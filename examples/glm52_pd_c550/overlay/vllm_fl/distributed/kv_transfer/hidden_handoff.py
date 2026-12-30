# SPDX-License-Identifier: Apache-2.0
"""Transfer the computed final prompt state with KV, preserving PD numerics.

Scoped to GLM MLA, equal TP, PP1, no speculative decoding. The decoder still
computes logits and samples normally. No probability or token is copied.
"""

import base64
import logging
import threading

import torch

logger = logging.getLogger(__name__)


class HiddenHandoff:
    def __init__(self, worker, config):
        self.worker = worker
        self.enabled = config.model_config.hf_config.model_type == "glm_moe_dsa"
        self.lock = threading.Lock()
        self.outgoing = {}
        self.incoming = {}
        if self.enabled and not (
            config.parallel_config.pipeline_parallel_size == 1
            and config.speculative_config is None
            and not config.cache_config.enable_prefix_caching
            and worker._physical_blocks_per_logical_kv_block == 1
        ):
            # Outside the validated scope keep the upstream recompute path.
            logger.warning(
                "GLM hidden handoff disabled: requires PP1, no "
                "speculative decoding and no prefix caching"
            )
            self.enabled = False
        self.hidden_size = config.model_config.hf_config.hidden_size

    def publish(self, req_ids, hidden_states, logits_indices, computed, scheduled):
        if not self.enabled or self.worker.kv_role == "kv_consumer":
            return
        with self.worker.reqs_need_send.lock:
            selected = [
                (i, rid)
                for i, rid in enumerate(req_ids)
                if rid in self.worker.reqs_need_send.reqs
            ]
        if not selected:
            return
        values = hidden_states[logits_indices].detach().cpu().contiguous()
        with self.lock:
            for index, rid in selected:
                raw = values[index].view(torch.uint8).numpy().tobytes()
                self.outgoing[rid] = {
                    "position": int(computed[index]) + int(scheduled[rid]) - 1,
                    "data": base64.b64encode(raw).decode("ascii"),
                }

    def export(self, request_ids):
        if not self.enabled:
            return None
        with self.lock:
            # Send-ready is committed only after the final prefill iteration.
            return {rid: self.outgoing[rid] for rid in request_ids}

    def receive(self, records, blocks):
        decoded = {}
        for rid, value in records.items():
            raw = base64.b64decode(value["data"])
            decoded[rid] = {
                "position": value["position"],
                "blocks": blocks[rid],
                "hidden": torch.frombuffer(
                    bytearray(raw), dtype=torch.bfloat16
                ).clone(),
            }
        with self.lock:
            self.incoming.update(decoded)

    def discard(self, request_ids):
        with self.lock:
            for rid in request_ids:
                self.outgoing.pop(rid, None)
                self.incoming.pop(rid, None)

    def forward(self, run_model, req_ids, padded_tokens, logits_indices):
        if not self.enabled or self.worker.kv_role == "kv_producer":
            return run_model()
        with self.lock:
            selected = [
                (i, rid, self.incoming[rid])
                for i, rid in enumerate(req_ids)
                if rid in self.incoming
            ]
        if not selected:
            return run_model()

        backups = []
        pure_handoff = len(selected) == len(req_ids)
        if pure_handoff:
            output = torch.zeros(
                (padded_tokens, self.hidden_size),
                dtype=torch.bfloat16,
                device=self.worker.kv_cache_device,
            )
        else:
            # Other requests in this batch still need a forward pass. Protect
            # the imported final KV block from the redundant last-token write.
            # Prefix caching is disabled, so these blocks are not shared with
            # any other request in the batch.
            for name, cache in self.worker.device_kv_caches.items():
                group = self.worker._layer_group_indices[name]
                block_size = self.worker._layer_specs[name].block_size
                ids = sorted(
                    {
                        value["blocks"][group][value["position"] // block_size]
                        for _, _, value in selected
                    }
                )
                indices = torch.tensor(ids, dtype=torch.int64, device=cache.device)
                # Byte views also cover packed/FP8 indexer caches without
                # depending on dtype-specific index_copy kernels.
                # Preserve whole blocks. A 2D alias uses Gems' row-gather
                # path; high-rank index_select otherwise materializes a
                # transposed copy of the entire KV layer on this backend.
                byte_cache = cache.view(torch.uint8).view(cache.shape[0], -1)
                backups.append(
                    (byte_cache, indices, byte_cache.index_select(0, indices))
                )
            output = run_model()
            for cache, indices, saved in backups:
                cache.index_copy_(0, indices, saved)

        indices = torch.tensor(
            [index for index, _, _ in selected],
            dtype=torch.int64,
            device=logits_indices.device,
        )
        destinations = logits_indices.index_select(0, indices)
        values = torch.stack([value["hidden"] for _, _, value in selected]).to(
            output.device
        )
        output.index_copy_(0, destinations, values)
        self.discard([rid for _, rid, _ in selected])
        return output
