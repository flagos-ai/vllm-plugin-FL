# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM v0.32.0 target_dependent_ar/cudagraph_utils.py.
"""NPU graph lifecycle for fixed-width autoregressive MTP drafts."""

from dataclasses import replace

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import prepare_inputs_to_capture
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.cudagraph_utils import (
    SpeculatorCudaGraphManager,
)

from vllm_fl.compilation.graph_params import GraphParams, use_graph_params

from .ascend_v2_graph import AscendGraphMixin


class AscendDraftGraphManager(AscendGraphMixin, SpeculatorCudaGraphManager):
    """Own a separate set of task handles for each draft phase."""

    def __init__(self, draft, width):
        super().__init__(
            draft.vllm_config, draft.device, CUDAGraphMode.FULL_DECODE_ONLY, width
        )
        self._init_npu_graphs(draft.vllm_config)
        self._params = GraphParams()
        self._input_buffers = None

    def capture(
        self,
        forward_fn,
        model_state,
        input_buffers,
        block_tables,
        attn_groups,
        kv_cache_config,
        progress_bar_desc="Capturing MTP graphs",
        specialize_spec_tokens=False,
    ):
        if not self.needs_capture():
            return
        if specialize_spec_tokens:
            raise NotImplementedError("Ascend MTP graphs require fixed draft counts")
        draft = forward_fn.__self__
        self.runtime.bind_attention_groups(attn_groups)
        self._input_buffers = input_buffers

        def create_forward_fn(desc, warmup):
            n = desc.num_reqs
            tokens = desc.num_tokens
            metadata, slots = prepare_inputs_to_capture(
                n,
                tokens,
                model_state,
                input_buffers,
                block_tables,
                attn_groups,
                kv_cache_config,
                full_cudagraph=True,
                max_query_len=self.decode_query_len,
            )
            if not warmup:
                # Upstream opens its own forward context for the draft. Pass
                # capture intent with a private copy of each draft layer's metadata.
                metadata = dict(metadata)
                for name in draft.draft_attn_layer_names:
                    metadata[name] = replace(metadata[name], draft_capture=True)
                self._capture_metadata[desc] = {
                    name: metadata[name] for name in draft.draft_attn_layer_names
                }
            across_dp = (
                torch.full((self.dp_size,), tokens, dtype=torch.int32)
                if self.dp_size > 1
                else None
            )
            extra = {}
            if self.decode_query_len == 1:
                extra["num_speculative_steps"] = draft.num_speculative_steps
            return lambda mode: forward_fn(
                n, tokens, metadata, slots, across_dp, mode, **extra
            )

        try:
            with use_graph_params(self._params):
                self._capture_graphs(create_forward_fn, progress_bar_desc)
                for desc in self.graphs:
                    tasks = self._params.attn_params.get(self._descriptor(desc), ())
                    if not tasks:
                        raise RuntimeError(
                            "MTP graph capture requires draft attention tasks"
                        )
        except Exception:
            self.release_graphs()
            raise

    def run_fullgraph(self, desc):
        # The prefill pass reads target lengths. Additional draft steps read
        # the draft buffers updated after rejection and after each proposal.
        lengths = self._input_buffers.seq_lens[: desc.num_reqs].cpu().tolist()
        lengths = [max(length, self.decode_query_len) for length in lengths]
        metadata = {
            name: replace(meta, seq_lens_list=lengths, draft_capture=False)
            for name, meta in self._capture_metadata[desc].items()
        }
        with use_graph_params(self._params):
            return self._replay(desc, metadata)

    def release_graphs(self):
        with use_graph_params(self._params):
            super().release_graphs()
        self._input_buffers = None
