# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Trim unused sync PP history only on pinned C550 R1 short and cap18 V1 text runners."""

import ast
import hashlib

SCHED = "vllm/v1/core/sched/scheduler.py"
DIGESTS = {
    SCHED: "712a8b9d93b3c51c45b4035d8ffa140289ad43d328f7fa28b8eed31903b0c71f",
    "vllm_metax/v1/worker/gpu_worker.py": "9453e9efb1648b25222952f252f79686e4a403d363759288f5ebc6f6f69cd39c",
    "vllm/v1/worker/gpu_model_runner.py": "55d9809d088998d50083b137e1ac88b5559f810cada0d2cab352e540ef2ab1b5",
    "vllm/v1/core/sched/output.py": "7543510d0207cbb13a5fb3d5ada622e8c2adaa5e87e4bd5847b3da7663509c04",
    "vllm/v1/worker/gpu_worker.py": "3f7c501ba9c8ddc833ac3ad7baf84a63b0e535adb180463681c6bfadcee05d77",
    "vllm/v1/executor/multiproc_executor.py": "110da26709b2a6aab1de2617fc2e6534edc90066035e30ae1dd4569446c54698",
    "vllm/distributed/device_communicators/shm_broadcast.py": "f3e7a3f3ff713fccbd535e0d41650ee05bdf8677e83d4b90519910645022c30b",
}
INIT = """        self._dsv4_history_file = os.getenv("DSV4_PP_HISTORY_MODE_FILE")
        self._dsv4_history_mode = 0
        self._dsv4_history_next_poll = 0.0
        self._dsv4_history_samples = 0
        self._dsv4_history_audit_ids = []
        self._dsv4_history_skipped_reqs = 0
        self._dsv4_history_skipped_ids = 0
        p = self.parallel_config
        cfg = self.vllm_config
        if not (self.use_pp and not self.use_v2_model_runner and not self.scheduler_config.async_scheduling
                and cfg.speculative_config is None and cfg.kv_transfer_config is None and cfg.ec_transfer_config is None
                and self.connector is None and self.ec_connector is None and self.lora_config is None
                and not self.is_encoder_decoder and not self.is_encoder_only and not cfg.model_config.is_diffusion
                and (p.tensor_parallel_size, p.pipeline_parallel_size, p.data_parallel_size) == (8, 4, 1)
                and self.dcp_world_size == self.pcp_world_size == 1 and self.max_model_len == 66560):
            self._dsv4_history_file = None
"""
POLL = """        if self._dsv4_history_file and scheduled_timestamp >= self._dsv4_history_next_poll:
            self._dsv4_history_next_poll = scheduled_timestamp + 0.25
            try:
                with open(self._dsv4_history_file) as control:
                    mode = int(control.read().strip())
            except (OSError, ValueError):
                mode = 0
            if mode not in (0, 1, 2):
                mode = 0
            if mode != self._dsv4_history_mode:
                logger.info("DSV4 sync history mode=%d; previous skipped requests=%d token_ids=%d",
                            mode, self._dsv4_history_skipped_reqs, self._dsv4_history_skipped_ids)
                self._dsv4_history_mode = mode
                self._dsv4_history_samples = self._dsv4_history_skipped_reqs = self._dsv4_history_skipped_ids = 0
        self._dsv4_history_audit_ids.clear()
"""
# If we cannot prove this is regular confirmed single-token decode, keep the
# original snapshot. The initial request and genuine resume retain it too.
REPLACEMENT = """                    may_omit = (
                        self._dsv4_history_mode != 0 and idx < num_running_reqs
                        and num_scheduled_tokens[req_id] == 1 and not spec_decode_tokens
                        and req.num_output_tokens > 0
                        and req.num_prompt_tokens <= req.num_computed_tokens == req.num_tokens - 1
                        and req.prompt_token_ids is not None and req.prompt_embeds is None
                        and not req.has_encoder_inputs and not req.mm_features and not req.resumable
                        and req.pooling_params is None and not req.use_structured_output
                    )
                    if may_omit and self._dsv4_history_mode == 1:
                        if self._dsv4_history_skipped_reqs == 0:
                            # One atomic receipt per transition to compact mode, with no token values.
                            # This gives the paired short test evidence from the live scheduler itself.
                            import json
                            receipt = self._dsv4_history_file + ".receipt"
                            tmp = receipt + "." + str(os.getpid()) + ".tmp"
                            try:
                                with open(tmp, "w") as writer:
                                    json.dump({"time_ns": time.time_ns(), "stage": "sync-running-reentry",
                                               "prompt_tokens": req.num_prompt_tokens,
                                               "computed_tokens": req.num_computed_tokens,
                                               "history_token_ids_omitted": req.num_tokens,
                                               "new_token_ids_kept": len(token_ids)}, writer)
                                os.replace(tmp, receipt)
                            except OSError as error:
                                logger.warning("DSV4 cannot save sync history receipt: %s", error)
                        self._dsv4_history_skipped_reqs += 1
                        self._dsv4_history_skipped_ids += req.num_tokens
                    else:
                        all_token_ids[req_id] = req.all_token_ids.copy()
                        if may_omit and self._dsv4_history_mode == 2 and self._dsv4_history_samples < 3:
                            self._dsv4_history_audit_ids.append(req_id)
"""
AUDIT = """        # Diagnostic mode measures the real CPU envelope. Both encodings
        # are discarded and the original output continues to the workers.
        if (self._dsv4_history_audit_ids and not scheduler_output.scheduled_new_reqs
                and not scheduler_output.scheduled_cached_reqs.resumed_req_ids
                and len(scheduler_output.num_scheduled_tokens) == scheduler_output.total_num_scheduled_tokens
                and not scheduler_output.scheduled_encoder_inputs):
            import dataclasses
            import pickle
            cached = scheduler_output.scheduled_cached_reqs
            eligible = set(self._dsv4_history_audit_ids)
            kept = {rid: ids for rid, ids in cached.all_token_ids.items() if rid not in eligible}
            slim = dataclasses.replace(scheduler_output, scheduled_cached_reqs=dataclasses.replace(cached, all_token_ids=kept))
            # The pinned TP8/PP4 backend returns from PP3, TP0=24. Plain text
            # decode with no connector has no tensor/out-of-band payload.
            def packet_bytes(output):
                return len(pickle.dumps(("execute_model", (output,), {}, 24), protocol=pickle.HIGHEST_PROTOCOL))
            full_bytes, slim_bytes = packet_bytes(scheduler_output), packet_bytes(slim)
            logger.info("DSV4 sync history audit rows=%d eligible=%d token_ids=%d full_bytes=%d slim_bytes=%d",
                        len(scheduler_output.num_scheduled_tokens), len(eligible),
                        sum(len(cached.all_token_ids[rid]) for rid in eligible), full_bytes, slim_bytes)
            self._dsv4_history_samples += 1
"""


def swap(text, mark, change):
    if text.count(mark) != 1:
        raise ValueError(f"Unexpected scheduler source around {mark!r}")
    return text.replace(mark, change)


def digests(long_context):
    if long_context:
        return DIGESTS
    return {
        **DIGESTS,
        SCHED: "e488fc227b806c6b37f711a26fac77b22ba63c5c41d8cc80791b9a9058bff6ca",
    }


def build(raw, long_context):
    init = (
        INIT
        if long_context
        else swap(
            INIT, "self.max_model_len == 66560", "self.max_model_len in (8192, 17408)"
        )
    )
    if hashlib.sha256(raw).hexdigest() != digests(long_context)[SCHED]:
        raise ValueError("Expected the approved R1 scheduler for the selected context")
    text = raw.decode()
    anchor = "        self.use_v2_model_runner = vllm_config.use_v2_model_runner\n"
    text = swap(text, anchor, anchor + init)
    anchor = "        scheduled_pp_decodes = set()\n"
    text = swap(text, anchor, POLL + anchor)
    anchor = "                    all_token_ids[req_id] = req.all_token_ids.copy()\n"
    text = swap(text, anchor, REPLACEMENT)
    anchor = "        return scheduler_output\n"
    text = swap(text, anchor, AUDIT + anchor)
    compile(text, "scheduler.py", "exec")
    return text


def plugin_mentions(root):
    if (
        not (root / "platform.py").is_file()
        or not (root / "v1/worker/gpu_worker.py").is_file()
    ):
        raise ValueError("Cannot verify vendor worker source, retain native history")
    hits = []
    for path in sorted(root.rglob("*.py")):
        raw = path.read_text()
        if "all_token_ids" not in raw:
            continue
        for node in ast.walk(ast.parse(raw)):
            if (isinstance(node, ast.Attribute) and node.attr == "all_token_ids") or (
                isinstance(node, ast.Constant) and node.value == "all_token_ids"
            ):
                hits.append(f"{path.relative_to(root)}:{node.lineno}")
    return hits
