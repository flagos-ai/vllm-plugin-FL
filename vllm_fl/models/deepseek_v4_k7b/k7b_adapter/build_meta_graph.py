# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Overlay the pinned V14r2/V16 site. Run after the other runner/scheduler overlays."""

from hashlib import sha256

RUN = "vllm/v1/worker/gpu_model_runner.py"
HELPER = "vllm/v1/worker/q16_metadata_graph.py"
SCHED = "vllm/v1/core/sched/scheduler.py"
SCHEMA = "vllm/v1/core/sched/output.py"


def digests(long_context):
    return {
        RUN: {"debca09da2d7f79466752072db14abcfefd69e0da22cd0aa737d80c32e135604"},
        SCHEMA: {"df6b8d21801b514de45307322e6fb5b79900a985a7684f51bca9eee65d717aa3"},
        SCHED: {
            (
                "0431cfc4d89a86bdc20859e2cfd5dfe5dfe83c25afa7b7e139b335f7f0afca04"
                if long_context
                else "0f843bbdd0ae927373994e8a55912f9a5b9c1a2d2faba92f917e3f25811444b9"
            )
        },
    }


READY = """                if (
                    self._q16_prepare_graph and is_graph_capturing and pad_attn
                    and self._q16_graph is None and num_active_loras == 0
                    and num_reqs == num_reqs_padded == num_tokens_unpadded == num_tokens_padded == 16
                    and max_query_len == 1 and ubatch_slices_padded is None
                    and self.speculative_config is None and not self.use_async_scheduling
                    and self.parallel_config.pipeline_parallel_size == 4
                    and self.parallel_config.tensor_parallel_size == 8
                    and self.parallel_config.data_parallel_size == self.dcp_world_size == 1
                    and self.parallel_config.prefill_context_parallel_size == 1
                    and self.model_config.hf_config.architectures == ["DeepseekV4ForCausalLM"]
                    and not self.routed_experts_initialized and self.lora_config is None
                    and not self.model_config.is_encoder_decoder and not self.is_mm_prefix_lm
                    and not self.cache_config.kv_sharing_fast_prefill
                    and not self.cache_config.use_replayssm and self.model_config.rswa_window is None
                    and not has_kv_transfer_group() and not has_ec_transfer()
                    and type(self.model) in (CUDAGraphWrapper, BreakableCUDAGraphWrapper)
                ):
                    allowed = {"DeepseekV32IndexerMetadataBuilder", "DeepseekV4FlashMLAMetadataBuilder",
                        "DeepseekSparseSWAMetadataBuilder", "DeepseekSparseSWAFlashMLAMetadataBuilder",
                        "CompressorMetadataBuilder"}
                    names = {type(g.get_metadata_builder(0)).__name__
                             for groups in self.attn_groups for g in groups}
                    if not names <= allowed:
                        raise RuntimeError(f"Unexpected DSV4 q16 builders: {names}")
                    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
                    if BreakableCUDAGraphCapture.is_active() or torch.cuda.is_current_stream_capturing():
                        raise RuntimeError("Q16 metadata graph capture must precede the model capture")
                    self._q16_force_unit_rows = True
                    try:
                        candidate = Q16MetadataGraph(self, slot_mappings_by_group)
                    finally:
                        self._q16_force_unit_rows = False
                    compared = candidate.check_startup(self, slot_mappings_by_group)
                    self._q16_graph = candidate
                    logger.info("DSV4 q16 metadata graph passed two boundary cases, %d tensor fields, builders %s",
                                compared, sorted(names))

"""
LIVE = """            q16_mode = scheduler_output.dsv4_metadata_graph
            graph = self._q16_graph
            if (q16_mode and graph is not None and pad_attn and not use_spec_decode
                    and num_reqs == num_reqs_padded == num_tokens_unpadded == num_tokens_padded == 16
                    and max_num_scheduled_tokens == 1 and ubatch_slices_attn is None
                    and not cascade_attn_prefix_lens and not scheduler_output.scheduled_encoder_inputs
                    and q16_model_has_full_entry(self.model, batch_desc,
                                                 CUDAGraphWrapper, BreakableCUDAGraphWrapper)
                    and graph.compatible(self, slot_mappings_by_group)):
                if q16_mode == 2 and not graph.tested_real_batch:
                    compared, oracle = graph.check(self, slot_mappings_by_group, return_layers=True)
                    graph.tested_real_batch = True
                    logger.info("DSV4 q16 metadata graph live equality: %d tensor fields", compared)
                    attn_metadata, spec_decode_common_attn_metadata = oracle, None
                else:
                    attn_metadata, spec_decode_common_attn_metadata = graph.replay(self)
                if not self._q16_graph_announced:
                    logger.info("DSV4 q16 metadata graph live replay active")
                    self._q16_graph_announced = True
            else:
                if q16_mode and not self._q16_graph_fallback_logged:
                    logger.info("DSV4 q16 native metadata fallback: candidate=%s wrapper=%s "
                                "mode=%s descriptor=%s prefill=%s spec=%s ubatch=%s",
                                graph is not None, type(self.model).__name__, cudagraph_mode, batch_desc,
                                bool(cascade_attn_prefix_lens), use_spec_decode, ubatch_slices_attn is not None)
                    self._q16_graph_fallback_logged = True
"""
SCHEDULE = """        metadata_mode = 0
        if (self._dsv4_metadata_file and len(scheduled_pp_decodes) == 16
                and len(num_scheduled_tokens) == total_num_scheduled_tokens == 16):
            with open(self._dsv4_metadata_file) as switch:
                metadata_mode = int(switch.read().strip())
            if metadata_mode not in (0, 2):
                raise ValueError("DSV4_METADATA_GRAPH_FILE expects 0 or 2 with first real batch equality")
"""


def replace(src, orig, revised):
    if src.count(orig) != 1:
        raise ValueError(f"Missing unique source anchor {orig[:80]!r}")
    return src.replace(orig, revised)


def overlay(name, raw, long_context):
    if sha256(raw).hexdigest() not in digests(long_context)[name]:
        raise ValueError(f"Unexpected {name} checksum {sha256(raw).hexdigest()}")
    src = raw.decode()
    if name == SCHEMA:
        marker = "    dsv4_static_pp_metadata: bool = False\n"
        src = replace(src, marker, marker + "    dsv4_metadata_graph: int = 0\n")
    elif name == SCHED:
        marker = "        self._dsv4_pp_metadata_observed = None\n"
        src = replace(
            src,
            marker,
            marker
            + '        self._dsv4_metadata_file = os.getenv("DSV4_METADATA_GRAPH_FILE")\n',
        )
        marker = "        scheduler_output = SchedulerOutput(\n            dsv4_static_pp_metadata=static_pp_header,"
        src = replace(
            src,
            marker,
            SCHEDULE + marker + "\n            dsv4_metadata_graph=metadata_mode,",
        )
    else:
        marker = (
            "from vllm.compilation.cuda_graph import CUDAGraphStat, CUDAGraphWrapper\n"
        )
        src = replace(
            src,
            marker,
            marker
            + "from vllm.v1.worker.q16_metadata_graph import Q16MetadataGraph, q16_model_has_full_entry\n",
        )
        marker = "        self._unit_map_enabled = False\n"
        src = replace(
            src,
            marker,
            marker
            + """        self._q16_prepare_graph = False
        self._q16_force_unit_rows = False
        self._q16_graph = None
        self._q16_graph_announced = False
        self._q16_graph_fallback_logged = False
""",
        )
        marker = "        if self._unit_map_file and not for_cudagraph_capture and ("
        src = replace(
            src,
            marker,
            """        if self._q16_force_unit_rows:
            cm_base._unit_query_rows = cm_base.query_start_loc[:-1]
        el"""
            + marker.lstrip(),
        )
        marker = "            start_free_gpu_memory = torch.accelerator.get_memory_info()[0]\n"
        src = replace(
            src,
            marker,
            marker
            + '            self._q16_prepare_graph = bool(os.getenv("DSV4_METADATA_GRAPH_FILE"))\n',
        )
        marker = "        # Disable cudagraph capturing globally, so any unexpected cudagraph\n"
        src = replace(
            src,
            marker,
            """        if self._q16_prepare_graph and self._q16_graph is None:
            logger.info("DSV4 q16 metadata graph not captured: wrapper=%s mode=%s sizes=%s "
                        "architecture=%s async=%s TP=%d PP=%d DP=%d DCP=%d PCP=%d "
                        "LoRA=%s routed_experts=%s spec=%s",
                        type(self.model).__name__, self.compilation_config.cudagraph_mode,
                        self.compilation_config.cudagraph_capture_sizes, self.model_config.hf_config.architectures,
                        self.use_async_scheduling, self.parallel_config.tensor_parallel_size,
                        self.parallel_config.pipeline_parallel_size, self.parallel_config.data_parallel_size,
                        self.dcp_world_size, self.parallel_config.prefill_context_parallel_size,
                        self.lora_config is not None, self.routed_experts_initialized,
                        self.speculative_config is not None)
        self._q16_prepare_graph = False
"""
            + marker,
        )
        marker = "                pad_attn = cudagraph_runtime_mode == CUDAGraphMode.FULL\n                attn_metadata, _ ="
        src = replace(
            src,
            marker,
            marker.split("\n")[0] + "\n" + READY + "                attn_metadata, _ =",
        )
        left = src.index(
            "            attn_metadata, spec_decode_common_attn_metadata = (\n"
        )
        right = src.index("\n\n", left)
        original = src[left:right]
        src = replace(
            src,
            original,
            LIVE + "\n".join("    " + line for line in original.splitlines()),
        )
    compile(src, name, "exec")
    return src
