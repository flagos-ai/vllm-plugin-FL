# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Shorten the CPU input staging fence without moving the GPU model forward."""

import hashlib


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Expected one source anchor {before[:100]!r}")
    return text.replace(before, after)


def build(src, pinned_sha):
    if hashlib.sha256(src).hexdigest() != pinned_sha:
        raise ValueError("Unexpected input runner checksum")
    text = src.decode()
    if "import os\n" not in text:
        text = replace_once(text, "import itertools\n", "import itertools\nimport os\n")
    text = replace_once(
        text,
        "        # Persistent buffers for CUDA graphs.\n",
        """        self._pp_input_fence_file = os.getenv("DSV4_PP_INPUT_FENCE_FILE")
        self._pp_input_fence_enabled = False
        self._pp_input_fence_poll_at = 0.0

        # Persistent buffers for CUDA graphs.
""",
    )
    text = replace_once(
        text,
        """    def _preprocess(
        self,
        scheduler_output: "SchedulerOutput",
        num_input_tokens: int,  # Padded
        intermediate_tensors: IntermediateTensors | None = None,
""",
        """    def _preprocess(
        self,
        scheduler_output: "SchedulerOutput",
        num_input_tokens: int,  # Padded
        intermediate_tensors: IntermediateTensors | None = None,
        defer_pp_receive: bool = False,
""",
    )
    text = replace_once(
        text,
        """        if is_first_rank:
            intermediate_tensors = None
        else:
            assert intermediate_tensors is not None
            intermediate_tensors = self.sync_and_gather_intermediate_tensors(
""",
        """        if is_first_rank:
            intermediate_tensors = None
        elif not defer_pp_receive:
            assert intermediate_tensors is not None
            intermediate_tensors = self.sync_and_gather_intermediate_tensors(
""",
    )
    anchor = """            (
                input_ids,
                inputs_embeds,
                positions,
                intermediate_tensors,
                model_kwargs,
                ec_connector_output,
            ) = self._preprocess(
                scheduler_output, num_tokens_padded, intermediate_tensors
            )
"""
    replacement = """            defer_pp_receive = False
            if (
                self._pp_input_fence_file
                and self.prepare_inputs_event is not None
                and not self.use_async_scheduling and self.speculative_config is None
                and self.parallel_config.pipeline_parallel_size == 4
                and self.parallel_config.tensor_parallel_size == 8
                and self.parallel_config.data_parallel_size == 1
                and type(self)._preprocess is GPUModelRunner._preprocess
                and not get_pp_group().is_first_rank and intermediate_tensors is not None
                and not self.model_config.is_encoder_decoder and not self.supports_mm_inputs
                and not self.enable_prompt_embeds and not self.is_pooling_model
                and max_num_scheduled_tokens == 1
                and num_tokens_unpadded == num_tokens_padded == num_reqs == num_reqs_padded
                and not has_kv_transfer_group() and not has_ec_transfer()
            ):
                now = time.monotonic()
                if now >= self._pp_input_fence_poll_at:
                    self._pp_input_fence_poll_at = now + 1.0
                    try:
                        with open(self._pp_input_fence_file) as control:
                            enabled = control.read().strip() == "1"
                    except OSError:
                        enabled = False
                    if enabled != self._pp_input_fence_enabled:
                        logger.info("DSV4 record CPU input fence before PP activation receive=%s", enabled)
                        self._pp_input_fence_enabled = enabled
                defer_pp_receive = self._pp_input_fence_enabled

            (
                input_ids,
                inputs_embeds,
                positions,
                intermediate_tensors,
                model_kwargs,
                ec_connector_output,
            ) = self._preprocess(
                scheduler_output, num_tokens_padded, intermediate_tensors,
                **({"defer_pp_receive": True} if defer_pp_receive else {}),
            )

        if defer_pp_receive:
            # CPU staging memory is protected by its event above. Only PP
            # activation receive and device-to-device copies are left. Preserve
            # the normal receive, TP gather, graph-input addresses and stream.
            assert intermediate_tensors is not None
            intermediate_tensors = self.sync_and_gather_intermediate_tensors(
                num_tokens_padded, intermediate_tensors, True
            )
"""
    text = replace_once(text, anchor, replacement)
    compile(text, "vllm/v1/worker/gpu_model_runner.py", "exec")
    return text


BASE = "691f63bfef502a56429d1e0715352c7a83ce240ff2165c976f009850c023fc29"
UNIT_MAP = "c3d31717e855c34ea718260d262a1cc4580969af80d1f164708d75bfe621879e"
