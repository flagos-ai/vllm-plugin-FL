# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Build the opt-in V1 synchronous PP decode quota for the pinned C550 image."""

import hashlib

NATIVE_SHA256 = "4b79ab760c3864af6838d555c01335deea3aac97c9be2be415fa0e5dab32f07e"


def build_overlay(source: bytes) -> str:
    if hashlib.sha256(source).hexdigest() != NATIVE_SHA256:
        raise ValueError("The input scheduler differs from vLLM-MetaX 0.28.0")
    native = source.decode()
    changes = [
        ("import itertools\n", "import itertools\nimport os\n"),
        (
            "        self.max_num_running_reqs = self.scheduler_config.max_num_seqs\n",
            """        self.max_num_running_reqs = self.scheduler_config.max_num_seqs
        self.pp_decode_batch = int(os.environ.get("DSV4_PP_DECODE_BATCH", "0"))
        self.pp_decode_batch_file = os.environ.get("DSV4_PP_DECODE_BATCH_FILE")
        self.pp_decode_batch_next_read = 0.0
        if self.pp_decode_batch or self.pp_decode_batch_file:
            if (self.scheduler_config.async_scheduling or self.vllm_config.speculative_config
                    or self.parallel_config.pipeline_parallel_size < 2):
                raise ValueError("DSV4 split decode requires synchronous PP, without speculation")
            if not 0 <= self.pp_decode_batch <= self.max_num_running_reqs:
                raise ValueError("DSV4_PP_DECODE_BATCH outside the active request limit")
""",
        ),
        (
            "        # First, schedule the RUNNING requests.\n",
            """        # Reconfigure only between experiments, by atomically replacing the
        # optional host file. Zero restores the native synchronous scheduler.
        if self.pp_decode_batch_file and scheduled_timestamp >= self.pp_decode_batch_next_read:
            self.pp_decode_batch_next_read = scheduled_timestamp + 1.0
            with open(self.pp_decode_batch_file) as decode_config:
                quota = int(decode_config.read())
            if not 0 <= quota <= self.max_num_running_reqs:
                raise ValueError("DSV4 decode quota outside the active request limit")
            if quota != self.pp_decode_batch:
                logger.info("Applying DSV4 PP decode batch size %d", quota)
                self.pp_decode_batch = quota
        scheduled_pp_decodes = set()
        # First, schedule the RUNNING requests.
""",
        ),
        (
            "            # Schedule newly needed KV blocks for the request.\n",
            """            # Charge only a request consuming its confirmed next token.
            # Replay and chunked prefill retain the full native token budget.
            quota_decode = (self.pp_decode_batch and num_new_tokens == 1
                            and request.num_computed_tokens >= request.num_prompt_tokens
                            and request.num_computed_tokens == request.num_tokens - 1)
            if quota_decode and len(scheduled_pp_decodes) >= self.pp_decode_batch:
                req_index += 1
                continue
            # Schedule newly needed KV blocks for the request.
""",
        ),
        (
            "                            scheduled_running_reqs.remove(preempted_req)\n",
            """                            scheduled_running_reqs.remove(preempted_req)
                            scheduled_pp_decodes.discard(preempted_req_id)
""",
        ),
        (
            "            scheduled_running_reqs.append(request)\n",
            """            scheduled_running_reqs.append(request)
            if quota_decode:
                scheduled_pp_decodes.add(request.request_id)
""",
        ),
    ]
    for before, after in changes:
        if native.count(before) != 1:
            raise ValueError(f"Unexpected scheduler source at {before.strip()}")
        native = native.replace(before, after)
    return native
