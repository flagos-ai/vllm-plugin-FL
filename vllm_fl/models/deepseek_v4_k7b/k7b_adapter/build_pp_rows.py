# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Extend V14r2's validated PP activation-header path to exact 12/13/16-row decode."""

import hashlib

SCHED = "vllm/v1/core/sched/scheduler.py"
WORKER = "vllm/v1/worker/gpu_worker.py"
SCHEMA = "vllm/v1/core/sched/output.py"
GROUP = "vllm/distributed/parallel_state.py"
DIGESTS = {
    SCHED: {
        "9e373a5b0851f3e557c957048c33b165f2276eb3fc3285599f5ecdb92c991318",
        "d84bcfcd3c005cbb5fc3c7c40a8a3b7cf458c4d6e44d17777349ed7d506e044f",
    },
    WORKER: {"0d953e52506cc758173f9aa2ae525e3cc8a30e249adafb191b2d5b5df9a6a1ad"},
}


def replace(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Expected V14r2 source at {before[:80]!r}")
    return text.replace(before, after)


def derive(name, source):
    if hashlib.sha256(source).hexdigest() not in DIGESTS[name]:
        raise ValueError(f"Unexpected V14r2 source for {name}")
    text = source.decode()
    if name == WORKER:
        text = replace(
            text,
            "        self._dsv4_q16_header = None",
            "        self._dsv4_pp_headers = {}",
        )
        text = replace(
            text,
            """            self._dsv4_q16_header = [("hidden_states", TensorMetadata(
                "cuda", vllm_config.model_config.dtype,
                torch.Size([16, hf.hc_mult, hf.hidden_size]),
            ))]""",
            """            for rows in (12, 13, 16):
                self._dsv4_pp_headers[rows] = [("hidden_states", TensorMetadata(
                    "cuda", vllm_config.model_config.dtype,
                    torch.Size([rows, hf.hc_mult, hf.hidden_size]),
                ))]""",
        )
        text = replace(
            text,
            """            if (self._dsv4_q16_header is None or num_scheduled_tokens != 16
                    or len(scheduler_output.num_scheduled_tokens) != 16):
                raise ValueError("Invalid q16 static-header RPC for this worker or batch")
            pp_header = self._dsv4_q16_header""",
            """            counts = scheduler_output.num_scheduled_tokens
            pp_header = self._dsv4_pp_headers.get(num_scheduled_tokens)
            if (pp_header is None or len(counts) != num_scheduled_tokens
                    or any(tokens != 1 for tokens in counts.values())):
                raise ValueError("Invalid static PP header RPC for this worker or decode shape")""",
        )
    else:
        text = replace(
            text,
            """        if (self._dsv4_pp_metadata_file and len(scheduled_pp_decodes) == 16
                and len(num_scheduled_tokens) == total_num_scheduled_tokens == 16):""",
            """        if (self._dsv4_pp_metadata_file and total_num_scheduled_tokens in (12, 13, 16)
                and len(scheduled_pp_decodes) == len(num_scheduled_tokens) == total_num_scheduled_tokens):""",
        )
    compile(text, name, "exec")
    return text
