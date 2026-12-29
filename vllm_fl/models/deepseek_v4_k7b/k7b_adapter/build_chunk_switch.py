# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Add a head-only, same-service prefill threshold switch after the V14r2 overlays."""

import hashlib

V14R2 = "9e373a5b0851f3e557c957048c33b165f2276eb3fc3285599f5ecdb92c991318"
INIT = """        self._dsv4_prefill_limit_file = os.environ.get("DSV4_PP_PREFILL_LIMIT_FILE")
        self._dsv4_prefill_limit_next_read = 0.0
        if self._dsv4_prefill_limit_file and (
            self.scheduler_config.long_prefill_token_threshold != 128
            or self.max_num_scheduled_tokens != 1024
            or self.scheduler_config.max_num_batched_tokens != 1024
            or not self.scheduler_config.enable_chunked_prefill
        ):
            raise ValueError("DSV4 prefill limit switch expects V14r2's initial 128/1024 configuration")
"""
POLL = """        # Only the scheduler reads this file. Worker RPC payloads already
        # contain the final per-request token counts, including in-flight work.
        if (self._dsv4_prefill_limit_file
                and scheduled_timestamp >= self._dsv4_prefill_limit_next_read):
            with open(self._dsv4_prefill_limit_file) as control:
                limit = int(control.read())
            if limit not in (128, 256, 512):
                raise ValueError("DSV4_PP_PREFILL_LIMIT_FILE must contain 128, 256, or 512")
            if self._dsv4_prefill_limit_next_read == 0.0 or limit != self.scheduler_config.long_prefill_token_threshold:
                logger.info("Applying DSV4 prefill limit %d; batch budget 1024", limit)
            self.scheduler_config.long_prefill_token_threshold = limit
            self._dsv4_prefill_limit_next_read = scheduled_timestamp + 0.25
"""


def build(source):
    if hashlib.sha256(source).hexdigest() != V14R2:
        raise ValueError(
            "Expected V14r2 scheduler after build_decode and build_pp_metadata"
        )
    src = source.decode()
    for marker, added in [
        ("        self.max_model_len = vllm_config.model_config.max_model_len\n", INIT),
        ("        scheduled_pp_decodes = set()\n", POLL),
    ]:
        if src.count(marker) != 1:
            raise ValueError(f"Unexpected V14r2 anchor {marker!r}")
        src = src.replace(marker, added + marker)
    compile(src, "scheduler.py", "exec")
    return src
