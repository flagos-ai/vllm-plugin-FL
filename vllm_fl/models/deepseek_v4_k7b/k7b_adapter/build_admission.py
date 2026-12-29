# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Cap only the native WAITING-to-RUNNING admission loop on the fixed 64K V16 instance."""

from hashlib import sha256

V16 = "e488fc227b806c6b37f711a26fac77b22ba63c5c41d8cc80791b9a9058bff6ca"
INIT = """        self._dsv4_admission_file = os.getenv("DSV4_64K_ADMISSION_FILE")
        self._dsv4_admission_limit = self.max_num_running_reqs
        self._dsv4_admission_poll = 0.0
"""
METHOD = """    def _dsv4_admission_ceiling(self, now):
        if not self._dsv4_admission_file:
            return self.max_num_running_reqs
        if now >= self._dsv4_admission_poll:
            with open(self._dsv4_admission_file) as control:
                limit = int(control.read().strip())
            if limit not in (0, 18, 19, 20, 64):
                raise ValueError("DSV4_64K_ADMISSION_FILE must contain 0, 18, 19, 20 or 64")
            if (self.max_model_len != 66560 or self.max_num_running_reqs != 64
                    or self.vllm_config.speculative_config is not None
                    or self.scheduler_config.async_scheduling or self.parallel_config.pipeline_parallel_size != 4
                    or self.parallel_config.tensor_parallel_size != 8
                    or self.parallel_config.data_parallel_size != 1):
                raise ValueError("64K admission A/B expects V16 q16, TP8 PP4, max-num-seqs 64")
            limit = limit or self.max_num_running_reqs
            if limit != self._dsv4_admission_limit:
                logger.info("DSV4 64K WAITING admission limit=%d, worker capacity=%d",
                            limit, self.max_num_running_reqs)
            self._dsv4_admission_limit = limit
            self._dsv4_admission_poll = now + 0.25
        return self._dsv4_admission_limit

"""


def one(text, anchor, out):
    if text.count(anchor) != 1:
        raise RuntimeError("Unexpected source near " + repr(anchor))
    return text.replace(anchor, out)


def build(raw):
    if sha256(raw).hexdigest() != V16:
        raise RuntimeError(
            "Expected the final V16 scheduler after queue and PP-row overlays"
        )
    text = raw.decode()
    anchor = "        self.max_num_running_reqs = self.scheduler_config.max_num_seqs\n"
    text = one(text, anchor, anchor + INIT)
    anchor = "    def _reserve_prefill_lookahead(\n"
    text = one(text, anchor, METHOD + anchor)
    anchor = "            while (self.waiting or self.skipped_waiting) and token_budget > 0:\n"
    text = one(
        text,
        anchor,
        "            admission_ceiling = self._dsv4_admission_ceiling(scheduled_timestamp)\n"
        + anchor,
    )
    anchor = "                if num_running >= self.max_num_running_reqs:\n"
    text = one(text, anchor, "                if num_running >= admission_ceiling:\n")
    compile(text, "scheduler.py", "exec")
    return text
