# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Build V9 pure-decode queue depth 4/5/6 and matching RPC transport bounds."""

from hashlib import sha256
from textwrap import indent

CORE = "vllm/v1/engine/core.py"
MP = "vllm/v1/executor/multiproc_executor.py"
PAR = "vllm/distributed/parallel_state.py"
PINNED = {
    CORE: "f4b1e07b6d91fac1549bc74a5c804e5a88793d663b5dc045c9e455db6550f5ad",
    MP: "d5ca86635611758c2bd543ffd1fe9ad200db62880ce1f47eda8e4c63847595ea",
    PAR: "c6d65b96a260ea0d779da1073d1799392813eee74c9ed44753dfa56f4e7a9e4c",
}


def once(text, anchor, result):
    if text.count(anchor) != 1:
        raise ValueError(f"Expected exactly one occurrence of {anchor[:80]!r}")
    return text.replace(anchor, result)


POLICY = """def _pure_decode_queue_depth(self, batch_queue):
    # Native input, result and response accounting continue to run in FIFO order.
    limit = self.batch_queue_size
    if not self._pp_depth_file:
        return limit
    now = time.monotonic()
    if now >= self._pp_depth_poll:
        self._pp_depth_poll = now + 1.0
        try:
            with open(self._pp_depth_file) as handle:
                requested = int(handle.read().strip())
        except (OSError, ValueError):
            requested = limit
        requested = requested if requested in (4, 5, 6) else limit
        if requested != self._pp_depth:
            self._pp_depth = requested
            self._pp_depth_observed = limit
            logger.info("DSV4 requested pure-decode queue depth %d", requested)
    if self._pp_depth == limit:
        return limit
    sched = self.scheduler
    if not sched.running or sched.waiting or sched.skipped_waiting:
        return limit
    # A completed prompt has its first genuine output token. For a ready
    # decode exactly one token is uncomputed, for an in-flight decode none.
    ready = False
    for req in sched.running:
        in_flight = req.num_in_flight_tokens
        if (req.num_output_tokens == 0 or req.is_prefill_chunk
                or req.num_stale_output_tokens or req.num_output_placeholders
                or req.use_structured_output or in_flight not in (0, 1)
                or req.num_computed_tokens < req.num_prompt_tokens
                or req.num_tokens - req.num_computed_tokens != 1 - in_flight):
            return limit
        ready |= in_flight == 0
    if not ready:
        return limit
    queued_tokens = 0
    for _, out, _ in batch_queue:
        if (out.scheduled_new_reqs or out.scheduled_encoder_inputs
                or out.scheduled_spec_decode_tokens or out.pending_structured_output_tokens
                or not out.num_scheduled_tokens
                or max(out.num_scheduled_tokens.values()) != 1):
            return limit
        queued_tokens += out.total_num_scheduled_tokens
    # Leave enough of the original KV in-flight upper bound for a whole next
    # scheduler step even if preemption changes the shape of the next batch.
    if queued_tokens > (limit - 1) * sched.max_num_scheduled_tokens:
        return limit
    return self._pp_depth

"""


def build(name, raw):
    accepted = {PINNED[name]}
    if name == PAR:
        # V9 optional q16 static peer metadata, applied before this overlay.
        accepted.add("813fcaf18b3badcb18f8372651822ad4ea882060fb2d82e414d99a2ce373ba0f")
    if sha256(raw).hexdigest() not in accepted:
        raise ValueError(f"Unexpected pinned file {name}")
    text = raw.decode()
    if name == CORE:
        anchor = "        self.batch_queue_size = vllm_config.max_concurrent_batches\n"
        text = once(
            text,
            anchor,
            anchor
            + """        self._pp_depth_file = os.getenv("DSV4_PP_DEPTH_FILE")
        self._pp_depth = self.batch_queue_size
        self._pp_depth_poll = 0.0
        self._pp_depth_observed = self.batch_queue_size
        if self._pp_depth_file and (
            self.batch_queue_size != 4 or vllm_config.use_v2_model_runner
            or vllm_config.scheduler_config.async_scheduling
            or vllm_config.speculative_config is not None
            or vllm_config.parallel_config.tensor_parallel_size != 8
            or vllm_config.parallel_config.pipeline_parallel_size != 4
            or vllm_config.parallel_config.data_parallel_size != 1
            or vllm_config.kv_transfer_config is not None
            or vllm_config.ec_transfer_config is not None
        ):
            raise ValueError("DSV4 queue depth requires native synchronous TP8/PP4/DP1 with no spec/KV connector")
""",
        )
        text = once(
            text,
            "self.batch_queue = deque(maxlen=self.batch_queue_size)",
            "self.batch_queue = deque(maxlen=6 if self._pp_depth_file else self.batch_queue_size)",
        )
        anchor = "    def step_with_batch_queue(\n"
        text = once(text, anchor, indent(POLICY, "    ") + anchor)
        text = once(
            text,
            "        assert len(batch_queue) < self.batch_queue_size\n",
            "        assert len(batch_queue) < batch_queue.maxlen\n"
            "        issue_depth = self._pure_decode_queue_depth(batch_queue)\n",
        )
        anchor = "        deferred_scheduler_output = None\n        if self.scheduler.has_requests():\n"
        text = once(
            text,
            anchor,
            "        deferred_scheduler_output = None\n"
            "        if len(batch_queue) < issue_depth and self.scheduler.has_requests():\n",
        )
        anchor = "                if len(batch_queue) < self.batch_queue_size and (\n"
        text = once(
            text,
            anchor,
            """                if self._pp_depth_file and len(batch_queue) > self._pp_depth_observed:
                    self._pp_depth_observed = len(batch_queue)
                    logger.info("DSV4 in-flight queue reached %d; microbatch rows=%s",
                                len(batch_queue), [len(s.num_scheduled_tokens) for _, s, _ in reversed(batch_queue)])
                if len(batch_queue) < issue_depth and (
""",
        )
    elif name == MP:
        anchor = "                max_chunk_bytes=max_chunk_bytes,\n                connect_ip=mq_connect_ip,\n"
        text = once(
            text,
            anchor,
            '                **({"max_chunks": 16} if os.getenv("DSV4_PP_DEPTH_FILE") else {}),\n'
            + anchor,
        )
    else:
        text = once(text, "import gc\n", "import gc\nimport os\n")
        for after in [
            "writer_rank=writer_rank,",
            "reader_rank=self.ranks[reader_rank_in_group],",
        ]:
            anchor = "            6,\n            " + after
            text = once(
                text,
                anchor,
                '            16 if os.getenv("DSV4_PP_DEPTH_FILE") else 6,\n            '
                + after,
            )
    compile(text, name, "exec")
    return text
