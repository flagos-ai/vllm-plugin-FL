# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Build the opt-in single-token request-map overlay after the V9 runner guard."""

from hashlib import sha256

RUNNER = "vllm/v1/worker/gpu_model_runner.py"
COMMON = "vllm/v1/attention/backend.py"
SWA = "vllm_metax/v1/attention/backends/mla/sparse_swa.py"
FILES = {
    RUNNER: "691f63bfef502a56429d1e0715352c7a83ce240ff2165c976f009850c023fc29",
    COMMON: "d77652795155fc743c3d8233b064cf855090d72aca485a48732b4fb3a1b736db",
    SWA: "b5a9405e200dbace19d91b3e1c70fad6d82fa54556a29536702869ecee9e9941",
}


def swap(source, original, updated):
    if source.count(original) != 1:
        raise ValueError(f"Expected a unique source anchor {original[:90]!r}")
    return source.replace(original, updated)


def overlay(name, source):
    if sha256(source).hexdigest() != FILES[name]:
        raise ValueError(f"Wrong pinned source for {name}")
    source = source.decode()
    if name == RUNNER:
        source = swap(source, "import itertools\n", "import itertools\nimport os\n")
        source = swap(
            source,
            "        # Persistent buffers for CUDA graphs.\n",
            """        # Optional A/B control, set to a node-local file containing 0 or 1.
        self._unit_map_file = os.getenv("DSV4_UNIT_MAP_FILE")
        self._unit_map_enabled = False
        self._unit_map_next_poll = 0.0

        # Persistent buffers for CUDA graphs.
""",
        )
        anchor = "        if self.dcp_world_size > 1:\n            self.dcp_local_seq_lens.cpu[:num_reqs] = get_dcp_local_seq_lens(\n"
        source = swap(
            source,
            anchor,
            """        if self._unit_map_file and not for_cudagraph_capture and (
            self.speculative_config is None and not self.use_async_scheduling
            and self.parallel_config.pipeline_parallel_size == 4
            and self.parallel_config.tensor_parallel_size == 8
            and self.parallel_config.data_parallel_size == 1
            and self.dcp_world_size == 1 and ubatch_slices is None
            and max_query_len == 1
            and num_tokens == num_reqs == num_reqs_padded == num_tokens_padded
        ):
            now = time.monotonic()
            if now >= self._unit_map_next_poll:
                self._unit_map_next_poll = now + 1.0
                try:
                    with open(self._unit_map_file) as control:
                        enabled = control.read().strip() == "1"
                except OSError:
                    enabled = False
                if enabled != self._unit_map_enabled:
                    logger.info("DSV4 exact single-token request map enabled=%s", enabled)
                    self._unit_map_enabled = enabled
            if self._unit_map_enabled:
                cm_base._unit_query_rows = cm_base.query_start_loc[:-1]

"""
            + anchor,
        )
    elif name == COMMON:
        source = swap(
            source,
            "    _token_to_req_indices_cache: torch.Tensor | None = None\n",
            "    _token_to_req_indices_cache: torch.Tensor | None = None\n"
            "    _unit_query_rows: torch.Tensor | None = None\n",
        )
        anchor = "        # Built from the device query_start_loc: adaptive verification decides the\n"
        source = swap(
            source,
            anchor,
            """        if self._unit_query_rows is not None:
            destination = buffer[:num_tokens]
            destination.copy_(self._unit_query_rows, non_blocking=True)
            self._token_to_req_indices_cache = destination
            return destination

"""
            + anchor,
        )
    else:
        start = source.index(
            "        query_lens = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]\n        x = torch.repeat_interleave"
        )
        end = source.index("\n\n", start)
        original = source[start:end]
        source = swap(
            source,
            original,
            """        if common_attn_metadata._unit_query_rows is not None:
            token_to_req_indices = self.token_to_req_indices[:num_reqs]
            token_to_req_indices.copy_(
                common_attn_metadata._unit_query_rows, non_blocking=True
            )
        else:
"""
            + "\n".join("    " + line for line in original.splitlines()),
        )
    compile(source, name, "exec")
    return source
