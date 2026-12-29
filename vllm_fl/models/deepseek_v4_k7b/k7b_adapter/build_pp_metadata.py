# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Specialize the fixed-q16 DeepSeek V4 PP metadata contract on vLLM-MetaX 0.28.0."""

import ast
import hashlib

WORKER = "vllm/v1/worker/gpu_worker.py"
GROUP = "vllm/distributed/parallel_state.py"
SCHED = "vllm/v1/core/sched/scheduler.py"
OUTPUT = "vllm/v1/core/sched/output.py"
EXECUTOR = "vllm/v1/executor/multiproc_executor.py"
MQ = "vllm/distributed/device_communicators/shm_broadcast.py"
DIGESTS = {
    OUTPUT: "51643386fab3a56b7747aa784ad657833966ebe823acee1f37222e33c1e5696a",
    MQ: "f3e7a3f3ff713fccbd535e0d41650ee05bdf8677e83d4b90519910645022c30b",
    SCHED: "2d35ed03e554055ab5fd7a0d5d272ca57c086fde0a4864d9320dc95effd273e0",
    EXECUTOR: "d5ca86635611758c2bd543ffd1fe9ad200db62880ce1f47eda8e4c63847595ea",
    WORKER: "5e8faf3e00649289c81c2917dd4557a80b0b351c33295d8e0c4b204a304e6552",
    GROUP: "c6d65b96a260ea0d779da1073d1799392813eee74c9ed44753dfa56f4e7a9e4c",
}


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected source anchor {old!r}")
    return source.replace(old, new)


def worker(source):
    source = replace(source, "    Handle,\n", "    Handle,\n    TensorMetadata,\n")
    anchor = "        self._pp_send_work: list[Handle] = []\n"
    source = replace(
        source,
        anchor,
        anchor
        + """
        self._dsv4_q16_header = None
        hf = vllm_config.model_config.hf_config
        if (
            getattr(hf, "architectures", None) == ["DeepseekV4ForCausalLM"]
            and vllm_config.parallel_config.pipeline_parallel_size == 4
            and vllm_config.parallel_config.tensor_parallel_size == 8
            and vllm_config.parallel_config.data_parallel_size == 1
            and vllm_config.speculative_config is None
            and not vllm_config.scheduler_config.async_scheduling
            and not self.use_v2_model_runner
        ):
            # DeepseekV4Model.forward returns exactly this tensor on non-last PP
            # stages. Its sequence-parallel path only activates for PP=1.
            self._dsv4_q16_header = [("hidden_states", TensorMetadata(
                "cuda", vllm_config.model_config.dtype,
                torch.Size([16, hf.hc_mult, hf.hidden_size]),
            ))]
""",
    )
    anchor = (
        "        num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens\n"
    )
    source = replace(
        source,
        anchor,
        anchor
        + """        # The PP sender and receiver see the bit from the same RPC payload.
        pp_header = None
        if getattr(scheduler_output, "dsv4_static_pp_metadata", False):
            if (self._dsv4_q16_header is None or num_scheduled_tokens != 16
                    or len(scheduler_output.num_scheduled_tokens) != 16):
                raise ValueError("Invalid q16 static-header RPC for this worker or batch")
            pp_header = self._dsv4_q16_header
""",
    )
    source = replace(
        source,
        "                    all_gather_tensors=all_gather_tensors,\n",
        "                    all_gather_tensors=all_gather_tensors,\n                    static_metadata=pp_header,\n",
    )
    source = replace(
        source,
        "            all_gather_tensors=all_gather_tensors,\n        )\n\n        return None",
        "            all_gather_tensors=all_gather_tensors,\n            static_metadata=pp_header,\n        )\n\n        return None",
    )
    return source


def group(source):
    anchor = "        all_gather_tensors: dict[str, bool] | None = None,\n"
    for name in ("isend_tensor_dict", "irecv_tensor_dict"):
        begin = source.index("    def " + name + "(")
        end = source.index("\n    def ", begin + 5)
        fn = replace(
            source[begin:end],
            anchor,
            anchor + "        static_metadata: list[tuple[str, Any]] | None = None,\n",
        )
        source = source[:begin] + fn + source[end:]
    source = replace(
        source,
        "        self.send_object(metadata_list, dst=dst)\n",
        """        if static_metadata is None:
            self.send_object(metadata_list, dst=dst)
        elif metadata_list != static_metadata:
            raise RuntimeError(f"DSV4 PP q16 header mismatch: {metadata_list!r} != {static_metadata!r}")
""",
    )
    source = replace(
        source,
        "        recv_metadata_list = self.recv_object(src=src)\n",
        """        recv_metadata_list = (
            self.recv_object(src=src) if static_metadata is None else static_metadata
        )
""",
    )
    return source


def scheduler(source):
    anchor = "        self.pp_decode_batch_next_read = 0.0\n"
    source = replace(
        source,
        anchor,
        anchor
        + """        # Only the controlling scheduler reads this file. A single immutable
        # mode bit travels with the batch to every TP and PP rank.
        self._dsv4_pp_metadata_file = os.environ.get("DSV4_PP_STATIC_Q16_FILE")
        self._dsv4_pp_metadata_observed = None
""",
    )
    anchor = "        scheduler_output = SchedulerOutput(\n"
    return replace(
        source,
        anchor,
        """        static_pp_header = False
        if (self._dsv4_pp_metadata_file and len(scheduled_pp_decodes) == 16
                and len(num_scheduled_tokens) == total_num_scheduled_tokens == 16):
            with open(self._dsv4_pp_metadata_file) as switch:
                value = switch.read().strip()
            if value not in ("0", "1"):
                raise ValueError("DSV4_PP_STATIC_Q16_FILE must contain 0 or 1")
            static_pp_header = value == "1"
            if self._dsv4_pp_metadata_observed != static_pp_header:
                logger.info("DSV4 PP q16 scheduler RPC static header=%d", static_pp_header)
                self._dsv4_pp_metadata_observed = static_pp_header

"""
        + anchor
        + "            dsv4_static_pp_metadata=static_pp_header,\n",
    )


def output_schema(source):
    classes = [
        c
        for c in ast.parse(source).body
        if isinstance(c, ast.ClassDef) and c.name == "SchedulerOutput"
    ]
    if len(classes) != 1:
        raise ValueError("Expected SchedulerOutput")
    cls = classes[0]
    decorators = [d.func if isinstance(d, ast.Call) else d for d in cls.decorator_list]
    if not any(isinstance(d, ast.Name) and d.id == "dataclass" for d in decorators):
        raise ValueError("Expected the v1 SchedulerOutput dataclass")
    fields = {
        n.target.id
        for n in cls.body
        if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
    }
    if (
        not {"scheduled_new_reqs", "num_scheduled_tokens", "total_num_scheduled_tokens"}
        <= fields
        or "dsv4_static_pp_metadata" in fields
    ):
        raise ValueError("Unexpected SchedulerOutput fields")
    # Append a defaulted field, preserving all existing positional and keyword callers.
    lines = source.splitlines(keepends=True)
    lines.insert(cls.end_lineno, "\n    dsv4_static_pp_metadata: bool = False\n")
    return "".join(lines)


def check_transport(site):
    for rel in (EXECUTOR, MQ):
        if hashlib.sha256((site / rel).read_bytes()).hexdigest() != DIGESTS[rel]:
            raise ValueError(f"Expected pinned MetaX 0.28.0 transport file {rel}")
