# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Collect one R11 window. An operator ID only counts after evidence review."""

import argparse
import base64
import csv
import hashlib
import inspect
import json
import math
import threading
import time
from contextlib import contextmanager
from functools import lru_cache, wraps
from importlib import metadata
from pathlib import Path

FIELDS = ("id", "function", "decision", "evidence")
OPERATORS = (
    "aten::copy_",
    "aten::addmm",
    "aten::mul",
    "aten::mm",
    "aten::add",
    "aten::cudnn_convolution_bias_fused",
    "aten::cat",
    "vllm::unified_attention_with_output",
    "FlashAttnFunc",
    "aten::cudnn_convolution",
    "aten::native_layer_norm",
    "FlashAttnVarlenFunc",
    "_C::fused_add_rms_norm",
    "aten::sin",
    "aten::masked_fill_",
    "_C_cache_ops::reshape_and_cache_flash",
    "rank_0_0.backbone.GraphModule.forward",
    "aten::cos",
    "aten::gelu",
    "rank_0_0.backbone.GraphModule.forward",
    "aten::_weight_norm_interface",
    "aten::sort",
    "aten::neg",
    "aten::fill_",
    "aten::pow",
    "aten::bitwise_not",
    "aten::logical_not",
    "aten::argmax",
    "null",
    "aten::silu",
    "aten::div_",
    "aten::exponential_",
    "aten::_softmax",
    "aten::index",
    "aten::reciprocal",
    "aten::upsample_nearest1d",
    "aten::index_select",
    "aten::sub",
    "aten::_index_put_impl_",
    "null",
    "aten::mish",
    "aten::scatter_",
    "_C::rms_norm",
    "aten::add_",
    "aten::gather",
    "aten::lt",
    "rank_0_0.backbone.GraphModule.forward",
    "aten::cumsum",
    "aten::elu",
    "aten::sum",
    "aten::div",
    "aten::reflection_pad1d",
    "aten::unfold_backward",
    "aten::bmm",
    "aten::max",
    "aten::arange",
    "aten::leaky_relu",
    "aten::exp",
    "aten::min",
    "aten::clamp",
    "aten::eq",
    "aten::_fft_r2c",
    "aten::upsample_linear1d",
    "aten::_fft_c2r",
    "aten::remainder",
    "aten::ge",
    "aten::any",
    "aten::complex",
    "aten::linalg_vector_norm",
    "aten::abs",
    "aten::gt",
    "aten::tanh",
    "aten::clamp_min",
    "aten::equal",
    "aten::linspace",
    "aten::ne",
)


def review(path, new=False):
    if new:
        with path.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(FIELDS)
            for i, name in enumerate(OPERATORS, 1):
                writer.writerow([i, name, "pending", ""])
        return
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Expected the original review header")
        rows = list(reader)
    if len(rows) != len(OPERATORS):
        raise ValueError("Incomplete review")
    hits = []
    for i, (row, name) in enumerate(zip(rows, OPERATORS, strict=True), 1):
        if (
            row["id"] != str(i)
            or row["function"] != name
            or None in row
            or row["decision"] not in ("hit", "miss", "mixed", "unknown")
            or not (row["evidence"] or "").strip()
        ):
            raise ValueError(f"Review the decision and evidence for ID {i}")
        if row["decision"] == "hit":
            hits.append(i)
    minimum = math.ceil(len(rows) * 0.8)
    print(
        json.dumps(
            {
                "reviewed_hits": hits,
                "total": len(rows),
                "threshold": minimum,
                "confirmed": len(hits),
                "without_sampling_write": len(set(hits) - {39}),
            }
        )
    )
    if len(hits) < minimum:
        raise SystemExit(1)


@lru_cache(maxsize=512)
def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@lru_cache(maxsize=1)
def tree_files():
    try:
        dist = metadata.distribution("flagtree")
    except metadata.PackageNotFoundError:
        return {}
    return {
        Path(dist.locate_file(f)).resolve(): f.hash.value
        for f in dist.files or ()
        if f.hash and f.hash.mode == "sha256"
    }


def from_tree(path):
    digest = (
        base64.urlsafe_b64encode(bytes.fromhex(file_sha(path))).decode().rstrip("=")
    )
    return tree_files().get(path) == digest


def origin(kernel):
    from triton.compiler.compiler import CompiledKernel, make_backend

    loader = Path(inspect.getfile(CompiledKernel)).resolve()
    codegen = Path(
        inspect.getfile(type(make_backend(kernel.metadata.target)))
    ).resolve()
    binary = kernel.kernel
    if not isinstance(binary, bytes | bytearray | memoryview):
        raise ValueError("Unavailable device binary")
    data = dict(
        kernel=kernel.name,
        binary_sha256=hashlib.sha256(binary).hexdigest(),
        loader_sha256=file_sha(loader),
        compiler_sha256=file_sha(codegen),
        flagtree_record_match=from_tree(loader) and from_tree(codegen),
    )
    fn = getattr(kernel.src, "fn", None)
    source = getattr(fn, "fn", fn)
    if callable(source):
        data.update(
            module=source.__module__,
            function=source.__qualname__,
            source_sha256=file_sha(Path(inspect.getfile(source)).resolve()),
        )
    return data


class Capture:
    """Observe JIT loads from initialization onward. Trace only the second pass."""

    def __init__(self, output):
        import torch
        from triton.compiler.compiler import CompiledKernel

        self.output = output
        self.cfg = torch._C._profiler._ExperimentalConfig(profile_all_threads=True)
        output.mkdir(parents=True, exist_ok=False)
        self.stage = "init"
        self.lock = threading.Lock()
        original = CompiledKernel._init_handles

        @wraps(original)
        def observe(kernel, *args, **kwargs):
            fresh = getattr(kernel, "module", None) is None
            result = original(kernel, *args, **kwargs)
            if fresh and getattr(kernel, "module", None) is not None:
                try:
                    event = origin(kernel)
                except (
                    OSError,
                    AttributeError,
                    TypeError,
                    ValueError,
                    ImportError,
                ) as exc:
                    event = {
                        "unresolved": str(exc),
                        "kernel": getattr(kernel, "name", None),
                    }
                event.update(unix_ns=time.time_ns(), stage=self.stage)
                with self.lock, (output / "loads.jsonl").open("a") as f:
                    print(json.dumps(event), file=f)
            return result

        # Each capture CLI owns one dedicated inference process.
        CompiledKernel._init_handles = observe

    @contextmanager
    def window(self, phase, model):
        import torch
        from torch.profiler import ProfilerActivity, profile, record_function

        self.stage = phase
        if phase != "measured":
            yield
            return
        torch.cuda.synchronize()
        start_ns = time.time_ns()
        with (
            profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                experimental_config=self.cfg,
                record_shapes=True,
                profile_memory=False,
                with_stack=False,
            ) as profiler,
            record_function("cv3_complete_request_window"),
        ):
            yield
            torch.cuda.synchronize()
        self.stage = "done"
        path = self.output / "rank0.cv3.pt.trace.json"
        profiler.export_chrome_trace(str(path))
        worker = model.model.llm.vllm.vllm_config.parallel_config.worker_cls
        versions = {
            name: metadata.version(name)
            for name in ("torch", "vllm", "flag-gems", "flaggems-vllm", "flagtree")
        }
        info = dict(
            worker=str(worker),
            versions=versions,
            requests=16,
            warmup=16,
            concurrency=16,
            flow_steps=5,
            rank=0,
            start_ns=start_ns,
            sha256=file_sha(path),
        )
        (self.output / "receipt.json").write_text(json.dumps(info, indent=2))
        review(self.output / "review.csv", new=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Review distinct native IDs. Match each hit to a trace event and kernel/provider evidence. Mark mixed or unresolved mappings separately. Use unknown for ID 39 without an isolated sampling write."
    )
    parser.add_argument("review_csv", type=Path)
    review(parser.parse_args().review_csv)
