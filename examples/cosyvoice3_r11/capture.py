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
import os
import sys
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
    filename = inspect.getsourcefile(source) if inspect.isfunction(source) else None
    if not filename or not Path(filename).is_file():
        filename = getattr(kernel.src, "path", None)
    if not filename or not Path(filename).is_file():
        (filename,) = [
            v
            for v in getattr(kernel, "metadata_group", {}).values()
            if str(v).endswith(".ttir")
        ]
    data.update(
        module=getattr(source, "__module__", None),
        function=getattr(source, "__qualname__", None),
        source_sha256=file_sha(Path(filename).resolve()),
    )
    return data


def source_receipt():
    root = Path(__file__).resolve().parents[2]
    files = [
        *sorted((root / "vllm_fl/models/cosyvoice3").rglob("*.py")),
        *sorted((root / "examples/cosyvoice3_r11").glob("*.py")),
        root / "examples/cosyvoice3_c550.py",
    ]
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    }


class Capture:
    """Observe JIT loads from initialization onward. Trace only the second pass."""

    def __init__(self, output, model_dir, manifest, side="r11"):
        import torch

        self.output = output
        self.cfg = torch._C._profiler._ExperimentalConfig(profile_all_threads=True)
        output.mkdir(parents=True, exist_ok=False)
        self.revision = source_receipt()
        self.side = side
        self.dataset = file_sha(manifest)
        self.weights = {
            key: file_sha(model_dir / key)
            for key in (
                "llm.pt",
                "flow.pt",
                "hift.pt",
                "vllm/config.json",
                "vllm/model.safetensors",
            )
        }
        self.registrations = {}
        if side == "native":
            return
        from triton.compiler.compiler import CompiledKernel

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

    def check_worker(self, model):
        config = model.model.llm.vllm.vllm_config
        pc = config.parallel_config
        worker = str(pc.worker_cls)
        if (
            pc.pipeline_parallel_size,
            pc.tensor_parallel_size,
            pc.data_parallel_size,
        ) != (1, 1, 1):
            raise ValueError("Capture requires TP1, PP1 and DP1")
        if (
            config.model_config.enforce_eager
            or str(config.compilation_config.cudagraph_mode).endswith("NONE")
            or str(config.model_config.dtype) != "torch.bfloat16"
            or not model.model.fp16
            or os.getenv("VLLM_ENABLE_V1_MULTIPROCESSING") != "0"
        ):
            raise ValueError(
                "Expected graph execution and BF16/FP16 in a single process"
            )
        if self.side == "native":
            forbidden = {
                "vllm_fl",
                "flag_gems",
                "flaggems_vllm",
                "flag_gems_vllm",
                "flagtree",
                "flagcx",
            }
            if worker != "vllm.v1.worker.gpu_worker.Worker" or forbidden.intersection(
                sys.modules
            ):
                raise ValueError("Expected the unmodified vendor worker without FL")
        elif "vllm_fl" not in worker:
            raise ValueError("Missing FL worker")
        return worker

    def instrument(self, library):
        """Annotate the actual CUDA registration. A registration alone earns no credit."""
        import torch

        registrations = self.registrations

        class Observed:
            def __getattr__(self, name):
                return getattr(library, name)

            def impl(self, key, fn, dispatch_key="", *args, **kwargs):
                if dispatch_key != "CUDA" or not isinstance(key, str):
                    return library.impl(key, fn, dispatch_key, *args, **kwargs)
                target = inspect.unwrap(fn)
                try:
                    digest = file_sha(Path(inspect.getfile(target)))
                except (OSError, TypeError):
                    return library.impl(key, fn, dispatch_key, *args, **kwargs)
                tag = f"cv3.dispatch.aten::{key}#{digest[:16]}"

                @wraps(fn)
                def invoke(*a, **kw):
                    with torch.profiler.record_function(tag):
                        return fn(*a, **kw)

                result = library.impl(key, invoke, dispatch_key, *args, **kwargs)
                registrations[tag] = dict(
                    schema=key, module=target.__module__, source_sha256=digest
                )
                return result

        return Observed()

    @contextmanager
    def window(self, phase, model):
        import torch
        from torch.profiler import ProfilerActivity, profile, record_function

        self.check_worker(model)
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
        worker = self.check_worker(model)
        if source_receipt() != self.revision:
            raise ValueError("Sources changed during capture")
        packages = ["torch", "vllm", "torchaudio", "transformers"]
        if self.side == "r11":
            packages.extend(["flag-gems", "flaggems-vllm", "flagtree"])
        versions = {name: metadata.version(name) for name in packages}
        loads = self.output / "loads.jsonl"
        meta = model.model.llm.vllm.vllm_config
        info = dict(
            worker=worker,
            side=self.side,
            pid=os.getpid(),
            seed=20261110,
            graph=str(meta.compilation_config.cudagraph_mode),
            checkpoint=self.weights,
            manifest=self.dataset,
            registrations=self.registrations,
            loads_sha256=file_sha(loads) if self.side == "r11" else None,
            source=self.revision,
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
        if self.side == "r11":
            review(self.output / "review.csv", new=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Review distinct native IDs. Match each hit to a trace event and kernel/provider evidence. Mark mixed or unresolved mappings separately. Use unknown for ID 39 without an isolated sampling write."
    )
    parser.add_argument("review_csv", type=Path)
    review(parser.parse_args().review_csv)
