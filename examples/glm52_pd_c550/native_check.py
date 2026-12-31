#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One-device MetaX cache diagnostic. No model, service, download, install or patch.

--self-test uses only Python's standard library, never importing Torch.
--device must be explicitly requested from an isolated native C550 container.
This is an operator prerequisite, never an end-to-end coverage measurement.
"""

import argparse
import collections
import hashlib
import importlib
import json
import os
import re
import struct
import sys
from importlib import metadata as md, util
from pathlib import Path

D, PAGE, PAD = 128, 64, 57
SIZES = (1, 14, 32, 4096)
PLUGINS = ["metax", "metax_attn_backends", "metax_enhanced_model", "metax_out_of_tree"]
OP_SHA256 = "005dbe6d84663bb8127d394a930289862ff3da64f416da711f89a35969086776"
PACKAGES = {
    "vllm": "0.32.0+empty",
    "vllm-metax": "0.32.0+g0962c87.maca3.9.0.31.torch2.10.0",
    "torch": "2.10.0+metax3.9.0.8",
    "triton": "3.6.0+metax3.9.0.8",
    "mcoplib": "0.4.15+g71cf364.maca3.9.0.31.torch2.10",
    "deep-gemm": "0.4.0+maca3.9.2.3",
    "mooncake-transfer-engine": "0.3.12+g00951c.d20261012.maca3.9.0.0",
}

# Exactly representable BF16 and E4M3FN values. absmax=448*scale, so the
# scale rounded upward to a power of two is exact in every test row.
BASE = (448, -448, 224, -224, 112, -112, 1, -1)
CODES = bytes([0x7E, 0xFE, 0x76, 0xF6, 0x6E, 0xEE, 0x38, 0xB8])
FORBIDDEN = re.compile(
    r"(?:vllm_fl|flag_?gems|flagtree|flagcx|flagos|flag_?attention)", re.IGNORECASE
)


def require(test, detail):
    if not test:
        raise RuntimeError(detail)


def vector(row, phase):
    scale = (1.0, 0.5, 2.0, 0.25)[(row + phase + row // PAGE) % 4]
    shift = (row + phase + row // PAGE) % 8
    vals = BASE[shift:] + BASE[:shift]
    bits = CODES[shift:] + CODES[:shift]
    return (
        [x * scale for x in vals] * (D // 8),
        bits * (D // 8),
        struct.pack("<f", scale),
    )


def fixtures(n, phase=0):
    pages = (n + PAGE - 1) // PAGE
    table = list(range(pages, 0, -1))
    slots = [table[i // PAGE] * PAGE + i % PAGE for i in range(n)]
    # Page 0 and the last page are guards. The last partial page must remain
    # unmodified outside the specified logical positions.
    layout = (pages + 2, PAGE, D + 4)
    fp8 = bytearray([PAD]) * ((pages + 2) * PAGE * (D + 4))
    bf16 = bytearray([PAD]) * ((pages + 2) * PAGE * D * 2)
    keys, codes, scales = [], bytearray(), bytearray()
    for row, slot in enumerate(slots):
        values, code, scale = vector(row, phase)
        keys.append(values)
        codes += code
        scales += scale
        page, offset = divmod(slot, PAGE)
        base = page * PAGE * (D + 4)
        start = base + offset * D
        fp8[start : start + D] = code
        start = base + PAGE * D + 4 * offset
        fp8[start : start + 4] = scale
        start = slot * D * 2
        bf16[start : start + D * 2] = b"".join(
            struct.pack("<f", x)[2:] for x in values[:8]
        ) * (D // 8)
    return {
        "layout": layout,
        "table": table,
        "slots": slots,
        "keys": keys,
        "fp8": bytes(fp8),
        "bf16": bytes(bf16),
        "codes": bytes(codes),
        "scales": bytes(scales),
    }


def compare(actual, expected):
    require(len(actual) == len(expected), "Unexpected cache byte count")
    first = next((i for i, (x, y) in enumerate(zip(actual, expected)) if x != y), None)
    return {
        "exact": actual == expected,
        "changed_bytes": len(actual) - actual.count(PAD),
        "first_difference": first,
        "expected_sha256": hashlib.sha256(expected).hexdigest(),
        "actual_sha256": hashlib.sha256(actual).hexdigest(),
    }


def self_test():
    for n in (1, 14, 32, 65, 4096):
        f = fixtures(n)
        actual = f["fp8"]
        require(len(set(f["slots"])) == n, "Repeated slot")
        if n > PAGE:
            require(
                f["codes"][:D] != f["codes"][D * PAGE : D * (PAGE + 1)],
                "Adjacent page swap invisible",
            )
        require(actual.count(PAD) == len(actual) - n * (D + 4), "Unexpected sentinel")
        require(compare(actual, actual)["exact"], "Exact-match test failed")
        require(
            not compare(actual, fixtures(n, 1)["fp8"])["exact"],
            "Stale replay went undetected",
        )
        require(
            not compare(bytes([PAD]) * len(actual), actual)["exact"],
            "No-op went undetected",
        )
        for i, slot in enumerate(f["slots"]):
            page, row = divmod(slot, PAGE)
            start = page * PAGE * (D + 4)
            code = actual[start + row * D : start + (row + 1) * D]
            scale = struct.unpack_from("<f", actual, start + PAGE * D + 4 * row)[0]
            for j, b in enumerate(code[:8]):
                x = (
                    (-1 if b & 128 else 1)
                    * 2 ** (((b >> 3) & 15) - 7)
                    * (1 + (b & 7) / 8)
                )
                y = struct.unpack_from(
                    "<f",
                    b"\0\0" + f["bf16"][2 * (slot * D + j) : 2 * (slot * D + j + 1)],
                )[0]
                require(
                    x * scale == y == f["keys"][i][j], "E4M3 or BF16 reference failed"
                )
    return {"offline_reference": "pass", "device_executed": False}


def audit_loaded():
    bad = [name for name in sys.modules if FORBIDDEN.search(name.split(".")[0])]
    if Path("/proc/self/maps").is_file():
        bad += [
            line.split()[-1]
            for line in Path("/proc/self/maps").read_text().splitlines()
            if FORBIDDEN.search(line)
        ]
    require(not bad, "A non-native provider was loaded")


def start(report):
    plugins = os.environ.get("VLLM_PLUGINS", "").split(",")
    require(plugins == PLUGINS, "Select only the expected MetaX plugins")
    require(os.environ.get("USE_PRECOMPILED_KERNEL") == "1", "Use vendor kernels")
    require(
        os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == "0",
        "Select the tested model runner",
    )
    require(
        os.environ.get("VLLM_METAX_SUPPORTS_FP8") == "1",
        "Set native FP8 gate before importing vLLM",
    )
    require(sys.byteorder == "little", "Little-endian host required")
    report["versions"] = {key: md.version(key) for key in PACKAGES}
    require(report["versions"] == PACKAGES, "Native package versions do not match")
    report["transformers"] = md.version("transformers")
    require(report["transformers"] == "5.19.0", "Unexpected Transformers version")
    report["triton_installers"] = md.packages_distributions().get("triton", [])
    require(report["triton_installers"] == ["triton"], "Verify the Triton distribution")
    report["plugins"] = plugins
    report["precompiled_setting"] = os.environ.get("USE_PRECOMPILED_KERNEL", "1")
    import torch
    import triton

    # isort: split
    from vllm.platforms import current_platform

    # isort: split
    from vllm_metax import _custom_ops as mx

    # isort: split
    # Initialize the MetaX device registration before loading the generic API.
    from vllm import _custom_ops as upstream
    from vllm.config.attention import AttentionConfig

    require(torch.cuda.device_count() == 1, "Expose exactly one test GPU")
    report["device"] = torch.cuda.get_device_name(0)
    require(
        "C550" in report["device"] and current_platform.supports_fp8(),
        "C550 and FP8 selector required",
    )
    require(current_platform.fp8_dtype() == torch.float8_e4m3fn, "Expected E4M3FN")
    report["attention_dtype"] = AttentionConfig(indexer_kv_dtype="fp8").indexer_kv_dtype
    require(report["attention_dtype"] == "fp8", "Indexer dtype override not accepted")
    report["triton_import"] = triton.__version__
    report["optional_modules"] = {
        k: util.find_spec(k) is not None for k in ("deep_gemm", "mooncake")
    }
    report["extensions"] = {}
    for mod in ("mcoplib._C", "vllm_metax._C", "vllm_metax._C_stable_libtorch"):
        path = getattr(sys.modules.get(mod), "__file__", None)
        if path and Path(path).is_file():
            h = hashlib.sha256()
            with open(path, "rb") as inp:
                for b in iter(lambda: inp.read(1 << 20), b""):
                    h.update(b)
            report["extensions"][mod] = h.hexdigest()
    report["schema"] = str(
        torch.ops._C_cache_ops.indexer_k_quant_and_cache.default._schema
    )
    require(
        report["extensions"] == {"mcoplib._C": OP_SHA256}, "Unexpected operator library"
    )
    report["device_registration"] = any(
        line.startswith(("CUDA:", "PrivateUse1:")) and "mcoplib" in line
        for line in torch._C._dispatch_dump_table(
            "_C_cache_ops::indexer_k_quant_and_cache"
        ).splitlines()
    )
    require(report["device_registration"], "Missing vendor device operator")
    audit_loaded()
    return torch, mx, upstream


def inspect_pd(report):
    """Diagnostic only. Symbols cannot establish numerical correctness or connectivity."""
    modules = {}
    report["pd_imports"] = modules
    for name, symbols in [
        (
            "deep_gemm",
            (
                "fp8_mqa_logits",
                "fp8_paged_mqa_logits",
                "fp8_fp4_mqa_logits",
                "fp8_fp4_paged_mqa_logits",
            ),
        ),
        ("mooncake.engine", ("TransferEngine",)),
    ]:
        try:
            module = importlib.import_module(name)
            modules[name] = {s: callable(getattr(module, s, None)) for s in symbols}
        except (
            ImportError,
            RuntimeError,
            OSError,
            ValueError,
            AssertionError,
            TypeError,
            KeyError,
            AttributeError,
        ) as exc:
            modules[name] = {"error": f"{type(exc).__name__}: {exc}"[:230]}
    audit_loaded()


def run_case(t, mx, upstream, n, data, report):
    device = "cuda:0"

    def tensor(value, dtype):
        return t.tensor(value, dtype=dtype, device=device).contiguous()

    def raw(x):
        return bytes(x.detach().contiguous().view(t.uint8).flatten().cpu().tolist())

    keys = tensor(data["keys"], t.bfloat16)
    slots = tensor(data["slots"], t.int64)
    pages = data["layout"][0]
    calls = {
        "bf16_control": lambda cache: mx.indexer_k_quant_and_cache(
            keys, cache, slots, D, "ue8m0"
        ),
        "direct": lambda cache: t.ops._C_cache_ops.indexer_k_quant_and_cache(
            keys, cache, slots, D, "ue8m0"
        ),
        "metax": lambda cache: mx.indexer_k_quant_and_cache(
            keys, cache, slots, D, "ue8m0"
        ),
    }
    calls["vllm"] = lambda cache: upstream.indexer_k_quant_and_cache(
        keys, cache, slots, D, "ue8m0"
    )
    chosen = "vllm"
    out = {"rows": n, "model_wrapper": chosen, "operations": {}}
    report["cases"].append(out)
    for name, fn in calls.items():
        item = out["operations"][name] = {}
        control = name == "bf16_control"
        cache = t.full(
            (pages, PAGE, D if control else D + 4),
            PAD,
            dtype=t.bfloat16 if control else t.uint8,
            device=device,
        )
        if control:
            cache.view(t.uint8).fill_(PAD)
        t.cuda.synchronize()
        require(
            raw(cache).count(PAD) == cache.numel() * cache.element_size(),
            "sentinel init failed",
        )
        ctx = t.profiler.profile(
            activities=[
                t.profiler.ProfilerActivity.CPU,
                t.profiler.ProfilerActivity.CUDA,
            ]
        )
        with ctx as prof:
            fn(cache)
            t.cuda.synchronize()
        item.update(compare(raw(cache), data["bf16" if control else "fp8"]))
        item["device_events"] = dict(
            collections.Counter(
                event.name
                for event in prof.events()
                if any(
                    s in str(event.device_type).upper()
                    for s in ("CUDA", "PRIVATEUSE1", "MACA")
                )
            )
        )
        if not item["exact"] or name != chosen:
            continue
        out["gather_checked"] = False
        if n >= PAGE and n % PAGE == 0:
            kg = t.zeros((n, D), dtype=t.uint8, device=device).view(t.float8_e4m3fn)
            sg = t.zeros((n, 4), dtype=t.uint8, device=device)
            table = tensor([data["table"]], t.int32)
            cu = tensor([0, n], t.int32)
            upstream.cp_gather_indexer_k_quant_cache(cache, kg, sg, table, cu)
            t.cuda.synchronize()
            out["gather_checked"] = True
            gathered_keys, gathered_scales = raw(kg), raw(sg)
            out["gather_exact"] = (
                gathered_keys == data["codes"] and gathered_scales == data["scales"]
            )
            out["gather_codes_sha256"] = hashlib.sha256(gathered_keys).hexdigest()
            out["gather_scales_sha256"] = hashlib.sha256(gathered_scales).hexdigest()
        if n in (1, 14, 32):
            original = keys.clone()
            stream = t.cuda.Stream()
            stream.wait_stream(t.cuda.current_stream())
            with t.cuda.stream(stream):
                fn(cache)
                graph = t.cuda.CUDAGraph()
                with t.cuda.graph(graph, stream=stream):
                    fn(cache)
                updated = fixtures(n, 1)
                keys.copy_(tensor(updated["keys"], t.bfloat16))
                cache.fill_(PAD)
                graph.replay()
            t.cuda.synchronize()
            out["replay"] = compare(raw(cache), updated["fp8"])
            keys.copy_(original)
        audit_loaded()
    out["ok"] = (
        all(x["exact"] for x in out["operations"].values())
        and out.get("gather_exact", True)
        and out.get("replay", {}).get("exact", True)
    )
    return out["ok"]


def check_receipt(report):
    """Require every device test, including the vLLM wrapper and changed inputs."""
    require(
        report["device"] == "MetaX C550" and report["attention_dtype"] == "fp8",
        "Unexpected device or indexer",
    )
    require(
        report["plugins"] == PLUGINS and report["precompiled_setting"] == "1",
        "Unexpected plugins",
    )
    require(
        report["extensions"] == {"mcoplib._C": OP_SHA256}, "Unexpected library hash"
    )
    for key, expected in PACKAGES.items():
        require(report["versions"].get(key) == expected, f"Unexpected package {key}")
    require(
        tuple(row["rows"] for row in report["cases"]) == SIZES, "Incomplete shape set"
    )
    for row in report["cases"]:
        n = row["rows"]
        ref = fixtures(n)
        require(
            row["model_wrapper"] == "vllm" and row["ok"],
            f"Cache self-check failed for {n} rows",
        )
        require(
            set(row["operations"]) == {"bf16_control", "direct", "metax", "vllm"},
            "Missing operation",
        )
        for name, op in row["operations"].items():
            control = name == "bf16_control"
            expected = hashlib.sha256(ref["bf16" if control else "fp8"]).hexdigest()
            require(
                op["exact"]
                and op["actual_sha256"] == op["expected_sha256"] == expected
                and op["changed_bytes"] == n * (256 if control else 132),
                "Unexpected bytes in the cache",
            )
            needle = (
                "indexer_k_cache_kernel<__maca_bfloat16,"
                if control
                else "indexer_k_quant_and_cache_kernel<__maca_bfloat16, unsigned char,"
            )
            require(
                sum(v for k, v in op["device_events"].items() if needle in k) == 1,
                f"Missing or repeated device event for {name}",
            )
        if n == 4096:
            require(
                row.get("gather_checked") and row.get("gather_exact"),
                "Paged gather not verified",
            )
            for part in ("codes", "scales"):
                require(
                    row.get(f"gather_{part}_sha256")
                    == hashlib.sha256(ref[part]).hexdigest(),
                    "Unexpected gather result",
                )
        else:
            replay = row.get("replay", {})
            expected = hashlib.sha256(fixtures(n, 1)["fp8"]).hexdigest()
            require(
                replay.get("exact")
                and replay["actual_sha256"] == replay["expected_sha256"] == expected
                and replay["changed_bytes"] == n * 132,
                "Missing or stale graph replay",
            )
    for name, symbols in {
        "deep_gemm": (
            "fp8_fp4_mqa_logits",
            "fp8_fp4_paged_mqa_logits",
            "fp8_mqa_logits",
            "fp8_paged_mqa_logits",
        ),
        "mooncake.engine": ("TransferEngine",),
    }.items():
        for attr in symbols:
            require(
                report.get("pd_imports", {}).get(name, {}).get(attr) is True,
                f"Missing {name}.{attr}",
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="CPU reference only")
    mode.add_argument(
        "--device",
        action="store_true",
        help="All four cache shapes, device events, gather, graph replay and PD imports",
    )
    opts = ap.parse_args()
    if opts.self_test:
        print(json.dumps(self_test()))
        return
    result = {
        "device_requested": True,
        "cases": [],
        "status": "failed",
        "scope": "native_cache_and_imports_only",
    }
    try:
        t, mx, upstream = start(result)
        for n in SIZES:
            run_case(t, mx, upstream, n, fixtures(n), result)
        inspect_pd(result)
        audit_loaded()
        check_receipt(result)
        result["status"] = "cache_and_import_checks_passed"
    except (
        ImportError,
        RuntimeError,
        OSError,
        ValueError,
        AssertionError,
        TypeError,
        KeyError,
        AttributeError,
    ) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"[:420]
    print(json.dumps(result, sort_keys=True), flush=True)
    if result["status"] != "cache_and_import_checks_passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
