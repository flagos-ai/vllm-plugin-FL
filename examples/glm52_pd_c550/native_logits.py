# SPDX-License-Identifier: Apache-2.0
"""One-card native DeepGEMM and indexer check. No model, downloads or service."""

import argparse
import hashlib
import json
import os
import struct
import sys
from importlib.metadata import version
from pathlib import Path

N, B, H, D, K = 4096, 64, 32, 128, 2048
PAGES = list(range(N // B, 0, -1))
LENGTHS = {"prefill": list(range(N - 63, N + 1)), "decode": [N, N - 37]}
OP_HASH = "005dbe6d84663bb8127d394a930289862ff3da64f416da711f89a35969086776"


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def code(i):
    return (1237 * i + 197) % N


def mask(r):
    return (691 * r + 1589) % N


def weight(h):
    # Repeated bit positions have coefficients summing to one after ReLU.
    factors = (0.75, 0.5, -0.25) if h % 12 < 8 else (1.25, -0.25)
    return factors[h // 12] * (1 << (h % 12)) / 32768


def data():
    # K[:,127] forces exact power-of-two scales 1/128 and 1/256.
    # A single signed 256 per head in Q selects one signed 0.5 in K.
    keys, codes, scales = [], bytearray(), bytearray()
    for i in range(N):
        vals = [0.5 if code(i) & (1 << j) else -0.5 for j in range(12)]
        keys.append(vals + [0.0] * (D - 13) + [1.75 if i % 2 else 3.5])
        codes.extend((0x70 if i % 2 else 0x68) | (0x80 if x < 0 else 0) for x in vals)
        codes.extend(bytes(D - 13) + b"\x7e")
        scales.extend(struct.pack("<f", 1 / (256 if i % 2 else 128)))
    return keys, codes, scales


def reference(r, length, reverse):
    # The second decode request reverses page order, preserving offsets in a page.
    return [
        (code(N - B - i // B * B + i % B if reverse else i) ^ mask(r)) / 256
        for i in range(length)
    ]


def cpu_test():
    keys, codes, scales = data()
    check(len(codes) == N * D and len(scales) == N * 4, "Incorrect lengths")

    def fp8(b):
        if b == 0:
            return 0.0
        return (-1 if b & 128 else 1) * 2 ** (((b >> 3) & 15) - 7) * (1 + (b & 7) / 8)

    for i, row in enumerate(keys):
        scale = struct.unpack_from("<f", scales, 4 * i)[0]
        check(
            all(fp8(b) * scale == x for b, x in zip(codes[i * D : (i + 1) * D], row)),
            "K encoding",
        )
    for stage, lengths in LENGTHS.items():
        for r, n in enumerate(lengths):
            rev = stage == "decode" and r == 1
            ref = reference(r, n, rev)
            check(len(set(ref)) == n and K < n <= N, "Ties or bad lengths")
            for i in (0, 63, 64, n - 1):
                row = keys[N - B - i // B * B + i % B if rev else i]
                score = sum(
                    weight(h)
                    * max(
                        0,
                        row[h % 12] * fp8(0xF8 if mask(r) & (1 << (h % 12)) else 0x78),
                    )
                    for h in range(H)
                )
                check(ref[i] == score, "Incorrect weighted ReLU formula")
    return {"status": "cpu_reference_passed", "device_executed": False}


def device(out, stages):
    check(os.environ.get("VLLM_METAX_SUPPORTS_FP8") == "1", "Enable native FP8")
    plugins = os.environ.get("VLLM_PLUGINS", "").split(",")
    check(
        "metax" in plugins and all(p.startswith("metax") for p in plugins),
        "Native plugins only",
    )
    import torch as t

    from vllm.platforms import current_platform
    from vllm.plugins import load_general_plugins

    check(
        t.cuda.device_count() == 1 and "C550" in t.cuda.get_device_name(0),
        "Expose one C550",
    )
    check(current_platform.supports_fp8(), "Missing FP8 support")
    out["versions"] = {
        p: version(p)
        for p in ("torch", "triton", "vllm", "vllm-metax", "mcoplib", "deep-gemm")
    }
    check(
        out["versions"]["vllm-metax"].startswith("0.32.0+g0962c87."),
        "Wrong vendor plugin",
    )
    load_general_plugins()
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.indexer_topk import get_indexer_topk
    from vllm.model_executor.layers.sparse_attn_indexer import kv_cache_as_quant_view
    from vllm.utils.import_utils import has_deep_gemm
    from vllm.utils.platform_utils import num_compute_units

    # isort: split
    from vllm_metax.utils import deep_gemm as dg

    out["has_deep_gemm"] = bool(has_deep_gemm())
    check(out["has_deep_gemm"], "DeepGEMM unavailable")
    check("mcoplib._C" in sys.modules, "Vendor kernels not loaded")
    with Path(sys.modules["mcoplib._C"].__file__).open("rb") as f:
        out["library"] = hashlib.file_digest(f, "sha256").hexdigest()
    check(out["library"] == OP_HASH, "Unexpected operator library")
    check(
        not any(
            k.startswith(("flag_gems", "flaggems", "flagcx", "flagtree", "vllm_fl"))
            for k in sys.modules
        ),
        "Non-native provider",
    )

    def tensor(x, dtype):
        return t.tensor(x, dtype=dtype, device="cuda").contiguous()

    out["step"] = "cache"
    keys, codes, scales = data()
    cache = t.full((len(PAGES) + 2, B, D + 4), 57, dtype=t.uint8, device="cuda")
    slots = tensor([PAGES[i // B] * B + i % B for i in range(N)], t.int64)
    ops.indexer_k_quant_and_cache(tensor(keys, t.bfloat16), cache, slots, D, "ue8m0")
    t.cuda.synchronize()
    out["step"] = "gather"
    kg = t.empty((N, D), dtype=t.float8_e4m3fn, device="cuda")
    sg = t.empty((N, 4), dtype=t.uint8, device="cuda")
    ops.cp_gather_indexer_k_quant_cache(
        cache, kg, sg, tensor([PAGES], t.int32), tensor([0, N], t.int32)
    )
    check(
        kg.view(t.uint8).cpu().equal(t.frombuffer(codes, dtype=t.uint8).view(N, D))
        and sg.cpu().equal(t.frombuffer(scales, dtype=t.uint8).view(N, 4)),
        "Gather bytes differ",
    )
    out["gather_exact"] = True
    for stage in stages:
        lens = LENGTHS[stage]
        m = len(lens)
        p = stage == "prefill"
        row = out[stage] = {"lengths": [min(lens), max(lens)], "rows": m}
        bits = bytearray(m * H * D)
        for i in range(m):
            for h in range(H):
                bits[(i * H + h) * D + h % 12] = (
                    0xF8 if mask(i) & (1 << (h % 12)) else 0x78
                )
        q = t.frombuffer(bits, dtype=t.uint8).cuda().view(t.float8_e4m3fn).view(m, H, D)
        w = tensor([[weight(h) for h in range(H)]] * m, t.float32)
        ends = tensor(lens, t.int32)
        if p:
            out["step"] = "prefill_logits"
            starts = t.zeros_like(ends)
            scores = dg.fp8_fp4_mqa_logits(
                (q, None),
                (kg, sg.view(t.float32).squeeze(-1)),
                w,
                starts,
                ends,
                clean_logits=False,
            )
        else:
            out["step"] = "schedule"
            ctx = ends.view(m, 1)
            table = tensor([PAGES, PAGES[::-1]], t.int32)
            sms = num_compute_units(0)
            sched = dg.get_paged_mqa_logits_metadata(ctx, B, sms, indices=None)
            row["schedule"] = list(sched.shape)
            check(
                sched.dtype == t.int32
                and sched.ndim == 2
                and sched.shape[1] == 2
                and 0
                < sched.shape[0]
                <= dg.get_num_blocks_paged_mqa_logits_metadata(sms) + 1,
                "Invalid scheduler metadata",
            )
            kv = kv_cache_as_quant_view(cache, D, False)
            check(
                kv.shape == (len(PAGES) + 2, B, 1, D + 4)
                and table.shape == (m, N // B),
                "Incorrect paged inputs",
            )
            out["step"] = "decode_logits"
            scores = dg.fp8_fp4_paged_mqa_logits(
                (q.unsqueeze(1), None),
                kv,
                w,
                ctx,
                table,
                sched,
                max_model_len=N,
                clean_logits=False,
                indices=None,
            )
        t.cuda.synchronize()
        row["logits_shape"] = list(scores.shape)
        check(
            scores.shape == (m, N)
            and scores.dtype == t.float32
            and scores.is_cuda
            and scores.stride(1) == 1,
            "Incorrect logits shape, dtype or layout",
        )
        # clean_logits=False leaves the masked tail unspecified. Compare valid columns only.
        values = scores.cpu()
        max_error = 0.0
        references = []
        for r, n in enumerate(lens):
            ref = t.tensor(
                reference(r, n, not p and r == 1), dtype=t.float32, device="cpu"
            )
            err = float((values[r, :n] - ref).abs().max())
            check(0 <= err < 1e-4, f"Row {r} max error {err}")
            max_error = max(max_error, err)
            references.append(set(ref.topk(K).indices.tolist()))
        row["max_error"] = max_error
        out["step"] = stage + "_topk"
        ids = t.full((m, K), -1, dtype=t.int32, device="cuda")
        if p:
            ops.top_k_per_row_prefill(
                scores, starts, ends, ids, m, scores.stride(0), scores.stride(1), K
            )
        else:
            select = get_indexer_topk("auto")
            row["selector"] = type(select).__module__
            if hasattr(select, "resolve_backend"):
                row["backend"] = select.resolve_backend(scores, K, m)
                check(row["backend"] != "torch", "Debug backend")
            select(scores, ctx, 1, ids, K, max(lens))
        for r, actual in enumerate(ids.cpu().tolist()):
            check(set(actual) == references[r], f"Incorrect TopK for row {r}")
        row["topk_sets_exact"] = True
    out.update(
        status="passed", step="done", peak_allocated_bytes=t.cuda.max_memory_allocated()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    switch = parser.add_mutually_exclusive_group(required=True)
    switch.add_argument("--self-test", action="store_true")
    switch.add_argument("--device", action="store_true")
    parser.add_argument(
        "--stage", choices=["prefill", "decode", "both"], default="both"
    )
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(cpu_test()))
    else:
        result = {"status": "failed", "step": "setup", "scope": "operator-only"}
        try:
            device(result, tuple(LENGTHS) if args.stage == "both" else (args.stage,))
        finally:
            print(json.dumps(result, sort_keys=True), flush=True)
