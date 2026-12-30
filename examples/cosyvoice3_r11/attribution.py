# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Find candidate launch evidence, never infer coverage from registration or time."""

import gzip
import json
import re
import sys
from collections import defaultdict

from capture import OPERATORS

# Several historical IDs have the same displayed function. Identify their
# distinct device roles by symbol and keep the original ID order for review.
NATIVE_ROLES = {
    8: "flash_fwd_splitkv_combine_kernel",
    9: "flash_fwd_kernel",
    12: "flash_fwd_splitkv_kernel",
    13: "FusedAddRMSNormKernelOpt",
    16: "reshape_and_cache_flash_kernel",
    17: "triton_poi_fused_mul_silu_slice_0",
    20: "triton_poi_fused_1",
    29: "_topk_topp_kernel",
    40: "_compute_slot_mapping_kernel",
    43: "rms_norm_default_kernel",
    47: "triton_poi_fused_0",
}
# Candidates only. A top-k replacement does not prove the remaining gather,
# comparison or masking branches. Inspect each role in the two traces.
R11_ROLES = {
    13: "triton_per_fused_fused_add_rms_norm_[0-9]+",
    17: "triton_poi_fused_mul_silu_slice_[0-9]+",
    20: "triton_poi_fused_3",
    40: "_compute_slot_mapping_kernel",
    43: "triton_per_fused_rms_norm_[0-9]+",
    47: "triton_poi_fused_1",
}
FUSIONS = {
    "cv3_flow_rotary_qk": ("rotary", (14, 18, 23)),
    "cv3_dit_adaptive_layer_norm": ("fusions", (11,)),
    "cv3_hift_snake": ("fusions", (14, 25, 35)),
    "cv3_topk_threshold": ("sampler", (15, 22, 29, 42, 45, 46)),
    "embedding_kernel": (None, (37, 45)),
}
APIS = {name: i for i, name in enumerate(OPERATORS, 1) if name.startswith("aten::")}
ROLE_PATTERN = re.compile(
    r"(?<!\w)(" + "|".join(map(re.escape, NATIVE_ROLES.values())) + r")(?!\w)"
)
ROLE_IDS = {k: i for i, k in NATIVE_ROLES.items()}


def events(path):
    """Decode one Chrome trace event at a time, including gzip exports."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        buf = stream.read(1 << 20)
        start = re.search(r'"traceEvents"\s*:\s*\[', buf)
        if not start:
            raise ValueError("Missing Chrome trace events")
        i = start.end()
        decoder = json.JSONDecoder()
        while True:
            if len(buf) - i < 65536:
                buf = buf[i:] + stream.read(1 << 20)
                i = 0
            while i < len(buf) and buf[i] in " \t\r\n,":
                i += 1
            if i < len(buf) and buf[i] == "]":
                return
            try:
                item, i = decoder.raw_decode(buf, i)
            except json.JSONDecodeError as e:
                more = stream.read(1 << 20)
                if not more or len(buf) - i > 16 << 20:
                    raise ValueError("Malformed or truncated profiler event") from e
                buf = buf[i:] + more
                i = 0
                continue
            if item.get("ph") == "X":
                yield item


def launches(path, pid):
    """Resolve nested calls by process, host thread, interval and correlation."""
    windows = []
    calls, scopes, kernels = defaultdict(list), defaultdict(list), defaultdict(list)
    for event in events(path):
        cat = event.get("cat")
        name = event.get("name", "")
        args = event.get("args", {})
        corr = args.get("correlation")
        if cat == "kernel":
            if corr is not None and args.get("device", 0) == 0:
                kernels[corr].append(sys.intern(name))
            continue
        if event.get("pid") != pid:
            continue
        tid = event["tid"]
        start = event["ts"]
        stop = start + event["dur"]
        if cat == "user_annotation" and name == "cv3_complete_request_window":
            windows.append((start, stop))
        elif (
            cat in ("cuda_driver", "cuda_runtime")
            and "Launch" in name
            and corr is not None
        ):
            calls[tid].append((start, stop, corr))
        elif (cat == "cpu_op" and name in APIS) or (
            cat == "user_annotation" and name.startswith("cv3.dispatch.aten::")
        ):
            scopes[tid].append((start, stop, sys.intern(name)))
    if len(windows) != 1:
        raise ValueError("Expected one measured request window")
    begin, end = windows[0]
    hits = {}
    ambiguous = set()
    for tid, sequence in calls.items():
        tags = sorted(scopes[tid])
        active, pos = [], 0
        for start, stop, corr in sorted(sequence):
            if not begin <= start <= stop <= end or corr not in kernels:
                continue
            while pos < len(tags) and tags[pos][0] <= start:
                active.append(tags[pos])
                pos += 1
            active = [s for s in active if s[1] >= stop]
            if corr in hits:
                ambiguous.add(corr)
            hits[corr] = (tid, start, tuple(s[2] for s in active))
    if not hits.keys() - ambiguous:
        raise ValueError("No unambiguous device launches in the measured window")
    for corr, (tid, ts, names) in hits.items():
        if corr not in ambiguous:
            for kernel in kernels[corr]:
                yield kernel, names, dict(correlation=corr, tid=tid, launch_us=ts)


def providers(rows):
    """Reject conflicting loader evidence and unresolved JIT compilations."""
    groups = defaultdict(list)
    for line, row in enumerate(rows, start=1):
        if row.get("kernel"):
            groups[row["kernel"]].append((line, row))
    return {
        name: entries
        for name, entries in groups.items()
        if len(
            {
                (row.get("loader_sha256"), row.get("compiler_sha256"))
                for _, row in entries
            }
        )
        == 1
        and all(
            row.get("flagtree_record_match") is True
            and all(
                re.fullmatch("[a-f0-9]{64}", row.get(key, ""))
                for key in (
                    "loader_sha256",
                    "compiler_sha256",
                    "binary_sha256",
                    "source_sha256",
                )
            )
            for _, row in entries
        )
    }


def collect(path, receipt, loads, *, unmatched=None):
    native = receipt["side"] == "native"
    verified = providers(loads)
    by_id = defaultdict(dict)
    for kernel, calls, site in launches(path, receipt["pid"]):
        indices = set()
        api = next((n for n in reversed(calls) if n in APIS), None)
        tag = next((n for n in reversed(calls) if n.startswith("cv3.dispatch.")), None)
        entries = verified.get(kernel, [])
        if native:
            role = ROLE_PATTERN.search(kernel)
            if role:
                indices.add(ROLE_IDS[role[1]])
            elif api:
                indices.add(APIS[api])
        else:
            if tag and tag in receipt["registrations"]:
                schema = receipt["registrations"][tag]["schema"].split(".")[0]
                if "aten::" + schema in APIS:
                    indices.add(APIS["aten::" + schema])
            elif api:
                indices.add(APIS[api])
            for i, pattern in R11_ROLES.items():
                if re.fullmatch(pattern, kernel):
                    indices.add(i)
            if kernel in FUSIONS:
                module, fused = FUSIONS[kernel]
                if module:
                    expected = receipt["source"][
                        f"vllm_fl/models/cosyvoice3/r11/{module}.py"
                    ]
                    if not all(x.get("source_sha256") == expected for _, x in entries):
                        entries = []
                indices.update(fused)
        # Some graph launches have no CPU frame. Expose those separately
        # rather than assigning a shared BLAS or copy symbol to an ATen ID.
        if not indices and unmatched is not None:
            record = unmatched.setdefault(kernel, dict(sample=site, calls=0))
            record["calls"] += 1
        for i in indices:
            key = (kernel, api, tag)
            if key not in by_id[i]:
                by_id[i][key] = dict(
                    kernel=kernel,
                    api=api,
                    registration=tag,
                    sample=site,
                    load_lines=[line for line, _ in entries],
                    calls=0,
                )
            by_id[i][key]["calls"] += 1
    return {index: list(rows.values()) for index, rows in by_id.items()}
