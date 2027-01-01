# SPDX-License-Identifier: Apache-2.0
"""Reconcile slot-mapping launches with a separate native/FL profile pair."""

import gzip
import hashlib
import json
import re
from collections import defaultdict


def _read(path):
    return json.loads(path.read_bytes())


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _events(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as stream:
        return json.load(stream)["traceEvents"]


def _links(events, window):
    """Join within the launching thread, then by correlation (not kernel name)."""
    marks = {}
    launches = defaultdict(list)
    kernels = defaultdict(list)
    by_thread = defaultdict(list)
    for event in events:
        name = event.get("name", "")
        cat = event.get("cat")
        if cat == "user_annotation" and name.startswith("FL_slot_"):
            if name in marks or event["pid"] != window["pid"]:
                raise ValueError("Duplicate or foreign slot annotation")
            marks[name] = event
        elif cat == "kernel":
            kernels[event["args"]["correlation"]].append(event)
        elif cat == "cuda_runtime" and "LaunchKernel" in name:
            launches[event["args"]["correlation"]].append(event)
            by_thread[event["pid"], event["tid"]].append(event)
    links = []
    seen = set()
    for i, call in enumerate(window["calls"]):
        label = f"FL_slot_{window['nonce']}_{i}"
        if label != call["label"] or label not in marks:
            raise ValueError("Missing or mismatched slot annotation")
        scope = marks.pop(label)
        start, stop = scope["ts"], scope["ts"] + scope["dur"]
        (launch,) = [
            item
            for item in by_thread[scope["pid"], scope["tid"]]
            if start <= item["ts"] and item["ts"] + item["dur"] <= stop
        ]
        corr = launch["args"]["correlation"]
        if corr in seen or len(launches[corr]) != 1:
            raise ValueError("Ambiguous slot launch correlation")
        seen.add(corr)
        (gpu,) = kernels[corr]
        data = gpu["args"]
        if data["device"] != 0 or data["grid"] != call["grid"] or gpu["dur"] <= 0:
            raise ValueError("Slot launch and device event disagree")
        links.append(
            dict(
                label=label,
                correlation=corr,
                grid=data["grid"],
                runtime=launch["name"],
                kernel=gpu["name"],
                device=data["device"],
                duration_us=gpu["dur"],
            )
        )
    if marks or not links:
        raise ValueError("Incomplete slot annotations or no device launches")
    return links


def _runtime(run, native):
    path = run / ("runtime.json" if native else "runtime-archive.json")
    if not native and not path.exists():
        path = run / "runtime.json"  # host-side container.sh
    info = _read(path)
    versions = info["versions"]
    if native:
        if (
            info["plugin"] != "vllm_metax"
            or "flagtree" in versions
            or not versions["vllm-metax"].startswith("0.32.0+g0962c87.")
        ):
            raise ValueError("Expected independent MetaX reference runtime")
    elif not info["plugin"].endswith("/vllm_fl/__init__.py") or not versions.get(
        "flagtree"
    ):
        raise ValueError("Expected FL runtime with FlagTree")
    return versions, _sha(path)


def verify_slots(run, native, reference):
    """Call after verify_capture has checked all trace and request hashes."""
    if native.resolve() == run.resolve() or (native / "slot-mapping").exists():
        raise ValueError("Use separate native and FL directories")
    paths = [root / "results/profile" for root in (run, native)]
    profiles = [_read(path / "summary.json") for path in paths]
    if len({c["sha256"] for profile in profiles for c in profile}) != 6:
        raise ValueError("Expected six distinct traces")
    versions, runtime = _runtime(run, False)
    _, baseline = _runtime(native, True)
    identities = {}
    nonces = set()
    sessions = set()
    proof = []
    for row, control in zip(*profiles, strict=True):
        length = row["length"]
        key = str(length)
        for path, item, env in zip(
            paths, (row, control), (runtime, baseline), strict=True
        ):
            if (
                item != _read(path / key / "summary.json")
                or item["length"] != length
                or item["runtime_sha256"] != env
                or item["inputs"]
                != {
                    phase: reference["workloads"][key][phase]
                    for phase in ("warmup", "profiled")
                }
            ):
                raise ValueError("Profile receipt, runtime or inputs changed")
        if "slot_sha256" in control or "nonce" in control:
            raise ValueError("Unexpected FL evidence in reference profile")
        events = _events(native / "traces" / control["trace"])
        if not any(e.get("cat") == "kernel" for e in events) or any(
            e.get("name", "").startswith("FL_slot_") for e in events
        ):
            raise ValueError("Missing native kernels or contaminated reference")
        del events
        path = run / "slot-mapping" / f"{length}.json"
        if _sha(path) != row["slot_sha256"]:
            raise ValueError("Modified slot receipt")
        window = _read(path)
        for field in ("nonce", "length", "warmup_sha256", "inputs", "requests_sha256"):
            if window[field] != row[field]:
                raise ValueError("Slot receipt does not belong to this profile")
        nonce = row["nonce"]
        if nonce in nonces or not re.fullmatch("[0-9a-f]{32}", nonce):
            raise ValueError("Invalid or reused slot window")
        nonces.add(nonce)
        sessions.add((window["session"], window["pid"]))
        for call in window["calls"]:
            handle = call["handle"]
            identity = tuple(
                call[k + "_sha256"] for k in ("binary", "source", "loader", "backend")
            )
            if (
                not all(re.fullmatch("[0-9a-f]{64}", value) for value in identity)
                or type(handle) is not int
                or handle <= 0
                or identities.setdefault(handle, identity) != identity
                or call["matched"] is not True
                or call["function"] != reference["operators"]["20"]
                or call["flagtree"] != versions["flagtree"]
            ):
                raise ValueError("Unverified slot function, handle or provider")
        links = _links(_events(run / "traces" / row["trace"]), window)
        proof.append(
            dict(
                length=length,
                launches=len(links),
                links=links,
                native_trace_sha256=control["sha256"],
                trace_sha256=row["sha256"],
                slot_sha256=row["slot_sha256"],
                requests_sha256=row["requests_sha256"],
            )
        )
    if len(sessions) != 1:
        raise ValueError("FL profiles came from different workers")
    return dict(
        operator_id="20",
        verified_native_pair=True,
        verified_slot_bindings=True,
        windows=proof,
    )
