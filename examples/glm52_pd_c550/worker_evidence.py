# SPDX-License-Identifier: Apache-2.0
"""Archive existing GLM short worker evidence and join trace counts to cache candidates."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import shlex
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import launch
import readiness

TOTAL = 130
KV = re.compile(
    r"\(Worker_TP(\d+) pid=(\d+)\)\s+GLM52_KV_CHECK (SENT|OK) "
    r"rank=(\d+) pages=(\d+) bytes=(\d+) count=(\d+)"
)
GRAPH_MODEL = "<class 'vllm_fl.compilation.graph.GraphWrapper'>"


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def sha(path):
    state = hashlib.sha256()
    stat = path.stat()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            state.update(chunk)
    end = path.stat()
    require(
        (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        == (end.st_ino, end.st_size, end.st_mtime_ns),
        f"Artifact changed during read: {path.name}",
    )
    return state.hexdigest()


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True)
        stream.write("\n")


def handoffs(role, text):
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    matches = KV.findall(text)
    require(
        len(matches) == text.count("GLM52_KV_CHECK"),
        "Missing worker PID, malformed handoff or KV failure",
    )
    rows = defaultdict(list)
    pids = {}
    for tp, pid, status, rank, pages, size, n in matches:
        require(
            status == ("SENT" if role[0] == "p" else "OK") and tp == rank,
            "Wrong worker rank or direction",
        )
        rank = int(rank)
        require(
            int(pid) > 0 and pids.setdefault(rank, int(pid)) == int(pid),
            "Worker restarted",
        )
        rows[rank].append((int(pages), int(size), int(n)))
    require(len(set(pids.values())) == len(pids), "Worker PID reused across ranks")
    return pids, rows


def workers(role, log, text):
    first = int(role[1]) * 8
    ranks = set(range(first, first + 8))
    pids, rows = handoffs(role, text)
    require(set(rows) == ranks, "Unexpected worker ranks")
    require(
        {p.name for p in log.glob("worker-*.jsonl")}
        == {f"worker-{r}.jsonl" for r in ranks},
        "Missing or unexpected worker receipts",
    )
    # Installation markers are evidence of registration only. Attribute calls
    # from the runtime trace, never from these markers.
    concat = set(
        re.findall(
            r"\(Worker_TP(\d+) pid=(\d+)\) [^\n]{0,24}_C_cache_ops::concat_mla_q -> glm52_concat_mla_q_kernel",
            text,
        )
    )
    takeover = set(
        re.findall(
            r"GLM52_GPU_TAKEOVER pid=(\d+) pair_add=Gems diff_out=Gems schedule=True",
            text,
        )
    )
    w2 = re.findall(r"GLM52 native routed W2 ran rank=(\d+) batch=(\d+)", text)
    results = []
    for rank in sorted(ranks):
        require(
            rows[rank] == [(6336, 379404288, 1)] * TOTAL,
            f"Rank {rank}: expected 130 full 4K handoffs",
        )
        path = log / f"worker-{rank}.jsonl"
        events = [json.loads(x) for x in path.read_text().splitlines()]
        require(
            len(events) == 2
            and events[0]["start"] is True
            and events[1]["start"] is False,
            f"Rank {rank}: expected one profiling interval",
        )
        for event in events:
            require(
                event["rank"] == rank
                and event["capture"] is (rank == 0)
                and event["plugins"] == "fl"
                and event["model"] == GRAPH_MODEL
                and math.isfinite(event["time"]),
                f"Rank {rank}: invalid profiler receipt",
            )
        start, stop = [e["time"] for e in events]
        require(0 < start < stop, f"Rank {rank}: invalid timestamps")
        pages, size, n = rows[rank][0]
        results.append(
            dict(
                rank=rank,
                pid=pids[rank],
                handoffs=len(rows[rank]),
                pages=pages,
                bytes=size,
                count=n,
                capture=rank == 0,
                started_at=start,
                stopped_at=stop,
                model=GRAPH_MODEL,
                plugins="fl",
                concat_registration_logged=(str(rank), str(pids[rank])) in concat,
                decode_takeover_logged=str(pids[rank]) in takeover,
                native_w2_rows=sorted({int(size) for r, size in w2 if int(r) == rank}),
                receipt_sha256=sha(path),
            )
        )
    require(
        max(w["started_at"] for w in results) < min(w["stopped_at"] for w in results),
        "No common profiling interval across the eight local ranks",
    )
    return results


def trace_info(role, log):
    files = list((log / "profile").iterdir())
    if role[1] == "1":
        require(not files, "Unexpected trace on a nonzero rank")
        return None
    require(len(files) == 1, "Expected exactly one runtime trace")
    path = files[0]
    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size > 0
        and re.fullmatch(r"(?:\w+_)?rank0\.\d+\.pt\.trace\.json", path.name)
        and "graph_capture" not in path.name,
        "Unexpected trace name or size",
    )
    return dict(file=path.name, bytes=path.stat().st_size, sha256=sha(path))


def cache_roots():
    home = Path.home()
    vllm = Path(os.getenv("VLLM_CACHE_ROOT", home / ".cache/vllm"))
    inductor = Path(os.getenv("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor_root"))
    triton = Path(os.getenv("TRITON_HOME", home))
    return {
        "vllm": vllm / "torch_compile_cache",
        "inductor": inductor,
        "triton": triton / ".triton/cache",
        "triton-xdg": home / ".cache/triton",
    }


def sources(roots):
    seen = set()
    for family, root in roots.items():
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if path.is_symlink() or not path.is_file() or path.resolve() in seen:
                continue
            if family == "vllm" and path.name == "computation_graph.py":
                kind = "vllm_graph"
            elif family == "inductor" and path.suffix == ".py":
                kind = "inductor"
            elif path.suffix == ".ttir" or (
                path.suffix == ".ttgir" and not path.with_suffix(".ttir").exists()
            ):
                kind = "triton"
            else:
                continue
            seen.add(path.resolve())
            yield kind, path, f"{family}/{path.relative_to(root).as_posix()}"


def source_record(kind, path, raw):
    text = raw.decode("utf-8", errors="replace")
    if kind == "triton":
        names = re.findall(r"\btt\.func\s+public\s+@([\w.$]+)", text)
    else:
        names = re.findall(r"^\s*def\s+(triton_\w+)\(", text, re.MULTILINE)
        names += re.findall(r"""async_compile\.triton\(\s*['"]([\w.$]+)['"]""", text)
    locations = sorted(
        {
            f"{name}:{line}"
            for name, line in re.findall(r'loc\("([^"\n]+\.py)":(\d+):\d+\)', text)
        }
    )
    static_calls = Counter(re.findall(r"\b(triton_\w+)\.run\(", text))
    return dict(
        path=path,
        kind=kind,
        sha256=hashlib.sha256(raw).hexdigest(),
        bytes=len(raw),
        kernels=sorted(set(names) | set(static_calls)),
        locations=locations,
        static_call_sites=dict(static_calls),
    )


def collect_cache(folder, roots):
    entries = []
    archive = folder / "compile.tgz"
    with tarfile.open(archive, "x:gz", compresslevel=1) as output:
        for kind, path, name in sources(roots):
            # Never execute cache code. Keep generated source only, no shared
            # objects, environment dumps, tuning records, weights or prompts.
            require(
                path.stat().st_size <= 128 << 20,
                f"Unexpectedly large cache file: {name}",
            )
            raw = path.read_bytes()
            entries.append(source_record(kind, name, raw))
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            info.mode = 0o600
            output.addfile(info, io.BytesIO(raw))
    write(folder / "cache.json", entries)
    return dict(
        entries=len(entries),
        sha256=sha(folder / "cache.json"),
        archive_sha256=sha(archive),
        kinds=dict(Counter(x["kind"] for x in entries)),
    )


def collect():
    role, profile, hosts = launch.deployment()
    require(profile == "short", "Expected a dedicated short deployment")
    log = launch.LOG
    readiness.verify(role, profile, TOTAL)
    path = log / f"{role}.log"
    text = path.read_text(errors="replace")
    require(
        shlex.join(launch.worker_args(role, profile, hosts))
        in text[:32768].splitlines(),
        "Worker command mismatch",
    )
    report = dict(
        role=role,
        profile=profile,
        requests_per_rank=TOTAL,
        workers=workers(role, log, text),
        trace=trace_info(role, log),
        worker_sha256=sha(launch.ROOT / "lib/vllm_fl/worker/worker.py"),
        graph_sha256=sha(launch.ROOT / "lib/vllm_fl/compilation/graph.py"),
    )
    folder = log / "worker-evidence"
    folder.mkdir(mode=0o700)
    # All four hosts keep their rank receipts. Only global rank zero has a
    # trace to join, so avoid exporting extra compiler caches on P1 and D1.
    report["cache"] = collect_cache(folder, cache_roots() if role[1] == "0" else {})
    write(folder / "summary.json", report)
    print(
        json.dumps(
            {
                "role": role,
                "workers": len(report["workers"]),
                "cache": report["cache"],
                "trace": report["trace"],
            }
        )
    )


def trace_counts(path, role, summary):
    calls = defaultdict(Counter)
    contexts = defaultdict(list)
    states = Counter()
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["kernel_name"]
            status = row["attribution"]
            require(
                row["role"] == role
                and name
                and status in {"direct", "missing", "unmatched", "ambiguous", "graph"},
                "Unexpected trace role or context",
            )
            n = int(row["kernel_call_count"])
            graph = int(row["graph_calls"])
            nodes = int(row["graph_node_calls"])
            require(
                n > 0 and 0 <= nodes <= n and graph == (n if status == "graph" else 0),
                "Inconsistent graph counts",
            )
            states[status] += n
            calls[name].update(
                kernel_call_count=n, graph_calls=graph, graph_node_calls=nodes
            )
            contexts[name].append(
                dict(attribution=status, operator_name=row["operator_name"], calls=n)
            )
    require(
        dict(states) == summary["attribution_calls"]
        and sum(states.values()) == summary["kernels"]
        and len(calls) == summary["unique_kernel_names"],
        "Kernel total mismatch",
    )
    return calls, contexts


def link(folder, path, out):
    report = json.loads((folder / "summary.json").read_text())
    trace = report["trace"]
    summary = json.loads((path.parent / "summary.json").read_text())
    role = summary["role"]
    require(
        role in ("P", "D")
        and report["role"] == role.lower() + "0"
        and report["profile"] == "short"
        and report["requests_per_rank"] == TOTAL
        and summary["rank"] == 0
        and trace
        and all(summary[k] == trace[k] for k in ("file", "bytes", "sha256")),
        "Trace and worker evidence do not match",
    )
    require(
        not summary["reported_event_loss"] and not summary["capture_setup_calls"],
        "Invalid recording",
    )
    if role == "D":
        require(
            summary["graph_launch_calls"]
            and summary["kernels_correlated_to_replay"] > 0,
            "Missing decode graph replay",
        )
    require(
        sha(path) == summary["kernel_time_sha256"]
        and sha(path.parent / "evidence.csv.gz") == summary["evidence_sha256"],
        "Changed trace extraction",
    )
    cache = report["cache"]
    require(
        sha(folder / "cache.json") == cache["sha256"]
        and sha(folder / "compile.tgz") == cache["archive_sha256"],
        "Changed compilation archive or index",
    )
    entries = json.loads((folder / "cache.json").read_text())
    require(len(entries) == cache["entries"], "Cache record count mismatch")
    by_name = defaultdict(list)
    for entry in entries:
        for name in entry["kernels"]:
            by_name[name].append(entry["path"])
    calls, contexts = trace_counts(path, role, summary)
    result = dict(
        role=role,
        trace_sha256=trace["sha256"],
        cache_sha256=cache["sha256"],
        kernel_time_sha256=summary["kernel_time_sha256"],
        evidence_sha256=summary["evidence_sha256"],
        extractor_sha256=summary["extractor_sha256"],
        graph_launch_calls=summary["graph_launch_calls"],
        kernels_correlated_to_replay=summary["kernels_correlated_to_replay"],
        note="A cache name match is a source candidate only. Calls are from the rank-zero runtime trace.",
        kernels=[
            dict(
                kernel_name=name,
                **counts,
                contexts=contexts[name],
                source_candidates=by_name[name],
            )
            for name, counts in sorted(calls.items())
        ],
    )
    write(out, result)
    print(
        json.dumps(
            dict(
                role=role,
                symbols=len(calls),
                runtime_calls=summary["kernels"],
                with_candidates=sum(bool(by_name[name]) for name in calls),
            )
        )
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "collect",
        help="Read existing local worker and cache files after the 130-request run",
    )
    off = sub.add_parser(
        "link", help="Join extracted trace counts to source candidates offline"
    )
    off.add_argument("--evidence", required=True, type=Path)
    off.add_argument("--kernels", required=True, type=Path)
    off.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    if args.command == "collect":
        collect()
    else:
        link(args.evidence, args.kernels, args.out)


if __name__ == "__main__":
    main()
