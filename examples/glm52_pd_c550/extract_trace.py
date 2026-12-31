# SPDX-License-Identifier: Apache-2.0
"""Extract kernel and API evidence from one rank-zero Kineto runtime trace.

Python 3.10+ with sqlite3. The output describes recorded events only.
Check the deployment, run window and request receipts separately.
"""

import argparse
import codecs
import csv
import gzip
import hashlib
import io
import json
import math
import re
import sqlite3
import tempfile
import zlib
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
from pathlib import Path

CHUNK = 1 << 20
MAX_RECORD = 32 << 20
RANK = re.compile(r"(?:^|[_.-])rank[_-]?(\d+)(?=[_.-]|$)", re.I)
LAUNCH = re.compile(r"^(?:cuda|cu|mc|maca|mx|hip)?GraphLaunch(?:$|[_\s(])", re.I)
SETUP = re.compile(
    r"^(?:cuda|cu|mc|maca|mx|hip)?(?:Stream(?:Begin|End)Capture|"
    r"Graph(?:Create|Instantiate|AddKernelNode))",
    re.I,
)
LOSS = re.compile(
    r"(?:drop(?:ped)?|lost|missed).*(?:event|record|activity|activities)|"
    r"(?:event|record|activity|activities).*(?:drop|lost|loss)",
    re.I,
)
COLUMNS = (
    "role",
    "kernel_name",
    "operator_name",
    "attribution",
    "kernel_call_count",
    "kernel_time_us",
    "graph_calls",
    "graph_node_calls",
)


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(CHUNK), b""):
            digest.update(block)
        return digest.hexdigest()


class DigestReader:
    def __init__(self, stream):
        self.stream = stream
        self.size = 0
        self.digest = hashlib.sha256()

    def read(self, n):
        data = self.stream.read(n)
        self.size += len(data)
        self.digest.update(data)
        return data


class JsonStream:
    """Decode one traceEvents entry at a time, including compact JSON."""

    def __init__(self, stream):
        self.stream = stream
        self.decoder = json.JSONDecoder()
        self.utf8 = codecs.getincrementaldecoder("utf-8-sig")()
        self.text = ""
        self.pos = 0
        self.eof = False

    def more(self):
        block = self.stream.read(CHUNK)
        self.eof = not block
        self.text = self.text[self.pos :] + self.utf8.decode(block, final=self.eof)
        self.pos = 0
        if len(self.text) > MAX_RECORD + CHUNK:
            raise ValueError("Single event or metadata field exceeds the record limit")

    def peek(self):
        while True:
            while self.pos < len(self.text):
                char = self.text[self.pos]
                if char not in " \t\r\n":
                    return char
                self.pos += 1
            if self.eof:
                return ""
            self.more()

    def expect(self, char):
        if self.peek() != char:
            raise ValueError(f"Expected {char!r} in Kineto JSON")
        self.pos += 1

    def value(self):
        self.peek()
        while True:
            try:
                value, end = self.decoder.raw_decode(self.text, self.pos)
            except json.JSONDecodeError:
                if self.eof:
                    raise
            else:
                # Look past numbers split at the end of a chunk.
                if self.eof or (
                    end < len(self.text) and self.text[end] in " \r\n\t,]}:"
                ):
                    self.pos = end
                    return value
            self.more()

    def events(self):
        self.expect("[")
        if self.peek() != "]":
            while True:
                item = self.value()
                if not isinstance(item, dict):
                    raise ValueError("Trace entries must be objects")
                yield item
                if self.peek() != ",":
                    break
                self.pos += 1
        self.expect("]")

    def read(self):
        if self.peek() == "[":
            yield from self.events()
        else:
            self.expect("{")
            found = False
            while True:
                key = self.value()
                if not isinstance(key, str):
                    raise ValueError("Expected a top-level JSON key")
                self.expect(":")
                if key == "traceEvents":
                    if found:
                        raise ValueError("Multiple traceEvents arrays")
                    found = True
                    yield from self.events()
                else:
                    check_loss({key: self.value()})
                if self.peek() != ",":
                    break
                self.pos += 1
            self.expect("}")
            if not found:
                raise ValueError("Missing traceEvents")
        if self.peek():
            raise ValueError("Extra data after Kineto JSON")


def check_loss(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if LOSS.search(key) and value not in (None, False, 0, "0", "", [], {}):
                raise ValueError(f"Profiler reported event loss: {key}")
            check_loss(value)
    elif isinstance(obj, list):
        for item in obj:
            check_loss(item)


def ident(value):
    if value in (None, "", "0", 0, "-1", -1):
        return ""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError("Expected a string or integer trace identifier")
    return str(value)


def field(args, *keys):
    for key in keys:
        if key in args:
            return ident(args[key])
    return ""


def external(args):
    return field(args, "External id", "External Id", "external_id", "externalId")


def correlation(args):
    return field(
        args, "correlation", "correlation id", "correlationId", "correlation_id"
    )


def micros(ns):
    return f"{ns // 1000}.{ns % 1000:03}"


def collect(db, events, require_graph):
    # Kernel events may precede their CPU or graph launch. Persist a compact
    # index until EOF. Keep repeated graph nodes in a bounded write buffer.
    db.executescript("""
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        PRAGMA cache_size=-16384;
        PRAGMA temp_store=MEMORY;
        CREATE TABLE cpu (eid, api, PRIMARY KEY(eid, api)) WITHOUT ROWID;
        CREATE TABLE replay (corr, api, eid, PRIMARY KEY(corr, api, eid)) WITHOUT ROWID;
        CREATE TABLE calls (
          symbol, eid, corr, graph, node, n, ns,
          PRIMARY KEY(symbol, eid, corr, graph, node)
        ) WITHOUT ROWID;
    """)
    ids = {}
    launches = Counter()
    pending = {}
    kernels = total = cpu = tagged = 0

    def flush():
        db.executemany(
            "INSERT INTO calls VALUES(?,?,?,?,?,?,?) ON CONFLICT DO UPDATE "
            "SET n=n+excluded.n, ns=ns+excluded.ns",
            ((*key, n, ns) for key, (n, ns) in pending.items()),
        )
        pending.clear()

    for event in events:
        cat = event.get("cat") or ""
        name = event.get("name", "")
        args = event.get("args") or {}
        if not isinstance(args, dict):
            raise ValueError("Invalid event arguments")
        if cat == "kernel":
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Missing kernel symbol")
            dur = event.get("dur")
            if type(dur) not in (int, float) or not math.isfinite(dur) or dur < 0:
                raise ValueError("Missing or invalid kernel duration")
            ns = round(dur * 1000)
            graph = field(
                args, "graph id", "graphId", "graph_id", "Graph Id", "graph ID"
            )
            node = field(
                args,
                "graph node id",
                "graphNodeId",
                "graph_node_id",
                "Graph Node Id",
                "graph node ID",
            )
            symbol = ids.setdefault(name, len(ids))
            key = (symbol, external(args), correlation(args), graph, node)
            row = pending.setdefault(key, [0, 0])
            row[0] += 1
            row[1] += ns
            total += ns
            kernels += 1
            if graph or node:
                tagged += 1
            if len(pending) >= 32768:
                flush()
        elif cat == "cpu_op":
            cpu += 1
            eid = external(args)
            if eid and name:
                db.execute("INSERT OR IGNORE INTO cpu VALUES(?,?)", (eid, name))
        elif "runtime" in cat or "driver" in cat:
            if SETUP.match(name):
                raise ValueError(f"Graph setup in runtime trace: {name}")
            if LAUNCH.match(name):
                launches[name] += 1
                corr = correlation(args)
                if corr:
                    db.execute(
                        "INSERT OR IGNORE INTO replay VALUES(?,?,?)",
                        (corr, name, external(args)),
                    )
        elif event.get("ph") == "M" or cat in ("metadata", "trace", "profiler"):
            check_loss(args)
    flush()
    if not kernels:
        raise ValueError("No cat=kernel events")
    if require_graph and not launches:
        raise ValueError("No runtime graph launches")
    return list(ids), {
        "kernels": kernels,
        "kernel_time_us": micros(total),
        "cpu_ops": cpu,
        "unique_kernel_names": len(ids),
        "kernels_with_graph_ids": tagged,
        "graph_launch_calls": dict(launches),
        "reported_event_loss": {},
        "capture_setup_calls": {},
    }


def export(db, names, role, folder, summary):
    @lru_cache(maxsize=4096)
    def cpu_names(eid):
        return [
            r[0]
            for r in db.execute("SELECT api FROM cpu WHERE eid=? ORDER BY api", (eid,))
        ]

    @lru_cache(maxsize=4096)
    def replay(corr):
        return [
            {"api": api, "external_id": eid}
            for api, eid in db.execute(
                "SELECT api,eid FROM replay WHERE corr=? ORDER BY api,eid", (corr,)
            )
        ]

    groups = defaultdict(lambda: [0, 0, 0, 0])
    states = Counter()
    correlated = 0
    matched_launches = set()
    with (
        (folder / "evidence.csv.gz").open("xb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, compresslevel=3) as zipped,
        io.TextIOWrapper(zipped, encoding="utf-8", newline="") as text,
    ):
        writer = csv.writer(text)
        writer.writerow(
            COLUMNS
            + (
                "external_id",
                "correlation",
                "graph_id",
                "graph_node_id",
                "cpu_candidates",
                "graph_launches",
            )
        )
        for sym, eid, corr, graph, node, n, ns in db.execute("SELECT * FROM calls"):
            candidates = cpu_names(eid) if eid else []
            launches = replay(corr) if corr else []
            if launches or graph or node:
                status = "graph"
            elif not eid:
                status = "missing"
            elif not candidates:
                status = "unmatched"
            elif len(candidates) > 1:
                status = "ambiguous"
            else:
                status = "direct"
            # Never propagate an outer graph launch API to the internal kernels.
            api = candidates[0] if status == "direct" else ""
            key = (role, names[sym], api, status)
            states[status] += n
            if launches:
                correlated += n
                matched_launches.add(corr)
            graph_n = n if status == "graph" else 0
            node_n = n if node else 0
            bucket = groups[key]
            bucket[0] += n
            bucket[1] += ns
            bucket[2] += graph_n
            bucket[3] += node_n
            writer.writerow(
                (
                    *key,
                    n,
                    micros(ns),
                    graph_n,
                    node_n,
                    eid,
                    corr,
                    graph,
                    node,
                    json.dumps(candidates),
                    json.dumps(launches),
                )
            )
    if sum(states.values()) != summary["kernels"] or (
        micros(sum(v[1] for v in groups.values())) != summary["kernel_time_us"]
    ):
        raise ValueError("Kernel totals do not match the input")
    with (folder / "kernel_time.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        for key, (n, ns, graph_n, node_n) in sorted(groups.items()):
            writer.writerow((*key, n, micros(ns), graph_n, node_n))
    summary.update(
        attribution_calls=dict(states),
        kernels_correlated_to_replay=correlated,
        graph_launch_ids_with_kernels=len(matched_launches),
        graph_launch_observed=bool(summary["graph_launch_calls"]),
        multi_context_symbols=sum(
            n > 1 for n in Counter(k[1] for k in groups).values()
        ),
        kernel_time_sha256=sha256(folder / "kernel_time.csv"),
        evidence_sha256=sha256(folder / "evidence.csv.gz"),
    )


def signature(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def extract(trace, role, out, require_graph=False):
    if role not in ("P", "D"):
        raise ValueError("Expected P or D")
    if (
        RANK.findall(trace.name) != ["0"]
        or "graph_capture" in trace.name.lower()
        or not trace.name.endswith((".json", ".json.gz"))
        or not trace.is_file()
    ):
        raise ValueError("Expected one rank0 runtime .json or .json.gz file")
    before = signature(trace)
    out.mkdir(parents=True, exist_ok=False)
    with (
        tempfile.TemporaryDirectory(dir=out) as temp,
        closing(sqlite3.connect(Path(temp) / "index.db")) as db,
    ):
        with trace.open("rb") as stream:
            raw = DigestReader(stream)
            if trace.name.endswith(".gz"):
                with gzip.GzipFile(fileobj=raw, mode="rb") as compressed:
                    expanded = DigestReader(compressed)
                    names, summary = collect(
                        db, JsonStream(expanded).read(), require_graph
                    )
            else:
                expanded = raw
                names, summary = collect(db, JsonStream(expanded).read(), require_graph)
        if signature(trace) != before or before[2] != raw.size:
            raise ValueError("Input trace changed during extraction")
        summary.update(
            role=role,
            rank=0,
            file=trace.name,
            bytes=raw.size,
            sha256=raw.digest.hexdigest(),
            expanded_bytes=expanded.size,
            expanded_sha256=expanded.digest.hexdigest(),
            extractor_sha256=sha256(Path(__file__)),
        )
        folder = Path(temp)
        export(db, names, role, folder, summary)
        if require_graph and not summary["kernels_correlated_to_replay"]:
            raise ValueError("No kernels correlated to graph replay")
        for filename in ("kernel_time.csv", "evidence.csv.gz"):
            (folder / filename).rename(out / filename)
        (folder / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (folder / "summary.json").rename(out / "summary.json")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--role", choices=("P", "D"), required=True)
    parser.add_argument(
        "--out", type=Path, required=True, help="New directory for this side"
    )
    parser.add_argument("--require-graph-replay", action="store_true")
    args = parser.parse_args()
    try:
        result = extract(args.trace, args.role, args.out, args.require_graph_replay)
    except (ValueError, OSError, EOFError, sqlite3.Error, zlib.error) as exc:
        parser.exit(1, f"Extraction failed: {exc}\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
