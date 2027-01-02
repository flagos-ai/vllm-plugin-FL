# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Build a separate, platform-applicable line coverage report for FlagCICD."""

import argparse
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENDOR = "vllm_fl/dispatch/backends/vendor/"
ALIASES = {"nvidia": "cuda", "enflame": "gcu", "mthreads": "musa", "tsingmicro": "txda"}
# Keep this aligned with VENDOR_DEVICE_MAP without importing the plugin.
DEVICES = {
    "cuda": "cuda",
    "amd": "cuda",
    "hygon": "cuda",
    "iluvatar": "cuda",
    "kunlunxin": "cuda",
    "metax": "cuda",
    "thead": "cuda",
    "ascend": "npu",
    "musa": "musa",
    "gcu": "gcu",
    "sunrise": "ptpu",
    "txda": "txda",
    "evas": "lpu",
}
# Vendor-owned paths outside the backend tree (PR #809).
EXPLICIT = {
    "vllm_fl/nvidia_platform.py": "cuda",
    "vllm_fl/distributed/nvidia_communicator.py": "cuda",
    "vllm_fl/worker/nvidia_worker.py": "cuda",
    "vllm_fl/distributed/metax_communicator.py": "metax",
    "vllm_fl/worker/metax_v2.py": "metax",
    "vllm_fl/kv_cache/ascend/": "ascend",
    "vllm_fl/dispatch/backends/flaggems/impl/musa_ops.py": "musa",
    "vllm_fl/patches/sunrise_compiler.py": "sunrise",
    "vllm_fl/worker/sunrise_": "sunrise",
}
KNOWN_HYBRID_FILES = (
    "vllm_fl/platform.py",
    "vllm_fl/__init__.py",
    "vllm_fl/utils.py",
    "vllm_fl/worker/worker.py",
    "vllm_fl/worker/model_runner.py",
    "vllm_fl/ops/fused_moe/fused_moe_utils.py",
    "vllm_fl/compilation/graph.py",
    "vllm_fl/dispatch/builtin_ops.py",
)


def owner(path: str) -> str | None:
    if path.startswith(VENDOR):
        directory, sep, _ = path.removeprefix(VENDOR).partition("/")
        return directory if sep else None
    return next((v for prefix, v in EXPLICIT.items() if path.startswith(prefix)), None)


def field(expr: ast.expr) -> str | None:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        if expr.attr == "type" and field(expr.value) == "device":
            return "tensor_device_type"
        return expr.attr
    if isinstance(expr, ast.Call):
        if field(expr.func) == "getattr" and len(expr.args) >= 2:
            name = expr.args[1]
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                return name.value
        return field(expr.func)
    return None


def foreign(test: ast.expr, vendor: str) -> bool:
    """Exclude only guards that rule out this backend. Keep ambiguous paths."""
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(foreign(part, vendor) for part in test.values)
    if not isinstance(test, ast.Compare) or len(test.ops) != 1:
        return False
    key = field(test.left)
    if key in {"vendor", "vendor_name", "_env_vendor_name"}:
        local = vendor
        known = DEVICES.keys()
        aliases = ALIASES
    elif key in {"device_type", "tensor_device_type"}:
        # Even on the local accelerator, a tensor can reside on the CPU.
        # Its negative device check is not a platform exclusion.
        if key == "tensor_device_type" and isinstance(
            test.ops[0], (ast.NotEq, ast.NotIn)
        ):
            return False
        local = DEVICES[vendor]
        known = DEVICES.values()
        aliases = {}
    else:
        return False

    op, rhs = test.ops[0], test.comparators[0]
    if isinstance(op, (ast.Eq, ast.NotEq)):
        values = [rhs]
    elif isinstance(op, (ast.In, ast.NotIn)) and isinstance(
        rhs, (ast.Tuple, ast.List, ast.Set)
    ):
        values = rhs.elts
    else:
        return False
    names = set()
    for item in values:
        if not isinstance(item, ast.Constant) or not isinstance(item.value, str):
            return False
        names.add(aliases.get(item.value, item.value))
    if not names or not names.issubset(known):
        return False
    if isinstance(op, (ast.NotEq, ast.NotIn)):
        return local in names
    return local not in names


def foreign_lines(source: str, vendor: str) -> set[int]:
    lines = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.If, ast.IfExp)) and foreign(node.test, vendor):
            body = node.body if isinstance(node, ast.If) else [node.body]
            for stmt in body:
                # A line shared by a guard and its body (or both arms of
                # a conditional expression) remains applicable.
                start = (
                    max(stmt.lineno, node.test.end_lineno + 1)
                    if isinstance(node, ast.If)
                    else stmt.lineno
                )
                end = stmt.end_lineno
                if isinstance(node, ast.IfExp):
                    end = min(end, node.test.lineno - 1)
                lines.update(range(start, end + 1))
    return lines


def summary(covered: int, missing: int, excluded: int) -> dict:
    total = covered + missing
    percent = 100 * covered / total if total else 100.0
    display = str(round(percent))
    if 0 < percent < 100:
        display = str(max(1, min(99, round(percent))))
    return dict(
        covered_lines=covered,
        num_statements=total,
        missing_lines=missing,
        excluded_lines=excluded,
        percent_covered=percent,
        percent_covered_display=display,
        percent_statements_covered=percent,
        percent_statements_covered_display=display,
    )


def filter_lines(entry: dict, cut: set[int]) -> None:
    for key in ("executed_lines", "missing_lines"):
        entry[key] = [line for line in entry[key] if line not in cut]
    entry["summary"] = summary(
        len(entry["executed_lines"]),
        len(entry["missing_lines"]),
        len(entry["excluded_lines"]),
    )


def filter_file(entry: dict, source: Path, cut: set[int]) -> None:
    # Older coverage.py releases can include non-statement trace events.
    # Reconstruct the statement set with the runner's installed coverage.py.
    covered = entry["summary"]["covered_lines"]
    if len(entry["executed_lines"]) != covered:
        from coverage import Coverage

        _, statements, _, _, _ = Coverage().analysis2(str(source))
        hits = set(statements) - set(entry["missing_lines"])
        if len(hits) != covered or not hits.issubset(entry["executed_lines"]):
            raise ValueError(f"Coverage and source disagree for {source}")
        cut = cut.union(set(entry["executed_lines"]) - hits)

    filter_lines(entry, cut)
    for group in ("classes", "functions"):
        for region in entry.get(group, {}).values():
            filter_lines(region, cut)


def scope_report(report: dict, platform: str, root: Path = ROOT) -> None:
    """Scope a loaded line report in memory. The on-disk input stays intact."""
    vendor = ALIASES.get(platform, platform)
    if vendor not in DEVICES:
        raise ValueError(f"Unknown coverage platform: {platform}")
    if report["meta"]["branch_coverage"] or report["meta"]["show_contexts"]:
        raise ValueError("Expected line coverage without contexts")
    files = {}
    for key, entry in report["files"].items():
        path = key.replace("\\", "/")
        _, sep, suffix = ("/" + path).rpartition("/vllm_fl/")
        if not sep:
            raise ValueError(f"Expected a vllm_fl coverage path: {key}")
        path = "vllm_fl/" + suffix
        if owner(path) not in (None, vendor):
            continue
        if path in KNOWN_HYBRID_FILES:
            source = root / path
            cut = foreign_lines(source.read_text(encoding="utf-8"), vendor)
            if cut:
                filter_file(entry, source, cut)
        files[key] = entry

    def total(key):
        return sum(f["summary"][key] for f in files.values())

    report["files"] = files
    report["totals"] = summary(
        total("covered_lines"), total("missing_lines"), total("excluded_lines")
    )
    if not report["totals"]["num_statements"]:
        raise ValueError("Empty platform coverage report")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform")
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.raw.resolve() == args.output.resolve():
        parser.error("Use a separate output path")
    report = json.loads(args.raw.read_text(encoding="utf-8"))
    raw = report["totals"]
    scope_report(report, args.platform)
    args.output.write_text(json.dumps(report), encoding="utf-8")
    for label, stats in (
        ("Full package", raw),
        ("Platform applicable", report["totals"]),
    ):
        print(
            f"{label} ({args.platform}): {stats['covered_lines']}/{stats['num_statements']} ({stats['percent_covered']:.2f}%)"
        )


if __name__ == "__main__":
    main()
