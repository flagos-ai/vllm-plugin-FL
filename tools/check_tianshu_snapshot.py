#!/usr/bin/env python3
"""Read-only CPU checks of the frozen runtime and included historical evidence.

This does not import the plugin, run model inference, check local vendor binary
compatibility, or regenerate any source contract.
"""

import ast
import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/tianshu/evidence/20261103"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    contract_path = ROOT / "vllm_fl/tianshu/source_manifest.json"
    contract = json.loads(contract_path.read_text())
    source_count = 0
    syntax_count = 0
    for relative, expected in contract["sources"].items():
        path = ROOT / relative
        require(digest(path) == expected, f"Frozen source mismatch: {relative}")
        source_count += 1
        if path.suffix == ".py":
            ast.parse(path.read_text(), filename=relative)
            syntax_count += 1

    gems = ROOT.parent / "FlagGems"
    for relative, expected in contract["operator_sources"].items():
        require(
            digest(gems / relative) == expected,
            f"FlagGems source mismatch: {relative}",
        )

    benchmark = ROOT / "benchmarks/benchmark_throughput_serve.py"
    expected_benchmark = (
        "0813eba574e9d1eb50c297c515baa426da1bcb61ce8c78a398b482f246005565"
    )
    require(digest(benchmark) == expected_benchmark, "Benchmark source mismatch")

    profile = json.loads((ROOT / "vllm_fl/tianshu/r14_defaults.json").read_text())
    require(len(profile) == 94, "Unexpected profile size")
    fixture = json.loads(
        (ROOT / "tests/fixtures/tianshu_r14_hook_chain.json").read_text()
    )
    finders = fixture["ordered_finders"]
    require(len(finders) == 42, "Unexpected import-finder count")
    for finder in finders:
        require(
            digest(ROOT / finder["source"]) == finder["sha256"],
            f"Hook source mismatch: {finder['source']}",
        )

    receipt = json.loads((EVIDENCE / "independent_result_check.json").read_text())
    included_artifacts = 0
    for original_path, expected in receipt["source_file_sha256"].items():
        included_path = EVIDENCE / Path(original_path).name
        if included_path.is_file():
            require(digest(included_path) == expected, "Historical evidence mismatch")
            included_artifacts += 1
    require(included_artifacts == 3, "Expected two CSVs and the original Math report")

    with (EVIDENCE / "raw_runs_20261103_090600.csv").open(newline="") as stream:
        raw = list(csv.DictReader(stream))
    with (EVIDENCE / "summary_20261103_090600.csv").open(newline="") as stream:
        summary = list(csv.DictReader(stream))
    require(len(raw) == 8 and len(summary) == 2, "Incomplete historical benchmark")
    successful_requests = 0
    results = []
    for input_len, requests in ((4096, 256), (16384, 128)):
        rounds = [row for row in raw if int(row["Prefill"]) == input_len]
        require(len(rounds) == 4, "Expected all four rounds")
        for row in rounds:
            require(row["Run Status"] == "SUCCESS", "Historical run failed")
            require(int(float(row["Conc"])) == 64, "Concurrency mismatch")
            require(int(float(row["Decode"])) == 1024, "Output length mismatch")
            require(int(float(row["Num Prompts"])) == requests, "Request mismatch")
            require(
                int(float(row["Successful Requests"])) == requests,
                "Incomplete historical requests",
            )
            require(
                int(float(row["Total Input Tokens"])) == requests * input_len,
                "Input token count mismatch",
            )
            require(
                int(float(row["Total Output Tokens"])) == requests * 1024,
                "Output token count mismatch",
            )
            successful_requests += requests
        aggregate = next(row for row in summary if int(row["Prefill"]) == input_len)
        for metric in ("Total tok/s", "Mean TTFT (ms)"):
            average = sum(float(row[metric]) for row in rounds[1:]) / 3
            require(
                math.isclose(average, float(aggregate[metric]), abs_tol=0.011),
                f"Historical summary mismatch: {input_len}, {metric}",
            )
        results.append(
            {
                "input_tokens_per_request": input_len,
                "rounds": 4,
                "requests_per_round": requests,
                "total_tok_s": float(aggregate["Total tok/s"]),
                "mean_ttft_ms": float(aggregate["Mean TTFT (ms)"]),
            }
        )
    require(successful_requests == 1536, "Expected all 1536 successful requests")

    report = json.loads((EVIDENCE / "math_500.json").read_text())
    execution = report["execution_summary"]
    require(report["num"] == 105, "Math denominator mismatch")
    require(execution["succeeded"] == 105 and execution["errored"] == 0,
            "Math request status mismatch")
    require(receipt["math"]["correct"] == 101, "Math numerator mismatch")
    require(receipt["math"]["denominator"] == 105, "Math receipt mismatch")
    require(
        math.isclose(report["metrics"][0]["score"], 101 / 105, abs_tol=0.0001),
        "Math score mismatch",
    )

    print(json.dumps({
        "scope": "CPU source identity and historical artifact consistency only",
        "complete": True,
        "frozen_source_manifest_sha256": digest(contract_path),
        "frozen_sources_checked": source_count,
        "python_sources_parsed": syntax_count,
        "operator_sources_checked": len(contract["operator_sources"]),
        "profile_settings": len(profile),
        "import_finders_checked": len(finders),
        "benchmark_sha256": digest(benchmark),
        "historical_evidence_date": "2026-11-03",
        "historical_original_artifacts_hash_checked": included_artifacts,
        "historical_successful_benchmark_requests": successful_requests,
        "historical_performance": results,
        "historical_math_correct": 101,
        "historical_math_denominator": 105,
        "current_gpu_inference_tested": False,
        "current_vendor_abi_tested": False,
    }, indent=2))


if __name__ == "__main__":
    main()
