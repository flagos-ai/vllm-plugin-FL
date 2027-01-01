# SPDX-License-Identifier: Apache-2.0
"""Use the unmodified FlagEval reader and evaluator inside audio-offline-eval."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=18783)
    args = p.parse_args()
    dest = Path("/results")
    summary = {}
    targets = {"librispeech-test-clean": 95.49, "aishell1-test": 90.72}
    for name, language, count in (
        ("librispeech-test-clean", "en", 2620),
        ("aishell1-test", "zh", 7176),
        ("librispeech-test-other", "en", 2939),
    ):
        dataset = Path("/workspace/datasets") / f"{name}.jsonl"
        paths = [
            json.loads(row)["input"]["audio"]
            for row in dataset.read_text().splitlines()
            if row.strip()
        ]
        if len(paths) != count or len(set(paths)) != count:
            raise ValueError(f"Invalid paths in {dataset}")
        manifest = dest / f"{name}.paths"
        manifest.write_text("\n".join(paths) + "\n")
        transcripts = dest / f"{name}.jsonl"
        subprocess.run(
            [
                sys.executable,
                "/evaluation/request_audio.py",
                str(manifest),
                str(transcripts),
                language,
                str(count),
                "--endpoint",
                f"http://127.0.0.1:{args.port}/v1/audio/transcriptions",
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "/evaluation/score_asr.py",
                name,
                str(transcripts),
                str(dest / name),
            ],
            check=True,
        )
        score = json.loads((dest / name / "result.json").read_text())["score"]
        if (
            score["total_samples"] != count
            or score["errors"]
            or not 0 <= score["wer_percent"] < float("inf")
        ):
            raise ValueError(f"Incomplete or invalid ASR score: {name}")
        summary[name] = {
            "count": count,
            "errors": score["errors"],
            "correctness_percent": 100 - score["wer_percent"],
        }
        (dest / "scores.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
    for name, ref in targets.items():
        if summary[name]["correctness_percent"] <= ref * 0.95:
            raise SystemExit(f"{name} missed the reference target")


if __name__ == "__main__":
    main()
