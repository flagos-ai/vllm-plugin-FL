# SPDX-License-Identifier: Apache-2.0
"""Reproduce both LibriSpeech rounds against an existing wc81a server."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

SIZE = 2620
DURATION = 19452.480625
KEYS = (
    "total_token_throughput",
    "mean_ttft_ms",
    "p99_ttft_ms",
    "mean_tpot_ms",
    "output_throughput",
)


def build(model, endpoint, folder, number):
    return [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "bench",
        "serve",
        "--model",
        str(model),
        "--served-model-name",
        "whisper-large-v3",
        "--backend",
        "openai-audio",
        "--base-url",
        endpoint,
        "--endpoint",
        "/v1/audio/transcriptions",
        "--dataset-name",
        "custom_audio",
        "--dataset-path",
        str(folder / "real.jsonl"),
        "--custom-output-len",
        "440",
        "--num-prompts",
        str(SIZE),
        "--no-oversample",
        "--disable-shuffle",
        "--max-concurrency",
        "128",
        "--request-rate",
        "inf",
        "--extra-body",
        '{"temperature":0,"repetition_penalty":1,"seed":0}',
        "--num-warmups",
        "128",
        "--seed",
        "0",
        "--ready-check-timeout-sec",
        "0",
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--save-result",
        "--save-detailed",
        "--result-dir",
        str(folder),
        "--result-filename",
        f"c128_round{number}.json",
    ]


def validate(row):
    if (
        row["completed"] != SIZE
        or row["failed"]
        or any(row["errors"])
        or len(row["generated_texts"]) != SIZE
        or len(row["output_lens"]) != SIZE
        or not all(t.strip() for t in row["generated_texts"])
        or not all(0 < n < 440 for n in row["output_lens"])
        or not (0 < row["duration"] < math.inf)
    ):
        raise ValueError("Incomplete or truncated C128 run")
    return {**{key: row[key] for key in KEYS}, "RTFx": DURATION / row["duration"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--test-clean", type=Path, required=True, help="LibriSpeech/test-clean"
    )
    parser.add_argument("--url", default="http://127.0.0.1:18783")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    folder = args.output.resolve()
    commands = [build(args.model.resolve(), args.url, folder, i) for i in (1, 2)]
    if args.dry_run:
        print(json.dumps(commands))
        return
    import soundfile as sf

    files = sorted(args.test_clean.resolve().rglob("*.flac"))
    if len(files) != SIZE or len({p.stem for p in files}) != SIZE:
        parser.error("Expected 2620 unique LibriSpeech test-clean recordings")
    if not math.isclose(
        math.fsum(sf.info(p).duration for p in files), DURATION, rel_tol=0, abs_tol=1e-7
    ):
        parser.error("Unexpected test-clean duration")
    # Compare identities and order independently of the host mount point.
    root = args.test_clean.resolve()
    manifest = "\n".join(p.relative_to(root).as_posix() for p in files)
    if (
        hashlib.sha256(manifest.encode()).hexdigest()
        != "7b33d542aee407ca87dd0cfa27f18d957d7907890e13a91df7c719fb327a97f5"
    ):
        parser.error("Unexpected test-clean file IDs or ordering")
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "real.jsonl").write_text(
        "".join(json.dumps({"prompt": "", "audio": str(p)}) + "\n" for p in files)
    )
    (folder / "commands.json").write_text(json.dumps(commands, indent=2))
    rows = []
    for i, cmd in enumerate(commands, 1):
        # Do not enable the enhanced model plugin in an audio benchmark client.
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            VLLM_PLUGINS=os.environ.get("CLIENT_PLUGINS", "fl"),
        )
        subprocess.run(cmd, check=True, env=env)
        rows.append(validate(json.loads((folder / f"c128_round{i}.json").read_text())))
        print(json.dumps(rows[-1]), flush=True)
    (folder / "summary.json").write_text(json.dumps(rows, indent=2))
    if rows[-1]["RTFx"] < 0.8 * 733.56769258 / 3.499:
        raise SystemExit("Second round missed the wc81a runtime target")


if __name__ == "__main__":
    main()
