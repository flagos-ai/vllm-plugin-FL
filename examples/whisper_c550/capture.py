# SPDX-License-Identifier: Apache-2.0
"""Replay one and eight LibriSpeech clips on a --trace-dir server.

Use separate output folders for the native and FL servers. Compare transcripts
and usage before attributing operators in the corresponding profiler traces.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
from pathlib import Path


def parse(path):
    data = [
        line[5:].strip()
        for line in path.read_text().splitlines()
        if line.startswith("data:")
    ]
    if not data or data.pop() != "[DONE]":
        raise ValueError(f"Missing end of stream: {path}")
    events = [json.loads(line) for line in data]
    if any(event.get("error") for event in events):
        raise ValueError(f"Error in stream: {path}")
    text = "".join(
        (x.get("delta") or {}).get("content") or ""
        for row in events
        for x in row.get("choices", [])
    )
    usage = [row["usage"] for row in events if row.get("usage")]
    if not text.strip() or not usage:
        raise ValueError(f"Missing transcription or usage: {path}")
    return {"text": text, "usage": usage[-1]}


def sha256(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def capture(base, dataset, out, trace_dir=None):
    import soundfile as sf

    out.mkdir(parents=True, exist_ok=False)
    curl = ["curl", "--noproxy", "*", "--fail-with-body", "-sS", "--max-time", "600"]

    for group, subset in (("single", (14,)), ("eight", range(8))):
        folder = out / group
        folder.mkdir()

        def traces():
            if trace_dir is None:
                return set()
            return {
                x
                for x in trace_dir.rglob("*.pt.trace.json*")
                if x.is_file()
                and x.name.endswith((".json", ".json.gz"))
                and not x.name.startswith("graph_capture_")
            }

        inputs = []
        for idx in subset:
            name = f"1089-134686-{idx:04}"
            pcm, sr = sf.read(
                dataset / "1089" / "134686" / (name + ".flac"), dtype="float32"
            )
            if sr != 16000 or pcm.ndim != 1:
                raise ValueError(name)
            wav = folder / (name + ".wav")
            sf.write(wav, pcm, sr)
            inputs.append(wav)

        def request(path, phase):
            output = path.with_suffix(f".{phase}.sse")
            cmd = [*curl, "-F", f"file=@{path};type=audio/wav"]
            for item in (
                "model=whisper-large-v3",
                "language=en",
                "stream=True",
                "stream_include_usage=True",
                "stream_continuous_usage_stats=True",
                "max_completion_tokens=440",
                "temperature=0",
                "seed=0",
                "repetition_penalty=1",
            ):
                cmd.extend(["-F", item])
            subprocess.run(
                [*cmd, base + "/v1/audio/transcriptions", "-o", str(output)], check=True
            )
            return parse(output)

        def batch(phase, inputs=tuple(inputs), request=request):
            with concurrent.futures.ThreadPoolExecutor(len(inputs)) as pool:
                result = list(pool.map(lambda x: request(x, phase), inputs))
            return {
                p.name: dict(
                    sha256=hashlib.sha256(p.read_bytes()).hexdigest(), **answer
                )
                for p, answer in zip(inputs, result, strict=True)
            }

        batch("warm")
        subprocess.run(
            [*curl, base + "/metrics", "-o", str(folder / "before.metrics")], check=True
        )
        before = traces()
        subprocess.run([*curl, "-X", "POST", base + "/start_profile"], check=True)
        try:
            measured = batch("measured")
        finally:
            subprocess.run([*curl, "-X", "POST", base + "/stop_profile"], check=True)
        subprocess.run(
            [*curl, base + "/metrics", "-o", str(folder / "after.metrics")], check=True
        )
        responses = folder / "responses.json"
        responses.write_text(json.dumps(measured, indent=2))
        if trace_dir is not None:
            (trace,) = traces() - before
            if not trace.stat().st_size:
                raise ValueError("Empty rank trace")
            proof = dict(
                mode=os.environ.get("WHISPER_TRACE_MODE", "external"),
                file=str(trace.relative_to(trace_dir)),
                sha256=sha256(trace),
                responses=sha256(responses),
                count=len(measured),
            )
            (folder / "proof.json").write_text(json.dumps(proof, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-clean", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:18783")
    parser.add_argument("--reference", type=Path)
    parser.add_argument(
        "--trace-dir",
        type=Path,
        help="Server profiler output mounted read-only to this client",
    )
    args = parser.parse_args()
    capture(args.url.rstrip("/"), args.test_clean, args.output, args.trace_dir)
    if args.reference:
        for group in ("single", "eight"):
            file = Path(group) / "responses.json"
            if json.loads((args.reference / file).read_text()) != json.loads(
                (args.output / file).read_text()
            ):
                raise SystemExit(f"{group}: transcript, usage or clip mismatch")
