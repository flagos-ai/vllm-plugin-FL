# SPDX-License-Identifier: Apache-2.0
"""Pass previously transcribed audio to the unmodified v1.0 data reader, scorer and CLI."""

import argparse
import json
import sys
from pathlib import Path


def lines(f):
    return [json.loads(x) for x in Path(f).read_text().splitlines() if x.strip()]


def main():
    sys.path.insert(0, "/workspace")
    import run_eval

    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument(
        "source", help="Native benchmark JSON or path-keyed offline transcripts"
    )
    p.add_argument("output")
    p.add_argument("--manifest")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    path = "/workspace/datasets/" + args.dataset + ".jsonl"
    lang = "zh" if args.dataset == "aishell1-test" else "en"
    count = {
        "aishell1-test": 7176,
        "librispeech-test-clean": 2620,
        "librispeech-test-other": 2939,
    }[args.dataset]
    dataset = lines(path)
    paths = [item["input"]["audio"] for item in dataset]
    assert len(set(paths)) == len(paths) == count
    assert all(Path(k).is_file() for k in paths)
    if args.manifest:
        assert args.dataset == "librispeech-test-clean"
        result = json.loads(Path(args.source).read_text())
        assert (
            result["completed"] == count
            and result["failed"] == 0
            and not any(result["errors"])
        )
        files = lines(args.manifest)
        keyed = {
            Path(x["audio"]).stem: txt
            for x, txt in zip(files, result["generated_texts"], strict=True)
        }
        assert len(files) == len(keyed) == count
        assert all(r["id"] == Path(r["input"]["audio"]).stem for r in dataset)
        by_path = {k: keyed[Path(k).stem] for k in paths}
    else:
        rows = lines(args.source)
        assert len(rows) == count and all(paths[r["i"]] == r["path"] for r in rows)
        by_path = {r["path"]: r["text"] for r in rows}
    assert set(paths) == set(by_path)
    assert all(isinstance(t, str) for t in by_path.values())
    print(
        "Keyed transcripts",
        len(by_path),
        "empty (kept for scoring)",
        sum(not t.strip() for t in by_path.values()),
        flush=True,
    )
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    (out / "source.json").write_text(json.dumps(vars(args), indent=2))

    class Transcripts:
        def transcribe(self, audio_path, language):
            assert language == lang
            return {"text": by_path[audio_path]}

    # Only the inference provider is changed. Never feed references to the recognizer.
    run_eval._load_whisper = lambda model_dir, device: Transcripts()
    sys.argv = [
        "run_eval.py",
        "--model_dir",
        "/data/models/whisper-large-v3",
        "--evalset",
        "asr-aishell1" if lang == "zh" else "asr-librispeech",
        "--evalset_path",
        path,
        "--output_dir",
        args.output,
        "--lang",
        lang,
    ]
    run_eval.main()
    score = json.loads((out / "result.json").read_text())["score"]
    assert score["errors"] == 0 and score["total_samples"] == count
    assert len((out / "wer_raw.tsv").read_text().splitlines()) == count


if __name__ == "__main__":
    main()
