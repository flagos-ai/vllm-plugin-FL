# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Zero-shot CV3 and Seed-TTS input contracts, inference and offline score verification."""

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean

# Manifest, language and reference metrics (correctness in %, SIM and optional P808).
PARA = {
    "am.mvn": "29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5",
    "config.yaml": "6602efa95e4c7248e1d1030f7ff454a3c9af0f57c335ed87f35260cd7faec35d",
    "configuration.json": "1acac324430b5a4680ef5ee2947575443ab2039a92c8a0551665f6bc9a606b41",
    "model.pt": "3d491689244ec5dfbf9170ef3827c358aa10f1f20e42a7c59e15e688647946d1",
    "seg_dict": "59a2ef803a3f1648ad03a2e1480db1c1ee0c0d7dc4ef4dbd16cea33944329022",
    "tokens.json": "2b20c2b12572d682afff84ce1c8d560f67b8b32a4c1f21567411d141ed352127",
}
GROUPS = {
    "seed-tts-cn": (
        "d23a27ddfbd1db0e4ed7d81072771eefdc6b8e1db46499711ea619f5ee2cd8c6",
        "zh",
        (97.60, 0.815, None),
    ),
    "seed-tts-en": (
        "a5de35308da1d2fa9e9de2b444b85111f04e0a56e38bcc5eb4fd7934655cf640",
        "en",
        (95.09, 0.682, None),
    ),
    "cv3-tts-cn": (
        "d9236182535db7373916382f786314c193059bbe2cbb77367c12881500173663",
        "zh",
        (94.90, 0.71471, 3.909563),
    ),
    "cv3-tts-en": (
        "efb5d813c40ebd70a450ef11ab13d6543b41bb7674b7d9d35d657604ccf0cdbc",
        "en",
        (94.53, 0.69309, 3.718642),
    ),
}
# These are paths inside the scoring image. Callers can mount from any directory.
PROMPTS = Path("/data/datasets/tts")
RESULTS = Path("/workspace/results")


def require(test, label):
    if not test:
        raise ValueError(label)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def inputs(root):
    plan, prompts = {}, set()
    for group, (digest, language, _) in GROUPS.items():
        path = root / "datasets" / (group.replace("cv3-tts", "cv3-eval") + ".jsonl")
        require(sha(path) == digest, f"Unexpected manifest: {path.name}")
        rows = read_rows(path)
        require(len(rows) == len({row["id"] for row in rows}) == 10, group)
        for r in rows:
            require(re.fullmatch(r"[\w-]+", r["id"], re.ASCII), "Invalid sample ID")
            item = r["input"]
            require(r["meta"]["language"] == language, "Unexpected language")
            for key in ("text", "prompt_audio"):
                require(item[key] == r["reference"][key], f"Inconsistent {key}")
            require(
                item["prompt_text"].strip()
                and "<|endofprompt|>" not in item["prompt_text"],
                "Expected a plain transcript",
            )
            prompt = root / "tts" / Path(item["prompt_audio"]).relative_to(PROMPTS)
            require(
                prompt.resolve(strict=True).is_relative_to((root / "tts").resolve()),
                "Unexpected prompt path",
            )
            prompts.add(prompt)
        plan[group] = rows
    combined = hashlib.sha256("".join(sorted(sha(p) for p in prompts)).encode())
    require(
        len(prompts) == 30
        and combined.hexdigest()
        == "44d3e004695aa358729a08e084b5565d6238047967ce685090f339f6660b7d41",
        "Prompt audio set differs",
    )
    return plan


def generate(model, root, plan, task, output):
    # Run one task per fresh process, sequentially in Chinese then English order.
    import torch
    import torchaudio

    from vllm_fl.models.cosyvoice3.batch import synthesize

    for language in ("cn", "en"):
        group = task + "-" + language
        dest = output / group
        (dest / "audio").mkdir(parents=True, exist_ok=False)
        with (dest / "predictions.jsonl").open("x", encoding="utf-8") as f:
            for row in plan[group]:
                item = row["input"]
                wav = root / "tts" / Path(item["prompt_audio"]).relative_to(PROMPTS)
                samples = synthesize(
                    model, item["prompt_text"].strip(), wav, item["text"].strip()
                )
                name = row["id"] + ".wav"
                torchaudio.save(
                    str(dest / "audio" / name),
                    torch.from_numpy(samples[None, :]),
                    model.sample_rate,
                )
                prediction = {
                    **row,
                    "output": {"audio": str(RESULTS / group / "audio" / name)},
                }
                print(json.dumps(prediction, ensure_ascii=False), file=f, flush=True)


def keyed(path, expected, sep="\t"):
    rows = [
        x.split(sep)
        for x in path.read_text().splitlines()
        if x and not x.startswith("avg ")
    ]
    require(
        len(rows) == len(expected) and {r[0] for r in rows} == set(expected),
        f"Score rows differ: {path.name}",
    )
    return rows


def reconcile(score, raw, tolerance):
    require(
        math.isfinite(score) and math.isclose(score, mean(raw), abs_tol=tolerance),
        "Score differs from per-sample values",
    )


def verify(group, rows, folder):
    lang, refs = GROUPS[group][1:]
    predicted = read_rows(folder / "predictions.jsonl")
    metrics = json.loads((folder / "result.json").read_text())["score"]
    count = len(rows)
    require(
        count
        == 10
        == len(predicted)
        == metrics["total_samples"]
        == metrics["sim_total_samples"],
        "Missing scores",
    )
    require(
        metrics["sim_status"] == "ok" and not any(metrics["skipped"].values()),
        "Skipped metrics",
    )
    by_wav = {}
    for row, pred in zip(rows, predicted, strict=True):
        require(
            not pred.get("error")
            and all(pred[k] == row[k] for k in ("id", "input", "reference", "meta")),
            "Prediction mismatch",
        )
        wav = row["id"] + ".wav"
        location = str(RESULTS / group / "audio" / wav)
        require(
            pred["output"]["audio"] == location
            and (folder / "audio" / wav).stat().st_size > 44,
            "Missing audio",
        )
        by_wav[location] = row["reference"]
    dirname = Path(metrics["work_dir"]).name
    require(dirname not in ("", ".", ".."), "Invalid score directory")
    work = folder / dirname
    wer_rows = keyed(work / "wer/overall/wav_res_ref_text.raw.wer", by_wav)
    for wav, _, text, *_ in wer_rows:
        require(text.strip() == by_wav[wav]["text"].strip(), "Reference mismatch")
    error = metrics["wer_percent"]["overall"]
    reconcile(error, [100 * float(r[1]) for r in wer_rows], 0.000501)
    sim = metrics["sim"]["overall"]
    scores = {"correctness_percent": 100 - error, "sim": sim}
    if group.startswith("seed-"):
        pairs = {
            f"{wav}_0_-1|{ref['prompt_audio']}_0_-1" for wav, ref in by_wav.items()
        }
        sim_rows = keyed(work / "sim/overall/sim.filtered.out", pairs)
        reconcile(sim, [float(r[1]) for r in sim_rows], 0.000501)
    else:
        ids = {x["id"] for x in rows}
        sim_rows = keyed(work / "sim" / lang / "spk_simi_scores.txt", ids, None)
        reconcile(sim, [float(r[2]) / 100 for r in sim_rows], 0.00000051)
        require(
            metrics["dnsmos_status"] == "ok"
            and metrics["dnsmos_total_samples"] == count,
            "Missing DNSMOS",
        )
        with (work / "dnsmos" / lang / "mos.csv").open() as src:
            mos = list(csv.DictReader(src))
        require(
            len(mos) == count and {r["filename"] for r in mos} == set(by_wav),
            "Missing P808 scores",
        )
        scores["dnsmos"] = metrics["dnsmos"]["overall"]
        reconcile(scores["dnsmos"], [float(r["P808_MOS"]) for r in mos], 0.00000051)
    ratios = {
        k: v / target
        for (k, v), target in zip(scores.items(), refs)
        if target is not None
    }
    return dict(
        dataset=group,
        samples=count,
        **scores,
        error_percent=error,
        reference_ratios=ratios,
        pass_all=all(ratio > 0.95 for ratio in ratios.values()),
        result_sha256=sha(folder / "result.json"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument(
        "--judges", nargs=2, type=Path, metavar=("WHISPER_PT", "PARAFORMER")
    )
    args = parser.parse_args()
    plan = inputs(args.inputs)
    if args.judges:
        whisper, para = args.judges
        require(
            sha(whisper)
            == "e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb",
            "Unexpected Whisper checkpoint",
        )
        for name, digest in PARA.items():
            require(sha(para / name) == digest, f"Unexpected Paraformer {name}")
    if args.results:
        reports = [verify(k, rows, args.results / k) for k, rows in plan.items()]
        for report in reports:
            print(json.dumps(report))
        if not all(r["pass_all"] for r in reports):
            raise SystemExit(1)
    else:
        print("Verified four manifests and all reference prompts")


if __name__ == "__main__":
    main()
