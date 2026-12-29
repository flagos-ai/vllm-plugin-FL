# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""CPU adapter for the pinned audio-offline-eval v1.0 container only."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path("/workspace")
TASKS = ("seed-tts-cn", "seed-tts-en", "cv3-tts-cn", "cv3-tts-en")
PARA = (
    'AutoModel(model="paraformer-zh")',
    'AutoModel(model="/data/judges/paraformer-zh", device="cpu", disable_update=True)',
)
# Only change device placement and local model lookup. Verify the resulting
# source against the checksums of the CPU evaluator used in the original run.
ADAPTERS = {
    "tts_evaluator_fix.py": (
        "20696aa82e6ec7eec9e3eefc12f08b4b0d267e397d033d93a25daa94cc20d874",
        [('"cuda:0"', '"cpu"')],
    ),
    "seed-tts-eval/run_wer.py": (
        "2ee02db2a33c12e54637a3989944fcd4e63f1709701b699b62eaaf446f0e22c8",
        [PARA, ('device = "cuda:0"', 'device = "cpu"')],
    ),
    "cv3-eval/utils/run_wer.py": (
        "2557c7b6d142d490795799c258399c89359b5b8ef6631634ed387aa256d39010",
        [PARA],
    ),
    "cv3-eval/scripts/eval_speaker_similarity.py": (
        "e32e7312e45d60e7889c316968806eee035b7a0a45197b37e4d5473df028fbf5",
        [('device = f"cuda:{devices[task_id % len(devices)]}"', 'device = "cpu"')],
    ),
    "seed-tts-eval/thirdparty/UniSpeech/downstreams/speaker_verification/verification_pair_list_v2.py": (
        "c255ca7ba3ff2b7e50b2cec4a54280f02880a71a375aad4e1f3e40c71ae2ccf3",
        [("use_gpu=True", 'use_gpu=(args.device != "cpu")')],
    ),
}


def check_file(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected evaluator artifact {path.name}")


def cpu_sources():
    check_file(
        ROOT / "run_eval.py",
        "dafcfc3f2d66b15b4c4b3bc46d07ee1dfc77f05fa6853b7fa6afe5c5309a842d",
    )
    updated = {}
    for name, (expected, replacements) in ADAPTERS.items():
        path = ROOT / "audio-eval/audio_eval/evaluators" / name
        text = path.read_text()
        for before, after in replacements:
            text = text.replace(before, after)
        if hashlib.sha256(text.encode()).hexdigest() != expected:
            raise ValueError(f"Unexpected evaluator revision for {name}")
        updated[path] = text
    return updated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=(*TASKS, "check"))
    task = parser.parse_args().task
    updates = cpu_sources()
    wavlm = Path("/root/.cache/torch/hub/checkpoints/wavlm_large.pt")
    check_file(
        wavlm, "6fb4b3c3e6aa567f0a997b30855859cb81528ee8078802af439f7b2da0bf100f"
    )
    if task == "check":
        print("Verified evaluator, CPU adaptations and WavLM")
        return
    # The shell starts a new disposable container with networking disabled.
    key = hashlib.sha256(
        b"https://hf-mirror.com/s3prl/converted_ckpts/resolve/main/wavlm_large.pt"
    ).hexdigest()
    local = Path("/root/.cache/s3prl/download") / (key + ".wavlm_large.pt")
    local.parent.mkdir(exist_ok=True, parents=True)
    if not local.exists():
        local.symlink_to(wavlm)
    check_file(
        local, "6fb4b3c3e6aa567f0a997b30855859cb81528ee8078802af439f7b2da0bf100f"
    )
    for path, text in updates.items():
        path.write_text(text)
    os.chdir(ROOT)
    manifest = task.replace("cv3-tts", "cv3-eval") + ".jsonl"
    cmd = [
        sys.executable,
        "run_eval.py",
        "--model_dir",
        "/data/models/Fun-CosyVoice3-0.5B-2512",
        "--evalset",
        task.rsplit("-", 1)[0],
        "--evalset_path",
        str(ROOT / "datasets" / manifest),
        "--output_dir",
        str(ROOT / "results" / task),
        "--lang",
        "zh" if task.endswith("-cn") else "en",
        "--skip_infer",
    ]
    os.execv(sys.executable, cmd)


if __name__ == "__main__":
    main()
