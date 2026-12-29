# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Single-process non-streaming speech synthesis on one visible C550."""

import argparse
import os
from importlib.metadata import version
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--load-only", action="store_true")
    parser.add_argument("--prompt-wav", type=Path)
    parser.add_argument("--prompt-text")
    parser.add_argument("--text")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.load_only and not all(
        (args.prompt_wav, args.prompt_text, args.text, args.output)
    ):
        parser.error("supply --load-only or all four synthesis arguments")
    os.environ.update(
        GEMS_VENDOR="metax",
        VLLM_PLUGINS="fl",
        USE_FLAGGEMS="1",
        VLLM_USE_V2_MODEL_RUNNER="0",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
    )
    if version("vllm").split("+")[0] != "0.28.0":
        parser.error("requires vLLM 0.28.0")
    import torch

    if torch.cuda.device_count() != 1 or "C550" not in torch.cuda.get_device_name(0):
        parser.error("expose one MetaX C550")
    from vllm_fl.models.cosyvoice3.engine import load

    model = load(args.model_dir)
    print("CosyVoice3 ready (FL TP1, 24000 Hz)", flush=True)
    if args.load_only:
        return
    import soundfile as sf

    prompt = "You are a helpful assistant.<|endofprompt|>" + args.prompt_text
    chunks = [
        part["tts_speech"].detach().cpu().float()
        for part in model.inference_zero_shot(
            args.text, prompt, str(args.prompt_wav), stream=False
        )
    ]
    audio = torch.cat(chunks, dim=1)
    if audio.shape[0] != 1 or not audio.numel() or not torch.isfinite(audio).all():
        raise RuntimeError("expected a finite, non-empty mono waveform")
    sf.write(str(args.output), audio[0].numpy(), model.sample_rate, subtype="FLOAT")


if __name__ == "__main__":
    main()
