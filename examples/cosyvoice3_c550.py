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
    parser.add_argument("--profile", choices=("r11", "baseline"), default="r11")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--seedtts-en",
        action="store_true",
        help="Verify the matching Seed-TTS English manifest, prompt audio and R11 C16 profile before measuring",
    )
    parser.add_argument(
        "--capture",
        action="store_true",
        help="Verify Seed-TTS, warm up 16 requests, then trace the same 16",
    )
    parser.add_argument("--quality-task", choices=("seed-tts", "cv3-tts"))
    parser.add_argument("--quality-input", type=Path)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--prompt-wav", type=Path)
    parser.add_argument("--prompt-text")
    parser.add_argument("--text")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.capture:
        args.seedtts_en = True
    if bool(args.quality_task) != bool(args.quality_input):
        parser.error("--quality-task and --quality-input are required together")
    if args.seedtts_en and (
        not args.manifest or args.concurrency != 16 or args.profile != "r11"
    ):
        parser.error(
            "--seedtts-en requires --manifest, --profile r11 and --concurrency 16"
        )
    single = (args.prompt_wav, args.prompt_text, args.text, args.output)
    if args.quality_task:
        if (
            args.load_only
            or any(single)
            or args.manifest
            or args.profile != "r11"
            or not args.output_dir
        ):
            parser.error("Use --quality-task with R11 and --output-dir only")
        from cosyvoice3_r11 import quality

        plan = quality.inputs(args.quality_input)
        if any(
            (args.output_dir / (args.quality_task + "-" + suffix)).exists()
            for suffix in ("cn", "en")
        ):
            parser.error("Refusing to overwrite quality results")
    elif args.load_only:
        if any(single) or args.manifest or args.output_dir:
            parser.error("--load-only cannot synthesize audio")
    elif args.manifest:
        if (
            any(single)
            or not args.output_dir
            or args.output_dir.exists()
            or args.concurrency < 1
        ):
            parser.error(
                "use --manifest with a new --output-dir and positive --concurrency"
            )
    elif not all(single) or args.output_dir:
        parser.error("supply --load-only or all four synthesis arguments")
    elif (
        not args.prompt_wav.is_file()
        or args.output.exists()
        or args.output.suffix.lower() != ".wav"
    ):
        parser.error("provide a local prompt and a new WAV output")
    if not (args.model_dir / "vllm" / "config.json").is_file():
        parser.error("provide a local checkpoint with a pre-exported speech LM")
    if args.profile == "r11":
        os.environ.update(
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            VLLM_FL_FLAGOS_WHITELIST="rms_norm,silu_and_mul,gelu_and_mul",
            HF_HUB_OFFLINE="1",
            VLLM_NO_USAGE_STATS="1",
        )
        os.environ.pop("VLLM_FL_FLAGOS_BLACKLIST", None)
        os.environ.pop("VLLM_FL_FLAGOS_BLACKLIST_APPEND", None)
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
    from vllm_fl.models.cosyvoice3.batch import (
        benchmark,
        check_seedtts_en,
        read_manifest,
        synthesize,
    )
    from vllm_fl.models.cosyvoice3.engine import load

    if args.manifest:
        rows = read_manifest(args.manifest)
        if args.seedtts_en:
            check_seedtts_en(args.manifest, rows)
        if args.concurrency > len(rows):
            parser.error("concurrency exceeds the number of input rows")
    if args.profile == "r11":
        from cosyvoice.utils.common import set_all_random_seed

        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        set_all_random_seed(20261110)

    capture = None
    if args.capture:
        from cosyvoice3_r11.capture import Capture

        rows = rows[:16]
        capture = Capture(args.output_dir / "profile", args.model_dir, args.manifest)
    model = load(args.model_dir)
    if args.profile == "r11":
        from vllm_fl.models.cosyvoice3.r11 import install

        install(model, capture=capture)
    print("CosyVoice3 ready (FL TP1, 24000 Hz)", flush=True)
    if args.load_only:
        return
    if args.quality_task:
        quality.generate(
            model, args.quality_input, plan, args.quality_task, args.output_dir
        )
        return
    if args.manifest:
        benchmark(
            model,
            rows,
            args.concurrency,
            args.output_dir,
            profile=args.profile,
            reference=args.seedtts_en,
            capture=capture,
        )
        return
    import soundfile as sf

    audio = synthesize(model, args.prompt_text, args.prompt_wav, args.text)
    sf.write(str(args.output), audio, model.sample_rate, subtype="FLOAT")


if __name__ == "__main__":
    main()
