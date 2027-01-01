# SPDX-License-Identifier: Apache-2.0
"""Serve a local Whisper-large-v3 checkpoint on one MetaX C550."""

import argparse
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

# Leave generic conv1d and conv1d's fallback path out of ATen registration.
# Stock stack must accept the encoder's non-contiguous time-major views.
_EXCLUDE = (
    "conv1d,convolution,linear,mm,mm_out,addmm,addmm_out,alias,transpose,"
    "unsqueeze,squeeze,unbind,expand,clone,copy_,_to_copy,pin_memory,"
    "_pin_memory,stack"
)


def check_checkpoint(model_dir: Path) -> None:
    required = (
        "config.json",
        "model.safetensors",
        "preprocessor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
    )
    for name in required:
        path = model_dir / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty checkpoint file: {name}")
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    expected = {
        "architectures": ["WhisperForConditionalGeneration"],
        "model_type": "whisper",
        "num_mel_bins": 128,
        "d_model": 1280,
        "encoder_layers": 32,
        "decoder_layers": 32,
        "max_source_positions": 1500,
        "max_target_positions": 448,
    }
    for key, value in expected.items():
        if not isinstance(config, dict) or config.get(key) != value:
            raise ValueError(f"Expected Whisper-large-v3 config: {key}={value}")


def build_command(argv: list[str]) -> tuple[list[str], dict[str, str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True, help="Visible C550 index")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-num-seqs", type=int, default=512)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument(
        "--profile", choices=("wc81a", "conv", "native"), default="wc81a"
    )
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument(
        "--trace-dir",
        type=Path,
        help="Opt in to the torch profiler for a separate trace run",
    )
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("Expected a positive CPU thread count")
    if args.gpu < 0 or not 1 <= args.port <= 65535:
        parser.error("Use a nonnegative GPU index and a port in 1..65535")
    if not 1 <= args.max_num_seqs <= args.max_num_batched_tokens:
        parser.error("The token budget must cover at least one token per sequence")
    if args.max_num_batched_tokens < 1500:
        parser.error("Reserve at least 1500 tokens for a full encoder input")
    model_dir = args.model_dir.expanduser().resolve()
    try:
        check_checkpoint(model_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if version("vllm").partition("+")[0] != "0.32.0":
        parser.error("Use the MetaX runtime for vLLM 0.32.0")
    if os.getenv("VLLM_FL_FLAGOS_WHITELIST"):
        parser.error("Unset VLLM_FL_FLAGOS_WHITELIST to honor the audio exclusions")

    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS=str(args.threads),
        MKL_NUM_THREADS=str(args.threads),
        VLLM_OMP_NUM_THREADS_SET_BY_VLLM="1",
        MACA_VISIBLE_DEVICES=str(args.gpu),
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        HF_HUB_OFFLINE="1",
    )
    if args.profile == "native":
        if not version("vllm-metax").startswith("0.32.0+g0962c87."):
            parser.error("Build Dockerfile.native for the reference profiler")
        env["VLLM_PLUGINS"] = (
            "metax,metax_attn_backends,metax_enhanced_model,metax_out_of_tree"
        )
    else:
        if args.profile == "wc81a":
            env.pop("VLLM_FL_FLAGOS_BLACKLIST", None)
            env.pop("VLLM_FL_FLAGOS_BLACKLIST_APPEND", None)
        env.update(
            VLLM_PLUGINS="fl",
            GEMS_VENDOR="metax",
            FL_WHISPER_C550="1",
            FL_WHISPER_WC81A="1" if args.profile == "wc81a" else "0",
            VLLM_FL_USE_FLAGGEMS_VLLM="1",
            VLLM_USE_V2_MODEL_RUNNER="1",
            VLLM_FL_PREFER_ENABLED="1",
            VLLM_FL_PREFER="flagos",
            VLLM_FL_OOT_ENABLED="1",
            VLLM_FL_FLAGOS_BLACKLIST_APPEND=",".join(
                filter(
                    None,
                    (
                        env.get("VLLM_FL_FLAGOS_BLACKLIST_APPEND"),
                        _EXCLUDE.removesuffix(",stack")
                        if args.profile == "wc81a"
                        else _EXCLUDE,
                    ),
                )
            ),
            USE_FLAGGEMS="1",
            USE_FLAGTUNE="0",
        )
    env.setdefault("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "1800")
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(model_dir),
        "--served-model-name",
        "whisper-large-v3",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--dtype",
        "float16",
        "--tensor-parallel-size",
        "1",
        "--disable-custom-all-reduce",
        "--max-model-len",
        "448",
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--max-num-batched-tokens",
        str(args.max_num_batched_tokens),
        "--generation-config",
        "vllm",
        "--seed",
        "0",
    ]
    if args.profile == "native":
        command.remove("--disable-custom-all-reduce")
    if args.trace_dir is not None:
        command.extend(
            [
                "--profiler-config",
                json.dumps(
                    dict(
                        profiler="torch",
                        torch_profiler_dir=str(args.trace_dir.resolve()),
                        torch_profiler_with_stack=False,
                        torch_profiler_record_shapes=True,
                        torch_profiler_with_memory=False,
                        torch_profiler_use_gzip=True,
                        torch_profiler_dump_cuda_time_total=False,
                        ignore_frontend=True,
                    )
                ),
            ]
        )
    if args.enforce_eager:
        command.append("--enforce-eager")
    return command, env


if __name__ == "__main__":
    import shlex

    args = sys.argv[1:]
    dry = "--dry-run" in args
    command, env = build_command([x for x in args if x != "--dry-run"])
    if dry:
        print(shlex.join(command))
        sys.exit(0)
    os.execve(command[0], command, env)
