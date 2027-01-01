# SPDX-License-Identifier: Apache-2.0
"""Run the C64 benchmark against the local PP0 endpoint, one trial per directory."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Taken from the accepted d2-locked-union-r1 results-2 command sidecars.
# Only the phase's seed, input length and artifact destination vary.
TEMPLATE = [
    sys.executable,
    "-m",
    "vllm.entrypoints.cli.main",
    "bench",
    "serve",
    "--base-url",
    os.environ.get("BASE_URL", "http://127.0.0.1:8058"),
    "--backend",
    "openai",
    "--endpoint",
    "/v1/completions",
    "--model",
    "hy4-preview",
    "--tokenizer",
    os.environ.get("MODEL_DIR", "/model"),
    "--dataset-name",
    "random",
    "--seed",
    "43",
    "--random-input-len",
    "1024",
    "--random-output-len",
    "1024",
    "--random-range-ratio",
    "0",
    "--random-prefix-len",
    "0",
    "--num-prompts",
    "128",
    "--max-concurrency",
    "64",
    "--request-rate",
    "inf",
    "--num-warmups",
    "0",
    "--ready-check-timeout-sec",
    "0",
    "--ignore-eos",
    "--extra-body",
    '{"min_tokens": 1024, "max_tokens": 1024, "ignore_eos": true, "add_special_tokens": false}',
    "--save-result",
    "--save-detailed",
    "--result-dir",
    "",
    "--result-filename",
    "",
    "--percentile-metrics",
    "ttft,tpot,itl",
    "--metric-percentiles",
    "99",
]


def load(p):
    return json.loads(p.read_bytes())


def write(p, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=p.parent, delete=False) as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    if p.name.endswith("-verified.json"):
        os.chmod(f.name, 0o600)
    os.replace(f.name, p)


def command(prompt, phase, folder):
    args = list(TEMPLATE)
    if prompt == 65536:
        args[1:3] = ["-B", str(Path(__file__).resolve()), "_native_long_cli"]
    for flag, value in (
        ("--seed", 42 if phase == "warmup" else 43),
        ("--random-input-len", prompt),
        ("--result-dir", folder),
        ("--result-filename", phase + ".json"),
    ):
        args[args.index(flag) + 1] = str(value)
    return args


def result(folder, prompt, phase):
    raw = folder / (phase + ".json")
    d = load(raw)
    args = load(folder / (phase + ".command.json"))
    if (
        args != command(prompt, phase, folder)
        or not (folder / (phase + ".log")).stat().st_size
    ):
        raise ValueError("missing original client log or mismatched command")
    inputs, outputs = prompt * 128, 1024 * 128
    if (
        d["completed"] != 128
        or d["failed"] != 0
        or any(d["errors"])
        or d["num_prompts"] != 128
        or d["max_concurrency"] != 64
        or d["input_lens"] != [prompt] * 128
        or d["output_lens"] != [1024] * 128
        or (d["total_input_tokens"], d["total_output_tokens"]) != (inputs, outputs)
    ):
        raise ValueError("incomplete or different C64/N128 workload")
    elapsed = d["duration"]
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("invalid native wall duration")
    rate = (inputs + outputs) / elapsed
    if not math.isclose(rate, d["total_token_throughput"], rel_tol=1e-9):
        raise ValueError(
            "native total throughput disagrees with wall time and token counts"
        )
    return dict(
        prompt=prompt,
        phase=phase,
        seed=42 if phase == "warmup" else 43,
        completed=128,
        failed=0,
        input_tokens=inputs,
        output_tokens=outputs,
        total_tokens=inputs + outputs,
        duration_s=elapsed,
        total_tok_s=rate,
        result=str(raw.relative_to(folder.parents[1])),
        sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
    )


def phase_run(session, lock, prompt, phase):
    case = session / f"p{prompt}"
    case.mkdir(exist_ok=True)
    receipt = case / (phase + "-verified.json")
    if receipt.exists():
        row = load(receipt)
        if result(session / row["result"].rsplit("/", 1)[0], prompt, phase) != row:
            raise ValueError(f"completed {phase} artifacts disagree with receipt")
        return row
    attempts = sorted(case.glob(phase + "-attempt-*"))
    for attempt in attempts:
        if (attempt / (phase + ".json")).is_file():
            try:
                row = result(attempt, prompt, phase)
            except (OSError, ValueError, KeyError):
                continue
            write(receipt, row)
            return row
    dest = case / f"{phase}-attempt-{len(attempts) + 1:03d}"
    dest.mkdir()
    args = command(prompt, phase, dest)
    write(dest / (phase + ".command.json"), args)
    write(
        session / "state.json",
        dict(
            state="running",
            prompt=prompt,
            phase=phase,
            attempt=dest.name,
            since=time.time(),
        ),
    )
    with (dest / (phase + ".log")).open("xb") as log:
        # If the driver exits unexpectedly, keep its lock until the native
        # benchmark exits. A later driver can then validate the resulting JSON.
        subprocess.run(
            args,
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=(lock.fileno(),),
            check=True,
        )
    row = result(dest, prompt, phase)
    write(receipt, row)
    return row


def drive(session, prompts):
    with (session / "driver.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            for prompt in prompts:
                for phase in ("warmup", "formal-1"):
                    phase_run(session, lock, prompt, phase)
            write(
                session / "state.json",
                dict(state="complete", at=time.time(), prompts=prompts),
            )
        except BaseException as exc:
            write(
                session / "state.json",
                dict(state="failed", at=time.time(), error=repr(exc)),
            )
            raise


def run_long_native_cli():
    import runpy

    import aiohttp
    import attr

    original_init = aiohttp.ClientSession.__init__

    def long_session(instance, *args, **kwargs):
        timeout = kwargs.get("timeout")
        if isinstance(timeout, aiohttp.ClientTimeout) and timeout.total == 6 * 60 * 60:
            kwargs["timeout"] = attr.evolve(timeout, total=48 * 60 * 60)
        return original_init(instance, *args, **kwargs)

    aiohttp.ClientSession.__init__ = long_session
    sys.argv = ["vllm", *sys.argv[2:]]
    runpy.run_module("vllm.entrypoints.cli.main", run_name="__main__")


REFERENCE = {1024: 2489.825, 4096: 2412.765, 16384: 2640.11, 65536: 2062.79}


def summarize(root, prompts=tuple(REFERENCE)):
    keys = (
        "total_token_throughput",
        "mean_ttft_ms",
        "p99_ttft_ms",
        "mean_tpot_ms",
        "output_throughput",
    )
    print(
        "input | total tok/s | Mean TTFT (ms) | P99 TTFT (ms) | Mean TPOT (ms) | output toks/s | pass"
    )
    for length in prompts:
        reference = REFERENCE[length]
        meta = json.loads((root / f"p{length}/formal-1-verified.json").read_text())
        data = json.loads((root / meta["result"]).read_text())
        values = [data[key] for key in keys]
        print(
            length,
            *(f"{x:.2f}" for x in values),
            values[0] >= reference * 0.3015 * 0.8,
            sep=" | ",
        )


if __name__ == "__main__" and sys.argv[1:2] == ["_native_long_cli"]:
    run_long_native_cli()
    raise SystemExit(0)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--lengths",
        nargs="+",
        type=int,
        choices=list(REFERENCE),
        default=list(REFERENCE),
        help="Input lengths to run in order (default: all four)",
    )
    opts = p.parse_args()
    output = opts.output.resolve()
    prompts = opts.lengths
    if len(set(prompts)) != len(prompts):
        p.error("Select each input length only once")
    if opts.dry_run:
        print(
            json.dumps(
                [
                    command(n, phase, output / f"p{n}")
                    for n in prompts
                    for phase in ("warmup", "formal-1")
                ]
            )
        )
        raise SystemExit(0)
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.environ.update(HF_HUB_OFFLINE="1", VLLM_PLUGINS="")
    drive(output, prompts)
    summarize(output, prompts)
