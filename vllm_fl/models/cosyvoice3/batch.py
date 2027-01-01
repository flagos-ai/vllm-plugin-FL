# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Run the same local zero-shot manifest twice on one engine."""

import hashlib
import json
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import nullcontext
from pathlib import Path


def read_manifest(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split("|", 4)[:4]]
        if len(fields) != 4 or not all(fields):
            raise ValueError(
                "Expected id|prompt transcript|prompt audio path|target text"
            )
        identifier, prompt, wav, text = fields
        audio = (path.parent / wav).resolve(strict=True)
        if not audio.is_file():
            raise ValueError("Prompt must be a local file")
        rows.append((identifier, prompt, audio, text))
    if not rows or len({row[0] for row in rows}) != len(rows):
        raise ValueError("Expected a nonempty manifest with distinct IDs")
    return rows


def check_seedtts_en(path, rows):
    expected = "7cd29f701743e6c7033edbca764ddc0b979de8c4f4907eff5e5454682114661f"
    if len(rows) != 1088 or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Expected the full 1088-row Seed-TTS English manifest")
    # Repeated speakers can reference the same clip. Check each distinct file once.
    prompts = sorted(set(row[2] for row in rows))
    root = path.parent.resolve()
    if len(prompts) != 666 or not all(wav.is_relative_to(root) for wav in prompts):
        raise ValueError("Expected the original prompt-wavs directory")
    digests = (hashlib.sha256(wav.read_bytes()).hexdigest() for wav in prompts)
    actual = hashlib.sha256("".join(digests).encode()).hexdigest()
    if actual != "332179355b3bdd50c739822364424dc9ec9e45c66d4153c3470ba06b3ab9b353":
        raise ValueError("Unexpected Seed-TTS English prompt audio")


def collect(model, prompt, wav, text):
    chunks = []
    for part in model.inference_zero_shot(
        text,
        "You are a helpful assistant.<|endofprompt|>" + prompt,
        str(wav),
        stream=False,
        speed=1.0,
        text_frontend=True,
    ):
        audio = part["tts_speech"]
        if audio.device.type != "cpu" or audio.ndim != 2 or audio.shape[0] != 1:
            raise RuntimeError("Expected a mono waveform on CPU")
        chunks.append(audio.detach().numpy())
    if not chunks:
        raise RuntimeError("No synthesized speech")
    return chunks


def combine(chunks):
    import numpy as np

    audio = np.concatenate(chunks, axis=-1)[0]
    if not audio.size or not np.isfinite(audio).all():
        raise RuntimeError("Expected finite, non-empty speech")
    return audio


def synthesize(model, prompt, wav, text):
    return combine(collect(model, prompt, wav, text))


def run_round(pool, rows, concurrency, generate, intervals=None):
    barrier = threading.Barrier(concurrency)

    def one(index):
        if index < concurrency:
            barrier.wait(timeout=180)
        start = time.perf_counter()
        result = generate(*rows[index][1:])
        finish = time.perf_counter()
        if intervals is not None:
            intervals[index] = start, finish
        return finish - start, result

    records = [None] * len(rows)
    started = time.perf_counter()
    pending = {pool.submit(one, i): i for i in range(concurrency)}
    following = concurrency
    while pending:
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            records[pending.pop(future)] = future.result()
            if following < len(rows):
                pending[pool.submit(one, following)] = following
                following += 1
    return time.perf_counter() - started, records


def maximum_overlap(intervals):
    edges = [
        (t, increment)
        for start, end in intervals
        for t, increment in ((start, 1), (end, -1))
    ]
    running = peak = 0
    for _, increment in sorted(edges):
        running += increment
        peak = max(running, peak)
    return peak


def pending_requests(model):
    engine = model.model
    return {
        "engine_unfinished": engine.llm.vllm.get_num_unfinished_requests(),
        "vllm_output_queues": len(engine.llm.vllm_output_queue),
        "tts_sessions": len(engine.tts_speech_token_dict),
        "llm_sessions": len(engine.llm_end_dict),
        "hift_sessions": len(engine.hift_cache_dict),
    }


def benchmark(
    model,
    rows,
    concurrency,
    output_dir,
    *,
    profile="r11",
    reference=False,
    capture=None,
):
    import numpy as np
    import soundfile as sf
    from cosyvoice.utils.common import set_all_random_seed

    if profile != "native":
        from .onset import snapshot

    if not 1 <= concurrency <= len(rows):
        raise ValueError(
            "Concurrency must be positive and no greater than the number of rows"
        )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=capture is not None)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        # Create the request threads before the warmup timer.
        ready = threading.Barrier(concurrency + 1)
        warm = [pool.submit(ready.wait, 180) for _ in range(concurrency)]
        ready.wait(timeout=180)
        for future in warm:
            future.result()
        for phase in ("warmup", "measured"):
            set_all_random_seed(20261110)
            intervals = [None] * len(rows)
            with capture.window(phase, model) if capture else nullcontext():
                wall, records = run_round(
                    pool,
                    rows,
                    concurrency,
                    lambda *args: collect(model, *args),
                    intervals,
                )
            peak = maximum_overlap(intervals)
            residual = pending_requests(model)
            if any(residual.values()) or (reference and peak != concurrency):
                raise RuntimeError(f"Invalid pass: peak={peak}, pending={residual}")
            latency = [elapsed for elapsed, _ in records]
            low_std = sum(
                float(np.std(combine(chunks))) <= 1e-3 for _, chunks in records
            )
            if low_std and reference:
                raise RuntimeError("Low-variance waveform in R11 reference pass")
            seconds = (
                sum(chunk.shape[-1] for _, chunks in records for chunk in chunks)
                / model.sample_rate
            )
            metrics = dict(
                status="completed",
                phase=phase,
                profile=profile,
                capture_only=capture is not None,
                seedtts_en_verified=reference,
                concurrency=concurrency,
                max_api_overlap=peak,
                cleanup=residual,
                low_std=low_std,
                completed=len(rows),
                duration_s=wall,
                audio_seconds=seconds,
                requests_per_second=len(rows) / wall,
                audio_seconds_per_second=seconds / wall,
                aggregate_rtf=wall / seconds,
                mean_latency_seconds=float(np.mean(latency)),
                latency_p50_seconds=float(np.percentile(latency, 50)),
                latency_p95_seconds=float(np.percentile(latency, 95)),
                latency_s=latency,
                ids=[row[0] for row in rows],
                onset_cumulative=snapshot() if profile != "native" else None,
            )
            if phase == "measured":
                for i, (_, chunks) in enumerate(records):
                    sf.write(
                        str(output_dir / f"{i:06d}.wav"),
                        combine(chunks),
                        model.sample_rate,
                        subtype="FLOAT",
                    )
            (output_dir / f"{phase}.json").write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False)
                + "\n",
                encoding="utf-8",
            )
            print(phase, len(rows), "requests", wall, "s", seconds / wall, "audio s/s")
            del records
