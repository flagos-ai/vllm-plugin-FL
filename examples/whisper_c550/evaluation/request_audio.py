# SPDX-License-Identifier: Apache-2.0
"""Collect C550 Whisper speech transcripts, independently of scoring and references."""

import argparse
import asyncio
import io
import json
import time
from pathlib import Path

import aiohttp
import soundfile as sf


async def transcribe(path, lang, session, endpoint):
    pcm, sr = sf.read(path, dtype="float32")
    wav = io.BytesIO()
    sf.write(wav, pcm, sr, format="WAV")
    form = aiohttp.FormData()
    form.add_field(
        "file", wav.getvalue(), filename="audio.wav", content_type="audio/wav"
    )
    payload = dict(
        model="whisper-large-v3",
        language=lang,
        stream=True,
        stream_include_usage=True,
        stream_continuous_usage_stats=True,
        max_completion_tokens=440,
        temperature=0,
        seed=0,
        repetition_penalty=1,
    )
    for key, value in payload.items():
        form.add_field(key, str(value))
    async with session.post(endpoint, data=form) as response:
        if response.status != 200:
            raise RuntimeError((response.status, (await response.text())[:300]))
        text, reason, done = [], None, False
        async for line in response.content:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            msg = json.loads(data)
            if "error" in msg:
                raise RuntimeError(str(msg)[:300])
            for choice in msg.get("choices", []):
                text.append(choice["delta"].get("content") or "")
                reason = choice.get("finish_reason") or reason
        if not done or reason not in (None, "stop"):
            raise RuntimeError(("incomplete", done, reason))
        return "".join(text)


async def main(args):
    paths = Path(args.paths).read_text().splitlines()
    assert len(paths) == len(set(paths)) == args.count
    assert all(Path(path).is_file() for path in paths)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    limit = asyncio.Semaphore(args.concurrency)
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=args.concurrency),
        timeout=aiohttp.ClientTimeout(total=600),
    ) as session:

        async def one(i, path):
            async with limit:
                answer = await transcribe(path, args.lang, session, args.endpoint)
                return dict(i=i, path=path, text=answer)

        with out.open("x") as fh:
            tasks = [one(i, path) for i, path in enumerate(paths)]
            for k, fut in enumerate(asyncio.as_completed(tasks), 1):
                item = await fut
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                if k % 100 == 0 or k in (1, len(paths)):
                    fh.flush()
                    print(k, len(paths), round(time.monotonic() - start, 2), flush=True)
    print("finished", len(paths), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths")
    p.add_argument("out")
    p.add_argument("lang", choices=["zh", "en"])
    p.add_argument("count", type=int)
    p.add_argument("--concurrency", type=int, default=128)
    p.add_argument(
        "--endpoint", default="http://127.0.0.1:18783/v1/audio/transcriptions"
    )
    asyncio.run(main(p.parse_args()))
