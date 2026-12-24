# Copyright (c) 2026 BAAI. All rights reserved.
"""Run MiMo-V2.6-Flash-RL on images, video and speech.

Usage: python examples/mimo_v26_omni_ascend.py MODEL [--speech recording.wav] [--graph]

Use a trusted local BF16 checkpoint with split Q/K/V, original vision and
audio weights, audio_tokenizer/, AutoConfig and AutoModelForCausalLM mappings.
The published mixed FP8/MXFP4 checkpoint requires offline decoding first.
For the decoded checkpoint, set architectures to ["MiMoV2OmniForCausalLM"]
and attention_projection_layout to "split". Omit quantization_config.
Keep the checkpoint code and map AutoModelForCausalLM to
modeling_mimo_v2.MiMoV2ForCausalLM in auto_map.
Omit --speech to skip loading the audio tower and tokenizer. With --graph,
only decoder steps use graphs. The encoders stay eager.
Supply a mono, 16-bit PCM WAV at 24 kHz (up to four seconds) to run both
speech recognition and a video with the same speech track. For paired input
pass decoded RGB frames and a synchronized waveform as one video item.
Use one constant-rate clip per prompt. This example groups the entire audio
track after the visual tokens for short clips. It does not localize speech
to individual frames. Leading silence can affect digit recognition in
speech and paired clips. The model can label solid-color images as black.
"""

import argparse
import json
import os
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def samples(speech):
    def circle(color):
        image = Image.new("RGB", (288, 288), "white")
        ImageDraw.Draw(image).ellipse(
            (34, 34, 254, 254), fill=color, outline="black", width=3
        )
        return image

    yield "image", circle("red"), "What color is the circle? One word."
    frames = [np.asarray(circle(color)) for color in ["blue"] * 4 + ["yellow"] * 4]
    yield (
        "video",
        np.stack(frames),
        (
            "What color is the circle at the start and at the end? "
            "Output exactly two words separated by a space. No punctuation, no explanation."
        ),
    )
    if speech:
        with wave.open(str(speech), "rb") as f:
            if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, 24000):
                raise ValueError("Expected mono 16-bit PCM WAV at 24 kHz")
            audio = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
        rate = 24000
        samples = audio.astype(np.float32) / 32768
        if not 0 < len(samples) <= 4 * rate:
            raise ValueError("Expected a nonempty recording of up to four seconds")
        yield "audio", (samples, rate), "Transcribe the speech."

        # Eight frames at two fps. Include the track in the video metadata
        # so changing it invalidates the cached video embeddings.
        track = np.pad(samples, (0, 4 * rate - len(samples)))
        clip = (
            np.stack([np.asarray(circle("red"))] * 8),
            {"fps": 2.0, "audio": (track, rate)},
        )
        yield "video", clip, "First transcribe the speech. Then name the circle color."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--speech", type=Path)
    parser.add_argument("--graph", action="store_true", help="Capture V2 decode graphs")
    args = parser.parse_args()
    os.environ.update(
        VLLM_PLUGINS="fl",
        VLLM_FL_PLATFORM="ascend",
        VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_FL_PER_OP="moe_sum=reference;rotary_embedding=reference",
        USE_FLAGGEMS="1",
        VLLM_FL_FLAGOS_WHITELIST="sigmoid",
    )
    from vllm import LLM, SamplingParams
    from vllm.model_executor.models.mimo_v2_omni import MiMoV2OmniForCausalLM

    options = {}
    if args.speech:
        # Keep the checkpoint's processor settings except for short-clip
        # grouping. This override is local to the example.
        config = json.loads((args.model / "config.json").read_text())
        options["hf_overrides"] = {
            "processor_config": {
                **config["processor_config"],
                "video_audio_interleave_length": -1,
            }
        }
    if args.graph:
        options["compilation_config"] = {
            "mode": "NONE",
            "backend": "eager",
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2],
            "max_cudagraph_capture_size": 2,
        }
    llm = LLM(
        model=str(args.model),
        trust_remote_code=True,
        tensor_parallel_size=16,
        enforce_eager=not args.graph,
        max_model_len=2048,
        max_num_seqs=2,
        max_num_batched_tokens=512,
        gpu_memory_utilization=0.9,
        enable_prefix_caching=False,
        limit_mm_per_prompt={
            "image": 1,
            "video": 1,
            "audio": int(args.speech is not None),
        },
        skip_mm_profiling=True,
        **options,
    )
    tokenizer = llm.get_tokenizer()
    for kind, data, question in samples(args.speech):
        placeholder = MiMoV2OmniForCausalLM.get_placeholder_str(kind, 0)
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": placeholder + question}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        request = {"prompt": prompt, "multi_modal_data": {kind: data}}
        output = llm.generate([request], SamplingParams(temperature=0, max_tokens=32))
        print(kind, output[0].outputs[0].text)


if __name__ == "__main__":
    main()
