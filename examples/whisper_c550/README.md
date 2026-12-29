# Whisper-large-v3 on one MetaX C550

This example starts vLLM's speech-to-text API with a model-local FP16
encoder adapter. It targets the `0.5.0-dev` branch and vLLM 0.32.0.

## Install from the checkout

Use the environment in the [MetaX guide](../../docs/usage/metax.md).
The runtime must provide a compatible MetaX PyTorch build, MACA
FlashAttention, FlagTree, FlagGems with `conv2d` and FlagGems-vLLM.
Keep the runtime's compiler path and PyTorch build. Provide the vLLM
audio dependencies in that environment, including PyAV, SciPy,
SoundFile and soxr. Use a working libsndfile installation and a
Transformers build with Whisper support.

Run these commands at the root of the plugin checkout in the runtime.

```bash
python -m pip install --no-build-isolation --no-deps -e .
python -c 'import av, scipy, soundfile, soxr, torch, vllm'
python examples/whisper_c550/serve.py --help
```

Provide a complete local `openai/whisper-large-v3` checkpoint with
`model.safetensors`, its tokenizer, processor and generation files.
Point `MODEL_DIR` at the directory visible to the runtime. The launcher
checks for required files and model dimensions before starting vLLM.
Model loading and weight validation remain with vLLM.

## Start the server

Select one available C550 visible in the runtime. The example uses
device 0. The process stays in the foreground and binds to localhost
by default.

```bash
export MODEL_DIR=/path/to/whisper-large-v3
python examples/whisper_c550/serve.py --model-dir "$MODEL_DIR" --gpu 0 --port 8000
```

The default profile selects TP1, FP16, the V2 runner and spawned workers.
The decoder has a 448-position limit. The scheduler admits up to 512
sequences with a budget of 8192 tokens per step. Use `--max-num-seqs`
and `--max-num-batched-tokens` to reduce the batch on smaller allocations.
Allow at least 1500 tokens for one encoder input. For graph diagnostics,
start a fresh server with `--enforce-eager`. Stop the server with Ctrl+C.

## Transcribe a clip

In another shell with access to the same loopback interface, set `AUDIO`
to a recording of speech. Start with one short mono WAV. Use `zh` in
place of `en` for Mandarin.

```bash
export AUDIO=/path/to/utterance.wav
curl -fsS http://localhost:8000/health
curl -fsS http://localhost:8000/v1/models
curl -fsS -N http://localhost:8000/v1/audio/transcriptions \
  -F "file=@$AUDIO" -F model=whisper-large-v3 -F language=en \
  -F stream=True -F temperature=0 -F max_completion_tokens=440
```

The model list should contain `whisper-large-v3`. Read the
`choices[].delta.content` fragments in order and check that a transcript
arrives before `[DONE]`.

## What the adapter changes

The launcher sets `FL_WHISPER_C550=1` in the child environment. Only the
MetaX FL registration hook uses this switch. The selected subclass
retains vLLM's audio processor, checkpoint names, encoder blocks, decoder
and transcription interface. It adapts the two standard unquantized
encoder convolutions on a single device.

| Layer | Input per clip | Time stride | Output per clip |
|---|---|---|---|
| conv1 | 128 × 3000 | 1 | 1280 × 3000 |
| conv2 | 1280 × 3000 | 2 | 1280 × 1500 |

A singleton spatial axis lets FlagGems run both convolutions with
`conv2d`. Only the time axis gets padding. The adapter removes the added
axis and preserves a caller-supplied batch dimension, even for one clip.
It accepts contiguous FP16 device inputs, weights and bias in inference
mode. Different lengths, layouts, dtypes and gradient-enabled calls use
the original PyTorch convolution. No process-wide convolution function
is replaced.

The launcher appends dispatch exclusions to the platform defaults.
Unset `VLLM_FL_FLAGOS_WHITELIST` before launching because a whitelist
overrides exclusions. The transposed encoder features use native
`stack`. LayerNorm and KV updates use the installed providers and the
branch's MetaX backend. This profile ports the wc81a convolution strategy.
It does not ship the separate transpose-copy, fixed LayerNorm launch or
alternate cache writer from that configuration.

## CPU checks

With PyTorch and pytest installed, run the following from the repository
root.

```bash
python -m pytest -q --noconftest tests/unit_tests/models/test_whisper_c550.py
```

The tests compare the convolution mapping against PyTorch, check both
full-sized shapes on the meta device and verify parameter identity,
fallback, registration and launch constraints. C550 kernel execution,
streaming output, transcription quality and throughput still need
validation on the target runtime.
