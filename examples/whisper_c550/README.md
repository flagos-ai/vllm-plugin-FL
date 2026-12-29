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

## wc81a dispatch

The default `--profile wc81a` uses 16 CPU threads, V2 and a C550
FlagGems operator set. Use `--threads` to change the CPU allocation.
Unset `VLLM_FL_FLAGOS_WHITELIST` before launching. For a checkpoint
and CLI check without loading the model, append `--dry-run`.
Use `--profile conv` to keep the convolution adapter alone.

The worker supplies its own registrar to FlagGems. This retains the
original registrations outside the two targeted inference paths and
does not overwrite files in the installed runtime.

* FP16 [1500, 1280] transposed views use 32 by 32 tiled copies before
  the normal grouped stack. All other layouts go to the original stack.
* FP16 native LayerNorm with width 1280 uses four warps and two stages.
  The output and statistics have ATen shapes. The reduction uses FP32.
* For unscaled [20, 64] heads the attention backend uses a two-warp
  program per mapped row, with separate page and head strides for K
  and V. Negative slots, out-of-range pages and padded input rows are
  never written. The scheduler must provide unique nonnegative slots.

The reference runtime used PyTorch 2.10.0 for MetaX 3.9.0.8, FlagTree
0.7.0+metax.git14f6eb96, FlagGems 63d484c8cbcb7f4cf18bc30a663644fa500509a2,
FlagGems-vllm b434eafb1715849d1019ddcd480c5fc39461665c and Transformers
5.19.0. The runner needs an audio-enabled vLLM installation including
a working soundfile decoder and a compatible torchaudio build. Check
these inside the runtime before launch. The checkpoint and WAV inputs
are supplied by the operator.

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
