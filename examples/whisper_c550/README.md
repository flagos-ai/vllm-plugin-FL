# Whisper-large-v3 on one MetaX C550

This example starts vLLM's speech-to-text API with a model-local FP16
encoder adapter. It targets the `0.5.0-dev` branch and vLLM 0.32.0.

## Install from the checkout

Start with a fresh container from the exact base in [Dockerfile](Dockerfile):
`harbor.baai.ac.cn/flagrelease-public/metax-plugin-0.32.0@sha256:1e73934aa791993ed5a67e1fc30eae952813ce4c27ef67b6d38abac574b53e1b`.
Map /dev/mxcd and only the assigned card and render nodes, use the host
network and 16 GiB of shared memory. Mount a writable /work and, if available,
the matching Hugging Face checkpoint at /model (read-only). No image build
or access to the host Docker socket is needed inside the container.

In the container, check out this PR and run the following from its root.
The installer validates the MetaX versions, removes the incompatible
torchcodec package in this disposable environment, installs the locked
audio wheels and installs the plugin. To use a nearby mirror first,
set `WHISPER_PIP_MIRROR` to its HTTPS simple index URL. The same hashes
are enforced on fallback to PyPI. Offline installs still accept
`PIP_NO_INDEX=1` and `PIP_FIND_LINKS` pointing to a local wheelhouse.

```bash
export PATH="/opt/conda/bin:$PATH"
bash examples/whisper_c550/install.sh
export MODEL_PATH=/model
# If no checkpoint was mounted, use these two commands instead:
# export MODEL_PATH=/work/model
# python examples/whisper_c550/prepare.py model "$MODEL_PATH"
```

## Start the server

```bash
bash examples/whisper_c550/runtime.sh serve
```

Use `check` instead of `serve` to stop after HTTP 200 from /health without
running any inference requests. Use `profile` only for a separate capture.
The launcher checks all 11 model files and binds to 127.0.0.1 on `PORT`
(default 18783). Each launch prints its own directory under
`OUTPUT_DIR` (default /work/runs). Keep the server running during requests.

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
curl -fsS http://127.0.0.1:18783/health
curl -fsS http://127.0.0.1:18783/v1/models
curl -fsS -N http://127.0.0.1:18783/v1/audio/transcriptions \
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
overrides exclusions. The default wc81a profile also
registers transpose-copy and fixed-width LayerNorm adapters and a paged
KV writer. Nonmatching layouts retain the previous implementations.

## CPU checks

With PyTorch and pytest installed, run the following from the repository
root.

```bash
python -m pytest -q --noconftest tests/unit_tests/models/test_whisper_c550*.py
```

The tests compare the convolution mapping against PyTorch, check both
full-sized shapes on the meta device and verify parameter identity,
fallback, registration and launch constraints. C550 kernel execution,
streaming output, transcription quality and throughput still need
validation on the target runtime.
