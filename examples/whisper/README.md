# Whisper large-v3 on Ascend

This example uses vLLM 0.32.0 with the FL plugin, torch-npu, and FlagGems. It runs
FP16 transcription on a single Ascend NPU.

Use the pinned Ascend 910C image and official FlagGems revision in the
[deployment guide](../../docs/usage/ascend.md). Start the server with only
the FlagGems GELU operator enabled:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export VLLM_PLUGINS=fl
export VLLM_USE_V2_MODEL_RUNNER=0
export USE_FLAGGEMS=1
export VLLM_FL_FLAGOS_WHITELIST=gelu

vllm serve openai/whisper-large-v3 --dtype float16 --enforce-eager
```

Send an audio file to the transcription endpoint:

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=openai/whisper-large-v3 \
  -F file=@sample.ogg \
  -F language=en
```

Use a local checkpoint by replacing the model identifier in both commands.
For PIECEWISE graph mode, set `VLLM_USE_BREAKABLE_CUDAGRAPH=0` before launch.
Remove `--enforce-eager` and add
`--compilation-config '{"cudagraph_mode":"PIECEWISE"}'`. Decoder attention
executes outside the captured segments so cross-attention can read the current
request's encoder cache metadata.
