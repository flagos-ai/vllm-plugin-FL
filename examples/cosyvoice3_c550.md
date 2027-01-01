# CosyVoice3 on one MetaX C550

Use the [MetaX vLLM 0.28 environment](../docs/usage/metax.md) and an isolated
Python environment with the dependencies of [CosyVoice](https://github.com/FunAudioLLM/CosyVoice/tree/074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc)
and its Matcha-TTS submodule installed. Provide a Fun-CosyVoice3-0.5B-2512
checkpoint including the acoustic weights, ONNX frontend, CosyVoice-BlankEN and
a pre-exported `vllm/` speech LM with a 6761-entry vocabulary. No weights or
audio data are downloaded. Set `COSYVOICE_ROOT` and `MODEL_DIR` to those two
directories and select an idle C550 in `GPU`.

```bash
python -m pip install --no-build-isolation --no-deps -e .
export PYTHONPATH="$COSYVOICE_ROOT:$COSYVOICE_ROOT/third_party/Matcha-TTS:${PYTHONPATH:-}"
export MACA_VISIBLE_DEVICES="$GPU" CUDA_VISIBLE_DEVICES="$GPU"
python examples/cosyvoice3_c550.py --model-dir "$MODEL_DIR" --load-only
```

The process prints `CosyVoice3 ready (FL TP1, 24000 Hz)` after constructing
the FL worker. To synthesize one utterance, supply a mono reference WAV and
its transcript. Run offline in a fresh process.

```bash
python examples/cosyvoice3_c550.py --model-dir "$MODEL_DIR" \
  --prompt-wav "$WAV" --prompt-text "$TRANSCRIPT" --text "Welcome aboard." --output example.wav
```

The BF16 engine takes prompt embeddings. A cooperative driver routes the latest
speech code to each active request under the model lock. The onset policy
limits repeated low-diversity prefixes before Top-K selection, using at most
25 intervention steps. It can alter synthesis and should be evaluated on
the intended language and speaker distribution. The FP16 acoustic path runs
five Flow steps and emits one 24 kHz mono waveform. This example does not
install custom acoustic kernels or implement HTTP serving.
