# Qwen3.8 Flash Next on MetaX C550

This profile serves the BF16 text model with eight C550 GPUs, vLLM 0.32,
MACA SDK 3.8.1.3 and FlagTree 0.6.1+metax3.6. It uses asynchronous scheduling,
an 8192-token batch budget and full decode graphs. Use MTP off.

The [MetaX platform adapter](https://github.com/flagos-ai/vllm-plugin-FL/pull/693)
is available on `main`. Use the matching MetaX Torch build and Transformers
5.21.0 for Qwen4Exp. The [shared Qwen4Exp integration](https://github.com/flagos-ai/vllm-plugin-FL/pull/752)
tracks the common model namespace and FP8 loader. The MetaX implementation
under `qwen4_exp/metax` uses the BF16 checkpoint.

The [pinned operator builds](metax_tuning/requirements.txt) provide the sampling,
QSA and GDN kernels. For an environment without these builds, install the pins
before building the plugin:

```sh
python -m pip install -r examples/qwen3_8_flash_next/metax_tuning/requirements.txt
```

Track the [GDN metadata interface](https://github.com/flagos-ai/FlagGems-vllm/pull/1056)
and [per-row TopK fix](https://github.com/flagos-ai/FlagGems-vllm/pull/1024)
when updating the pins. The [index-select correction](https://github.com/flagos-ai/FlagGems/pull/8299)
has merged into FlagGems. The release runtime includes an optional kernel
for clearing invalid expert routes. When it is absent, the plugin uses its
MetaX implementation before reducing expert outputs.

In the matching runtime, install this checkout to build its mapped-host
memory extension, then launch from the repository root:

```sh
VLLM_VENDOR=metax python -m pip install --no-build-isolation --no-deps .
export MODEL_PATH=/models/Qwen3.8-Flash-Next
export QWEN38_CACHE_ROOT=/cache/qwen38-vllm032-sdk3813
sh examples/qwen3_8_flash_next/serve_metax.sh --host 0.0.0.0 --port 8000
```

Mount the BF16 checkpoint read-only. Give each service its own writable cache.
The release runtime includes the measured FG and Triton selections under
/opt/qwen38/profile. Fresh caches on other installations compile and tune
as needed. Sampling defaults come from the checkpoint.
