# Qwen3.8 Flash Next on MetaX C550

This profile serves the BF16 text model with eight C550 GPUs, vLLM 0.32,
MACA SDK 3.8.1.3 and FlagTree 0.6.1+metax3.6. It uses asynchronous scheduling,
an 8192-token batch budget and full decode graphs. Use MTP off.

[Qwen4Exp integration #752](https://github.com/flagos-ai/vllm-plugin-FL/pull/752) targets the same branch and owns the shared Qwen4Exp namespace and FP8 loading helper. This PR adds the MetaX implementation under qwen4_exp/metax. The tested checkpoint is BF16.

The MetaX platform adaptation is in the plugin's 0.5.0-dev branch
([#693](https://github.com/flagos-ai/vllm-plugin-FL/pull/693)).
Use the matching MetaX Torch build and Transformers 5.21.0 for Qwen4Exp.
The [operator pins](metax_tuning/requirements.txt) select the public reference builds with the Qwen sampling, QSA and GDN kernels. The validated runtime also bundles the optional route-clear kernel. The remaining upstream changes tracked by this profile are the MetaX [GDN metadata interface](https://github.com/flagos-ai/FlagGems-vllm/pull/1056), the [index-select correction](https://github.com/flagos-ai/FlagGems/pull/8299), and the per-row selection fix in
[FGV #1024](https://github.com/flagos-ai/FlagGems-vllm/pull/1024).
Upstream's public inplace MoE alignment selects the four-stage implementation
on this compiler. The optional grouped route-clear kernel in the internal
runtime accelerates the expert output reduction. A build without this API
uses the MetaX plugin's existing route-clear implementation.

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
