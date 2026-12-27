# FlagGems-vllm operators

Compatible, explicit FlagGems operator imports use FlagGems-vllm directly.
No environment variable or opt-in is required. `flag_gems.enable()` continues
to own ATen registration. NVIDIA uses vLLM 0.36.0 with the upstream GPU
runner and native CUDA extensions. See the [NVIDIA guide](usage/nvidia.md)
for the pinned Harbor image, dependency revisions and setup instructions.

## Install in the NVIDIA CI image

With this checkout mounted at `/workspace`, run the following in the image.

```bash
cd /workspace
bash .github/scripts/nvidia/setup.sh
```

The image includes FlagGems-vllm `0.3.0.dev1` from [ced601d](https://github.com/flagos-ai/FlagGems-vllm/commit/ced601d4cd0f037aacb7019293571924070fc220) (2026-12-26 UTC).
CI installs the local plugin and checks the native CUDA extension.
Differences from the tested package versions produce warnings.

## Confirm activation

The worker logs the following once per process after successfully importing
the package during FlagGems backend registration:

```text
FlagGems-vllm integration activated: package=...
```

This confirms provider activation. Per-operator dispatch policy can still
select a vendor or reference implementation. Package installation or an
export lookup alone does not prove that a model executed a particular kernel.

## Migration scope

Compatible activation, attention/cache, MLA, RoPE, MoE and fused-experts calls
use existing FlagGems-vllm exports with the existing arguments. This migration
adds no state-layout converters or composite fallback operators.

Dynamic per-token INT8 quantization retains its baseline dispatch chain:
FlagGems-vllm `scaled_int8_quant`, then the in-tree Triton implementation,
then the PyTorch reference if dispatch falls back after an error. The local
Triton kernel and the existing FlagGems-vllm entry are unchanged; neither is
part of this interface migration.

The migration changes the provider of existing explicit operator calls. It does
not enable OOT activations, change `compilation_config.custom_ops`, or add
custom compilation boundaries. Upstream vLLM and the existing dispatch policy
continue to decide which operator entry points execute. Native activation
formulas in graph mode are not forced through FlagGems-vllm.

See [interfaces retained from FlagGems](flaggems-vllm-unsupported-ops.md) for
missing or incompatible APIs. Device detection, runtime helpers, and the
validated Ascend vendor paths retain their existing implementations.

## CI and local verification

Use the NVIDIA CI image with its default provider settings.

```bash
python3 tests/run.py --platform nvidia --scope unit
python3 tests/run.py --platform nvidia --scope functional
```

For real models, run the [adaptation gate](../tools/adaptation-gate-cases/README.md)
in eager and graph modes. NVIDIA validation does not establish correctness on
another vendor's runtime.
