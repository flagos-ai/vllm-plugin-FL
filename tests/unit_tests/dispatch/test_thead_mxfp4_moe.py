# Copyright (c) 2026 BAAI. All rights reserved.

"""T-Head MXFP4 MoE patch: dequantization math, activation kernels and oracle.

These tests cover the pure-PyTorch pieces the T-Head MXFP4 EMULATION path adds
(packed E2M1/E8M0 dequantization, activation quantize/dequantize emulation, the
GPT-OSS SwiGLU kernels) and the backend-selection wrapper, without requiring
PPU hardware.
"""

import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def mxfp4_patch():
    source = (
        Path(__file__).resolve().parents[3]
        / "vllm_fl/dispatch/backends/vendor/thead/patches/mxfp4_moe.py"
    )
    spec = importlib.util.spec_from_file_location("thead_mxfp4_moe", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dequant_mxfp4_decodes_nibbles_and_e8m0_scales(mxfp4_patch):
    # Byte 0x21: low nibble 1 -> 0.5, high nibble 2 -> 1.0
    # Byte 0x8F: low nibble 15 -> -6.0, high nibble 8 -> -0.0
    x = torch.full((1, 16), 0x21, dtype=torch.uint8)
    x[0, 0] = 0x8F
    scale = torch.tensor([[127]], dtype=torch.uint8)  # 2^0 = 1.0
    scale[0, 0] = 128  # 2^1 = 2.0

    out = mxfp4_patch._dequant_mxfp4(x, scale, torch.float32)

    assert out.shape == (1, 32)
    assert out[0, 0].item() == -12.0
    assert out[0, 1].item() == 0.0
    # Remaining 30 elements come from x byte 0x21 scaled by 2.0.
    assert out[0, 2].item() == 1.0
    assert out[0, 3].item() == 2.0
    assert torch.all(out[0, 2::2] == 1.0)
    assert torch.all(out[0, 3::2] == 2.0)


def test_dequant_mxfp4_rejects_bad_shapes(mxfp4_patch):
    x = torch.zeros((2, 8), dtype=torch.uint8)
    scale = torch.zeros((2, 1), dtype=torch.uint8)  # 8 != 1 * 16
    with pytest.raises(ValueError):
        mxfp4_patch._dequant_mxfp4(x, scale, torch.bfloat16)


def test_quant_dequant_mxfp4_stays_on_e2m1_grid(mxfp4_patch):
    torch.manual_seed(0)
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    out = mxfp4_patch._quant_dequant_mxfp4(x)

    assert out.shape == x.shape and out.dtype == x.dtype
    # Every value must be one of the E2M1 codes times its block's power-of-two
    # scale, so the relative error of each element is bounded by rounding to
    # the nearest grid point.
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
    xf = x.float()
    of = out.float()
    for row in range(x.shape[0]):
        for block in range(0, x.shape[1], 32):
            src = xf[row, block : block + 32]
            dst = of[row, block : block + 32]
            amax = src.abs().max().clamp_min(2.0**-126)
            base_exp = torch.floor(torch.log2(amax))
            bump = (amax >= 1.75 * torch.exp2(base_exp)).to(torch.float32)
            scale = torch.exp2((base_exp + bump - 2.0).clamp(-126.0, 127.0))
            ratio = (dst / scale).abs().reshape(-1, 1)
            # Each dequantized magnitude matches one allowed E2M1 code.
            dist = (ratio - grid[None, :]).abs().min(1).values
            assert torch.all(dist < 1e-5)
            # And it is the nearest code to the input value.
            ref_ratio = (src.clamp(-6 * scale, 6 * scale) / scale).clamp(-6, 6)
            dist_ref = (ref_ratio.abs()[:, None] - grid[None, :]).abs()
            got = (ratio - grid[None, :]).abs().argmin(1)
            got_dist = (ref_ratio.abs() - grid[got]).abs()
            assert torch.all(got_dist <= dist_ref.min(1).values + 1e-6)


def test_swiglu_impls_match_reference_formulas(mxfp4_patch):
    torch.manual_seed(1)
    x = torch.randn(3, 16, dtype=torch.float32)

    out = torch.empty(3, 8)
    mxfp4_patch._swigluoai_and_mul_impl(out, x, alpha=1.702, limit=7.0)
    gate, up = x[..., ::2], x[..., 1::2]
    expected = (
        (up.clamp(-7.0, 7.0) + 1.0)
        * gate.clamp(max=7.0)
        * torch.sigmoid(1.702 * gate.clamp(max=7.0))
    )
    assert torch.allclose(out, expected, atol=1e-6)

    out2 = torch.empty(3, 8)
    mxfp4_patch._silu_and_mul_with_clamp_impl(out2, x, 7.0, 1.702, 1.0)
    g2, u2 = x[..., :8], x[..., 8:]
    expected2 = (
        g2.clamp(max=7.0)
        * torch.sigmoid(1.702 * g2.clamp(max=7.0))
        * (u2.clamp(-7.0, 7.0) + 1.0)
    )
    assert torch.allclose(out2, expected2, atol=1e-6)


class _FakeBackend:
    EMULATION = "EMULATION"
    TRITON = "TRITON"


class _FakeActivationFormat:
    Standard = "standard"
    BatchedExperts = "batched"


def _fake_mxfp4_modules(experts_cls, supported=True, reason=None):
    oracle = ModuleType("vllm.model_executor.layers.fused_moe.oracle.mxfp4")
    oracle.mk = SimpleNamespace(FusedMoEActivationFormat=_FakeActivationFormat)
    oracle.Mxfp4MoeBackend = _FakeBackend
    oracle.kMxfp4Static = "kMxfp4Static"
    oracle.logger = SimpleNamespace(info_once=lambda *a, **k: None)
    oracle.calls = []

    def original(config, activation_key=None):
        oracle.calls.append((config, activation_key))
        return ("upstream", "upstream-cls")

    oracle.select_mxfp4_moe_backend = original
    quant = ModuleType("vllm.model_executor.layers.quantization.mxfp4")
    quant.select_mxfp4_moe_backend = original
    experts_cls.is_supported_config = staticmethod(
        lambda cls, config, weight_key, activation_key, activation_format: (
            supported,
            reason,
        )
    )
    return oracle, quant, original


def test_selection_picks_emulation_for_auto_and_explicit(mxfp4_patch):
    class Experts:
        pass

    oracle, quant, original = _fake_mxfp4_modules(Experts)
    config = SimpleNamespace(
        moe_backend="auto",
        moe_parallel_config=SimpleNamespace(use_batched_activation_format=False),
    )

    mxfp4_patch._patch_backend_selection(oracle, quant, Experts)
    wrapper = oracle.select_mxfp4_moe_backend
    assert quant.select_mxfp4_moe_backend is wrapper
    assert wrapper(config, None) == ("EMULATION", Experts)
    assert wrapper(config, "activation-key") == ("EMULATION", Experts)
    assert oracle.calls == []

    explicit = SimpleNamespace(
        moe_backend="emulation",
        moe_parallel_config=SimpleNamespace(use_batched_activation_format=False),
    )
    assert wrapper(explicit, None) == ("EMULATION", Experts)

    other = SimpleNamespace(
        moe_backend="triton",
        moe_parallel_config=SimpleNamespace(use_batched_activation_format=False),
    )
    assert wrapper(other, None) == ("upstream", "upstream-cls")
    assert oracle.calls and oracle.calls[0][0] is other


def test_selection_raises_clear_error_when_config_unsupported(mxfp4_patch):
    class Experts:
        pass

    oracle, quant, _ = _fake_mxfp4_modules(Experts, supported=False, reason="bad")
    config = SimpleNamespace(
        moe_backend="auto",
        moe_parallel_config=SimpleNamespace(use_batched_activation_format=False),
    )
    mxfp4_patch._patch_backend_selection(oracle, quant, Experts)
    with pytest.raises(ValueError, match="bad"):
        oracle.select_mxfp4_moe_backend(config, None)
