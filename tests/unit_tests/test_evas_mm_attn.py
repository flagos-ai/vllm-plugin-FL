# Copyright (c) 2026 BAAI. All rights reserved.
"""Unit tests for the explicit multimodal attention patch."""

import inspect
import math
import types
from importlib import import_module

import pytest
import torch
import torch.nn.functional as F

from vllm_fl.dispatch.backends.vendor.evas.patches import mm_attn as mm
from vllm_fl.dispatch.backends.vendor.evas.patches.mm_attn import (
    _auto_chunks,
    _flash_eligible,
    _install_vit_attn,
    _manual_sdpa,
)

if not hasattr(F, "scaled_dot_product_attention"):
    pytest.skip(
        "torch build lacks F.scaled_dot_product_attention",
        allow_module_level=True,
    )


def _require_lpu():
    from tests.utils.device_utils import get_backend, is_accelerator_available

    if get_backend() != "evas" or not is_accelerator_available():
        pytest.skip("requires an LPU device")


def _sdpa_supports_kwarg(name):
    """Return whether this torch build accepts an optional SDPA keyword.

    A signature match is only a veto check: some vendor builds expose the
    keyword while ignoring GQA broadcasting, so ``enable_gqa`` is confirmed
    with unequal query/key head counts.  The ``scale`` probe keeps the
    signature fast path and tiny runtime fallback for builtin builds.
    """
    try:
        params = inspect.signature(F.scaled_dot_product_attention).parameters
    except (TypeError, ValueError):
        params = None
    if params is not None and name not in params:
        return False
    if name == "enable_gqa":
        # Use the same head geometry as the comparison test (Hq=8, Hk=2):
        # Hk=1 / ratio=2 is a degenerate zone where a naive broadcast vendor
        # can accept the kwarg without implementing GQA expansion.
        q = torch.zeros(1, 8, 2, 2)
        kv = torch.zeros(1, 2, 2, 2)
        try:
            F.scaled_dot_product_attention(q, kv, kv, enable_gqa=True)
        except Exception:
            return False
        return True
    if params is not None:
        return True
    probe = torch.zeros(1, 1, 2, 2)
    try:
        if name == "scale":
            F.scaled_dot_product_attention(probe, probe, probe, scale=0.5)
        else:
            return False
        return True
    except TypeError:
        return False
    except RuntimeError as exc:
        if name in str(exc):
            return False
        return name in (F.scaled_dot_product_attention.__doc__ or "")


_SDPA_PARAMS = {name: _sdpa_supports_kwarg(name) for name in ("scale", "enable_gqa")}


def _reference(q, k, v, scale=None, enable_gqa=False):
    """Version-independent SDPA reference.

    GQA is expanded manually so this runs on torch builds that lack the
    ``enable_gqa`` keyword (the keyword is only probed by the dedicated
    direct-comparison test when the installed signature supports it).
    """
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    if enable_gqa and q.shape[1] != k.shape[1]:
        groups = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    kwargs = {"dropout_p": 0.0}
    if _SDPA_PARAMS["scale"]:
        kwargs["scale"] = scale
    elif scale is not None:
        # SDPA applies its default 1/sqrt(head_dim) scale; compensate so the
        # premultiplied query reproduces the requested scale exactly.
        q = q * (scale * math.sqrt(q.shape[-1]))
    out = F.scaled_dot_product_attention(q, k, v, **kwargs)
    return out.transpose(1, 2)


def test_manual_sdpa_matches_reference():
    torch.manual_seed(0)
    q = torch.randn(2, 6, 4, 8)
    k = torch.randn(2, 6, 4, 8)
    v = torch.randn(2, 6, 4, 8)
    got = _manual_sdpa(q, k, v)
    ref = _reference(q, k, v)
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-5)


def test_manual_sdpa_matches_reference_with_gqa_and_scale():
    torch.manual_seed(0)
    q = torch.randn(2, 6, 8, 16)
    k = torch.randn(2, 6, 2, 16)
    v = torch.randn(2, 6, 2, 16)
    got = _manual_sdpa(q, k, v, scale=0.25, enable_gqa=True)
    ref = _reference(q, k, v, scale=0.25, enable_gqa=True)
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-5)


def test_reference_scale_fallback_matches_manual_sdpa(monkeypatch):
    monkeypatch.setitem(_SDPA_PARAMS, "scale", False)
    torch.manual_seed(0)
    q = torch.randn(2, 6, 8, 16)
    k = torch.randn(2, 6, 2, 16)
    v = torch.randn(2, 6, 2, 16)
    got = _manual_sdpa(q, k, v, scale=0.25, enable_gqa=True)
    ref = _reference(q, k, v, scale=0.25, enable_gqa=True)
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-5)


def test_manual_sdpa_matches_torch_enable_gqa_when_supported():
    if not _SDPA_PARAMS["enable_gqa"]:
        pytest.skip("installed torch F.scaled_dot_product_attention lacks enable_gqa")
    torch.manual_seed(0)
    q = torch.randn(2, 6, 8, 16)
    k = torch.randn(2, 6, 2, 16)
    v = torch.randn(2, 6, 2, 16)
    got = _manual_sdpa(q, k, v, scale=0.25, enable_gqa=True)
    qh, kh, vh = (x.transpose(1, 2) for x in (q, k, v))
    kwargs = {"dropout_p": 0.0, "enable_gqa": True}
    if _SDPA_PARAMS["scale"]:
        kwargs["scale"] = 0.25
    else:
        qh = qh * 0.25
    ref = F.scaled_dot_product_attention(qh, kh, vh, **kwargs).transpose(1, 2)
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-5)


def test_auto_chunks_bound_the_score_matrix():
    # A vision pass with a 35B checkpoint next to it cannot hold a 1 GiB fp32
    # score matrix; one chunk (batch x heads x queries x keys) must stay within
    # Q and K are BHSD. A head dimension of 72 must not be mistaken for
    # the key sequence length of 8192 when budgeting the score block.
    q = torch.empty((2, 4, 8192, 72), device="meta")
    k = torch.empty((2, 4, 8192, 72), device="meta")
    head_chunk, query_chunk = _auto_chunks(q, k)
    assert 1 <= head_chunk <= 4
    assert 1 <= query_chunk <= 8192
    peak = 2 * head_chunk * query_chunk * 8192 * 4
    assert peak <= 256 << 20


def test_auto_chunks_scale_with_batch():
    # The budget covers the whole score block, so a larger batch must shrink
    # the head/query chunks instead of multiplying the allocation.
    q1 = torch.empty((1, 16, 4096, 72), device="meta")
    q4 = torch.empty((4, 16, 4096, 72), device="meta")
    h1, s1 = _auto_chunks(q1, q1)
    h4, s4 = _auto_chunks(q4, q4)
    assert h4 * s4 * 4 * 4096 * 4 <= 256 << 20
    assert h1 * s1 * 1 * 4096 * 4 <= 256 << 20
    assert h4 * s4 <= h1 * s1


def test_auto_chunks_reject_shape_over_budget():
    # A shape whose single query row of one head exceeds the budget is
    # rejected up front instead of being allocated past the ceiling.
    q = torch.empty((1, 1, 1, 72), device="meta")
    k = torch.empty((1, 1, (256 << 20) // 4 + 8, 72), device="meta")
    with pytest.raises(ValueError, match="budget"):
        _auto_chunks(q, k)


def test_manual_sdpa_matches_reference_when_chunked(monkeypatch):
    # (2, 6, 8) after transpose: batch=2, keys=8 -> 96 bytes per plane; a
    # two-plane budget forces both head and query chunking.
    monkeypatch.setattr(mm, "SCORES_BUDGET_BYTES", 96)
    torch.manual_seed(0)
    q = torch.randn(2, 6, 4, 8)
    k = torch.randn(2, 6, 4, 8)
    v = torch.randn(2, 6, 4, 8)
    got = _manual_sdpa(q, k, v)
    ref = _reference(q, k, v)
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-5)


@pytest.mark.gpu
def test_flash_sdpa_matches_manual_at_vit_scale():
    """The flash kernel covers the real vision-attention shape."""
    _require_lpu()

    if mm._load_flash_forward() is None:
        pytest.skip("EVAS flash forward unavailable")
    from tests.utils.device_utils import get_device

    device = get_device()
    torch.manual_seed(0)
    shape = (1, 1060, 16, 128)
    q = torch.randn(*shape, dtype=torch.bfloat16, device=device)
    k = torch.randn(*shape, dtype=torch.bfloat16, device=device)
    v = torch.randn(*shape, dtype=torch.bfloat16, device=device)
    out = mm._flash_sdpa(q, k, v)
    ref = mm._manual_sdpa(q, k, v)
    assert out is not None
    assert out.shape == ref.shape
    torch.testing.assert_close(
        out.float().cpu(), ref.float().cpu(), rtol=1e-2, atol=1e-2
    )


@pytest.mark.gpu
def test_flash_sdpa_accepts_noncontiguous_chunks():
    """Varlen chunks sliced from a multi-image batch are non-contiguous."""
    _require_lpu()

    if mm._load_flash_forward() is None:
        pytest.skip("EVAS flash forward unavailable")
    from tests.utils.device_utils import get_device

    device = get_device()
    torch.manual_seed(3)
    b, s, h, d = 2, 96, 8, 64
    q_full = torch.randn(b, s + 32, h, d, dtype=torch.bfloat16, device=device)
    q = q_full[:, 8 : 8 + s]
    assert not q.is_contiguous()
    k = torch.randn(b, s, h, d, dtype=torch.bfloat16, device=device)
    v = torch.randn(b, s, h, d, dtype=torch.bfloat16, device=device)
    out = mm._flash_sdpa(q, k, v)
    ref = mm._manual_sdpa(q, k, v)
    assert out is not None
    assert out.shape == ref.shape
    torch.testing.assert_close(
        out.float().cpu(), ref.float().cpu(), rtol=1e-2, atol=1e-2
    )


def test_install_replaces_apply_sdpa_and_is_idempotent():
    module = types.SimpleNamespace(apply_sdpa=lambda *a, **k: None)
    assert _install_vit_attn(module)
    installed = module.apply_sdpa
    assert getattr(installed, "_lpu_attn_patch", False)
    assert _install_vit_attn(module)
    assert module.apply_sdpa is installed

    assert not _install_vit_attn(types.SimpleNamespace())


def _fake_bshd(device="lpu", dtype=torch.bfloat16, heads=8, kv_heads=8):
    dev = types.SimpleNamespace(type=device)

    def tensor(seq, n_heads):
        return types.SimpleNamespace(
            device=dev, dtype=dtype, shape=(1, seq, n_heads, 64), dim=lambda: 4
        )

    return tensor(10, heads), tensor(10, kv_heads), tensor(10, kv_heads)


def test_flash_eligible_gate(monkeypatch):
    monkeypatch.setattr(mm, "_flash_available", lambda: True)
    q, k, v = _fake_bshd()
    assert _flash_eligible(q, k, v, False)
    assert _flash_eligible(q, k, v, True)
    # fp32 keeps the explicit path
    q32, k32, v32 = _fake_bshd(dtype=torch.float32)
    assert not _flash_eligible(q32, k32, v32, False)
    # head mismatch without enable_gqa is not a valid flash call
    q16, k4, v4 = _fake_bshd(heads=16, kv_heads=4)
    assert not _flash_eligible(q16, k4, v4, False)
    assert _flash_eligible(q16, k4, v4, True)
    # CPU never takes the flash route
    qc, kc, vc = _fake_bshd(device="cpu")
    assert not _flash_eligible(qc, kc, vc, False)
    # no EVAS flash forward -> never eligible
    monkeypatch.setattr(mm, "_flash_available", lambda: False)
    assert not _flash_eligible(q, k, v, False)


def test_apply_sdpa_prefers_flash_when_eligible(monkeypatch):
    module = types.SimpleNamespace(apply_sdpa=lambda *a, **k: None)
    assert _install_vit_attn(module)
    sentinel = torch.full((1, 4, 2, 8), 7.0)
    calls = []

    def fake_flash(q, k, v, scale=None):
        calls.append(scale)
        return sentinel

    monkeypatch.setattr(mm, "_flash_eligible", lambda q, k, v, g: True)
    monkeypatch.setattr(mm, "_flash_sdpa", fake_flash)
    q = torch.zeros(1, 4, 8, 8)
    out = module.apply_sdpa(q, q, q, scale=0.5)
    assert out is sentinel
    assert calls == [0.5]


def test_apply_sdpa_propagates_selected_kernel_failure(monkeypatch):
    # The implementation is chosen before it runs; once selected, a failure
    # surfaces instead of being retried through the explicit path, because the
    # device may already hold partial state.

    module = types.SimpleNamespace(apply_sdpa=lambda *a, **k: None)
    assert _install_vit_attn(module)

    def broken(q, k, v, scale=None):
        raise RuntimeError("launch rejected")

    monkeypatch.setattr(mm, "_flash_eligible", lambda q, k, v, g: True)
    monkeypatch.setattr(mm, "_flash_sdpa", broken)
    q = torch.randn(2, 6, 4, 8)
    with pytest.raises(RuntimeError, match="launch rejected"):
        module.apply_sdpa(q, q, q)


# --- merged from test_evas_mm_pos_embed, updated for the hybrid path ---
from vllm_fl.dispatch.backends.vendor.evas.patches import mm_pos_embed
from vllm_fl.dispatch.backends.vendor.evas.patches.mm_pos_embed import (
    _install_qwen3_vl,
)


def _make_module():
    calls = []

    def pos_embed_interpolate_native(weight, t, h, w, num_grid_per_side, m_size, dtype):
        calls.append(
            {
                "on_host": weight.device.type == "cpu",
                "grid": (t, h, w),
                "num_grid": num_grid_per_side,
                "m_size": m_size,
                "dtype": dtype,
            }
        )
        return torch.zeros(t * h * w, weight.shape[1], dtype=dtype)

    class Qwen3_VisionTransformer:
        def __init__(self):
            self.pos_embed = torch.nn.Module()
            self.pos_embed.weight = torch.nn.Parameter(torch.zeros(16, 4))
            self.num_grid_per_side = 4
            self.spatial_merge_size = 2
            self.dtype = torch.float32

        def fast_pos_embed_interpolate(self, grid_thw):
            raise AssertionError("upstream path must be replaced")

    module = types.SimpleNamespace(
        pos_embed_interpolate_native=pos_embed_interpolate_native,
        Qwen3_VisionTransformer=Qwen3_VisionTransformer,
    )
    return module, calls


def test_hybrid_keeps_grids_and_skips_upstream_native(monkeypatch):
    module, calls = _make_module()
    assert _install_qwen3_vl(module)

    seen = []

    def fake_hybrid(weight, t, h, w, num_grid_per_side, m_size, dtype):
        seen.append((t, h, w, num_grid_per_side, m_size, dtype))
        return torch.zeros(t * h * w, weight.shape[1], dtype=dtype)

    monkeypatch.setattr(mm_pos_embed, "pos_embed_interpolate_device", fake_hybrid)

    layer = module.Qwen3_VisionTransformer()
    out = layer.fast_pos_embed_interpolate([[1, 4, 4], [1, 2, 4]])

    assert out.shape == (16 + 8, 4)
    assert calls == []  # the host-only upstream fallback is no longer used
    assert [s[:3] for s in seen] == [(1, 4, 4), (1, 2, 4)]
    assert seen[0][3] == 4 and seen[0][4] == 2
    assert seen[0][5] == torch.float32


def test_hybrid_matches_upstream_native_on_cpu():
    qwen3_vl = import_module("vllm.model_executor.models.qwen3_vl")
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16):
        weight = torch.randn(16, 8, dtype=dtype)
        reference = qwen3_vl.pos_embed_interpolate_native(weight, 2, 4, 4, 4, 2, dtype)
        out = mm_pos_embed.pos_embed_interpolate_device(weight, 2, 4, 4, 4, 2, dtype)
        assert out.shape == reference.shape
        assert torch.equal(out, reference)


def test_device_index_math_is_exact_at_grid_edge():
    """Device math must match the upstream linspace bitwise at grid edges."""
    qwen3_vl = import_module("vllm.model_executor.models.qwen3_vl")
    torch.manual_seed(4)
    dtype = torch.float32
    for h, w in ((32, 32), (48, 64), (64, 64)):
        weight = torch.randn(48 * 48, 8, dtype=dtype)
        reference = qwen3_vl.pos_embed_interpolate_native(weight, 1, h, w, 48, 2, dtype)
        out = mm_pos_embed.pos_embed_interpolate_device(weight, 1, h, w, 48, 2, dtype)
        assert torch.equal(out, reference), (h, w)


def test_index_cache_reuses_per_key():
    from vllm_fl.dispatch.backends.vendor.evas.patches import mm_pos_embed as mm

    mm._INDEX_CACHE.clear()
    cpu = torch.device("cpu")
    a = mm._cached_indices_and_weights(4, 4, 4, torch.float32, cpu)
    b = mm._cached_indices_and_weights(4, 4, 4, torch.float32, cpu)
    assert a[0] is b[0] and a[1] is b[1]
    c = mm._cached_indices_and_weights(4, 4, 4, torch.bfloat16, cpu)
    assert c[0] is not a[0]
    # the cached table itself must be the upstream-exact one
    reference = mm._device_indices_and_weights(4, 4, 4, torch.float32, cpu)
    assert torch.equal(a[0], reference[0]) and torch.equal(a[1], reference[1])


@pytest.mark.gpu
def test_hybrid_matches_reference_at_image_scale():
    """Image-scale guard: a reduced dim-0 sum used to diverge here."""
    _require_lpu()
    from tests.utils.device_utils import get_device

    qwen3_vl = import_module("vllm.model_executor.models.qwen3_vl")
    torch.manual_seed(2)
    h = w = 64
    num_grid_per_side = 48
    merge = 2
    dtype = torch.bfloat16
    weight_cpu = torch.randn(num_grid_per_side * num_grid_per_side, 1152, dtype=dtype)
    reference = qwen3_vl.pos_embed_interpolate_native(
        weight_cpu, 1, h, w, num_grid_per_side, merge, dtype
    )
    weight = weight_cpu.to(get_device())
    out = mm_pos_embed.pos_embed_interpolate_device(
        weight, 1, h, w, num_grid_per_side, merge, dtype
    )
    torch.testing.assert_close(
        out.cpu().float(), reference.float(), rtol=1e-2, atol=1e-2
    )


@pytest.mark.gpu
def test_hybrid_matches_upstream_native_on_device():
    _require_lpu()
    from tests.utils.device_utils import get_device

    qwen3_vl = import_module("vllm.model_executor.models.qwen3_vl")
    torch.manual_seed(0)
    device = get_device()
    for dtype, rtol, atol in (
        (torch.float32, 1e-4, 1e-4),
        (torch.bfloat16, 1e-2, 1e-2),
    ):
        weight_cpu = torch.randn(16, 8, dtype=dtype)
        reference = qwen3_vl.pos_embed_interpolate_native(
            weight_cpu, 2, 4, 4, 4, 2, dtype
        )
        weight = weight_cpu.to(device)
        out = mm_pos_embed.pos_embed_interpolate_device(weight, 2, 4, 4, 4, 2, dtype)
        assert out.device == weight.device
        torch.testing.assert_close(out.cpu(), reference, rtol=rtol, atol=atol)


def test_install_is_idempotent_and_tolerates_layout_drift():
    module, _ = _make_module()
    assert _install_qwen3_vl(module)
    installed = module.Qwen3_VisionTransformer.fast_pos_embed_interpolate
    assert _install_qwen3_vl(module)
    assert module.Qwen3_VisionTransformer.fast_pos_embed_interpolate is installed

    drifted = types.SimpleNamespace(Qwen3_VisionTransformer=object)
    assert not _install_qwen3_vl(drifted)
