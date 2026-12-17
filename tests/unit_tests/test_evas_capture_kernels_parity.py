# Copyright (c) 2026 BAAI. All rights reserved.
"""Parity pins for the capture-path Triton kernels added with the borrow batch.

Each kernel exists only because the torch expression it replaces cannot run
inside ``LPUGraph`` capture on LPU (host sync / ``api prohibited in capture``),
so eager e2e runs never exercise the ``M == 1`` capture half in isolation.
These tests pin kernel output against the reference implementation:

* ``_vocab_mask_kernel``       vs upstream ``get_masked_input_and_mask``
* ``_sigmoid_gate_mul_kernel`` vs ``F.sigmoid(gate) * x``
* ``_split_qkv_gate_kernel``   vs upstream ``split`` + ``view`` + ``chunk``
* ``_gemma_rms_norm_kernel``   vs upstream ``ir.ops.rms_norm`` /
  ``fused_add_rms_norm`` (what ``GemmaRMSNorm.forward_native`` calls)
* ``_rmsnorm_gated_kernel``    vs ``RMSNormGated.forward_static``

``_gdn_gating_kernel`` (``gdn_fused_update``) is exempt from this file: it is
already covered by model-level bitwise evidence (27B/35B watch tokens and the
eight-run A/B token identity in ``deploy_logs/t20261213-01/result.md``).

Every comparison happens on the host: ``torch.equal`` on live LPU tensors is
racy (observed: ``b[2] = 99`` then ``torch.equal(ones, b)`` returned ``True``
because the device write had not landed), so ``.cpu()`` is mandatory before
any equality claim.
"""

import pytest
import torch

from vllm_fl.dispatch.backends.vendor.evas.patches.qwen2_moe_gate import (
    _lpu_sigmoid_gate_mul,
)
from vllm_fl.dispatch.backends.vendor.evas.patches.qwen3_next_qkv_gate import (
    _lpu_split_qkv_gate,
)
from vllm_fl.dispatch.backends.vendor.evas.patches.vocab_embedding import (
    _triton_get_masked_input_and_mask,
)

# Vocab region parameters: org [100, 200) padded by 7, added [1000, 1100).
ORG_START, ORG_END = 100, 200
NUM_PAD = 7
ADDED_START, ADDED_END = 1000, 1100

# Every boundary plus out-of-region values, so the mask and the local-id
# arithmetic are both pinned at the edges.
_VOCAB_VALUES = [
    -1,  # below zero
    0,
    50,  # outside, below org
    ORG_START - 1,
    ORG_START,  # first org id
    ORG_END - 1,  # last org id
    ORG_END,  # first id above org
    250,
    ADDED_START - 1,
    ADDED_START,  # first added id
    ADDED_END - 1,  # last added id
    ADDED_END,  # first id above added
    5000,  # far outside
    150,  # mid org
    1050,  # mid added
]


def _require_lpu():
    from tests.utils.device_utils import get_backend, is_accelerator_available

    if get_backend() != "evas" or not is_accelerator_available():
        pytest.skip("requires an LPU device")


def _vocab_input(values: list[int], dtype: torch.dtype, layout: str) -> torch.Tensor:
    base = torch.tensor(values, dtype=dtype)
    if layout == "contig":
        return base
    if layout == "strided":
        wide = torch.zeros(len(values) * 2, dtype=dtype)
        wide[::2] = base
        return wide[::2]  # stride 2, storage offset 0
    if layout == "offset":
        wide = torch.zeros(len(values) * 2 + 1, dtype=dtype)
        wide[1::2] = base
        return wide[1::2]  # stride 2, storage offset 1
    raise AssertionError(layout)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("layout", ["contig", "strided", "offset"])
def test_vocab_mask_kernel_matches_upstream(dtype, layout):
    _require_lpu()
    from tests.utils.device_utils import get_device
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        get_masked_input_and_mask,
    )

    device = get_device()
    cpu_in = _vocab_input(_VOCAB_VALUES, dtype, layout)
    ref_out, ref_mask = get_masked_input_and_mask(
        cpu_in.clone(),
        ORG_START,
        ORG_END,
        NUM_PAD,
        ADDED_START,
        ADDED_END,
    )
    got_out, got_mask = _triton_get_masked_input_and_mask(
        cpu_in.to(device),
        ORG_START,
        ORG_END,
        NUM_PAD,
        ADDED_START,
        ADDED_END,
    )
    assert got_out.dtype == cpu_in.dtype
    assert got_out.shape == cpu_in.shape
    assert torch.equal(got_out.cpu(), ref_out)
    assert torch.equal(got_mask.cpu(), ref_mask)


@pytest.mark.gpu
def test_vocab_mask_kernel_single_element():
    """The capture-side M == 1 shape must match upstream too."""
    _require_lpu()
    from tests.utils.device_utils import get_device
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        get_masked_input_and_mask,
    )

    device = get_device()
    for value in (ORG_START, ADDED_END - 1, 4242):
        cpu_in = torch.tensor([value], dtype=torch.int64)
        ref_out, ref_mask = get_masked_input_and_mask(
            cpu_in.clone(),
            ORG_START,
            ORG_END,
            NUM_PAD,
            ADDED_START,
            ADDED_END,
        )
        got_out, got_mask = _triton_get_masked_input_and_mask(
            cpu_in.to(device),
            ORG_START,
            ORG_END,
            NUM_PAD,
            ADDED_START,
            ADDED_END,
        )
        assert torch.equal(got_out.cpu(), ref_out)
        assert torch.equal(got_mask.cpu(), ref_mask)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("m,d", [(1, 64), (5, 64), (1, 100), (4, 1)])
def test_sigmoid_gate_mul_matches_torch(dtype, m, d):
    _require_lpu()
    from tests.utils.device_utils import get_device

    device = get_device()
    torch.manual_seed(0)
    gate = torch.randn((m, 1), dtype=dtype, device=device)
    x = torch.randn((m, d), dtype=dtype, device=device)
    got = _lpu_sigmoid_gate_mul(gate, x).cpu()
    ref = torch.nn.functional.sigmoid(gate.cpu()) * x.cpu()
    assert got.shape == ref.shape
    assert got.dtype == ref.dtype
    # The kernel rounds sigmoid into the x dtype before multiplying, which is
    # the same two-step rounding torch performs (sigmoid -> dtype, then the
    # product -> dtype). bf16 (the production dtype) is bitwise; fp32 can differ
    # by one ulp on some shapes because the exp implementations differ, so fp32
    # pins to ulp-level tolerance instead.
    if dtype == torch.bfloat16:
        assert torch.equal(got, ref)
    else:
        assert torch.allclose(got, ref, rtol=1e-6, atol=1e-8), (
            f"max_abs={(got - ref).abs().max().item()}"
        )


@pytest.mark.gpu
@pytest.mark.parametrize("m", [1, 4])
@pytest.mark.parametrize("num_heads,num_kv_heads,head_dim", [(8, 2, 64), (4, 4, 72)])
def test_split_qkv_gate_matches_upstream_chunk(m, num_heads, num_kv_heads, head_dim):
    _require_lpu()
    from tests.utils.device_utils import get_device

    device = get_device()
    torch.manual_seed(0)
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    qkv = torch.randn(
        (m, 2 * q_size + 2 * kv_size),
        dtype=torch.bfloat16,
        device=device,
    )
    got_q, got_gate, got_k, got_v = _lpu_split_qkv_gate(
        qkv, num_heads, num_kv_heads, head_dim
    )

    # Upstream eager path (qwen3_next.Qwen3NextAttention._project_qkv_gate),
    # split + view + chunk only: norms and RoPE happen after this point.
    ref_q_gate, ref_k, ref_v = qkv.split([2 * q_size, kv_size, kv_size], dim=-1)
    orig_shape = ref_q_gate.shape[:-1]
    ref_q_gate = ref_q_gate.view(*orig_shape, num_heads, -1)
    ref_q, ref_gate = torch.chunk(ref_q_gate, 2, dim=-1)
    ref_q = ref_q.reshape(*orig_shape, -1)
    ref_gate = ref_gate.reshape(*orig_shape, -1)

    for got, ref, name in (
        (got_q, ref_q, "q"),
        (got_gate, ref_gate, "gate"),
        (got_k, ref_k, "k"),
        (got_v, ref_v, "v"),
    ):
        got, ref = got.cpu(), ref.cpu()
        assert got.shape == ref.shape, name
        assert torch.equal(got, ref), name


@pytest.mark.gpu
@pytest.mark.parametrize(
    "shape",
    [(1, 64), (5, 64), (1, 100), (3, 2048), (2, 4, 64)],
    ids=["m1-d64", "m5-d64", "m1-d100", "m3-d2048-twopass", "3d-m2h4"],
)
@pytest.mark.parametrize("residual", [False, True])
def test_gemma_rms_norm_kernel_matches_upstream(shape, residual):
    """Pin ``_gemma_rms_norm_kernel`` against ``GemmaRMSNorm.forward_native``.

    The upstream forward is literally ``ir.ops.rms_norm(x, weight + 1, eps)``
    (``vllm.ir`` native), so the reference calls that directly — no CustomOp
    instantiation, no dependence on whether the patch is installed. D=2048
    forces the two-pass kernel path (``SINGLE_PASS`` is only true for
    D <= 1024).
    """
    _require_lpu()
    from vllm import ir

    from vllm_fl.dispatch.backends.vendor.evas.patches.rms_norm_operands import (
        _lpu_gemma_rms_norm,
    )

    dev = torch.zeros(1, device="lpu").device
    torch.manual_seed(0)
    d = shape[-1]
    eps = 1e-6
    x_cpu = torch.randn(*shape, dtype=torch.bfloat16)
    weight_cpu = torch.randn(d)  # fp32, as GemmaRMSNorm initializes it

    if residual:
        r_cpu = torch.randn(*shape, dtype=torch.bfloat16)
        ref_out, ref_res = ir.ops.fused_add_rms_norm(
            x_cpu, r_cpu, weight_cpu + 1.0, eps
        )
    else:
        r_cpu = None
        ref_out = ir.ops.rms_norm(x_cpu, weight_cpu + 1.0, eps)
        ref_res = None

    got = _lpu_gemma_rms_norm(
        x_cpu.to(dev),
        weight_cpu.to(dev),
        eps,
        r_cpu.to(dev) if residual else None,
    )
    if residual:
        got_out, got_res = got
    else:
        got_out, got_res = got, None

    assert got_out.shape == ref_out.shape
    # bf16 output with fp32 accumulation on both sides: summation order can
    # flip the last bf16 rounding, so pin to norm-scale tolerance rather than
    # bitwise.
    assert torch.allclose(
        got_out.cpu().float(), ref_out.float(), rtol=1e-2, atol=1e-3
    ), f"max_abs={(got_out.cpu().float() - ref_out.float()).abs().max().item()}"
    if residual:
        assert got_res is not None and ref_res is not None
        # x + residual is a single fp32 add rounded once on both sides.
        assert torch.allclose(
            got_res.cpu().float(), ref_res.float(), rtol=1e-2, atol=1e-3
        ), f"res max_abs={(got_res.cpu().float() - ref_res.float()).abs().max().item()}"


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(1, 64), (5, 64)], ids=["m1", "m5"])
@pytest.mark.parametrize("group_size", [None, 16], ids=["nogroup", "gs16"])
@pytest.mark.parametrize(
    "norm_before_gate", [False, True], ids=["gatefirst", "normfirst"]
)
@pytest.mark.parametrize("activation", ["silu", "swish", "sigmoid"])
def test_rmsnorm_gated_kernel_matches_forward_static(
    shape, group_size, norm_before_gate, activation
):
    """Pin ``_rmsnorm_gated_kernel`` against ``RMSNormGated.forward_static``.

    ``forward_static`` is a pure-torch static method (never patched), so it is
    the exact upstream reference. ``swish`` shares the silu path in both
    implementations; ``sigmoid`` selects the ``USE_SIGMOID`` kernel branch.
    """
    _require_lpu()
    from vllm.model_executor.layers.layernorm import RMSNormGated

    from vllm_fl.dispatch.backends.vendor.evas.patches.rms_norm_operands import (
        _lpu_rmsnorm_gated,
    )

    dev = torch.zeros(1, device="lpu").device
    torch.manual_seed(0)
    d = shape[-1]
    eps = 1e-5
    x_cpu = torch.randn(*shape, dtype=torch.bfloat16)
    z_cpu = torch.randn(*shape, dtype=torch.bfloat16)
    weight_cpu = torch.randn(d)  # fp32

    ref = RMSNormGated.forward_static(
        x_cpu,
        z_cpu,
        weight_cpu,
        eps,
        torch.bfloat16,
        group_size=group_size,
        norm_before_gate=norm_before_gate,
        activation=activation,
    )
    got = _lpu_rmsnorm_gated(
        x_cpu.to(dev),
        z_cpu.to(dev),
        weight_cpu.to(dev),
        eps,
        group_size,
        norm_before_gate,
        activation,
    )
    assert got is not None
    assert got.shape == ref.shape
    assert torch.allclose(got.cpu().float(), ref.float(), rtol=1e-2, atol=1e-3), (
        f"max_abs={(got.cpu().float() - ref.float()).abs().max().item()}"
    )


@pytest.mark.gpu
def test_rmsnorm_gated_kernel_without_gate_matches_reference():
    """z=None selects HAS_Z=false: plain grouped RMS norm on both sides."""
    _require_lpu()
    from vllm.model_executor.layers.layernorm import RMSNormGated

    from vllm_fl.dispatch.backends.vendor.evas.patches.rms_norm_operands import (
        _lpu_rmsnorm_gated,
    )

    dev = torch.zeros(1, device="lpu").device
    torch.manual_seed(0)
    x_cpu = torch.randn(5, 64, dtype=torch.bfloat16)
    weight_cpu = torch.randn(64)
    eps = 1e-5
    ref = RMSNormGated.forward_static(
        x_cpu,
        None,
        weight_cpu,
        eps,
        torch.bfloat16,
        group_size=None,
        norm_before_gate=False,
        activation="silu",
    )
    got = _lpu_rmsnorm_gated(
        x_cpu.to(dev), None, weight_cpu.to(dev), eps, None, False, "silu"
    )
    assert got is not None
    assert torch.allclose(got.cpu().float(), ref.float(), rtol=1e-2, atol=1e-3), (
        f"max_abs={(got.cpu().float() - ref.float()).abs().max().item()}"
    )
