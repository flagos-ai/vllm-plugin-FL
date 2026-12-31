# Copyright (c) 2026 BAAI. All rights reserved.

"""Check W4A16 checkpoint layouts against the local packed GEMM."""

import pytest
import torch

from vllm.model_executor import parameter
from vllm.model_executor.kernels import linear as linear_kernels
from vllm.model_executor.kernels.linear import MPLinearLayerConfig
from vllm.platforms import PlatformEnum
from vllm.scalar_type import scalar_types

from vllm_fl.quantization.wna16 import FLWNA16LinearKernel


@pytest.fixture(autouse=True)
def single_rank(monkeypatch):
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)


def _config(explicit, n=64, group_size=32, dtype=torch.float16):
    return MPLinearLayerConfig(
        full_weight_shape=(128, n),
        partition_weight_shape=(128, n),
        weight_type=scalar_types.uint4 if explicit else scalar_types.uint4b8,
        act_type=dtype,
        group_size=group_size,
        zero_points=explicit,
        has_g_idx=False,
    )


def _pack(values):
    shifts = torch.arange(8) * 4
    return (values.reshape(*values.shape[:-1], -1, 8) << shifts).sum(-1).int()


def _layer(config, output_dim):
    k, n = config.partition_weight_shape
    groups = 1 if config.group_size == -1 else k // config.group_size
    gen = torch.Generator().manual_seed(42)
    weight = torch.randint(16, (n, k), generator=gen)
    scales = torch.randint(1, 5, (groups, n), generator=gen).to(config.act_type) / 8
    zeros = torch.randint(16, (groups, n), generator=gen)
    layer = torch.nn.Module()
    layer.weight = parameter.PackedvLLMParameter(
        data=_pack(weight),
        input_dim=1,
        output_dim=0,
        packed_dim=1,
        packed_factor=8,
        weight_loader=None,
    )
    layer.scales = parameter.GroupQuantScaleParameter(
        data=scales.t().contiguous() if output_dim == 0 else scales.clone(),
        input_dim=1 - output_dim,
        output_dim=output_dim,
        weight_loader=None,
    )
    packed = _pack(zeros)
    args = dict(
        data=packed.t().contiguous() if output_dim == 0 else packed.clone(),
        output_dim=output_dim,
        packed_dim=output_dim,
        packed_factor=8,
        weight_loader=None,
    )
    if groups == 1:
        layer.qzeros = parameter.PackedColumnParameter(**args)
    else:
        layer.qzeros = parameter.PackedvLLMParameter(input_dim=1 - output_dim, **args)
    kernel = FLWNA16LinearKernel(config, "weight", "scales", "qzeros")
    return kernel, layer, weight, scales, zeros


@pytest.mark.parametrize(
    "oot,prefer,flaggems,blacklist,expect_fl",
    [
        ("1", "1", "1", "", True),
        ("0", "1", "1", "", False),
        ("1", "0", "1", "", False),
        ("1", "1", "0", "", False),
        ("1", "1", "1", "wna16_linear", False),
    ],
)
def test_wna16_linear_selection_respects_policy(
    monkeypatch, oot, prefer, flaggems, blacklist, expect_fl
):
    class FallbackKernel(FLWNA16LinearKernel):
        @classmethod
        def can_implement(cls, config):
            return True, None

    monkeypatch.setenv("VLLM_FL_OOT_ENABLED", oot)
    monkeypatch.setenv("USE_FLAGGEMS", flaggems)
    monkeypatch.setenv("VLLM_FL_FLAGOS_BLACKLIST", blacklist)
    monkeypatch.setenv("VLLM_FL_PREFER_ENABLED", prefer)
    monkeypatch.delenv("VLLM_FL_PREFER", raising=False)
    monkeypatch.delenv("VLLM_FL_FLAGOS_WHITELIST", raising=False)
    monkeypatch.delenv("VLLM_FL_FLAGOS_BLACKLIST_APPEND", raising=False)
    monkeypatch.setattr("vllm_fl.dispatch.config.get_flagos_blacklist", lambda: [])
    monkeypatch.setattr(linear_kernels.current_platform, "_enum", PlatformEnum.OOT)
    monkeypatch.setitem(
        linear_kernels._POSSIBLE_KERNELS,
        PlatformEnum.OOT,
        [FLWNA16LinearKernel, FallbackKernel],
    )

    selected = linear_kernels.choose_mp_linear_kernel(
        _config(False), compute_capability=80
    )
    assert selected is (FLWNA16LinearKernel if expect_fl else FallbackKernel)


@pytest.mark.parametrize("explicit", [True, False])
def test_wna16_zero_point_selection(explicit):
    config = _config(explicit)
    assert FLWNA16LinearKernel.can_implement(config)[0]
    config.zero_points = not explicit
    assert not FLWNA16LinearKernel.can_implement(config)[0]


@pytest.mark.parametrize("output_dim", [0, 1])
@pytest.mark.parametrize("n,group_size", [(64, 32), (32, 32), (64, -1)])
def test_packed_zero_point_layout(output_dim, n, group_size):
    # N=32 makes both axes length four, so shape alone cannot detect a transpose.
    kernel, layer, _, scales, zeros = _layer(_config(True, n, group_size), output_dim)
    kernel.process_weights_after_loading(layer)
    assert layer.qzeros.is_contiguous()
    torch.testing.assert_close(layer.qzeros, _pack(zeros))
    torch.testing.assert_close(layer.scales, scales)


@pytest.mark.parametrize(
    "problem", ["missing", "metadata", "axis", "factor", "shape", "dtype"]
)
def test_invalid_zero_points(problem):
    kernel, layer, *_ = _layer(_config(True), 1)
    if problem == "missing":
        layer.qzeros = None
    elif problem == "metadata":
        layer.qzeros = torch.nn.Parameter(layer.qzeros.data, requires_grad=False)
    elif problem == "axis":
        layer.qzeros._packed_dim = 0
    elif problem == "factor":
        layer.qzeros._packed_factor = 4
    elif problem == "shape":
        layer.qzeros.data = layer.qzeros.data[:2]
    else:
        layer.qzeros.data = layer.qzeros.data.short()
    with pytest.raises(ValueError, match="zero points"):
        kernel.process_weights_after_loading(layer)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "explicit,output_dim", [(True, 0), (True, 1), (False, 1), (False, 0)]
)
def test_wna16_local_gemm(dtype, explicit, output_dim):
    config = _config(explicit, dtype=dtype)
    kernel, layer, weight, scales, zeros = _layer(config, output_dim)
    if not explicit and output_dim == 0:
        del layer.qzeros
    kernel.process_weights_after_loading(layer)
    if not explicit:
        assert layer.qzeros is None
    layer.cuda()
    inputs = torch.randint(-2, 3, (5, 128), generator=torch.Generator().manual_seed(13))
    offsets = zeros.repeat_interleave(32, dim=0) if explicit else 8
    dense = (weight.t() - offsets) * scales.float().repeat_interleave(32, dim=0)
    expected = inputs.float() @ dense
    actual = kernel.apply_weights(layer, inputs.to(device="cuda", dtype=dtype))
    torch.testing.assert_close(actual.cpu(), expected.to(dtype), rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
@pytest.mark.parametrize("bits,ordered", [(4, True), (8, True), (8, False)])
@pytest.mark.parametrize("tp", [1, 2])
def test_gptq_grouped_linear(monkeypatch, bits, ordered, tp):
    from types import SimpleNamespace

    from vllm_fl.quantization.wna16 import linear, packed

    quant = object.__new__(packed.AutoGPTQConfig)
    quant.is_sym = True
    quant.group_size = 128
    quant.weight_bits = bits
    quant.full_config = {"checkpoint_format": "gptq"}
    monkeypatch.setattr(
        packed,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(quant_config=quant),
    )
    gen = torch.Generator().manual_seed(23)
    k, n = 256, 64
    config = _config(False, n=n, group_size=128)
    config.partition_weight_shape = (k, n)
    config.full_weight_shape = (k * tp, n)
    config.has_g_idx = ordered
    groups = torch.arange(k * tp, dtype=torch.int32) // 128
    if ordered:
        groups = groups[torch.randperm(k * tp, generator=gen)]
    groups = groups[-k:]
    count = (k * tp if ordered else k) // 128
    codes = torch.randint(1 << bits, (n, k), generator=gen)
    scales = torch.randint(1, 5, (count, n), generator=gen).half() / 8
    layer = torch.nn.Module()
    if bits == 4:
        packed = _pack(codes)
        cls = linear.FLGPTQW4A16ActOrderLinearKernel
    else:
        config.weight_type = scalar_types.uint8b128
        packed = codes.to(torch.uint8).view(torch.int32)
        cls = linear.FLGPTQW8A16LinearKernel
    assert cls.can_implement(config)[0]
    kernel = cls(config, "weight", "scales", "qzeros", "g_idx")
    layer.weight = parameter.PackedvLLMParameter(
        data=packed.t().contiguous(),
        input_dim=0,
        output_dim=1,
        packed_dim=0,
        packed_factor=32 // bits,
        weight_loader=None,
    )
    layer.scales = parameter.GroupQuantScaleParameter(
        data=scales.clone(),
        input_dim=0,
        output_dim=1,
        weight_loader=None,
    )
    layer.register_buffer("g_idx", groups)
    layer.register_buffer(
        "qzeros",
        torch.full(
            (count, n * bits // 32),
            0x77777777 if bits == 4 else 0x7F7F7F7F,
            dtype=torch.int32,
        ),
    )
    kernel.process_weights_after_loading(layer)
    layer.cuda()
    x = torch.randint(-2, 3, (5, k), generator=gen)
    dense = (codes.t() - (1 << (bits - 1))) * scales[
        groups if ordered else groups - groups[0]
    ].float()
    actual = kernel.apply_weights(layer, x.half().cuda())
    torch.testing.assert_close(actual.cpu(), (x.float() @ dense).half(), rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
@pytest.mark.parametrize("bits", [4, 8])
def test_awq_output_packed_linear(bits):
    from types import SimpleNamespace

    from vllm_fl.quantization.wna16.linear import (
        FLAWQW4A16LinearMethod,
        FLAWQW8A16LinearMethod,
    )

    def pack(values):
        if bits == 8:
            return values.to(torch.uint8).view(torch.int32)
        reordered = values.view(-1, 8)[:, [0, 2, 4, 6, 1, 3, 5, 7]]
        return _pack(reordered.view_as(values))

    gen = torch.Generator().manual_seed(31)
    codes = torch.randint(1 << bits, (256, 64), generator=gen)
    zeros = torch.randint(1 << bits, (2, 64), generator=gen)
    scales = torch.randint(1, 5, (2, 64), generator=gen).half() / 8
    layer = torch.nn.Module()
    layer.qweight = pack(codes)
    layer.qzeros = pack(zeros)
    layer.scales = scales
    cls = FLAWQW4A16LinearMethod if bits == 4 else FLAWQW8A16LinearMethod
    method = object.__new__(cls)
    method.quant_config = SimpleNamespace(group_size=128)
    method.process_weights_after_loading(layer)
    layer.cuda()
    x = torch.randint(-2, 3, (5, 256), generator=gen)
    dense = (
        codes - zeros.repeat_interleave(128, dim=0)
    ) * scales.float().repeat_interleave(128, dim=0)
    actual = method.apply(layer, x.half().cuda())
    torch.testing.assert_close(actual.cpu(), (x.float() @ dense).half(), rtol=0, atol=0)
