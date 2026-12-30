import pytest
import torch

from vllm_fl.dispatch.backends.reference.impl.fused_moe import (
    moe_align_block_size_torch,
)
from vllm_fl.quantization.wna16.reference import fused_moe_wna16_torch_impl


@pytest.mark.parametrize("ignore_invalid", [False, True])
def test_reference_alignment_preserves_routes_and_expert_map(ignore_invalid):
    ids = torch.tensor([[2, 0], [3, 1], [2, 1]], dtype=torch.int32)
    expert_map = torch.tensor([1, -1, 0, -1], dtype=torch.int32)
    sorted_ids, experts, padded = moe_align_block_size_torch(
        ids,
        4,
        4,
        expert_map,
        ignore_invalid_experts=ignore_invalid,
    )
    recovered = []
    for block in range(int(padded[0]) // 4):
        local = int(experts[block])
        if ignore_invalid:
            assert local >= 0
        for route in sorted_ids[block * 4 : (block + 1) * 4].tolist():
            if route < ids.numel():
                assert int(expert_map[ids.flatten()[route]]) == local
                recovered.append(route)
    expected = [
        i
        for i, expert in enumerate(ids.flatten())
        if not ignore_invalid or expert_map[expert] >= 0
    ]
    assert sorted(recovered) == expected


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("ep", [False, True])
def test_reference_w4a16_packed_routes(weighted, ep):
    torch.manual_seed(52)
    rows, experts, columns, width, topk = 3, 4, 16, 64, 2
    inputs = torch.randn(rows, width)
    packed = torch.randint(256, (experts, columns, width // 2), dtype=torch.uint8)
    scales = torch.rand(experts, columns, width // 32) * 0.1
    ids = torch.tensor([[0, 2], [3, 1], [2, 0]], dtype=torch.int32)
    weights = torch.rand(rows, topk)
    expert_map = torch.tensor([0, -1, 2, -1], dtype=torch.int32) if ep else None
    sorted_ids, expert_ids, padded = moe_align_block_size_torch(
        ids, 4, experts, expert_map
    )
    output = torch.full((rows, topk, columns), float("nan"))
    fused_moe_wna16_torch_impl(
        inputs,
        packed,
        output,
        scales,
        None,
        weights,
        sorted_ids,
        expert_ids,
        padded,
        weighted,
        topk,
        {"BLOCK_SIZE_M": 4},
        None,
        False,
        True,
        [0, 32],
    )
    expected = torch.zeros_like(output)
    for row in range(rows):
        for route in range(topk):
            expert = int(ids[row, route])
            if ep and expert_map[expert] < 0:
                continue
            raw = packed[expert]
            decoded = torch.empty(columns, width)
            decoded[:, ::2] = (raw & 15).float() - 8
            decoded[:, 1::2] = (raw >> 4).float() - 8
            decoded *= scales[expert].repeat_interleave(32, dim=-1)
            expected[row, route] = decoded @ inputs[row]
            if weighted:
                expected[row, route] *= weights[row, route]
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize(
    "oot,device,order,enabled,flagos,expected",
    [
        (True, "cuda", ["vendor:hygon"], True, False, True),
        (True, "cuda", ["reference"], False, False, True),
        (True, "cuda", None, True, True, True),
        (True, "cuda", None, True, False, False),
        (True, "cuda", None, False, True, False),
        (True, "cpu", ["reference"], True, True, False),
        (False, "cuda", ["reference"], True, True, False),
    ],
)
def test_wna16_registration_policy(
    monkeypatch, oot, device, order, enabled, flagos, expected
):
    from types import SimpleNamespace

    from vllm import platforms
    from vllm.platforms import PlatformEnum

    from vllm_fl.dispatch import SelectionPolicy, policy_context
    from vllm_fl.quantization.wna16 import (
        FLWNA16LinearKernel,
        moe,
        register_fl_wna16_linear_kernel,
    )
    from vllm_fl.quantization.wna16.linear import (
        FLGPTQW4A16ActOrderLinearKernel,
        FLGPTQW8A16LinearKernel,
    )
    from vllm_fl.quantization.wna16.moe import (
        _should_enable_wna16_moe,
        install_fl_wna16_moe_selector,
    )

    platform = SimpleNamespace(is_out_of_tree=lambda: oot, device_type=device)
    monkeypatch.setitem(vars(platforms), "current_platform", platform)
    monkeypatch.setattr(moe, "is_oot_enabled", lambda: enabled)
    monkeypatch.setattr(
        moe, "use_flaggems_op", lambda name: flagos and name == "fused_moe_wna16"
    )
    policy = SelectionPolicy.from_dict(
        per_op_order={"fused_moe_wna16": order} if order else None
    )
    with policy_context(policy):
        assert _should_enable_wna16_moe() is expected
        if not expected:
            assert not install_fl_wna16_moe_selector()

        # Dense models use Linear independently of the MoE backend policy.
        native = object()
        registry = {PlatformEnum.OOT: [native]}
        supported = oot and device == "cuda"
        for _ in range(2):
            assert register_fl_wna16_linear_kernel(registry) is supported
        assert registry[PlatformEnum.OOT] == (
            [
                FLGPTQW8A16LinearKernel,
                FLGPTQW4A16ActOrderLinearKernel,
                FLWNA16LinearKernel,
                native,
            ]
            if supported
            else [native]
        )


@pytest.mark.parametrize("has_marlin", [False, True])
def test_wna16_selector_preserves_native_fallback(monkeypatch, has_marlin):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm.model_executor.layers.fused_moe import fused_moe
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        compressed_tensors_moe,
        compressed_tensors_moe_wna16,
    )

    from vllm_fl.quantization.wna16.moe import install_fl_wna16_moe_selector

    monkeypatch.setattr(
        "vllm_fl.quantization.wna16.moe._should_enable_wna16_moe", lambda: True
    )
    check_shape = Mock(return_value=True)
    monkeypatch.setattr(
        compressed_tensors_moe, "check_moe_marlin_supports_layer", check_shape
    )
    marlin = SimpleNamespace(
        default=SimpleNamespace(has_kernel_for_dispatch_key=lambda key: has_marlin)
    )
    monkeypatch.setattr(
        torch.ops._moe_C, "moe_wna16_marlin_gemm", marlin, raising=False
    )
    scheme = compressed_tensors_moe_wna16.CompressedTensorsWNA16MoEMethod
    load_weights = Mock(spec=[])
    native_apply = Mock()
    monkeypatch.setattr(scheme, "process_weights_after_loading", load_weights)
    monkeypatch.setattr(scheme, "apply", native_apply)
    native_align = fused_moe.moe_align_block_size
    install_fl_wna16_moe_selector()
    installed = scheme.process_weights_after_loading
    install_fl_wna16_moe_selector()
    assert scheme.process_weights_after_loading is installed
    assert fused_moe.moe_align_block_size is native_align
    assert (
        compressed_tensors_moe.check_moe_marlin_supports_layer(None, 32) is has_marlin
    )
    if has_marlin:
        check_shape.assert_called_once_with(None, 32)

    method = object.__new__(scheme)
    method.num_bits = 8
    method.moe_kernel = None
    layer = SimpleNamespace()
    method.process_weights_after_loading(layer)
    load_weights.assert_called_once_with(method, layer)
    assert (
        method.apply(layer, None, None, None, None, None) is native_apply.return_value
    )


@pytest.mark.parametrize(
    "enabled, installed", [(False, True), (True, False), (True, True)]
)
def test_vendor_wna16_registration(monkeypatch, enabled, installed):
    from types import SimpleNamespace

    from vllm.config import set_current_vllm_config

    from vllm_fl.dispatch.backends.vendor.hygon import patch, register_ops
    from vllm_fl.dispatch.backends.vendor.hygon.hygon import HygonBackend
    from vllm_fl.dispatch.registry import OpRegistry

    def get_operator(module, name):
        if installed and (module, name) == ("aiter.ops.triton.moe_op", "fused_moe"):
            return object
        return None

    monkeypatch.setattr(HygonBackend, "is_available", lambda self: True)
    monkeypatch.setattr(patch, "apply_hygon_patches", lambda: None)
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1" if enabled else "0")
    monkeypatch.setattr(register_ops, "get_vendor_operator", get_operator)
    registry = OpRegistry()
    register_ops.register_builtins(registry)
    impl = registry.get_implementation("fused_moe_wna16", "vendor.hygon")
    # The same registry entry can serve models with different expert placement.
    assert impl is not None
    assert impl.is_available() == (enabled and installed)
    for ep in (True, False):
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(enable_expert_parallel=ep)
        )
        with set_current_vllm_config(config):
            assert impl.is_available() == (enabled and installed)


@pytest.fixture
def hygon_wna16():
    from vllm_fl.dispatch.backends.vendor.hygon.impl import wna16

    wna16._get_wna16_config.cache_clear()
    yield wna16
    wna16._get_wna16_config.cache_clear()


@pytest.mark.parametrize("down_proj", [False, True])
def test_hygon_wna16_tuned_config(monkeypatch, hygon_wna16, down_proj):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    tuned = dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64, num_warps=8)
    lookup = Mock(return_value=(tuned, 32) if down_proj else tuned)
    monkeypatch.setattr(hygon_wna16, "get_vendor_operator", lambda module, name: lookup)

    def launch(*args, config, **kwargs):
        # AITER may update the supplied dictionary in place.
        assert config.pop("BLOCK_SIZE_N") == 128
        assert config["num_warps"] == 8
        assert config["BLOCK_SIZE_K"] == 64
        assert not config["USE_MLS_LOAD"]

    monkeypatch.setitem(
        sys.modules, "aiter.ops.triton.moe_op", SimpleNamespace(fused_moe=launch)
    )
    weight = torch.empty(
        (128, 2048, 256) if down_proj else (128, 1024, 1024), device="meta"
    )
    output = torch.empty(7, 8, weight.shape[1], device="meta")
    for _ in range(2):
        hygon_wna16.fused_moe_wna16(
            None,
            weight,
            output,
            None,
            None,
            None,
            None,
            None,
            None,
            down_proj,
            1 if down_proj else 8,
            {"BLOCK_SIZE_M": 16},
            None,
            False,
            True,
            [0, 32],
        )
    lookup.assert_called_once_with(
        tuple(weight.shape),
        8,
        "int4_w4a16",
        7,
        is_marlin=False,
        block_shape=[0, 32],
        is_bottom=down_proj,
    )
    assert tuned["BLOCK_SIZE_N"] == 128 and "USE_MLS_LOAD" not in tuned


@pytest.mark.parametrize(
    "invalid",
    [
        {"BLOCK_SIZE_M": 32},
        {"BLOCK_SIZE_K": 128},  # K=192 has a partial tile.
        {"BLOCK_SIZE_N": 96},
        {"COMBINE_SCALE_LOAD": True},
        {"USE_MLS_LOAD": True},
        {"num_warps": 3},
    ],
)
def test_hygon_wna16_rejects_incompatible_tuning(monkeypatch, hygon_wna16, invalid):
    default = dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64)
    tuned = {**default, "BLOCK_SIZE_N": 128, "num_stages": 2, **invalid}

    def get_operator(module, name):
        return (
            lambda *args, **kwargs: tuned
            if name == "try_get_optimal_moe_config"
            else default
        )

    monkeypatch.setattr(hygon_wna16, "get_vendor_operator", get_operator)
    config = hygon_wna16._get_wna16_config(
        (8, 512, 96), 5, 2, 16, 64, False, "int4_w4a16"
    )
    assert config["BLOCK_SIZE_M"] == 16
    assert config["BLOCK_SIZE_N"] == config["BLOCK_SIZE_K"] == 64
    assert config["num_stages"] == 1
    assert not config["COMBINE_SCALE_LOAD"] and not config["USE_MLS_LOAD"]


def test_hygon_wna16_fallback_without_config_helpers(monkeypatch, hygon_wna16):
    monkeypatch.setattr(hygon_wna16, "get_vendor_operator", lambda *args: None)
    select = hygon_wna16._get_wna16_config
    config = select((128, 2048, 256), 64, 8, 32, 32, True, "int4_w4a16")
    assert config["BLOCK_SIZE_M"] == 32
    assert config["BLOCK_SIZE_N"] == 64
    assert config["BLOCK_SIZE_K"] == 32
    assert (
        select((128, 2048, 256), 64, 8, 32, 16, True, "int4_w4a16")["BLOCK_SIZE_K"]
        == 16
    )
    with pytest.raises(NotImplementedError, match="group_size"):
        select((128, 2048, 252), 64, 8, 32, 32, True, "int4_w4a16")


@pytest.mark.parametrize("down_proj", [False, True])
def test_hygon_wna16_ep_replay(down_proj):
    from vllm.platforms import current_platform

    if getattr(current_platform, "vendor_name", None) != "hygon":
        pytest.skip("requires Hygon AITER")
    from vllm.triton_utils import tl

    from vllm_fl.dispatch.backends.vendor.hygon.hygon import HygonBackend

    backend = HygonBackend()
    mixed = [[0, 1], [3, 2], [0, 2]]
    ids = torch.tensor(mixed, device="cuda", dtype=torch.int32)
    mapping = torch.tensor([1, -1, 0, -1], device="cuda", dtype=torch.int32)
    weights = torch.tensor([[0.25, 0.75]] * 3, device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(52)
    packed = torch.randint(
        256, (2, 64, 32), generator=generator, device="cuda", dtype=torch.uint8
    )
    scales = torch.full((2, 64, 2), 0.125, device="cuda", dtype=torch.bfloat16)
    top_k = 1 if down_proj else 2
    inputs = torch.randint(
        -2,
        3,
        (ids.numel() // top_k, 64),
        generator=generator,
        device="cuda",
        dtype=torch.bfloat16,
    )
    output = inputs.new_empty((*ids.shape, 64))
    expected = torch.empty_like(output)

    def project(align, gemm, out):
        routes = align(ids, 16, 4, mapping, ignore_invalid_experts=True)
        gemm(
            inputs,
            packed,
            out,
            scales,
            None,
            weights,
            *routes,
            down_proj,
            top_k,
            {"BLOCK_SIZE_M": 16},
            tl.bfloat16,
            False,
            True,
            [0, 32],
        )

    def run():
        # Match the caller's zeroed reduction buffer for skipped remote routes.
        project(backend.moe_align_block_size, backend.fused_moe_wna16, output.zero_())

    project(moe_align_block_size_torch, fused_moe_wna16_torch_impl, expected)
    run()
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for routes in ([[1, 3]] * 3, [[2, 0]] * 3, mixed):
        ids.copy_(ids.new_tensor(routes))
        project(moe_align_block_size_torch, fused_moe_wna16_torch_impl, expected)
        output.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_vendor_alignment_initializes_padding(monkeypatch):
    import sys
    from types import SimpleNamespace

    from vllm_fl.dispatch.backends.vendor.hygon.impl.fused_moe import (
        moe_align_block_size_hygon,
    )

    def align(ids, num_experts, block_size, sorted_ids, experts, padded):
        sorted_ids[0] = 0
        sorted_ids[block_size] = 1
        experts[:2] = ids.flatten()
        padded.fill_(2 * block_size)

    monkeypatch.setitem(
        sys.modules, "aiter", SimpleNamespace(moe_align_block_size=align)
    )
    ids = torch.tensor([[0, 1]], dtype=torch.int32)
    sorted_ids, _, padded = moe_align_block_size_hygon(ids, 4, 256)
    assert sorted_ids[: padded.item()].tolist() == [0, 2, 2, 2, 1, 2, 2, 2]


@pytest.mark.parametrize("weight_on_input", [False, True])
@pytest.mark.parametrize("has_map", [False, True])
def test_w4a16_experts_reference_output(monkeypatch, weight_on_input, has_map):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import int4_w4a16_moe_quant_config

    from vllm_fl.dispatch import SelectionPolicy, policy_context
    from vllm_fl.quantization.wna16 import moe_experts

    monkeypatch.setattr(
        moe_experts,
        "try_get_optimal_moe_config",
        lambda *args, **kwargs: {"BLOCK_SIZE_M": 4},
    )
    generator = torch.Generator().manual_seed(37)

    def weights(channels, width):
        dense = torch.randint(
            16, (2, channels, width), dtype=torch.uint8, generator=generator
        )
        packed = dense[..., ::2] | (dense[..., 1::2] << 4)
        scales = torch.rand(2, channels, width // 32, generator=generator) * 0.1
        return packed, scales, (dense.float() - 8) * scales.repeat_interleave(32, -1)

    w1, scale1, dense1 = weights(64, 64)
    w2, scale2, dense2 = weights(64, 32)
    quant = int4_w4a16_moe_quant_config(scale1, scale2, block_shape=[0, 32])
    experts = moe_experts.FLWNA16Experts(moe_config=None, quant_config=quant)
    inputs = torch.randn(3, 64, generator=generator)
    ids = torch.tensor([[2, 1], [0, -1], [3, 0]], dtype=torch.int32)
    if weight_on_input:
        ids = ids[:, :1].contiguous()
    routing = torch.rand(ids.shape, generator=generator)
    expert_map = torch.tensor([1, -1, 0], dtype=torch.int32) if has_map else None
    expected = torch.zeros_like(inputs)
    for row, row_ids in enumerate(ids):
        for route, global_id in enumerate(row_ids):
            if global_id < 0 or global_id >= (3 if has_map else 2):
                continue
            local = expert_map[global_id] if has_map else global_id
            if local < 0:
                continue
            state = (
                inputs[row] * routing[row, route] if weight_on_input else inputs[row]
            )
            gate, up = (dense1[local] @ state).chunk(2)
            result = dense2[local] @ (torch.nn.functional.silu(gate) * up)
            expected[row] += result if weight_on_input else result * routing[row, route]

    output = torch.empty_like(inputs)
    workspace = torch.full((ids.numel(), 64), float("nan"))
    ops = ("moe_align_block_size", "fused_moe_wna16", "silu_and_mul", "moe_sum")
    reference = SelectionPolicy.from_dict(
        strict=True, per_op_order={op: ["reference"] for op in ops}
    )
    with policy_context(reference):
        experts.apply(
            output,
            inputs * routing if weight_on_input else inputs,
            w1,
            w2,
            routing,
            ids,
            MoEActivation.SILU,
            3 if has_map else 2,
            expert_map,
            None,
            None,
            workspace.clone(),
            workspace,
            None,
            weight_on_input,
        )
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("has_map", [False, True])
@pytest.mark.parametrize("ignore_invalid", [False, True])
def test_hygon_aiter_alignment_replay(has_map, ignore_invalid):
    from vllm.platforms import current_platform

    if getattr(current_platform, "vendor_name", None) != "hygon":
        pytest.skip("requires Hygon AITER")
    from vllm_fl.dispatch.backends.vendor.hygon.impl.fused_moe import (
        moe_align_block_size_hygon,
    )

    ids = torch.tensor([[1, -1], [0, 256], [255, 2]], device="cuda", dtype=torch.int32)
    block = 16
    mapping = torch.arange(256, device="cuda", dtype=torch.int32) if has_map else None
    if has_map:
        mapping[1::2] = -1
        mapping[::2] //= 2

    def align(x):
        return moe_align_block_size_hygon(x, block, 256, mapping, True, ignore_invalid)

    assert align(ids[:0])[2].item() == 0
    align(ids)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sorted_ids, experts, padded = align(ids)
    for all_invalid in (False, True):
        if all_invalid:
            ids.fill_(-1)
        graph.replay()
        routes = {}
        length = int(padded.item())
        assert length % block == 0
        for i, expert in enumerate(experts[: length // block].tolist()):
            for route in sorted_ids[i * block : (i + 1) * block].tolist():
                if route != ids.numel():
                    assert route not in routes
                    routes[route] = expert
        expected = {}
        for route, expert in enumerate(ids.flatten().tolist()):
            if 0 <= expert < 256:
                local = int(mapping[expert]) if has_map else expert
                if local >= 0 or not ignore_invalid:
                    expected[route] = local
        assert routes == expected
        assert (sorted_ids[length:] == ids.numel()).all()
        assert (experts[length // block :] == -1).all()


def test_oot_quant_registration_keeps_all_wna16_selectors(monkeypatch):
    from unittest.mock import Mock

    from vllm_fl.quantization import quant_linear
    from vllm_fl.quantization.wna16 import moe, packed

    compressed = Mock(return_value=False)
    monkeypatch.setattr(moe, "_install_compressed_tensors_moe_selector", compressed)
    for module in (moe, packed):
        monkeypatch.setattr(module, "supports_wna16_platform", lambda: True)
        monkeypatch.setattr(module, "is_oot_enabled", lambda: True)
        monkeypatch.setattr(module, "use_flaggems_op", lambda op: True)
    monkeypatch.setattr(packed.AutoAWQConfig, "TYPE_MAP", {})
    for config in (packed.AutoAWQConfig, moe.AutoGPTQConfig):
        monkeypatch.setattr(config, "get_quant_method", lambda *args: None)

    quant_linear.add_oot_quant_kernel()
    compressed.assert_called_once_with()
    awq, gptq = (
        packed.AutoAWQConfig.get_quant_method,
        moe.AutoGPTQConfig.get_quant_method,
    )
    assert awq._fl_wna16 and gptq._fl_wna16
    quant_linear.add_oot_quant_kernel()
    assert packed.AutoAWQConfig.get_quant_method is awq
    assert moe.AutoGPTQConfig.get_quant_method is gptq


def _packed_layer(hidden, intermediate, experts, tp):
    from types import SimpleNamespace

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    layer = torch.nn.Module()
    layer.apply_router_weight_on_input = False
    layer.moe_config = SimpleNamespace(
        num_experts=experts,
        num_local_experts=experts,
        num_logical_experts=experts,
        hidden_dim=hidden,
        intermediate_size=intermediate,
        tp_size=tp,
        tp_rank=tp - 1,
        ep_size=1,
        activation=MoEActivation.SILU,
        has_bias=False,
        is_lora_enabled=False,
        in_dtype=torch.float16,
        moe_parallel_config=SimpleNamespace(use_batched_activation_format=False),
    )
    return layer


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize(
    "hidden,intermediate,experts,tp",
    [
        (128, 256, 2, 1),
        (256, 768, 3, 2),
        (384, 512, 2, 4),
        (128, 1024, 2, 8),
    ],
)
def test_packed_gptq_expert_loading(hidden, intermediate, experts, tp, bits, ordered):
    from vllm_fl.quantization.wna16.moe_experts import (
        FLPackedWNA16ActOrderExperts,
        FLPackedWNA16Experts,
    )

    layer = _packed_layer(hidden, intermediate, experts, tp)
    cls = FLPackedWNA16ActOrderExperts if ordered else FLPackedWNA16Experts
    assert cls.supports_layer(layer, 128)
    method = cls(layer.moe_config, bits=bits, group_size=128)
    local_width = intermediate // tp
    method.create_weights(layer, experts, hidden, local_width, torch.float16)
    with pytest.raises(ValueError, match="Incomplete"):
        method.process_weights_after_loading(layer)

    per_word = 32 // bits
    for expert in range(experts):
        for shard in ("w1", "w2", "w3"):
            down = shard == "w2"
            k, n = (intermediate, hidden) if down else (hidden, intermediate)
            groups = torch.arange(k, dtype=torch.int32) // 128
            values = {
                "scales": torch.arange(k // 128)
                .half()[:, None]
                .expand(-1, n)
                .contiguous(),
                "g_idx": groups.flip(0) if ordered else groups,
                "qweight": torch.full(
                    (k // per_word, n), expert + 1, dtype=torch.int32
                ),
                "qzeros": torch.full(
                    (k // 128, n // per_word),
                    0x77777777 if bits == 4 else 0x7F7F7F7F,
                    dtype=torch.int32,
                ),
            }
            for field, value in values.items():
                name = ("w2_" if down else "w13_") + field
                param = getattr(layer, name)
                assert param.weight_loader(
                    param, value, f"experts.{name}", shard, expert, return_success=True
                )

    method.process_weights_after_loading(layer)
    gate_up = layer.packed13 if ordered else layer.w13_qweight
    down_scales = layer.scale2 if ordered else layer.w2_scales
    assert gate_up.shape == (experts, 2 * local_width, hidden * bits // 8)
    assert down_scales.shape == (experts, hidden, local_width // 128)
    assert torch.all(down_scales[..., 0] == (intermediate - local_width) // 128)
    if ordered:
        assert torch.all(layer.order[:, 0] == hidden - 128)


@pytest.mark.parametrize(
    "hidden,intermediate,tp,group",
    [
        (2048, 512, 8, 128),
        (192, 512, 2, 128),
        (256, 512, 2, 64),
    ],
)
def test_packed_moe_declines_partial_or_unsupported_groups(
    hidden, intermediate, tp, group
):
    from vllm_fl.quantization.wna16.moe_experts import FLPackedWNA16Experts

    layer = _packed_layer(hidden, intermediate, 2, tp)
    assert FLPackedWNA16Experts.select(layer, 4, group) is None


@pytest.mark.parametrize("provider", ["reference", "vendor"])
def test_packed_moe_explicit_order_without_flaggems(monkeypatch, provider):
    from vllm_fl.dispatch import SelectionPolicy, policy_context
    from vllm_fl.quantization.wna16 import moe

    monkeypatch.setattr(moe, "supports_wna16_platform", lambda: True)
    monkeypatch.setattr(moe, "is_oot_enabled", lambda: True)
    monkeypatch.setattr(moe, "use_flaggems_op", lambda op: False)
    monkeypatch.delenv("VLLM_FL_FLAGOS_WHITELIST", raising=False)
    monkeypatch.setenv("VLLM_FL_FLAGOS_BLACKLIST", "fused_moe_wna16")
    policy = SelectionPolicy.from_dict(per_op_order={"fused_moe_wna16": [provider]})
    with policy_context(policy):
        assert moe.should_enable_packed_wna16_moe()
        monkeypatch.setenv("VLLM_FL_FLAGOS_BLACKLIST", "wna16_moe")
        assert not moe.should_enable_packed_wna16_moe()
        monkeypatch.delenv("VLLM_FL_FLAGOS_BLACKLIST")
        monkeypatch.setattr(moe, "is_oot_enabled", lambda: False)
        assert not moe.should_enable_packed_wna16_moe()


def test_packed_moe_missing_provider():
    from vllm_fl.dispatch import SelectionPolicy, policy_context
    from vllm_fl.quantization.wna16.moe_experts import FLPackedWNA16Experts

    layer = _packed_layer(256, 512, 3, 2)
    order = {"fused_moe_wna16": ["vendor:unavailable"]}
    with policy_context(SelectionPolicy.from_dict(strict=False, per_op_order=order)):
        assert FLPackedWNA16Experts.select(layer, 8, 128) is None
    strict = SelectionPolicy.from_dict(strict=True, per_op_order=order)
    with policy_context(strict), pytest.raises(RuntimeError, match="fused_moe_wna16"):
        FLPackedWNA16Experts.select(layer, 8, 128)


def _packed_moe_case(bits, layout, dtype=torch.float16):
    """Pack test weights from dense codes, retaining the unpacked oracle."""
    experts, hidden, width, group = 3, 256, 128, 128
    layer = _packed_layer(hidden, width, experts, 1)
    layer.moe_config.in_dtype = dtype
    generator = torch.Generator().manual_seed(35)
    midpoint = 1 << (bits - 1)

    def projection(n, k):
        codes = torch.randint(
            2 * midpoint, (experts, n, k), dtype=torch.uint8, generator=generator
        )
        scales = torch.randint(1, 4, (experts, n, k // group), generator=generator)
        scales = (scales / (midpoint * 32)).to(dtype)
        zeros = torch.full_like(scales, midpoint, dtype=torch.uint8)
        if layout == "awq":
            zeros.random_(0, 2 * midpoint, generator=generator)
        dense = (codes.float() - zeros.repeat_interleave(group, -1)) * (
            scales.repeat_interleave(group, -1)
        )
        if bits == 4:
            codes = codes[..., ::2] | (codes[..., 1::2] << 4)
            zeros = zeros[:, ::2] | (zeros[:, 1::2] << 4)
        return codes, scales, zeros, dense.to(dtype).float()

    w13, scales13, zeros13, dense13 = projection(2 * width, hidden)
    w2, scales2, zeros2, dense2 = projection(hidden, width)
    if layout == "act_order":
        layer.packed13, layer.packed2 = w13, w2
        layer.scale13, layer.scale2 = scales13, scales2
        layer.order = torch.stack(
            [torch.randperm(hidden, generator=generator) for _ in range(experts)]
        ).int()
    else:
        layer.w13_qweight, layer.w2_qweight = w13, w2
        layer.w13_scales, layer.w2_scales = scales13, scales2
        if layout == "awq":
            layer.w13_qzeros, layer.w2_qzeros = zeros13, zeros2

    x = torch.randn(5, hidden, generator=generator).to(dtype)
    ids = torch.tensor([[1, 0], [0, 2], [1, -1], [3, 2], [-1, 3]], dtype=torch.int32)
    weights = torch.rand(ids.shape, generator=generator)
    expected = torch.zeros_like(x)
    for row, row_ids in enumerate(ids):
        for route, expert in enumerate(row_ids):
            if not 0 <= expert < experts:
                continue
            inputs = x[row]
            if layout == "act_order":
                inputs = inputs[layer.order[expert].long()]
            gate, up = (dense13[expert] @ inputs.float()).to(dtype).chunk(2)
            activated = torch.nn.functional.silu(gate) * up
            down = (dense2[expert] @ activated.float()).to(dtype)
            expected[row] += (down.float() * weights[row, route]).to(dtype)
    return layer, x, weights, ids, expected


_PACKED_OPS = ("moe_align_block_size", "fused_moe_wna16", "silu_and_mul", "moe_sum")


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("layout", ["gptq", "act_order", "awq"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_packed_moe_reference_and_chunking(monkeypatch, bits, layout, dtype):
    from vllm_fl.dispatch import SelectionPolicy, policy_context
    from vllm_fl.quantization.wna16 import moe_experts

    monkeypatch.setattr(
        moe_experts, "try_get_optimal_moe_config", lambda *args: {"BLOCK_SIZE_M": 4}
    )
    layer, x, weights, ids, expected = _packed_moe_case(bits, layout, dtype)
    cls = (
        moe_experts.FLPackedWNA16ActOrderExperts
        if layout == "act_order"
        else moe_experts.FLPackedWNA16Experts
    )
    policy = SelectionPolicy.from_dict(
        strict=True, per_op_order={op: ["reference"] for op in _PACKED_OPS}
    )
    with policy_context(policy):
        method = cls.select(
            layer, bits, 128, awq_method=object() if layout == "awq" else None
        )
        result = method.apply(layer, x, weights, ids, None, None)
        torch.testing.assert_close(result, expected)
        monkeypatch.setattr(moe_experts, "_ROUTED_WORKSPACE_BYTES", 1)
        chunked = method.apply(layer, x, weights, ids, None, None)
        torch.testing.assert_close(chunked, result, rtol=0, atol=0)
        empty = method.apply(layer, x[:0], weights[:0], ids[:0], None, None)
        assert empty.shape == x[:0].shape


def test_packed_moe_runtime_policy_and_fallback(monkeypatch):
    from unittest.mock import Mock

    from vllm_fl import dispatch
    from vllm_fl.dispatch.backends.reference.register_ops import register_builtins
    from vllm_fl.quantization.wna16 import moe_experts

    manager = dispatch.OpManager(register_builtins=False)
    register_builtins(manager.registry)
    fail = Mock(side_effect=RuntimeError("projection failed"), spec=[])
    manager.registry.register_impl(
        dispatch.OpImpl(
            "fused_moe_wna16", "test", dispatch.BackendImplKind.DEFAULT, fail
        )
    )
    monkeypatch.setattr(dispatch, "get_default_manager", lambda: manager)
    monkeypatch.setattr(
        moe_experts, "try_get_optimal_moe_config", lambda *args: {"BLOCK_SIZE_M": 4}
    )
    layer, x, weights, ids, expected = _packed_moe_case(8, "act_order")
    order = {op: ["reference"] for op in _PACKED_OPS}
    policy = dispatch.SelectionPolicy.from_dict
    with dispatch.policy_context(policy(strict=True, per_op_order=order)):
        method = moe_experts.FLPackedWNA16ActOrderExperts.select(layer, 8, 128)
        torch.testing.assert_close(
            method.apply(layer, x, weights, ids, None, None), expected
        )
        fail.assert_not_called()

    order["fused_moe_wna16"] = ["flagos", "reference"]
    strict = policy(strict=True, per_op_order=order)
    with (
        dispatch.policy_context(strict),
        pytest.raises(RuntimeError, match="projection failed"),
    ):
        method.apply(layer, x, weights, ids, None, None)
    with dispatch.policy_context(policy(strict=False, per_op_order=order)):
        result = method.apply(layer, x, weights, ids, None, None)
        torch.testing.assert_close(result, expected)
    assert fail.call_count == 2
