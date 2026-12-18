# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

from types import SimpleNamespace

import pytest
import torch

from vllm.models.minimax_m3.common import indexer, sparse_attention
from vllm.models.minimax_m3.nvidia import model
from vllm.v1.kv_cache_interface import FullAttentionSpec, MLAAttentionSpec

from vllm_fl import dispatch
from vllm_fl.dispatch.backends.vendor.ascend.patches import minimax_m3 as patch
from vllm_fl.models import minimax_m3 as adapter


def config():
    return SimpleNamespace(
        use_v2_model_runner=True,
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                model_type="minimax_m3_text",
                sparse_attention_config={"sparse_block_size": 128},
            ),
            dtype=torch.bfloat16,
            enforce_eager=True,
            get_num_kv_heads=lambda _: 2,
            get_head_size=lambda: 128,
        ),
        parallel_config=SimpleNamespace(),
        cache_config=SimpleNamespace(cache_dtype="auto", block_size=128),
        attention_config=SimpleNamespace(
            resolve_indexer_kv_dtype=lambda default: default
        ),
    )


def test_install_preflights_bundle_and_dispatches_once(monkeypatch):
    # Isolate all process-level symbols so later tests can load the original model.
    for owner, names in (
        (
            model,
            ["ops", "MiniMaxM3SparseAttention", "select_main_backend_and_impl_cls"],
        ),
        (model.MiniMAXGemmaRMSNorm, ["forward"]),
        (
            indexer,
            [
                "MiniMaxM3IndexerCache",
                *[n for n in patch.ATTENTION_CALLS if "_index_" in n],
            ],
        ),
        (sparse_attention, [n for n in patch.ATTENTION_CALLS if "_sparse_attn" in n]),
    ):
        for name in names:
            monkeypatch.setattr(owner, name, getattr(owner, name))
    resolves, calls = [], []

    def resolve(name):
        resolves.append(name)

        def impl(*args, **kwargs):
            calls.append((name, args, kwargs))
            raise RuntimeError("provider execution failed")

        return impl

    monkeypatch.setattr(dispatch, "resolve_op", resolve)
    cfg = config()
    cfg.model_config.hf_text_config.model_type = "other"
    patch.install_minimax_m3(cfg)
    assert resolves == []
    cfg.model_config.hf_text_config.model_type = "minimax_m3_text"
    original_ops = model.ops
    original_attention = model.MiniMaxM3SparseAttention
    with monkeypatch.context() as mp:
        mp.setattr(sparse_attention, "minimax_m3_sparse_attn", lambda: None)
        with pytest.raises(TypeError):
            patch.install_minimax_m3(cfg)
        assert model.ops is original_ops
        assert model.MiniMaxM3SparseAttention is original_attention
    resolves.clear()
    patch.install_minimax_m3(cfg)
    patch.install_minimax_m3(cfg)
    assert resolves == [*patch.ATTENTION_CALLS, "minimax_m3_qknorm_rope_kv_insert"]
    assert model.MiniMaxM3SparseAttention is adapter.AscendMiniMaxSparseAttention
    assert indexer.MiniMaxM3IndexerCache is adapter.AscendMiniMaxIndexerCache
    assert original_ops is not model.ops
    with pytest.raises(RuntimeError, match="provider execution failed"):
        model.ops.fused_minimax_m3_qknorm_rope_kv_insert("input", kv_cache_dtype="auto")
    assert calls == [
        ("minimax_m3_qknorm_rope_kv_insert", ("input",), {"kv_cache_dtype": "auto"})
    ]


@pytest.mark.parametrize(
    ("setting", "message"),
    [("speculative_config", "speculative decoding"), ("quantization", "unquantized")],
)
def test_unsupported_model_settings_fail_before_install(setting, message):
    cfg = config()
    owner = cfg if setting == "speculative_config" else cfg.model_config
    setattr(owner, setting, object())
    with pytest.raises(ValueError, match=message):
        patch.install_minimax_m3(cfg)


def test_install_rolls_back_after_set_failure():
    owner = SimpleNamespace(marker="original")
    with pytest.raises(AttributeError):
        patch._apply_replacements(
            [(owner, "marker", 1), (int, "__missing_attribute__", 2)]
        )
    assert owner.marker == "original"


@pytest.mark.parametrize("heads", [1, 2])
def test_main_index_pages_and_binding(heads):
    cfg = config()
    cfg.model_config.get_num_kv_heads = lambda _: heads
    sparse_cls, impl_cls = adapter.select_main_backend(
        topk_blocks=16, kv_cache_dtype="auto", num_kv_heads=heads
    )
    assert impl_cls is sparse_attention.MiniMaxM3SparseTritonImpl
    main = sparse_cls.customize_spec(
        FullAttentionSpec(
            block_size=128, num_kv_heads=heads, head_size=128, dtype=torch.bfloat16
        )
    )
    index_cache = adapter.AscendMiniMaxIndexerCache.__new__(
        adapter.AscendMiniMaxIndexerCache
    )
    torch.nn.Module.__init__(index_cache)
    index_cache.head_dim = 128
    index_cache.dtype = torch.bfloat16
    index = index_cache.get_kv_cache_spec(cfg)
    assert isinstance(index, MLAAttentionSpec)
    assert main.page_size_bytes == index.page_size_bytes == 128 * heads * 256 * 2
    assert index.num_kv_heads == main.num_heads == 1
    assert sparse_cls.customize_spec(main) == main

    owner = SimpleNamespace(num_kv_heads=heads, head_dim=128)
    storage = torch.full((4, 1, 128, heads * 256), -7, dtype=torch.bfloat16)
    adapter.AscendMiniMaxSparseAttention.bind_kv_cache(owner, storage)
    owner.kv_cache[1, heads - 1, 93, :] = 1
    assert storage[1, 0, 93, (heads - 1) * 256 :].eq(1).all()
    assert storage.ne(-7).sum().item() == 256


def test_gemma_norm_weight_and_mutation():
    layer = model.MiniMAXGemmaRMSNorm(4, eps=1e-5)
    x = torch.tensor([[1.5, 2, -1.25, 0.5]], dtype=torch.bfloat16)
    residual = torch.tensor([[0.5, -0.25, 1, 0.125]], dtype=x.dtype)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([0.25, -0.5, 1.5, 0.125]))
        initial_x = x.clone()
        for use_residual in (False, True):
            total = initial_x.double() + (residual.double() if use_residual else 0)
            norm = (total.square().mean(dim=-1, keepdim=True) + 1e-5).rsqrt()
            expected = (total * norm * (1 + layer.weight.double())).to(x.dtype)
            result = adapter.gemma_norm_forward(
                layer, x, residual if use_residual else None
            )
            if use_residual:
                assert result[0] is x and result[1] is residual
                torch.testing.assert_close(x, expected)
                torch.testing.assert_close(residual, total.to(x.dtype))
            else:
                torch.testing.assert_close(result, expected)
                assert torch.equal(x, initial_x)


def test_vendor_registration_checks_capabilities_and_forwards_arguments(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.ascend import register_ops
    from vllm_fl.dispatch.backends.vendor.ascend.ascend import AscendBackend
    from vllm_fl.dispatch.backends.vendor.ascend.impl import minimax_m3_attention
    from vllm_fl.dispatch.registry import OpRegistry

    actual = []
    available = {}

    def provider(name):
        return available[name]

    def record(*args, **kwargs):
        actual.append((args, kwargs))
        raise RuntimeError("kernel failed")

    monkeypatch.setattr(AscendBackend, "is_available", lambda self: True)
    monkeypatch.setattr(minimax_m3_attention, "get_flag_attention_op", provider)
    registry = OpRegistry()
    register_ops.register_builtins(registry)
    for name in patch.ATTENTION_CALLS:
        entry = registry.get_implementation(name, "vendor.ascend")
        assert entry is not None and not entry.is_available()
        available[name] = record
        assert entry.is_available()
        with pytest.raises(RuntimeError, match="kernel failed"):
            entry.fn(name, out="sentinel")
    assert actual == [((name,), {"out": "sentinel"}) for name in patch.ATTENTION_CALLS]


@pytest.mark.gpu
def test_bf16_qk_writes_distinct_main_and_padded_index_slots():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Requires an Ascend device")

    from vllm_fl.dispatch.backends.vendor.ascend.impl.minimax_m3_qk import (
        fused_minimax_m3_qknorm_rope_kv_insert,
    )

    options = dict(device="npu", dtype=torch.bfloat16)
    projection = torch.ones((2, 5 * 128), **options)
    weight = torch.zeros(128, **options)
    cos_sin = torch.zeros((1, 64), **options)
    cos_sin[:, 32:] = 1
    main = torch.full((2, 128, 1, 256), -7, **options)
    index = torch.full((2, 256, 128), -7, **options)
    q_out = torch.empty((2, 128), **options)
    index_q_out = torch.empty_like(q_out)
    fused_minimax_m3_qknorm_rope_kv_insert(
        projection,
        weight,
        weight,
        cos_sin,
        torch.zeros(2, dtype=torch.long, device="npu"),
        1,
        1,
        64,
        1e-6,
        weight,
        weight,
        1,
        torch.tensor([133, -1], device="npu"),
        torch.tensor([-1, 9], device="npu"),
        main.transpose(1, 2),
        index[:, :128],
        128,
        q_out,
        index_q_out,
    )
    query = torch.ones((2, 128), dtype=torch.bfloat16)
    query[:, :32] = -1
    torch.testing.assert_close(q_out.cpu(), query)
    torch.testing.assert_close(index_q_out.cpu(), query)
    expected_main = torch.full(main.shape, -7, dtype=main.dtype)
    expected_main[1, 5, 0, :128] = query[0]
    expected_main[1, 5, 0, 128:] = 1
    expected_index = torch.full(index.shape, -7, dtype=index.dtype)
    expected_index[0, 9] = query[1]
    torch.testing.assert_close(main.cpu(), expected_main)
    torch.testing.assert_close(index.cpu(), expected_index)
    assert projection[:, :128].eq(1).all().item()
    assert projection[:, 3 * 128 : 4 * 128].eq(1).all().item()
