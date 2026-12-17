# Copyright (c) 2026 BAAI. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from vllm_fl.dispatch.backends.reference.impl import indexer as fp8_ops, mla_ops
from vllm_fl.patches.glm_5_2 import _get_moe_router_dtype


def test_glm_router_preserves_fp32_for_target_and_mtp():
    for model_type in ("glm_moe_dsa", "deepseek_mtp"):
        config = SimpleNamespace(model_type=model_type, moe_router_dtype="float32")
        assert _get_moe_router_dtype(config, torch) == torch.float32
    assert _get_moe_router_dtype(SimpleNamespace(model_type="other"), torch) is None


@pytest.mark.parametrize("model_type", ["glm_moe_dsa", "other"])
def test_glm_grammar_preserves_model_stop_tokens(monkeypatch, model_type):
    import xgrammar as xgr

    from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend

    from vllm_fl.patches.glm_5_2 import patch_glm5_2_grammar_stop_tokens

    initialized = []
    tokenizers = []
    original_compiler = object()

    def original_init(self):
        initialized.append(self)
        self.compiler = original_compiler

    def tokenizer_info(tokenizer, **kwargs):
        tokenizers.append(kwargs)
        return kwargs

    monkeypatch.setattr(XgrammarBackend, "__post_init__", original_init)
    monkeypatch.setattr(
        XgrammarBackend, "_fl_glm5_2_stop_tokens_patched", False, raising=False
    )
    monkeypatch.setattr(xgr.TokenizerInfo, "from_huggingface", tokenizer_info)
    monkeypatch.setattr(xgr, "GrammarCompiler", lambda info, **kwargs: info)
    patch_glm5_2_grammar_stop_tokens()
    installed = XgrammarBackend.__post_init__
    patch_glm5_2_grammar_stop_tokens()
    assert XgrammarBackend.__post_init__ is installed

    backend = SimpleNamespace(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    model_type=model_type, index_topk_freq=4, eos_token_id=[11, 12, 13]
                )
            )
        ),
        tokenizer=SimpleNamespace(eos_token_id=11),
        vocab_size=16,
    )
    installed(backend)
    assert initialized == [backend]
    if model_type == "glm_moe_dsa":
        assert tokenizers == [{"vocab_size": 16, "stop_token_ids": [11, 12, 13]}]
        assert backend.compiler == tokenizers[0]
    else:
        assert not tokenizers
        assert backend.compiler is original_compiler


def test_reference_sparse_masks_nonfinite_null_slots():
    q = torch.ones(2, 2, 8)
    cache = torch.full((4, 1, 8), float("nan"))
    cache[1] = 2
    ids = torch.tensor([[[1, -1, 99]], [[-1, -1, -1]]], dtype=torch.int32)
    output, _, lse = mla_ops.flash_mla_sparse_fwd(q, cache, ids, 0.1, d_v=4)
    torch.testing.assert_close(output[0], torch.full((2, 4), 2.0))
    torch.testing.assert_close(output[1], torch.zeros(2, 4))
    assert torch.isposinf(lse[1]).all()


@pytest.mark.parametrize("next_n", [1, 3, 5])
def test_reference_mtp_topk_uses_explicit_causal_lengths(next_n):
    rows, width, topk = 2 * next_n, 32, 8
    logits = torch.arange(width).float().repeat(rows, 1)
    lengths = torch.arange(10, 10 + rows).view(2, next_n)
    result = torch.empty(rows, topk, dtype=torch.int32)
    mla_ops.top_k_per_row_decode(logits, next_n, lengths, result, rows, width, 1, topk)
    expected = lengths.flatten()[:, None] - 1 - torch.arange(topk)
    torch.testing.assert_close(result.long(), expected)


def test_reference_ue8m0_rounding_at_power_of_two_boundaries():
    scales = torch.tensor([1e-12, 1e-10, 0.125, 0.126, 0.25, 0.4999, 0.5, 1.0, 1.01])
    inputs = (scales * 448).reshape(-1, 1).repeat(1, 128)
    _, actual = fp8_ops.per_token_group_quant_fp8(inputs, 128, 1e-10, True)
    expected = scales.clamp_min(1e-10).log2().ceil().exp2()
    torch.testing.assert_close(actual[:, 0], expected, atol=0, rtol=0)


def test_reference_mla_cache_accepts_vllm_keyword_contract():
    latent, rope = torch.randn(2, 8), torch.randn(2, 4)
    cache = torch.zeros(2, 4, 12)
    slots = torch.tensor([1, 6])
    mla_ops.concat_and_cache_mla(
        kv_c=latent,
        k_pe=rope,
        kv_cache=cache,
        slot_mapping=slots,
        kv_cache_dtype="bfloat16",
        scale=torch.ones(1),
    )
    torch.testing.assert_close(cache[0, 1], torch.cat((latent[0], rope[0])))
    torch.testing.assert_close(cache[1, 2], torch.cat((latent[1], rope[1])))


def test_flaggems_mla_cache_preserves_vllm_keywords(monkeypatch):
    import flag_gems

    from vllm_fl.dispatch.backends.flaggems.impl.sparse_mla import (
        get_operator,
    )

    calls = []
    monkeypatch.setattr(
        flag_gems, "concat_and_cache_mla", lambda *args: calls.append(args)
    )
    latent, rope, cache, slots, scale = [object() for _ in range(5)]
    get_operator("concat_and_cache_mla")(
        kv_c=latent,
        k_pe=rope,
        kv_cache=cache,
        slot_mapping=slots,
        kv_cache_dtype="bfloat16",
        scale=scale,
    )
    assert calls == [(latent, rope, cache, slots, "auto", scale)]


def test_reference_prefill_topk_returns_request_local_indices():
    logits = torch.arange(12).float().repeat(2, 1)
    starts, ends = torch.tensor([0, 7]), torch.tensor([3, 11])
    result = torch.empty(2, 2, dtype=torch.int32)
    mla_ops.top_k_per_row_prefill(logits, starts, ends, result, 2, 12, 1, 2)
    torch.testing.assert_close(
        result, torch.tensor([[2, 1], [3, 2]], dtype=torch.int32)
    )


@pytest.mark.parametrize(
    ("device_type", "has_cuda_kernel", "needs_bridge"),
    [("npu", False, False), ("cuda", True, False), ("cuda", False, True)],
)
def test_sparse_bridge_preserves_native_backends(
    monkeypatch, device_type, has_cuda_kernel, needs_bridge
):
    from vllm.v1.attention.backends import registry

    from vllm_fl.patches import glm_5_2, glm_sparse_mla

    def has_kernel(key):
        assert key == "CUDA"
        return has_cuda_kernel

    calls = []
    monkeypatch.setattr(
        "vllm.platforms._current_platform", SimpleNamespace(device_type=device_type)
    )
    op = SimpleNamespace(
        default=SimpleNamespace(has_kernel_for_dispatch_key=has_kernel)
    )
    monkeypatch.setattr(torch.ops._C, "top_k_per_row_decode", op, raising=False)
    monkeypatch.setattr(
        registry, "register_backend", lambda *a, **kw: calls.append("registry")
    )
    monkeypatch.setattr(
        glm_sparse_mla, "patch_compiled_custom_ops", lambda: calls.append("compile")
    )
    monkeypatch.setattr(
        glm_sparse_mla, "patch_sparse_mla_ops", lambda: calls.append("sparse")
    )

    monkeypatch.setattr(
        glm_5_2, "patch_glm5_2_sparse_mla_no_prefill", lambda: calls.append("backend")
    )
    glm_sparse_mla.install_sparse_mla_bridges()
    assert calls == (["backend", "compile", "sparse"] if needs_bridge else [])


def test_sparse_constructor_preserves_dense_selection(monkeypatch):
    from vllm.model_executor.layers.attention import mla_attention as mla

    from vllm_fl.patches.glm_5_2 import patch_glm5_2_sparse_mla_no_prefill

    hf = SimpleNamespace(model_type="glm_moe_dsa", index_topk_freq=4)
    config = SimpleNamespace(model_config=SimpleNamespace(hf_config=hf))
    config.attention_config = SimpleNamespace(backend=None)
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: config)
    dense = object()

    class Attention:
        def __init__(self, use_sparse=False, attn_backend=None, indexer=None):
            self.attn_backend = attn_backend
            self.prefill_backend = mla.get_mla_prefill_backend(config)()
            self.initialized = True

    monkeypatch.setattr(mla, "MLAAttention", Attention)
    monkeypatch.setattr(mla, "get_mla_prefill_backend", lambda config: lambda: dense)
    patch_glm5_2_sparse_mla_no_prefill()
    cache = SimpleNamespace()
    indexer = SimpleNamespace(k_cache=cache, is_inplace_rope=True)
    sparse = Attention(use_sparse=True, indexer=indexer)
    assert not indexer.is_inplace_rope
    assert cache.get_attn_backend().get_preferred_block_size(16) == 64
    from vllm_fl.attention.sparse_mla import SparseMLAFLBackend

    assert sparse.initialized and sparse.attn_backend is SparseMLAFLBackend
    explicit = Attention(use_sparse=True, attn_backend=dense)
    assert explicit.attn_backend is dense and explicit.prefill_backend is dense
    with pytest.raises(NotImplementedError, match="unquantized"):
        sparse.prefill_backend.supports_quant_output(object())
    assert Attention().prefill_backend is dense
    hf.model_type = "other"
    assert Attention(use_sparse=True).prefill_backend is dense


@pytest.mark.parametrize("vendor", ["hygon", "nvidia", "ascend"])
def test_plugin_registers_glm_for_every_platform(monkeypatch, vendor):
    import vllm.platforms
    from vllm import ModelRegistry
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    import vllm_fl
    from vllm_fl.configs.glm_moe_dsa import GlmMoeDsaConfig
    from vllm_fl.dispatch.backends.vendor.hygon import patch as hygon_patch
    from vllm_fl.patches import glm_5_2, moe_sum, qwen3_5_text

    calls = []
    for hook in (
        "vllm_fl._patch_ascend_torch_accelerator",
        "vllm_fl.models.glm5.runtime.register_glm5_next_support",
        "vllm_fl.patches.qwen3_8_flash_next.apply_qwen3_8_flash_next_patches",
        "vllm_fl.models.hy4.registration.register_hy_v4_support",
        "vllm_fl.models.minimax_m3_registration.register_minimax_m3_support",
        "vllm_fl._register_gdn_packed_decode_patch",
    ):
        monkeypatch.setattr(hook, lambda: None)
    monkeypatch.setattr(qwen3_5_text, "apply_qwen3_5_text_patches", lambda: None)
    monkeypatch.setattr(moe_sum, "patch_vllm_moe_sum", lambda: None)
    for name in (
        "_register_flagcx_connector",
        "register_quant_linear",
        "register_router",
    ):
        monkeypatch.setattr(vllm_fl, name, lambda: None)
    monkeypatch.setattr(
        hygon_patch,
        "apply_hygon_model_construction_patches",
        lambda: calls.append("vendor"),
    )
    monkeypatch.setattr(
        glm_5_2, "patch_glm5_2_grammar_stop_tokens", lambda: calls.append("grammar")
    )
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda arch, path: calls.append((arch, path))
    )

    monkeypatch.delitem(_CONFIG_REGISTRY, "glm_moe_dsa", raising=False)
    monkeypatch.setattr(
        vllm.platforms,
        "_current_platform",
        SimpleNamespace(
            vendor_name=vendor, device_type="npu" if vendor == "ascend" else "cuda"
        ),
    )
    vllm_fl.register_model()
    assert _CONFIG_REGISTRY["glm_moe_dsa"] is GlmMoeDsaConfig

    assert (
        "GlmMoeDsaForCausalLM",
        "vllm_fl.models.glm_5_2:GlmMoeDsaFLForCausalLM",
    ) in calls
    assert "grammar" in calls
    assert ("vendor" in calls) == (vendor == "hygon")


def test_glm_5_2_and_legacy_config():
    from vllm_fl.configs.glm_moe_dsa import GlmMoeDsaConfig
    from vllm_fl.patches.glm_5_2 import uses_shared_glm_indexer

    rope = {"rope_type": "default", "rope_theta": 8000000}
    legacy = GlmMoeDsaConfig()
    shared = GlmMoeDsaConfig(index_topk_freq=4, rope_parameters=rope)
    assert shared.rope_theta == rope["rope_theta"]
    if hasattr(shared, "rope_parameters"):
        assert shared.rope_parameters["rope_theta"] == rope["rope_theta"]
    for hf, expected in [(legacy, False), (shared, True)]:
        assert (
            uses_shared_glm_indexer(
                SimpleNamespace(model_config=SimpleNamespace(hf_config=hf))
            )
            is expected
        )


def test_legacy_glm_constructs_original_model(monkeypatch):
    from vllm_fl.models import glm_5_2

    calls = []
    monkeypatch.setattr(
        glm_5_2.GlmMoeDsaForCausalLM, "__init__", lambda self, **kw: calls.append(kw)
    )
    for name in ("patch_glm5_2_router_fp32", "install_sparse_mla_bridges"):
        monkeypatch.setattr(
            glm_5_2, name, lambda: pytest.fail("5.2 hook ran on legacy GLM-5")
        )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="glm_moe_dsa")
        )
    )
    glm_5_2.GlmMoeDsaFLForCausalLM(vllm_config=config, prefix="legacy")
    assert calls == [{"vllm_config": config, "prefix": "legacy"}]


@pytest.mark.parametrize("with_key", [True, False])
def test_rotary_bridge_preserves_unrotated_suffix(monkeypatch, with_key):
    from vllm_fl.dispatch.backends.reference.impl.rotary import rotary_embedding_torch
    from vllm_fl.ops import rotary_embedding as module

    monkeypatch.setattr(module, "_rotary_embedding", rotary_embedding_torch)
    query = torch.randn(2, 3, 8)
    key = torch.randn(2, 1, 8) if with_key else None
    before = query.clone()
    positions = torch.arange(2)
    cache = torch.tensor([[0.0, 0.0, 1.0, 1.0]]).expand(2, -1)
    expected = torch.cat((-before[..., 2:4], before[..., :2], before[..., 4:]), -1)
    result, result_key = module.apply_rotary_embedding(
        positions, query, key, 8, cache, True
    )
    torch.testing.assert_close(result, expected)
    assert (result_key is not None) == with_key


def test_glm_and_hy4_resolve_separate_paged_logits(monkeypatch):
    from vllm import platforms

    from vllm_fl.dispatch import OpManager
    from vllm_fl.dispatch.backends.flaggems.impl import mla_ops, sparse_mla
    from vllm_fl.ops import indexer

    name = "fp8_fp4_paged_mqa_logits"

    def ordinary(*args):
        return args

    def lookup(op):
        return ordinary if op == name else None

    monkeypatch.setattr(mla_ops, "get_flaggems_vllm_operator", lookup)
    monkeypatch.setattr(sparse_mla, "get_flaggems_vllm_operator", lookup)
    monkeypatch.setattr(mla_ops, "use_flaggems_op", lambda _: True)
    monkeypatch.setattr(indexer, "use_flaggems_op", lambda op: op == name)
    shared = OpManager(register_builtins=False)
    mla_ops.register_mla_operators(shared.registry, allow=lambda op: op == name)
    monkeypatch.setattr(indexer, "get_default_manager", lambda: shared)
    monkeypatch.setattr(
        platforms, "_current_platform", SimpleNamespace(is_cuda=lambda: True)
    )
    # Build a fresh private registry without modifying the process-wide cache.
    local = indexer.get_sparse_manager.__wrapped__()
    assert shared.registry.get_implementation(name, "default.flagos").is_available()
    assert mla_ops.get_operator(name) is ordinary
    assert local.registry.get_implementation(name, "default.flagos") is None
    assert local.registry.get_implementation(name, "reference.torch") is not None
    assert shared.registry.get_implementation(name, "reference.torch") is None
    monkeypatch.setattr(
        platforms, "_current_platform", SimpleNamespace(is_cuda=lambda: False)
    )
    assert not mla_ops.is_available(name)


def test_glm_bridge_delegates_outside_its_engine(monkeypatch):
    from vllm_fl.patches import glm_sparse_mla as bridge

    layers = {"indexer": torch.nn.Identity()}
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=layers)
    )
    bridge.mark_sparse_worker(config)
    monkeypatch.setattr(bridge, "get_current_vllm_config_or_none", lambda: None)
    monkeypatch.setattr(bridge, "is_forward_context_available", lambda: True)
    context = SimpleNamespace(no_compile_layers=layers)
    monkeypatch.setattr(bridge, "get_forward_context", lambda: context)
    call = bridge._glm_only(lambda x: x - 1, lambda x: x + 1)
    compiled = torch._dynamo.optimize("eager", nopython=True)(call)
    x = torch.tensor(0)
    assert compiled(x).item() == 1
    context.no_compile_layers = {"indexer": torch.nn.Identity()}
    assert compiled(x).item() == -1


def test_sparse_backend_preserves_vllm_module_and_maps_padded_indices(monkeypatch):
    from vllm.v1.attention.backends.mla import flashmla_sparse
    from vllm.v1.attention.ops import flashmla

    from vllm_fl.attention import sparse_mla
    from vllm_fl.dispatch import (
        BackendImplKind,
        OpImpl,
        OpManager,
        SelectionPolicy,
        get_policy,
        policy_context,
    )

    assert flashmla_sparse.flash_mla_sparse_fwd is flashmla.flash_mla_sparse_fwd
    inputs = []

    def global_topk(local, requests, table, block_size):
        inputs.append(local)
        return mla_ops.compute_global_topk_indices_and_lens(
            local, requests, table, block_size
        )

    received = []

    def sparse(q, kv, indices, scale, topk_length):
        received.append((indices[:, 0], topk_length))
        return q, None, None

    attempts = []

    def unsupported(*args, **kwargs):
        attempts.append("flagos")
        raise NotImplementedError

    op = "flash_mla_sparse_fwd"
    manager = OpManager()
    monkeypatch.setattr(manager, "ensure_initialized", lambda: None)
    monkeypatch.setattr(sparse_mla, "get_sparse_manager", lambda: manager)
    manager.registry.register_impl(
        OpImpl(
            "compute_global_topk_indices_and_lens",
            "reference.torch",
            BackendImplKind.REFERENCE,
            global_topk,
        )
    )
    manager.registry.register_many(
        [
            OpImpl(op, "default.flagos", BackendImplKind.DEFAULT, unsupported),
            OpImpl(
                op, "vendor.test", BackendImplKind.VENDOR, pytest.fail, vendor="test"
            ),
            OpImpl(op, "reference.torch", BackendImplKind.REFERENCE, sparse),
        ]
    )
    layer = sparse_mla.SparseMLAFLImpl.__new__(sparse_mla.SparseMLAFLImpl)
    layer._excluded_vendors = ("test",)
    layer.topk_indices_buffer = torch.tensor(
        [[0, 3, -1, 4], [1, 2, 4, -1]], dtype=torch.int32
    )
    layer.softmax_scale = 1.0
    meta = SimpleNamespace(
        req_id_per_token=torch.tensor([1, 0]),
        block_table=torch.tensor([[2, 1], [1, 3]], dtype=torch.int32),
        block_size=2,
    )
    q = torch.ones(2, 1, 8)
    with policy_context(
        SelectionPolicy.from_dict(
            per_op_order={op: ["flagos", "vendor:test", "reference"]}
        )
    ):
        for _ in range(2):
            out, _ = layer.forward_mqa(q, torch.ones(4, 2, 8), meta, None)
            assert "test" not in get_policy().deny_vendors
    assert attempts == ["flagos"] and len(received) == 2
    assert out is q and inputs[0].max() == 3
    torch.testing.assert_close(
        received[0][0],
        torch.tensor([[2, 7, -1, -1], [5, 2, -1, -1]], dtype=torch.int32),
    )
    torch.testing.assert_close(received[0][1], torch.tensor([2, 2], dtype=torch.int32))


@pytest.mark.parametrize("speculative", [False, True])
def test_sparse_layer_requires_batch_invariant_vendor_for_speculation(
    monkeypatch, speculative
):
    from vllm_fl.attention import sparse_mla

    config = SimpleNamespace(speculative_config=object() if speculative else None)
    monkeypatch.setattr(sparse_mla.FlashMLASparseImpl, "__init__", lambda self: None)
    monkeypatch.setattr(sparse_mla, "get_current_vllm_config", lambda: config)
    impls = [
        SimpleNamespace(vendor=None, fn=SimpleNamespace()),
        SimpleNamespace(
            vendor="test_dtk", fn=SimpleNamespace(supports_batch_invariance=False)
        ),
        SimpleNamespace(vendor="unknown", fn=SimpleNamespace()),
        SimpleNamespace(
            vendor="other", fn=SimpleNamespace(supports_batch_invariance=True)
        ),
    ]
    monkeypatch.setattr(
        sparse_mla,
        "get_sparse_manager",
        lambda: SimpleNamespace(resolve_candidates=lambda _: impls),
    )
    assert sparse_mla.SparseMLAFLImpl()._excluded_vendors == (
        ("test_dtk", "unknown") if speculative else ()
    )
