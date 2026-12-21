# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import types

import pytest
import torch

from vllm_fl.patches import musa_whisper_coverage as patch


@pytest.fixture(autouse=True)
def _fake_musa(monkeypatch):
    monkeypatch.setattr(
        patch,
        "_is_musa_tensor",
        lambda value: isinstance(value, torch.Tensor),
    )
    monkeypatch.setattr(
        patch,
        "_is_musa_half_tensor",
        lambda value: isinstance(value, torch.Tensor) and value.dtype == torch.float16,
    )


def test_addmm_eligibility_requires_target_shapes_and_alpha():
    input_tensor = torch.zeros(1500, 1280, dtype=torch.float16)
    weight = torch.zeros(1280, 1280, dtype=torch.float16)
    bias = torch.zeros(1280, dtype=torch.float16)
    assert patch._is_eligible_linear_addmm(input_tensor, weight, bias)
    assert patch._is_eligible_addmm_ops(
        (bias, input_tensor, weight), {"beta": 1, "alpha": 1}
    )
    assert not patch._is_eligible_addmm_ops(
        (bias, input_tensor, weight), {"beta": 1, "alpha": 2}
    )
    assert not patch._is_eligible_linear_addmm(input_tensor[:10], weight, bias)


def test_addmm_eligibility_handles_positional_beta_alpha():
    bias = torch.zeros(1280, dtype=torch.float16)
    mat1 = torch.zeros(1500, 1280, dtype=torch.float16)
    mat2 = torch.zeros(1280, 1280, dtype=torch.float16)
    assert patch._is_eligible_addmm_ops((bias, mat1, mat2, 1, 1), {})
    assert not patch._is_eligible_addmm_ops((bias, mat1, mat2, 2, 1), {})
    assert not patch._is_eligible_addmm_ops((bias, mat1, mat2), {"other": 1})


def test_gems_addmm_impl_passes_positional_beta_alpha_as_keywords(monkeypatch):
    import flag_gems

    bias = torch.zeros(1280, dtype=torch.float16)
    mat1 = torch.zeros(1500, 1280, dtype=torch.float16)
    mat2 = torch.zeros(1280, 1280, dtype=torch.float16)
    calls = []

    def fake_addmm(*args, **kwargs):
        calls.append((args, kwargs))
        return mat1

    monkeypatch.setattr(flag_gems, "addmm", fake_addmm)
    assert patch._gems_addmm_impl((bias, mat1, mat2, 1, 1), {}) is mat1
    assert calls == [((bias, mat1, mat2), {"beta": 1, "alpha": 1})]


def test_patch_has_no_direct_flag_gems_imports():
    import inspect

    assert "import flag_gems" not in inspect.getsource(patch)


def test_whisper_dispatch_ops_use_cached_op_without_retry(monkeypatch):
    import vllm_fl.dispatch as dispatch
    from vllm_fl.dispatch import CachedOp

    expected = {
        "whisper_encoder_add",
        "whisper_encoder_addmm",
        "whisper_encoder_layer_norm",
        "whisper_encoder_sdpa",
        "whisper_flash_attn_varlen",
    }
    assert set(patch._WHISPER_DISPATCH_OPS) == expected
    for op_name, cached_op in patch._WHISPER_DISPATCH_OPS.items():
        assert isinstance(cached_op, CachedOp), op_name
        assert cached_op._retry_on_error is False, op_name
        assert cached_op in dispatch._CACHED_OPS, op_name

    calls = []

    class FakeOp:
        def __call__(self, *args, **kwargs):
            calls.append((args, kwargs))
            return "sentinel"

    monkeypatch.setitem(patch._WHISPER_DISPATCH_OPS, "whisper_encoder_add", FakeOp())
    assert patch._dispatch_call("whisper_encoder_add", 1, 2, alpha=1) == "sentinel"
    assert calls == [((1, 2), {"alpha": 1})]


def test_gems_add_impl_materializes_and_dispatches(monkeypatch):
    calls = []

    def fake_dispatch(op_name, *args, **kwargs):
        calls.append((op_name, args, kwargs))
        return args[0]

    monkeypatch.setattr(patch, "_dispatch_call", fake_dispatch)
    storage = torch.zeros(1, 8, 16, dtype=torch.float16)
    noncontiguous = storage.transpose(1, 2)
    other = torch.zeros(1, 16, 8, dtype=torch.float16)
    assert not noncontiguous.is_contiguous()

    result = patch._gems_add_impl((noncontiguous, other), {})
    assert result is calls[0][1][0]
    assert calls[0][0] == "whisper_encoder_add"
    assert calls[0][1][0].is_contiguous()
    assert calls[0][2] == {"alpha": 1}


def test_position_weight_preserves_parameter_contract():
    module = torch.nn.Embedding(8, 4)
    module.weight = patch._PositionWeight(module.weight.detach())
    assert dict(module.named_parameters())["weight"] is module.weight
    module.load_state_dict({"weight": torch.ones(8, 4)})
    torch.testing.assert_close(
        module.weight.as_subclass(torch.Tensor), torch.ones(8, 4)
    )


def test_position_weight_slice_routes_only_positional_add(monkeypatch):
    calls = []

    def fake_via_dispatch(left, right):
        calls.append((left, right))
        return left + right

    monkeypatch.setattr(patch, "_gems_add_via_dispatch", fake_via_dispatch)
    weight = patch._PositionWeight(torch.randn(16, 8, dtype=torch.float16))
    embeds = torch.randn(1, 16, 8, dtype=torch.float16)
    residual = torch.randn_like(embeds)
    position_slice = weight[:16]
    assert isinstance(position_slice, patch._PositionWeightSlice)

    positioned = embeds + position_slice
    unrelated = embeds + residual

    assert len(calls) == 1
    assert calls[0][0] is embeds
    torch.testing.assert_close(positioned, embeds + weight.as_subclass(torch.Tensor))
    torch.testing.assert_close(unrelated, embeds + residual)


def test_make_encoder_forward_preserves_upstream_body(monkeypatch):
    calls = []

    def fake_via_dispatch(left, right):
        calls.append("whisper_encoder_add")
        return left + right

    monkeypatch.setattr(patch, "_gems_add_via_dispatch", fake_via_dispatch)

    class MiniEncoder:
        def __init__(self):
            self.embed_positions = types.SimpleNamespace(
                weight=torch.randn(8, 4, dtype=torch.float16)
            )
            self.body_calls = 0

        def forward(self, features):
            self.body_calls += 1
            embeds = features.transpose(-1, -2)
            return (embeds + self.embed_positions.weight[: embeds.size(-2), :]).to(
                embeds.dtype
            )

    original = MiniEncoder.forward
    MiniEncoder.forward = patch._make_encoder_forward(original)
    encoder = MiniEncoder()
    features = torch.randn(1, 4, 8, dtype=torch.float16)
    output = encoder.forward(features)

    assert encoder.body_calls == 1
    assert isinstance(encoder.embed_positions.weight, patch._PositionWeight)
    assert calls == ["whisper_encoder_add"]
    with torch._C._DisableTorchDispatch():
        expected = (
            features.transpose(-1, -2)
            + encoder.embed_positions.weight.as_subclass(torch.Tensor)[:8, :]
        ).to(features.dtype)
    torch.testing.assert_close(output, expected)


def test_install_encoder_layer_norm_site_is_instance_scoped(monkeypatch):
    calls = []

    def fake_dispatch(op_name, *args, **kwargs):
        calls.append(op_name)
        input_tensor, normalized_shape, weight, bias, eps = args
        with torch._C._DisableTorchDispatch():
            output = torch.nn.functional.layer_norm(
                input_tensor, normalized_shape, weight, bias, eps
            )
        stats = input_tensor.new_ones((1,), dtype=torch.float32)
        return output, stats, stats

    monkeypatch.setattr(patch, "_dispatch_call", fake_dispatch)
    encoder = types.SimpleNamespace(layer_norm=torch.nn.LayerNorm(8).half())
    other_layer_norm = torch.nn.LayerNorm(8).half()

    assert patch._install_encoder_layer_norm_site(encoder)
    assert getattr(encoder.layer_norm.forward, patch._PATCH_MARK, False)
    assert not getattr(other_layer_norm.forward, patch._PATCH_MARK, False)

    hidden = torch.randn(1, 4, 8, dtype=torch.float16)
    output = encoder.layer_norm(hidden)
    assert calls == ["whisper_encoder_layer_norm"]
    with torch._C._DisableTorchDispatch():
        expected = torch.nn.functional.layer_norm(
            hidden,
            encoder.layer_norm.normalized_shape,
            encoder.layer_norm.weight,
            encoder.layer_norm.bias,
            encoder.layer_norm.eps,
        )
    torch.testing.assert_close(output, expected)


def test_gems_layer_norm_routes_through_flag_gems(monkeypatch):
    import flag_gems

    calls = []

    def fake_native_layer_norm(
        input, normalized_shape, weight=None, bias=None, eps=1e-5
    ):
        calls.append((tuple(input.shape), tuple(normalized_shape), eps))
        return (
            input,
            input.new_empty((1,), dtype=torch.float32),
            input.new_empty((1,), dtype=torch.float32),
        )

    monkeypatch.setattr(flag_gems, "native_layer_norm", fake_native_layer_norm)
    layer_norm = torch.nn.LayerNorm(1280).to(torch.float16)
    hidden = torch.randn(1500, 1280, dtype=torch.float16)
    output = patch._gems_layer_norm_forward(layer_norm, hidden)
    assert output.shape == hidden.shape
    assert calls == [((1500, 1280), (1280,), layer_norm.eps)]


def test_encoder_sdpa_eligibility_checks_causal_and_debug_mask():
    # _is_eligible_encoder_sdpa expects [B, S, H, D] inputs from view_qkv_to_4d.
    query = torch.zeros(1, 1500, 20, 64, dtype=torch.float16)
    key = torch.zeros_like(query)
    value = torch.zeros_like(query)
    assert patch._is_eligible_encoder_sdpa(
        (query, key, value, None, 0.0, False, False), {}
    )
    assert not patch._is_eligible_encoder_sdpa(
        (query, key, value, None, 0.0, True, False), {}
    )
    assert not patch._is_eligible_encoder_sdpa(
        (query, key, value, None, 0.0, False, True), {}
    )


def test_gems_sdpa_impl_forwards_arguments_and_preserves_schema(monkeypatch):
    from flag_gems.ops import attention as gems_attention

    calls = []
    query = torch.zeros(1, 2, 4, 8, dtype=torch.float16)
    key = torch.zeros_like(query)
    value = torch.zeros_like(query)
    expected = torch.ones_like(query)
    lse = torch.zeros(1, 2, 4, dtype=torch.float32)

    def fake_sdpa(*args):
        calls.append(args)
        return expected, lse

    monkeypatch.setattr(
        gems_attention, "scaled_dot_product_attention_forward", fake_sdpa
    )
    output, out_lse, debug_mask, rng_state = patch._gems_sdpa_impl(
        (query, key, value, None, 0.0, False, False), {"scale": 0.125}
    )

    assert output is expected
    assert out_lse is lse
    assert debug_mask.shape == (0,)
    assert rng_state.shape == (2,)
    assert calls == [(query, key, value, None, 0.0, False, 0.125, False)]


def test_varlen_route_rejects_cpu_inputs_and_maps_params(monkeypatch):
    from vllm_fl.patches import musa_flash_attn

    monkeypatch.setattr(
        patch,
        "_is_musa_tensor",
        lambda value: isinstance(value, torch.Tensor) and value.device.type == "musa",
    )
    monkeypatch.setattr(
        patch,
        "_is_musa_half_tensor",
        lambda value: isinstance(value, torch.Tensor)
        and value.device.type == "musa"
        and value.dtype == torch.float16,
    )
    monkeypatch.setattr(
        patch,
        "_dispatch_call",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("CPU varlen inputs must not reach dispatch")
        ),
    )

    assert patch._route_varlen_to_flaggems() is musa_flash_attn._UNHANDLED
    q = torch.zeros(1, 20, 64, dtype=torch.float16)
    out = torch.empty_like(q)
    cu = torch.tensor([0, 1], dtype=torch.int32)
    assert (
        patch._route_varlen_to_flaggems(
            q=q,
            k=q,
            v=q,
            out=out,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=1,
            max_seqlen_k=1,
        )
        is musa_flash_attn._UNHANDLED
    )
    assert patch._varlen_params((1, 2), {"causal": False}) == {
        "q": 1,
        "k": 2,
        "causal": False,
    }


def test_varlen_route_routes_batched_paged_attention(monkeypatch):
    from flag_gems.ops import attention as gems_attention

    batch = 4
    q = torch.zeros(batch, 20, 64, dtype=torch.float16)
    k = torch.zeros(16, 64, 20, 64, dtype=torch.float16)
    v = torch.zeros_like(k)
    out = torch.empty_like(q)
    block_table = torch.arange(batch * 3, dtype=torch.int32).reshape(batch, 3)
    seqused_k = torch.full((batch,), 128, dtype=torch.int32)
    cu_q = torch.arange(batch + 1, dtype=torch.int32)
    calls = []

    def fake_varlen(*args, **kwargs):
        calls.append((args, kwargs))
        return kwargs["out"]

    monkeypatch.setattr(gems_attention, "flash_attn_varlen_func", fake_varlen)
    result = patch._route_varlen_to_flaggems(
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=None,
        max_seqlen_q=1,
        max_seqlen_k=128,
        seqused_k=seqused_k,
        block_table=block_table,
        softmax_scale=0.125,
        causal=True,
        window_size=(-1, -1),
        num_splits=0,
    )

    assert result is out
    assert len(calls) == 1
    _, kwargs = calls[0]
    assert kwargs["block_table"] is block_table
    assert kwargs["seqused_k"] is seqused_k
    assert kwargs["cu_seqlens_k"] is None
    assert kwargs["out"] is out
    assert kwargs["fa_version"] == 2


def test_varlen_route_routes_batched_dense_attention(monkeypatch):
    from flag_gems.ops import attention as gems_attention

    batch = 3
    q = torch.zeros(batch * 2, 20, 64, dtype=torch.float16)
    k = torch.zeros_like(q)
    v = torch.zeros_like(q)
    out = torch.empty_like(q)
    cu = torch.tensor([0, 2, 4, 6], dtype=torch.int32)
    calls = []

    def fake_varlen(*args, **kwargs):
        calls.append(kwargs)
        return kwargs["out"]

    monkeypatch.setattr(gems_attention, "flash_attn_varlen_func", fake_varlen)
    assert (
        patch._route_varlen_to_flaggems(
            q=q,
            k=k,
            v=v,
            out=out,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=2,
            max_seqlen_k=2,
            softmax_scale=0.125,
            causal=True,
            window_size=None,
            num_splits=0,
        )
        is out
    )
    assert calls[0]["cu_seqlens_k"] is cu
    assert calls[0]["block_table"] is None
    assert calls[0]["seqused_k"] is None


def test_varlen_route_supports_paged_prefill_with_noncontiguous_rows(monkeypatch):
    from flag_gems.ops import attention as gems_attention

    batch = 3
    q = torch.zeros(6, 20, 64, dtype=torch.float16)
    k = torch.zeros(16, 64, 20, 64, dtype=torch.float16)
    v = torch.zeros_like(k)
    out = torch.empty_like(q)
    block_storage = torch.arange(batch * 5, dtype=torch.int32).reshape(batch, 5)
    block_table = block_storage[:, :3]
    assert block_table.stride(0) == 5
    seqused_k = torch.full((batch,), 128, dtype=torch.int32)
    cu_q = torch.tensor([0, 2, 4, 6], dtype=torch.int32)
    calls = []

    def fake_varlen(*args, **kwargs):
        calls.append(kwargs)
        return kwargs["out"]

    monkeypatch.setattr(gems_attention, "flash_attn_varlen_func", fake_varlen)
    assert (
        patch._route_varlen_to_flaggems(
            q=q,
            k=k,
            v=v,
            out=out,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=None,
            max_seqlen_q=2,
            max_seqlen_k=128,
            seqused_k=seqused_k,
            block_table=block_table,
            softmax_scale=0.125,
            causal=True,
            window_size=(-1, -1),
        )
        is out
    )
    assert calls[0]["block_table"] is block_table
    assert calls[0]["cu_seqlens_q"] is cu_q
    assert calls[0]["cu_seqlens_k"] is None


def test_varlen_route_falls_back_for_unsupported_kwargs(monkeypatch):
    from flag_gems.ops import attention as gems_attention

    from vllm_fl.patches import musa_flash_attn

    q = torch.zeros(2, 20, 64, dtype=torch.float16)
    k = torch.zeros(2, 20, 64, dtype=torch.float16)
    v = torch.zeros_like(k)
    out = torch.empty_like(q)
    cu = torch.arange(3, dtype=torch.int32)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("FlagGems should not be called for softcap")

    monkeypatch.setattr(gems_attention, "flash_attn_varlen_func", fail_if_called)
    assert (
        patch._route_varlen_to_flaggems(
            q=q,
            k=k,
            v=v,
            out=out,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=1,
            max_seqlen_k=1,
            softcap=0.1,
            window_size=(-1, -1),
        )
        is musa_flash_attn._UNHANDLED
    )


@pytest.mark.parametrize(
    "mutate",
    [
        "cu_q_int64",
        "q_noncontiguous",
        "window",
        "dense_batch_mismatch",
        "paged_capacity",
        "return_softmax_lse",
        "dropout",
    ],
)
def test_varlen_route_falls_back_for_invalid_layouts(monkeypatch, mutate):
    from flag_gems.ops import attention as gems_attention

    from vllm_fl.patches import musa_flash_attn

    batch = 2
    q = torch.zeros(batch, 20, 64, dtype=torch.float16)
    k = torch.zeros(8, 64, 20, 64, dtype=torch.float16)
    v = torch.zeros_like(k)
    out = torch.empty_like(q)
    block_table = torch.arange(batch * 2, dtype=torch.int32).reshape(batch, 2)
    seqused_k = torch.full((batch,), 64, dtype=torch.int32)
    cu_q = torch.arange(batch + 1, dtype=torch.int32)
    kwargs = {
        "q": q,
        "k": k,
        "v": v,
        "out": out,
        "cu_seqlens_q": cu_q,
        "cu_seqlens_k": None,
        "max_seqlen_q": 1,
        "max_seqlen_k": 64,
        "seqused_k": seqused_k,
        "block_table": block_table,
        "causal": True,
    }

    if mutate == "cu_q_int64":
        kwargs["cu_seqlens_q"] = cu_q.long()
    elif mutate == "q_noncontiguous":
        storage = torch.zeros(batch, 20, 128, dtype=torch.float16)
        kwargs["q"] = storage[..., ::2]
        kwargs["out"] = torch.empty_like(kwargs["q"])
    elif mutate == "window":
        kwargs["window_size"] = (1, 1)
    elif mutate == "dense_batch_mismatch":
        kwargs.update(
            k=torch.zeros_like(q),
            v=torch.zeros_like(q),
            block_table=None,
            seqused_k=None,
            cu_seqlens_k=torch.arange(batch + 2, dtype=torch.int32),
            max_seqlen_q=1,
            max_seqlen_k=1,
        )
    elif mutate == "paged_capacity":
        kwargs["max_seqlen_k"] = 129
    elif mutate == "return_softmax_lse":
        kwargs["return_softmax_lse"] = True
    elif mutate == "dropout":
        kwargs["dropout_p"] = 0.1

    def fail_if_called(*args, **kwargs):
        raise AssertionError(f"FlagGems should not be called for mutation {mutate}")

    monkeypatch.setattr(gems_attention, "flash_attn_varlen_func", fail_if_called)
    assert patch._route_varlen_to_flaggems(**kwargs) is musa_flash_attn._UNHANDLED


def test_is_whisper_model_checks_model_type_and_architecture():
    whisper_config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            hf_config=types.SimpleNamespace(
                model_type="whisper",
                architectures=["WhisperForConditionalGeneration"],
            )
        )
    )
    other_config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            hf_config=types.SimpleNamespace(
                model_type="llama", architectures=["LlamaForCausalLM"]
            )
        )
    )
    assert patch._is_whisper_model(whisper_config)
    assert not patch._is_whisper_model(other_config)


def test_maybe_apply_is_scoped_and_idempotent(monkeypatch):
    import vllm.platforms
    from vllm.model_executor.models import whisper

    from vllm_fl.patches import musa_flash_attn

    class FakeEncoder:
        def __init__(self):
            pass

        def forward(self, input_features):
            return input_features

    class FakeAttention:
        def _forward_sdpa(self, query, key, value, cu_seqlens=None):
            return query

    monkeypatch.setattr(
        vllm.platforms, "current_platform", types.SimpleNamespace(device_type="musa")
    )
    monkeypatch.setattr(whisper, "WhisperEncoder", FakeEncoder)
    monkeypatch.setattr(whisper, "WhisperEncoderAttention", FakeAttention)
    monkeypatch.setattr(musa_flash_attn, "_varlen_override", None)
    monkeypatch.setattr(patch, "_musa_sdpa_op_available", lambda: True)

    vllm_config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            hf_config=types.SimpleNamespace(
                model_type="whisper", architectures=["WhisperForConditionalGeneration"]
            )
        )
    )
    assert patch.maybe_apply_musa_whisper_coverage_patch(vllm_config)
    first_init = FakeEncoder.__init__
    first_forward = FakeEncoder.forward
    first_sdpa = FakeAttention._forward_sdpa
    assert patch.maybe_apply_musa_whisper_coverage_patch(vllm_config)
    assert FakeEncoder.__init__ is first_init
    assert FakeEncoder.forward is first_forward
    assert FakeAttention._forward_sdpa is first_sdpa
    assert getattr(first_init, patch._PATCH_MARK, False)
    assert getattr(first_forward, patch._PATCH_MARK, False)
    assert getattr(first_sdpa, patch._PATCH_MARK, False)


def test_maybe_apply_rolls_back_on_failure(monkeypatch):
    import vllm.platforms
    from vllm.model_executor.models import whisper

    from vllm_fl.patches import musa_flash_attn

    class FakeEncoder:
        def __init__(self):
            pass

        def forward(self, input_features):
            return input_features

    class FakeAttention:
        def _forward_sdpa(self, query, key, value, cu_seqlens=None):
            return query

    original_init = FakeEncoder.__init__
    original_forward = FakeEncoder.forward
    original_sdpa = FakeAttention._forward_sdpa
    monkeypatch.setattr(
        vllm.platforms, "current_platform", types.SimpleNamespace(device_type="musa")
    )
    monkeypatch.setattr(whisper, "WhisperEncoder", FakeEncoder)
    monkeypatch.setattr(whisper, "WhisperEncoderAttention", FakeAttention)
    monkeypatch.setattr(musa_flash_attn, "_varlen_override", None)
    monkeypatch.setattr(patch, "_musa_sdpa_op_available", lambda: True)
    monkeypatch.setattr(
        patch,
        "_make_whisper_encoder_sdpa_forward",
        lambda *args: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    vllm_config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            hf_config=types.SimpleNamespace(
                model_type="whisper", architectures=["WhisperForConditionalGeneration"]
            )
        )
    )
    with pytest.raises(RuntimeError, match="boom"):
        patch.maybe_apply_musa_whisper_coverage_patch(vllm_config)
    assert FakeEncoder.__init__ is original_init
    assert FakeEncoder.forward is original_forward
    assert FakeAttention._forward_sdpa is original_sdpa
    assert musa_flash_attn._varlen_override is None


def test_maybe_apply_skips_only_missing_musa_sdpa_operator(monkeypatch):
    import vllm.platforms
    from vllm.model_executor.models import whisper

    from vllm_fl.patches import musa_flash_attn

    class FakeEncoder:
        def forward(self, input_features):
            return input_features

    class FakeAttention:
        def _forward_sdpa(self, query, key, value, cu_seqlens=None):
            return query

    monkeypatch.setattr(
        vllm.platforms, "current_platform", types.SimpleNamespace(device_type="musa")
    )
    monkeypatch.setattr(whisper, "WhisperEncoder", FakeEncoder)
    monkeypatch.setattr(whisper, "WhisperEncoderAttention", FakeAttention)
    monkeypatch.setattr(musa_flash_attn, "_varlen_override", None)
    monkeypatch.setattr(patch, "_musa_sdpa_op_available", lambda: False)
    original_forward = FakeEncoder.forward
    original_sdpa = FakeAttention._forward_sdpa
    vllm_config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            hf_config=types.SimpleNamespace(
                model_type="whisper", architectures=["WhisperForConditionalGeneration"]
            )
        )
    )

    assert patch.maybe_apply_musa_whisper_coverage_patch(vllm_config) is True
    assert FakeEncoder.forward is not original_forward
    assert getattr(FakeEncoder.forward, patch._PATCH_MARK, False)
    assert getattr(FakeEncoder.__init__, patch._PATCH_MARK, False)
    assert FakeAttention._forward_sdpa is original_sdpa
    assert musa_flash_attn._varlen_override is patch._route_varlen_to_flaggems
