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


def test_varlen_route_rejects_cpu_inputs_and_maps_params():
    from vllm_fl.patches import musa_flash_attn

    assert patch._route_varlen_to_flaggems() is musa_flash_attn._UNHANDLED
    q = torch.zeros(1, 20, 64, dtype=torch.float16)
    out = torch.empty_like(q)
    cu_q = torch.zeros(2, dtype=torch.int32)
    assert (
        patch._route_varlen_to_flaggems(
            q=q,
            k=q,
            v=q,
            out=out,
            cu_seqlens_q=cu_q,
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
