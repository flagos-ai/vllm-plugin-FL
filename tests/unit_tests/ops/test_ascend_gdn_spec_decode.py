# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

"""Exercise the eager GDN cache contract independently of the numerical ops."""

from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(scope="module")
def gdn():
    pytest.importorskip("vllm")
    from vllm.platforms import current_platform

    if current_platform.device_type != "npu":
        pytest.skip("Ascend GDN requires the NPU attention backend")
    from vllm_fl.dispatch.backends.vendor.ascend.impl import gdn

    return gdn


@pytest.fixture
def batch(gdn, monkeypatch):
    # Rows verify three and one tokens respectively, around a two-token prefill.
    meta = SimpleNamespace(
        spec_sequence_masks=torch.tensor([True, False, True]),
        num_spec_decodes=2,
        spec_query_start_loc=torch.tensor([0, 3, 4]),
        spec_state_indices_tensor=torch.tensor([[4, 2, 1], [3, 6, 7]]),
        num_accepted_tokens=torch.tensor([2, 3]),
        spec_token_indx=torch.tensor([0, 1, 2, 5]),
        non_spec_token_indx=torch.tensor([3, 4]),
        num_prefills=1,
        num_decodes=0,
        num_decode_tokens=0,
        non_spec_query_start_loc=torch.tensor([0, 2]),
        non_spec_state_indices_tensor=torch.tensor([5]),
        has_initial_state=torch.tensor([False]),
    )
    ctx = SimpleNamespace(attn_metadata={"test": meta})
    monkeypatch.setattr(gdn, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(gdn, "is_conv_state_dim_first", lambda: True)

    class Layer(gdn.AscendQwenGatedDeltaNetAttention):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.prefix = "test"
            self.enable_packed_recurrent_decode = True
            conv = torch.arange(32).reshape(8, 1, 4)
            ssm = torch.arange(8).reshape(8, 1, 1, 1)
            self.kv_cache = (conv, ssm)

        def _operator_kwargs(self):
            return {"conv_weights": torch.ones(1, 3)}

    x = torch.arange(10, 16).reshape(6, 1)
    return Layer(), meta, (x, x + 20, x + 10, torch.full_like(x.unsqueeze(-1), -1))


def test_ragged_checkpoints_and_mixed_prefill(batch, gdn, monkeypatch):
    layer, _, args = batch
    conv, ssm = layer.kv_cache

    def decode(x, a, b, lanes, history, state, out, **kwargs):
        assert kwargs["packed_beta"] is True
        assert torch.equal(a, x + 10)
        assert torch.equal(b, x + 20)
        out.copy_(state[lanes, :, :, 0])
        state[lanes, :, 0, 0] += x
        history[lanes, :, 0] = history[lanes, :, 1]
        history[lanes, :, 1] = x

    def prefill(x, a, b, slots, initial, history, state, out, **kwargs):
        assert slots.tolist() == [5] and not initial.item()
        assert history.size(-1) == 2
        out.copy_(x.unsqueeze(-1))

    monkeypatch.setattr(gdn, "_gdn_decode", decode)
    monkeypatch.setattr(gdn, "_gdn_prefill", prefill)
    layer._forward_core(*args)
    assert args[-1].flatten().tolist() == [2, 12, 23, 13, 14, 7]
    assert ssm.flatten().tolist() == [0, 35, 23, 22, 12, 5, 6, 7]
    assert conv[4].flatten().tolist() == [18, 10, 11, 12]
    assert conv[3].flatten().tolist() == [15, 15, 14, 15]
    assert conv[0].flatten().tolist() == [0, 1, 2, 3]


def test_invalid_capacity_precedes_any_write(batch, gdn, monkeypatch):
    layer, meta, args = batch
    meta.spec_query_start_loc = torch.tensor([0, 1, 5])
    monkeypatch.setattr(
        gdn, "_gdn_decode", lambda *a, **kw: pytest.fail("unexpected dispatch")
    )
    with pytest.raises(ValueError, match="capacity"):
        layer._forward_core(*args)


@pytest.mark.parametrize("accepted, slot", [(0, 3), (4, 3), (1, 0), (1, -1), (1, 8)])
def test_invalid_checkpoint_preserves_cache(batch, accepted, slot):
    layer, meta, args = batch
    meta.num_accepted_tokens[1] = accepted
    meta.spec_state_indices_tensor[1, 0] = slot
    before = [state.clone() for state in layer.kv_cache]
    with pytest.raises(ValueError, match="offset|slot"):
        layer._forward_core(*args)
    for original, actual in zip(before, layer.kv_cache):
        assert torch.equal(original, actual)


def test_decode_failure_is_not_retried(batch, gdn, monkeypatch):
    layer, _, args = batch
    calls = []

    def fail(x, a, b, lanes, history, state, out, **kwargs):
        calls.append(x.clone())
        state.fill_(99)
        raise RuntimeError("decode failed")

    monkeypatch.setattr(gdn, "_gdn_decode", fail)
    with pytest.raises(RuntimeError, match="decode failed"):
        layer._forward_core(*args)
    assert len(calls) == 1
    assert layer.kv_cache[1].flatten().tolist() == list(range(8))


@pytest.mark.parametrize("drafts", [1, 3])
def test_uniform_verification_uses_per_request_acceptance(
    batch, gdn, monkeypatch, drafts
):
    layer, meta, _ = batch
    length = drafts + 1
    meta.num_prefills = 0
    meta.spec_sequence_masks = torch.tensor([True, True])
    meta.spec_query_start_loc = torch.tensor([0, length, 2 * length])
    meta.spec_state_indices_tensor = torch.arange(1, 2 * length + 1).view(2, length)
    meta.num_accepted_tokens = torch.tensor([1, length])
    meta.spec_token_indx = torch.arange(2 * length, dtype=torch.int32)
    # Non-contiguous channel-first view of a dimension-last cache.
    conv = torch.arange((2 * length + 1) * (length + 1) * 2).reshape(
        2 * length + 1, length + 1, 2
    )
    state = torch.arange(2 * length + 1).view(-1, 1, 1, 1)
    layer.kv_cache = conv, state
    layer.enable_packed_recurrent_decode = False
    monkeypatch.setattr(gdn, "is_conv_state_dim_first", lambda: False)
    saved = conv.clone()
    x = torch.arange(2 * length).view(-1, 1).expand(-1, 2) + 100
    out = torch.full((2 * length, 1, 1), -1)

    def decode(x, a, b, lanes, history, ssm, output, **kwargs):
        assert kwargs["packed_beta"] is False
        assert lanes.tolist() == [1, 2]
        output.copy_(ssm[lanes, :, :, 0])
        ssm[lanes, :, 0, 0] = x[:, :1]
        history[lanes, :, 0] = history[lanes, :, 1]
        history[lanes, :, 1] = x

    monkeypatch.setattr(gdn, "_gdn_decode", decode)
    layer._forward_core(x, x, x, out)
    assert torch.equal(conv[0], saved[0])
    assert state[0].item() == 0
    for row, accepted in enumerate([1, length]):
        base = 1 + row * length
        tokens = slice(base - 1, base + length - 1)
        assert torch.equal(conv[base, 0], saved[base, accepted])
        assert torch.equal(conv[base, 1:], x[tokens])
        assert torch.equal(state[base : base + length].flatten(), x[tokens, 0])
        assert out[base - 1].item() == base + accepted - 1
        assert torch.equal(out[base : base + length - 1, 0, 0], x[tokens][:-1, 0])
