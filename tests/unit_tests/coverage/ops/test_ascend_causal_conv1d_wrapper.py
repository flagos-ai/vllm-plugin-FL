# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU coverage tests for the Ascend causal-conv1d wrapper.

``vllm_fl/dispatch/backends/vendor/ascend/impl/causal_conv1d.py`` exposes a
PyTorch reference (``causal_conv1d_ref``), a prefill wrapper
(``causal_conv1d_fn``) and the decode/update wrapper
(``causal_conv1d_update_npu``) around an NPU Triton kernel.

The Triton kernel and the ``vllm`` boundary are external; the reference and
the wrapper argument/validation logic run unmodified on plain CPU tensors.
The real module is loaded through ``spec_from_file_location`` under stubbed
``triton``/``vllm`` modules, and the kernel launch is replaced by a recorder
so the argument packing (tiling, activation flags, varlen/spec switches) is
asserted without an accelerator.
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

_SOURCE = (
    Path(__file__).resolve().parents[4]
    / "vllm_fl/dispatch/backends/vendor/ascend/impl/causal_conv1d.py"
)
_FQ = "vllm_fl.dispatch.backends.vendor.ascend.impl.causal_conv1d"

_PAD_SLOT_ID = -1
_NULL_BLOCK_ID = 0


class _KernelRecorder:
    """Stand-in for the Triton kernel: records every ``[...](...)`` launch."""

    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append((grid, args, kwargs))
            return None

        return launch


@pytest.fixture
def conv(monkeypatch):
    """Load the real causal_conv1d module under stubbed triton/vllm."""
    tl = types.ModuleType("triton.language")
    tl.constexpr = "constexpr"
    tl.int32 = "int32"
    tl.int64 = "int64"
    tl.float16 = "float16"
    tl.float32 = "float32"

    triton = types.ModuleType("triton")
    triton.__path__ = []

    def jit(fn=None, **kwargs):
        if fn is not None:
            return fn
        return lambda f: f

    triton.jit = jit
    triton.language = tl
    triton.next_power_of_2 = lambda n: 1 << (max(1, n - 1)).bit_length()
    triton.cdiv = lambda a, b: -(-a // b)

    utils = types.ModuleType("vllm.v1.attention.backends.utils")
    utils.NULL_BLOCK_ID = _NULL_BLOCK_ID
    utils.PAD_SLOT_ID = _PAD_SLOT_ID
    for name in (
        "vllm",
        "vllm.v1",
        "vllm.v1.attention",
        "vllm.v1.attention.backends",
        "vllm.v1.attention.backends.utils",
    ):
        module = types.ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", tl)
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.utils", utils)

    spec = importlib.util.spec_from_file_location(_FQ, _SOURCE)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, _FQ, module)
    spec.loader.exec_module(module)

    recorder = _KernelRecorder()
    monkeypatch.setattr(module, "_causal_conv1d_update_kernel_npu_tiled", recorder)
    module._kernel = recorder
    return module


def _ref_pair(x, weight, bias=None, state=None, activation=None):
    """Independent reference for a single sequence via explicit arithmetic."""

    dim, width = weight.shape
    seqlen = x.shape[-1]
    if state is None:
        padded = torch.cat([torch.zeros(dim, width - 1, dtype=x.dtype), x], dim=-1)
    else:
        padded = torch.cat([state, x], dim=-1)
    out = torch.zeros(dim, seqlen, dtype=x.dtype)
    for t in range(seqlen):
        acc = torch.zeros(dim, dtype=x.dtype)
        if bias is not None:
            acc = acc + bias
        for k in range(width):
            acc = acc + weight[:, k] * padded[:, t + k]
        out[:, t] = acc
    if activation in ("silu", "swish"):
        out = torch.nn.functional.silu(out)
    return out


class TestCausalConv1dRef:
    def test_invalid_activation(self, conv):
        x = torch.zeros(1, 2, 3)
        weight = torch.zeros(2, 2)
        with pytest.raises(NotImplementedError):
            conv.causal_conv1d_ref(x, weight, activation="relu")

    def test_no_activation_with_bias(self, conv):
        x = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])
        weight = torch.tensor([[1.0, 10.0], [2.0, 20.0]])
        bias = torch.tensor([0.5, -0.5])
        out, final = conv.causal_conv1d_ref(x, weight, bias, activation=None)
        expected = _ref_pair(x.squeeze(0), weight, bias, activation=None).unsqueeze(0)
        assert torch.allclose(out, expected)
        assert final is None

    def test_silu_activation_without_bias(self, conv):
        x = torch.tensor([[[1.0, -2.0, 0.5]]])
        weight = torch.tensor([[1.0, 2.0]])
        out, _ = conv.causal_conv1d_ref(x, weight, activation="swish")
        expected = _ref_pair(x.squeeze(0), weight, activation="swish").unsqueeze(0)
        assert torch.allclose(out, expected)

    def test_initial_states_and_final_states_out(self, conv):
        x = torch.tensor([[[1.0, 2.0, 3.0]]])
        weight = torch.tensor([[2.0, 3.0]])
        state = torch.tensor([[[4.0]]])
        final_out = torch.zeros(1, 1, 1)
        out, final = conv.causal_conv1d_ref(
            x,
            weight,
            initial_states=state,
            return_final_states=True,
            final_states_out=final_out,
            activation=None,
        )
        expected = _ref_pair(
            x.squeeze(0), weight, state=state.squeeze(0), activation=None
        ).unsqueeze(0)
        assert torch.allclose(out, expected)
        assert final is final_out
        assert final_out.item() == 3.0

    def test_final_states_allocated(self, conv):
        x = torch.tensor([[[1.0, 2.0, 3.0]]])
        weight = torch.tensor([[2.0, 3.0]])
        _, final = conv.causal_conv1d_ref(
            x, weight, return_final_states=True, activation=None
        )
        assert final is not None
        assert final.item() == 3.0


class TestCausalConv1dFn:
    def _args(self):
        weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        conv_states = torch.zeros(2, 2, 1)
        qsl = torch.tensor([0, 2, 3], dtype=torch.int32)
        return x, weight, None, conv_states, qsl

    def test_prefix_cache_args_rejected(self, conv):
        x, weight, bias, states, qsl = self._args()
        with pytest.raises(NotImplementedError):
            conv.causal_conv1d_fn(
                x, weight, bias, states, qsl, block_idx_first_scheduled_token=1
            )

    def test_block_align_rejected(self, conv):
        x, weight, bias, states, qsl = self._args()
        with pytest.raises(NotImplementedError):
            conv.causal_conv1d_fn(x, weight, bias, states, qsl, block_size_to_align=16)

    def test_multi_state_per_sequence_rejected(self, conv):
        x, weight, bias, states, qsl = self._args()
        with pytest.raises(NotImplementedError):
            conv.causal_conv1d_fn(
                x, weight, bias, states, qsl, cache_indices=torch.zeros(1, 2)
            )

    def test_invalid_activation(self, conv):
        x, weight, bias, states, qsl = self._args()
        with pytest.raises(NotImplementedError):
            conv.causal_conv1d_fn(x, weight, bias, states, qsl, activation="relu")

    def test_varlen_with_initial_state(self, conv):
        x, weight, bias, states, qsl = self._args()
        states = torch.zeros(3, 2, 1)
        cache_indices = torch.tensor([1, 2], dtype=torch.int32)
        has_initial_state = torch.tensor([True, False])
        expected_states = states.clone()
        out = conv.causal_conv1d_fn(
            x,
            weight,
            bias,
            states,
            qsl,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            activation=None,
        )
        first = _ref_pair(
            x[:, 0:2],
            weight,
            bias,
            state=expected_states[1][:, :1],
            activation=None,
        )
        second = _ref_pair(x[:, 2:3], weight, bias, activation=None)
        assert torch.allclose(out[:, 0:2], first)
        assert torch.allclose(out[:, 2:3], second)
        assert torch.allclose(states[1][:, :1], torch.tensor([[2.0], [5.0]]))

    def test_pad_slot_is_skipped(self, conv):
        x, weight, bias, states, qsl = self._args()
        cache_indices = torch.tensor([_PAD_SLOT_ID, 1], dtype=torch.int32)
        out = conv.causal_conv1d_fn(
            x,
            weight,
            bias,
            states,
            qsl,
            cache_indices=cache_indices,
            activation=None,
        )
        assert torch.equal(out[:, 0:2], torch.zeros(2, 2))
        assert torch.allclose(
            out[:, 2:3], _ref_pair(x[:, 2:3], weight, bias, activation=None)
        )

    def test_zero_length_sequence_skipped(self, conv):
        weight = torch.tensor([[1.0, 2.0]])
        x = torch.tensor([[1.0, 2.0]])
        states = torch.zeros(2, 1, 1)
        qsl = torch.tensor([0, 0, 2], dtype=torch.int32)
        out = conv.causal_conv1d_fn(x, weight, None, states, qsl, activation=None)
        assert torch.equal(out[:, 0:0], torch.zeros(1, 0))
        assert torch.allclose(out[:, 0:2], _ref_pair(x, weight, activation=None))

    def test_true_activation_and_noncontiguous_input(self, conv):
        weight = torch.tensor([[1.0, 2.0]])
        base = torch.tensor([[1.0, 0.0, 2.0, 0.0, 3.0, 0.0]])
        x = base[:, ::2]
        assert x.stride(-1) == 2
        states = torch.zeros(1, 1, 1)
        qsl = torch.tensor([0, 3], dtype=torch.int32)
        out = conv.causal_conv1d_fn(x, weight, None, states, qsl, activation=True)
        assert torch.allclose(out, _ref_pair(x, weight, activation="silu"))


class TestCausalConv1dUpdate:
    def _state(self, num, dim, width=4):
        return torch.zeros(num, dim, width - 1)

    def _call(self, conv, **overrides):
        dim = overrides.pop("dim", 8)
        batch = overrides.pop("batch", 2)
        width = overrides.pop("width", 4)
        x = torch.randn(batch, dim)
        weight = torch.randn(dim, width)
        bias = torch.randn(dim)
        state = self._state(batch, dim, width)
        kwargs = dict(
            x=x,
            conv_state=state,
            weight=weight,
            bias=bias,
            activation=None,
        )
        kwargs.update(overrides)
        if kwargs.get("query_start_loc") is not None:
            tokens = int(kwargs["query_start_loc"][-1])
            kwargs["x"] = torch.randn(tokens, dim)
        out = conv.causal_conv1d_update_npu(**kwargs)
        return out, state, weight, bias, kwargs

    def test_decode_default(self, conv):
        out, _, weight, _, kwargs = self._call(conv)
        assert out.shape == (2, 8)
        launch = conv._kernel.launches[-1][2]
        assert launch["KERNEL_WIDTH"] == 4
        assert launch["BLOCK_N"] == 256
        assert launch["T_CHUNK"] == 48
        assert launch["B_TILE"] == 1
        assert launch["IS_VARLEN"] is False
        assert launch["SILU_ACTIVATION"] is False

    def test_bool_activation_true(self, conv):
        _, _, _, _, _ = self._call(conv, activation=True)
        assert conv._kernel.launches[-1][2]["SILU_ACTIVATION"] is True

    def test_bool_activation_false(self, conv):
        _, _, _, _, _ = self._call(conv, activation=False)
        assert conv._kernel.launches[-1][2]["SILU_ACTIVATION"] is False

    def test_invalid_activation_asserts(self, conv):
        with pytest.raises(AssertionError):
            self._call(conv, activation="relu")

    def test_out_shape_mismatch(self, conv):
        with pytest.raises(ValueError):
            self._call(conv, out=torch.zeros(3, 8))

    def test_out_dtype_mismatch(self, conv):
        with pytest.raises(ValueError):
            self._call(conv, out=torch.zeros(2, 8, dtype=torch.float64))

    def test_out_provided(self, conv):
        out = torch.zeros(2, 8)
        result, _, _, _, _ = self._call(conv, out=out)
        assert torch.equal(result, out)
        assert result.shape == out.shape

    def test_validate_data_valid(self, conv):
        dim, width = 8, 4
        x = torch.randn(2, dim)
        weight = torch.randn(dim, width)
        weight = weight.contiguous()
        state = torch.zeros(2, width - 1, dim).transpose(1, 2)
        assert state.stride(-2) == 1
        out = conv.causal_conv1d_update_npu(
            x,
            state,
            weight,
            bias=torch.randn(dim),
            activation=None,
            validate_data=True,
        )
        assert out.shape == (2, dim)

    def test_dtype_conversion_via_state(self, conv):
        x = torch.randn(2, 8, dtype=torch.float32)
        state = torch.zeros(2, 8, 3, dtype=torch.float16)
        out = conv.causal_conv1d_update_npu(
            x, state, torch.randn(8, 4, dtype=torch.float16), activation=None
        )
        assert out.dtype is torch.float32

    def test_no_bias(self, conv):
        self._call(conv, bias=None)
        assert conv._kernel.launches[-1][2]["HAS_BIAS"] is False

    def test_varlen(self, conv):
        qsl = torch.tensor([0, 1, 3], dtype=torch.int32)
        out, _, _, _, kwargs = self._call(
            conv,
            batch=2,
            query_start_loc=qsl,
            max_query_len=2,
            conv_state_indices=torch.tensor([0, 1], dtype=torch.int32),
        )
        assert out.shape == (3, 8)
        assert kwargs["x"].shape == (3, 8)
        assert conv._kernel.launches[-1][2]["IS_VARLEN"] is True

    def test_varlen_requires_state_indices(self, conv):
        with pytest.raises(AssertionError):
            self._call(
                conv,
                query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
                max_query_len=1,
            )

    def test_spec_decoding_state_len(self, conv):
        qsl = torch.tensor([0, 1, 3], dtype=torch.int32)
        self._call(
            conv,
            batch=2,
            query_start_loc=qsl,
            max_query_len=2,
            conv_state_indices=torch.tensor([0, 1], dtype=torch.int32),
            num_accepted_tokens=torch.ones(2, dtype=torch.int32),
        )
        launch = conv._kernel.launches[-1][2]
        assert launch["IS_SPEC_DECODING"] is True
        assert launch["NP2_STATELEN"] == 4

    def test_tiling_batch_2(self, conv):
        self._call(conv, batch=81)
        assert conv._kernel.launches[-1][2]["B_TILE"] == 2

    def test_tiling_batch_4(self, conv):
        self._call(conv, batch=200)
        assert conv._kernel.launches[-1][2]["B_TILE"] == 4

    def test_tiling_batch_8(self, conv):
        self._call(conv, batch=800)
        assert conv._kernel.launches[-1][2]["B_TILE"] == 8

    def test_large_channel_tiling(self, conv):
        self._call(conv, dim=512)
        launch = conv._kernel.launches[-1][2]
        assert launch["BLOCK_N"] == 512
        assert launch["T_CHUNK"] == 20

    def test_apc_and_null_block_flags(self, conv):
        self._call(
            conv,
            batch=2,
            block_idx_last_scheduled_token=torch.zeros(2, dtype=torch.int32),
            initial_state_idx=torch.zeros(2, dtype=torch.int32),
        )
        launch = conv._kernel.launches[-1][2]
        assert launch["IS_APC_ENABLED"] is True
        assert launch["HAS_NULL_BLOCK"] is True
