# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the Ascend causal-conv1d prefill paths.

``vllm_fl/dispatch/backends/vendor/ascend/impl/causal_conv1d.py`` has a
triton kernel for the NPU update path (GPU-only, covered by the base
suite's ``.npu`` tests), but its prefill path — ``causal_conv1d_ref`` and
the varlen orchestration in ``causal_conv1d_fn`` — is plain
``torch.nn.functional`` and runs on CPU. The module is loaded via
``spec_from_file_location`` (its triton import is satisfied by the
installed CPU triton; the kernel is never launched here):

* ``causal_conv1d_ref`` — a hand-rolled explicit-conv oracle over
  left-padded windows: with and without initial states, with/without
  bias, silu vs identity activation, final-state extraction, and the
  unsupported-activation NotImplementedError;
* ``causal_conv1d_fn`` — varlen splitting, per-sequence state read/write
  through ``cache_indices``, pad/null-slot skipping, the
  channel-contiguous output layout, and every guard NotImplementedError
  (prefix-caching args, multi-dim cache_indices, bad activation);
* ``causal_conv1d_fn`` — state semantics: sequences without initial
  state read the existing state buffer only when has_initial_state says
  so (mirroring the production contract).
"""

import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch
import torch.nn.functional as F

_STUB_ROOTS = ("vllm", "vllm_fl")
_MISSING = object()


@pytest.fixture(autouse=True)
def _fl_sys_modules():
    """Snapshot sys.modules around the stub install and restore exactly."""
    saved = {}
    for name in list(sys.modules):
        if name.split(".")[0] in _STUB_ROOTS:
            saved[name] = sys.modules.get(name, _MISSING)
    try:
        yield saved
    finally:
        for name in [
            name
            for name in list(sys.modules)
            if name.split(".")[0] in _STUB_ROOTS and name not in saved
        ]:
            mod = sys.modules.get(name)
            if mod is not None and getattr(mod, "__spec__", None) is not None:
                # A REAL module imported during the test (e.g. through a
                # loader chain) stays registered: evicting it makes a later
                # re-import re-run torch.library registrations (duplicate
                # op/type asserts on CI). Only fabricated stubs are removed.
                continue
            del sys.modules[name]
        for name, module in saved.items():
            if module is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _leaf(modules, name, **attrs):
    parts = name.split(".")
    for length in range(1, len(parts) + 1):
        partial = ".".join(parts[:length])
        if partial not in modules:
            module = ModuleType(partial)
            module.__path__ = []
            modules[partial] = module
    for length in range(1, len(parts)):
        setattr(
            modules[".".join(parts[:length])],
            parts[length],
            modules[".".join(parts[: length + 1])],
        )
    for key, value in attrs.items():
        setattr(modules[name], key, value)
    return modules[name]


@pytest.fixture(scope="module")
def conv():
    """Load the real causal_conv1d module (pure-torch paths only used).

    Its module-level vllm import (NULL/PAD ids) is stubbed; the triton
    import resolves against the installed CPU triton but no kernel is
    launched by the paths under test.
    """
    modules = {}
    _leaf(
        modules,
        "vllm.v1.attention.backends.utils",
        NULL_BLOCK_ID=-1,
        PAD_SLOT_ID=-2,
    )
    saved = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    import importlib.util

    source = (
        Path(__file__).resolve().parents[4]
        / "vllm_fl/dispatch/backends/vendor/ascend/impl/causal_conv1d.py"
    )
    spec = importlib.util.spec_from_file_location(
        "vllm_fl.dispatch.backends.vendor.ascend.impl.causal_conv1d", source
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    return module


class TestCausalConv1dRef:
    """causal_conv1d_ref against a hand-rolled windowed oracle."""

    def _tensors(self, seqlen=6, dim=3, width=3, seed=1):
        generator = torch.Generator().manual_seed(seed)
        x = torch.randn(dim, seqlen, generator=generator)
        weight = torch.randn(dim, width, generator=generator) * 0.3
        bias = torch.randn(dim, generator=generator) * 0.2
        return x, weight, bias

    def test_no_initial_state_with_bias_silu(self, conv):
        x, weight, bias = self._tensors()
        got, _ = conv.causal_conv1d_ref(x.unsqueeze(0), weight, bias, activation="silu")
        # Oracle: conv1d with left padding width-1, truncated to seqlen.
        expected = F.conv1d(
            x.unsqueeze(0),
            weight.unsqueeze(1),
            bias,
            padding=weight.shape[1] - 1,
            groups=weight.shape[0],
        )[..., : x.shape[-1]]
        expected = F.silu(expected)
        torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)

    def test_initial_state_prepends_context(self, conv):
        """With initial states the conv reads context without padding."""
        x, weight, bias = self._tensors(seqlen=4)
        states = torch.randn(1, weight.shape[0], weight.shape[1] - 1)
        got, _ = conv.causal_conv1d_ref(
            x.unsqueeze(0), weight, bias, initial_states=states, activation=None
        )
        padded = torch.cat([states, x.unsqueeze(0)], dim=-1)
        expected = F.conv1d(
            padded, weight.unsqueeze(1), bias, padding=0, groups=weight.shape[0]
        )[..., : x.shape[-1]]
        torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)

    def test_final_states_extracted(self, conv):
        """return_final_states yields the last width-1 input samples."""
        x, weight, bias = self._tensors(seqlen=5)
        width = weight.shape[1]
        out, final = conv.causal_conv1d_ref(
            x.unsqueeze(0), weight, bias, return_final_states=True, activation=None
        )
        assert final.shape == (1, weight.shape[0], width - 1)
        torch.testing.assert_close(
            final.squeeze(0), x[..., -(width - 1) :], rtol=1e-6, atol=1e-6
        )

    def test_final_states_written_into_buffer(self, conv):
        """final_states_out receives the extracted window in place."""
        x, weight, bias = self._tensors(seqlen=5)
        width = weight.shape[1]
        buffer = torch.zeros(1, weight.shape[0], width - 1)
        _, returned = conv.causal_conv1d_ref(
            x.unsqueeze(0),
            weight,
            bias,
            return_final_states=True,
            final_states_out=buffer,
            activation=None,
        )
        assert returned is buffer
        torch.testing.assert_close(buffer.squeeze(0), x[..., -(width - 1) :])

    def test_identity_activation(self, conv):
        x, weight, bias = self._tensors()
        got, _ = conv.causal_conv1d_ref(x.unsqueeze(0), weight, bias, activation=None)
        expected = F.conv1d(
            x.unsqueeze(0),
            weight.unsqueeze(1),
            bias,
            padding=weight.shape[1] - 1,
            groups=weight.shape[0],
        )[..., : x.shape[-1]]
        torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)

    def test_bad_activation_rejected(self, conv):
        x, weight, bias = self._tensors()
        with pytest.raises(NotImplementedError, match="activation must be"):
            conv.causal_conv1d_ref(x.unsqueeze(0), weight, bias, activation="gelu")

    def test_dtype_preserved(self, conv):
        """Output returns to the input dtype even when weight is float32."""
        x, weight, bias = self._tensors()
        x = x.to(torch.bfloat16)
        got, _ = conv.causal_conv1d_ref(
            x.unsqueeze(0), weight.float(), bias.float(), activation=None
        )
        assert got.dtype is torch.bfloat16


class TestCausalConv1dFnVarlen:
    """The varlen orchestration of causal_conv1d_fn on CPU tensors."""

    def _setup(self, seed=7):
        generator = torch.Generator().manual_seed(seed)
        dim, width = 4, 3
        # Two sequences of 3 and 2 tokens, concatenated channel-major.
        seqlens = [3, 2]
        x = torch.randn(dim, sum(seqlens), generator=generator)
        weight = torch.randn(dim, width, generator=generator) * 0.3
        bias = torch.randn(dim, generator=generator) * 0.2
        states = torch.zeros(4, dim, width - 1)
        query_start_loc = torch.tensor([0, 3, 5], dtype=torch.int32)
        return x, weight, bias, states, seqlens, query_start_loc

    def test_varlen_split_and_state_update(self, conv):
        """Each sequence convolves against its own state slot; the state
        receives the last width-1 samples of the padded stream."""
        x, weight, bias, states, seqlens, qsl = self._setup()
        width = weight.shape[1]
        expected_states = states.clone()
        expected_out = torch.zeros_like(x)
        start = 0
        for i, n in enumerate(seqlens):
            chunk = x[:, start : start + n]
            out = F.conv1d(
                chunk.unsqueeze(0),
                weight.unsqueeze(1),
                bias,
                padding=width - 1,
                groups=weight.shape[0],
            )[..., :n]
            expected_out[:, start : start + n] = F.silu(out).squeeze(0)
            expected_states[i] = chunk[:, -(width - 1) :] if n >= width - 1 else chunk
            start += n
        got = conv.causal_conv1d_fn(x, weight, bias, states, qsl, activation="silu")
        torch.testing.assert_close(got, expected_out, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(states, expected_states, rtol=1e-5, atol=1e-5)

    def test_cache_indices_route_state_slots(self, conv):
        """cache_indices select which state row each sequence uses."""
        x, weight, bias, states, seqlens, qsl = self._setup()
        # Sequence 0 → slot 2, sequence 1 → slot 0.
        cache_indices = torch.tensor([2, 0], dtype=torch.int32)
        seed_state = torch.randn_like(states)
        states.copy_(seed_state)
        conv.causal_conv1d_fn(
            x,
            weight,
            bias,
            states,
            qsl,
            cache_indices=cache_indices,
            activation="silu",
        )
        # Slot 2 was updated by sequence 0; slots 1 and 3 untouched.
        assert not torch.equal(states[2], seed_state[2])
        assert torch.equal(states[1], seed_state[1])
        assert torch.equal(states[3], seed_state[3])

    def test_pad_and_null_slots_skipped(self, conv):
        """pad/null cache indices contribute nothing and keep their rows."""
        x, weight, bias, states, seqlens, qsl = self._setup()
        seed_state = states.clone()
        pad = -2
        null = -1
        cache_indices = torch.tensor([pad, null], dtype=torch.int32)
        got = conv.causal_conv1d_fn(
            x,
            weight,
            bias,
            states,
            qsl,
            cache_indices=cache_indices,
            pad_slot_id=pad,
            null_block_id=null,
            activation=None,
        )
        # No state row touched.
        torch.testing.assert_close(states, seed_state)
        # The output for those sequences is zeros (skipped).
        assert torch.equal(got, torch.zeros_like(got))

    def test_output_is_channel_strided(self, conv):
        """The returned [dim, tokens] tensor has unit channel stride.

        Production builds the output as ``zeros_like(x.T).T``: the
        storage is token-major so channel (dim 0) strides by 1 and the
        caller's transpose to [tokens, channels] is free.
        """
        x, weight, bias, states, seqlens, qsl = self._setup()
        got = conv.causal_conv1d_fn(x, weight, bias, states, qsl, activation=None)
        assert got.shape == x.shape
        assert got.stride(0) == 1
        assert got.stride(-1) == x.shape[0]

    def test_has_initial_state_controls_context(self, conv):
        """A sequence flagged has_initial_state convolves from its state."""
        x, weight, bias, states, seqlens, qsl = self._setup()
        width = weight.shape[1]
        states[0] = torch.randn(weight.shape[0], width - 1)
        initial_context = states[0].clone()
        has_initial = torch.tensor([True, False])
        conv.causal_conv1d_fn(
            x,
            weight,
            bias,
            states,
            qsl,
            has_initial_state=has_initial,
            activation=None,
        )
        # Slot 0's state now ends with sequence 0's last samples (context
        # consumed); the flagged sequence read the previous content.
        assert not torch.equal(states[0], initial_context)

    # -- guard branches -----------------------------------------------------

    def test_prefix_caching_args_rejected(self, conv):
        x, weight, bias, states, seqlens, qsl = self._setup()
        with pytest.raises(NotImplementedError, match="prefix caching disabled"):
            conv.causal_conv1d_fn(
                x,
                weight,
                bias,
                states,
                qsl,
                block_idx_first_scheduled_token=torch.tensor([1]),
            )

    def test_block_size_to_align_rejected(self, conv):
        x, weight, bias, states, seqlens, qsl = self._setup()
        with pytest.raises(NotImplementedError, match="prefix caching disabled"):
            conv.causal_conv1d_fn(x, weight, bias, states, qsl, block_size_to_align=16)

    def test_multidim_cache_indices_rejected(self, conv):
        x, weight, bias, states, seqlens, qsl = self._setup()
        with pytest.raises(NotImplementedError, match="one state per sequence"):
            conv.causal_conv1d_fn(
                x,
                weight,
                bias,
                states,
                qsl,
                cache_indices=torch.zeros(2, 1, dtype=torch.int32),
            )

    def test_bad_activation_rejected(self, conv):
        x, weight, bias, states, seqlens, qsl = self._setup()
        with pytest.raises(NotImplementedError, match="activation must be"):
            conv.causal_conv1d_fn(x, weight, bias, states, qsl, activation="gelu")

    def test_bool_activation_maps_to_silu(self, conv):
        """activation=True normalizes to 'silu' (legacy call contract)."""
        x, weight, bias, states, seqlens, qsl = self._setup()
        got_true = conv.causal_conv1d_fn(x, weight, bias, states, qsl, activation=True)
        got_silu = conv.causal_conv1d_fn(
            x, weight, bias, states, qsl, activation="silu"
        )
        torch.testing.assert_close(got_true, got_silu)
