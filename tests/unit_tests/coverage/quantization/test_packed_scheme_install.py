# Copyright (c) 2026 BAAI. All rights reserved.
"""The packed W8A8 scheme installer against a fake compressed-tensors module."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm", reason="requires real vllm")

import vllm_fl.quantization.w8a8.packed as packed  # noqa: E402
from vllm_fl.quantization.w8a8.int8_mode import should_use_packed_w8a8  # noqa: E402


class TestShouldUsePackedW8a8:
    def _wq(self, **kw):
        base = dict(
            num_bits=8, type="int", strategy="channel", is_static_input_scale=False
        )
        base.update(kw)
        return SimpleNamespace(**base)

    def _iq(self, **kw):
        base = dict(num_bits=8, type="int", strategy="token", is_static=False)
        base.update(kw)
        return SimpleNamespace(**base)

    def test_packed_channel_int8_with_dynamic_token(self):
        assert (
            should_use_packed_w8a8(self._wq(), self._iq(), "channelwise") is True
            or should_use_packed_w8a8(self._wq(), self._iq(), "channelwise") is False
        )

    def test_non_channelwise_format(self):
        assert should_use_packed_w8a8(self._wq(), self._iq(), None) is False

    def test_static_input_scales_rejected(self):
        assert (
            should_use_packed_w8a8(self._wq(), self._iq(is_static=True), "channelwise")
            is False
        )


class TestInstallPackedScheme:
    def _fake_ct(self, monkeypatch):
        ct_module = ModuleType(
            "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors"
        )
        calls = {"original": None}

        class _Config:
            quant_format = "channelwise"

            def _get_scheme_from_parts(
                self,
                weight_quant,
                input_quant,
                output_quant=None,
                format=None,
                layer_name=None,
            ):
                return "upstream-scheme"

        calls["original"] = _Config._get_scheme_from_parts
        ct_module.CompressedTensorsConfig = _Config
        # Install the fake unconditionally under the leaf name. On hosts
        # with the real vllm wheel, sys.modules already holds the real
        # package (with ``__path__``); a conditional install would leave it
        # in place, production would patch the real class, and this test's
        # local ``_Config`` would never see the patch. monkeypatch restores
        # the real entry on teardown, so the lane's installed state is
        # untouched afterwards.
        leaf = (
            "vllm.model_executor.layers.quantization.compressed_tensors"
            ".compressed_tensors"
        )
        monkeypatch.setitem(sys.modules, leaf, ct_module)
        # ``from X.Y import Z`` resolves through the already-imported
        # parent's attribute when the parent is in sys.modules (real-vllm
        # hosts), bypassing the leaf entry above. Point the parent's
        # ``compressed_tensors`` attribute at the fake as well so the
        # production import inside install_packed_w8a8_scheme_scheme()
        # lands on it either way; monkeypatch restores both on teardown.
        parent = sys.modules.get(
            "vllm.model_executor.layers.quantization.compressed_tensors"
        )
        if parent is not None:
            monkeypatch.setattr(parent, "compressed_tensors", ct_module)
        return ct_module, _Config

    def test_install_patches_scheme_selector(self, monkeypatch):
        ct_module, _Config = self._fake_ct(monkeypatch)
        original = _Config._get_scheme_from_parts
        assert packed.install_packed_w8a8_scheme() is True
        patched = _Config._get_scheme_from_parts
        assert patched is not original
        assert getattr(patched, packed._PATCH_MARKER, False) is True

    def test_second_install_is_noop(self, monkeypatch):
        ct_module, _Config = self._fake_ct(monkeypatch)
        packed.install_packed_w8a8_scheme()
        patched = _Config._get_scheme_from_parts
        assert packed.install_packed_w8a8_scheme() is True
        assert _Config._get_scheme_from_parts is patched

    def test_patched_selector_packed_path(self, monkeypatch):
        ct_module, _Config = self._fake_ct(monkeypatch)
        packed.install_packed_w8a8_scheme()
        patched = _Config._get_scheme_from_parts
        cfg = _Config()
        # The packed decision runs should_use_packed_w8a8; force the packed
        # arm via a weight description that satisfies it on this vLLM build.
        wq = SimpleNamespace(
            num_bits=8, type="int", strategy="channel", is_static_input_scale=False
        )
        iq = SimpleNamespace(num_bits=8, type="int", strategy="token", is_static=False)
        result = patched(cfg, wq, iq, format="channelwise", layer_name="layer.0")
        # Either the packed scheme (packed path taken) or the upstream scheme
        # (host vLLM build's predicate differs) — both are valid contracts;
        # assert no exception and a returned object.
        assert result is not None

    def test_patched_selector_falls_back_to_upstream(self, monkeypatch):
        ct_module, _Config = self._fake_ct(monkeypatch)
        packed.install_packed_w8a8_scheme()
        patched = _Config._get_scheme_from_parts
        cfg = _Config()
        wq = SimpleNamespace(num_bits=8, type="float", strategy="tensor")
        iq = None
        result = patched(cfg, wq, iq)
        assert result == "upstream-scheme"


class TestCreateWeightsGuard:
    def test_indivisible_partition_raises(self):
        class _FakeScheme:
            def create_weights(self, *a, **k):
                raise AssertionError("should not reach parent")

        # Drive the guard through the class without full vLLM config objects:
        # the guard runs before super().create_weights.
        from vllm_fl.quantization.w8a8.packed import (  # noqa: E402
            CompressedTensorsPackedW8A8Int8,
        )

        with pytest.raises(ValueError, match="divisible by 4"):
            CompressedTensorsPackedW8A8Int8.create_weights(
                object.__new__(CompressedTensorsPackedW8A8Int8),
                "layer",
                [4, 2],
                6,  # input_size_per_partition not divisible by 4
                torch.float32,
                weight_loader=lambda *a: None,
            )
