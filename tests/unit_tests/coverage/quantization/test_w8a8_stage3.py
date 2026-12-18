# Copyright 2025 BAAI. All rights reserved.
"""Stage-3 supplementary coverage: ``vllm_fl.quantization.w8a8`` (linear + packed).

The core suites ``tests/unit_tests/quantization/test_w8a8_linear.py`` and
``test_packed_int8.py`` execute on every platform but leave specific arms of
``w8a8/linear.py`` and ``w8a8/packed.py`` unexecuted on the CPU gates
(17 + 12 statements in the combined OOT reports, concentrated in the two
rejection arms of ``process_weights_after_loading``, the OOT-disabled arm of
``is_supported``, the divisibility guard of ``create_weights`` and the entire
``install_packed_w8a8_scheme`` patch). This stage-3 supplementary file closes
those arms and pins the packed-scheme patch contract:

* ``FLW8A8DynamicLinearKernel.is_supported`` — the OOT-disabled rejection;
* ``process_weights_after_loading`` — the non-2D-int8 and
  scale-count-mismatch ValueErrors (real torch tensors, real exceptions);
* ``CompressedTensorsPackedW8A8Int8.create_weights`` — the
  ``input_size_per_partition % 4`` ValueError;
* ``install_packed_w8a8_scheme`` — first install wraps
  ``CompressedTensorsConfig._get_scheme_from_parts`` with the FL selector
  (marker attribute set, marker idempotency on second call), the wrapped
  selector routes packed metadata to
  ``CompressedTensorsPackedW8A8Int8``, non-packed metadata falls through to
  the original selector, and ``layer_name``/``format=None`` defaulting
  (``self.quant_format``) is honored.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)

import vllm_fl.quantization.w8a8.linear as linear
import vllm_fl.quantization.w8a8.packed as packed

pytestmark = [pytest.mark.supplementary]


def _kernel():
    kernel = object.__new__(linear.FLW8A8DynamicLinearKernel)
    kernel.layer_param_names = [
        "weight",
        "weight_scale",
        "input_scale",
        "input_zero_point",
        "azp_adj",
    ]
    return kernel


def _layer(weight, weight_scale):
    return SimpleNamespace(
        weight=weight,
        weight_scale=weight_scale,
        input_scale=None,
        input_zero_point=None,
        azp_adj=None,
    )


class TestLinearIsSupported:
    def test_oot_disabled_rejects(self, monkeypatch):
        monkeypatch.setattr(linear, "is_oot_enabled", lambda: False)
        supported, reason = linear.FLW8A8DynamicLinearKernel.is_supported()
        assert supported is False
        assert reason == "FL W8A8 kernels are disabled"

    def test_oot_enabled_without_policy_gate(self, monkeypatch):
        """OOT on + policy on: the acceptance arm (paired with the two
        rejection arms already covered by the core suite)."""
        monkeypatch.setattr(linear, "is_oot_enabled", lambda: True)
        monkeypatch.setattr(linear, "use_flaggems_op", lambda op: True)
        supported, reason = linear.FLW8A8DynamicLinearKernel.is_supported()
        assert supported is True
        assert reason is None


class TestProcessWeightsRejections:
    """process_weights_after_loading validation arms (real exceptions)."""

    def test_non_2d_weight_rejected(self):
        kernel = _kernel()
        weight = torch.ones(4, 3, 2, dtype=torch.int8)  # 3D
        layer = _layer(weight, torch.ones(3))
        with pytest.raises(ValueError, match="2D int8"):
            kernel.process_weights_after_loading(layer)

    def test_non_int8_weight_rejected(self):
        kernel = _kernel()
        weight = torch.ones(4, 3, dtype=torch.float32)
        layer = _layer(weight, torch.ones(3))
        with pytest.raises(ValueError, match="2D int8"):
            kernel.process_weights_after_loading(layer)

    def test_scale_count_mismatch_rejected(self):
        kernel = _kernel()
        weight = torch.ones(4, 3, dtype=torch.int8)
        layer = _layer(weight, torch.ones(3))  # 3 scales for 4 channels
        with pytest.raises(ValueError, match="one scale per output channel"):
            kernel.process_weights_after_loading(layer)


def _weight_args(strategy=QuantizationStrategy.CHANNEL) -> QuantizationArgs:
    return QuantizationArgs(
        num_bits=8,
        type=QuantizationType.INT,
        strategy=strategy,
        symmetric=True,
        dynamic=False,
    )


def _activation_args() -> QuantizationArgs:
    return QuantizationArgs(
        num_bits=8,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.TOKEN,
        symmetric=True,
        dynamic=True,
    )


class TestPackedCreateWeightsGuard:
    def test_indivisible_input_size_rejected(self, monkeypatch):
        scheme = packed.CompressedTensorsPackedW8A8Int8(layer_name="m.l")
        monkeypatch.setattr(
            "vllm.model_executor.parameter.get_tensor_model_parallel_rank",
            lambda: 0,
        )
        monkeypatch.setattr(
            "vllm.model_executor.parameter.get_tensor_model_parallel_world_size",
            lambda: 1,
        )
        with pytest.raises(ValueError, match="divisible by 4"):
            scheme.create_weights(
                layer=torch.nn.Module(),
                output_partition_sizes=[4],
                input_size_per_partition=6,  # not divisible by 4
                params_dtype=torch.bfloat16,
                weight_loader=lambda *a, **k: None,
            )


class TestInstallPackedScheme:
    """install_packed_w8a8_scheme: patch contract on the real config class."""

    @pytest.fixture(autouse=True)
    def restore_scheme_selector(self):
        """Snapshot the real selector so installs never leak between tests."""
        from vllm.model_executor.layers.quantization.compressed_tensors import (
            compressed_tensors as ct_module,
        )

        original = ct_module.CompressedTensorsConfig._get_scheme_from_parts
        yield ct_module.CompressedTensorsConfig
        ct_module.CompressedTensorsConfig._get_scheme_from_parts = original

    def _config(self, quant_format="pack-quantized"):
        from vllm.model_executor.layers.quantization.compressed_tensors import (
            compressed_tensors as ct_module,
        )

        config = object.__new__(ct_module.CompressedTensorsConfig)
        config.quant_format = quant_format
        return config

    def test_install_marks_and_idempotent(self):
        config_cls = self._config().__class__
        installed = packed.install_packed_w8a8_scheme()
        assert installed is True
        selector = config_cls._get_scheme_from_parts
        assert getattr(selector, packed._PATCH_MARKER, False) is True
        # Second call short-circuits through the marker without rewrapping.
        selector_identity = config_cls._get_scheme_from_parts
        assert packed.install_packed_w8a8_scheme() is True
        assert config_cls._get_scheme_from_parts is selector_identity

    def test_packed_metadata_routes_to_fl_scheme(self):
        """The wrapped selector returns CompressedTensorsPackedW8A8Int8 for
        canonical packed channelwise INT8 + dynamic-token activation."""
        cfg = self._config()
        assert cfg is not None  # scheme installed under a real config
        packed.install_packed_w8a8_scheme()
        config = self._config()

        scheme = config._get_scheme_from_parts(
            _weight_args(),
            _activation_args(),
            format="pack-quantized",
            layer_name="model.layers.0",
        )
        assert isinstance(scheme, packed.CompressedTensorsPackedW8A8Int8)
        assert scheme.layer_name == "model.layers.0"

    def test_format_none_falls_back_to_quant_format(self):
        """format=None makes the selector read self.quant_format."""
        cfg = self._config()
        assert cfg is not None  # scheme installed under a real config
        packed.install_packed_w8a8_scheme()
        config = self._config("pack-quantized")

        scheme = config._get_scheme_from_parts(
            _weight_args(),
            _activation_args(),
            format=None,
        )
        assert isinstance(scheme, packed.CompressedTensorsPackedW8A8Int8)

    def test_unpacked_metadata_falls_through_to_original(self):
        """Non-packed weight metadata delegates to the original selector."""
        config_cls = self._config().__class__
        sentinel = object()
        sentinel2 = object()
        captured = {}

        def original(
            self,
            weight_quant,
            input_quant,
            output_quant=None,
            format=None,
            layer_name=None,
        ):
            captured["args"] = (
                weight_quant,
                input_quant,
                output_quant,
                format,
                layer_name,
            )
            return sentinel

        config_cls._get_scheme_from_parts = original
        packed.install_packed_w8a8_scheme()

        config = self._config("dense-quantized")
        weight_quant = _weight_args()
        input_quant = _activation_args()
        result = config._get_scheme_from_parts(
            weight_quant,
            input_quant,
            output_quant=sentinel2,
            format=None,
            layer_name="x",
        )
        assert result is sentinel
        assert captured["args"][0] is weight_quant
        assert captured["args"][1] is input_quant
        assert captured["args"][2] is sentinel2
        assert captured["args"][3] is None
        assert captured["args"][4] == "x"

    def test_non_packed_format_falls_through(self):
        """A non pack-quantized format must not build the FL scheme even
        when the quant args otherwise match."""
        config_cls = self._config().__class__
        sentinel = object()

        def original(
            self,
            weight_quant,
            input_quant,
            output_quant=None,
            format=None,
            layer_name=None,
        ):
            return sentinel

        config_cls._get_scheme_from_parts = original
        packed.install_packed_w8a8_scheme()
        config = self._config("dense-quantized")
        result = config._get_scheme_from_parts(
            _weight_args(),
            _activation_args(),
            format="dense-quantized",
        )
        assert result is sentinel
