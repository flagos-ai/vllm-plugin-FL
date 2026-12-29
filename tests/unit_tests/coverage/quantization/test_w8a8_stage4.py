# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: W8A8 reference ops and scheme gates.

The ``vllm_fl.quantization.w8a8`` package (184 missing statements across
linear/packed/moe/reference/int8_mode) is pure quantization math plus
scheme-selection contracts. All run verbatim on CPU.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
import torch

pytestmark = [pytest.mark.supplementary]

w8a8_ref = pytest.importorskip("vllm_fl.quantization.w8a8.reference")
int8_mode = pytest.importorskip("vllm_fl.quantization.w8a8.int8_mode")


class TestUnpackUint8b128Stage4:
    def test_unpack_round_trips_offsets(self):
        # one int32 word = 4 offset-binary bytes; low byte first
        packed = torch.tensor([[0x81828384 - (1 << 32)]], dtype=torch.int32)
        out = w8a8_ref.unpack_uint8b128_int32(packed)
        assert out.shape == (1, 4)
        assert out[0].tolist() == [4, 3, 2, 1]

    def test_in_features_truncates(self):
        packed = torch.tensor([[0x81828384 - (1 << 32)]], dtype=torch.int32)
        out = w8a8_ref.unpack_uint8b128_int32(packed, in_features=2)
        assert out.shape == (1, 2)
        assert out[0].tolist() == [4, 3]

    def test_bad_ndim_raises(self):
        with pytest.raises(ValueError, match="2D int32"):
            w8a8_ref.unpack_uint8b128_int32(torch.zeros(3, dtype=torch.int32))

    def test_bad_dtype_raises(self):
        with pytest.raises(ValueError, match="2D int32"):
            w8a8_ref.unpack_uint8b128_int32(torch.zeros(1, 1, dtype=torch.float32))

    def test_in_features_out_of_range_raises(self):
        packed = torch.tensor([[1]], dtype=torch.int32)
        with pytest.raises(ValueError, match="incompatible"):
            w8a8_ref.unpack_uint8b128_int32(packed, in_features=99)


class TestDynamicPerTokenQuantStage4:
    def test_symmetric_quant_math(self):
        x = torch.tensor([[1.0, -2.0, 0.5], [4.0, -4.0, 0.0]])
        q, scale = w8a8_ref.dynamic_per_token_quant_int8(x)
        assert q.shape == x.shape
        assert scale.shape == (2, 1)
        # dequantized values recover the input within one quantum
        deq = q.float() * scale
        assert torch.allclose(deq, x, atol=scale.max().item())

    def test_non_2d_raises(self):
        with pytest.raises(ValueError, match="2D"):
            w8a8_ref.dynamic_per_token_quant_int8(torch.zeros(3))

    def test_non_floating_raises(self):
        with pytest.raises(TypeError, match="x must be floating point"):
            w8a8_ref.dynamic_per_token_quant_int8(torch.zeros(2, 2, dtype=torch.int32))

    def test_zero_row_quantizes_to_zero(self):
        # all-zero row: scale is absmax/127 = 0 and q stays zero
        x = torch.zeros(1, 4)
        q, scale = w8a8_ref.dynamic_per_token_quant_int8(x)
        assert scale[0, 0].item() == 0.0
        assert torch.equal(q, torch.zeros_like(q))


class TestW8A8LinearReferenceStage4:
    def test_linear_dequantizes_and_multiplies(self):
        x = torch.tensor([[100.0, -100.0]])
        wq = torch.tensor([[100, -100]], dtype=torch.int8)
        w_s = torch.tensor([0.5])  # one per output channel
        out = w8a8_ref.w8a8_linear_reference(x, wq, w_s, bias=None)
        # exact: inputs quantize exactly at the int8 boundary
        expected = x @ (wq.float() * w_s).t()
        assert torch.allclose(out, expected, atol=1.0)


class TestInt8ModeGatesStage4:
    def _wq(self, **kw):
        from compressed_tensors.quantization import (
            QuantizationStrategy,
            QuantizationType,
        )

        base = dict(
            num_bits=8,
            type=QuantizationType.INT,
            symmetric=True,
            dynamic=False,
            strategy=QuantizationStrategy.CHANNEL,
        )
        base.update(kw)
        return NS(**base)

    def _iq(self, **kw):
        from compressed_tensors.quantization import (
            QuantizationStrategy,
            QuantizationType,
        )

        base = dict(
            num_bits=8,
            type=QuantizationType.INT,
            strategy=QuantizationStrategy.TOKEN,
            symmetric=True,
            dynamic=True,
        )
        base.update(kw)
        return NS(**base)

    def test_packed_int8_weight_detected(self):
        from compressed_tensors.config import CompressionFormat

        wq = self._wq()
        fmt = CompressionFormat.pack_quantized.value
        assert int8_mode.is_packed_int8_weight(wq, fmt) is True

    def test_plain_format_not_packed(self):
        from compressed_tensors.config import CompressionFormat

        wq = self._wq()
        assert (
            int8_mode.is_packed_int8_weight(wq, CompressionFormat.dense.value) is False
        )

    def test_none_quant_not_packed(self):
        assert int8_mode.is_packed_int8_weight(None, "pack-quantized") is False

    def test_dynamic_weight_not_packed(self):
        from compressed_tensors.config import CompressionFormat

        wq = self._wq(dynamic=True)
        assert (
            int8_mode.is_packed_int8_weight(wq, CompressionFormat.pack_quantized.value)
            is False
        )

    def test_dynamic_token_int8_gate(self):
        assert int8_mode.is_dynamic_token_int8(self._iq()) is True

    def test_dynamic_token_none_args(self):
        assert int8_mode.is_dynamic_token_int8(None) is False

    def test_static_token_not_dynamic(self):
        iq = self._iq(dynamic=False)
        assert int8_mode.is_dynamic_token_int8(iq) is False
