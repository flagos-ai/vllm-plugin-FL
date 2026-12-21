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

"""Layer separation for the activation dispatch backends.

The FlagGems backend must reach FlagGems only; vendor kernels stay in the
vendor backend.  These tests fail if a vendor kernel call creeps back into the
generic backend.
"""

from __future__ import annotations

import inspect
import sys
import types

import pytest
import torch

from vllm_fl.dispatch.backends.flaggems.impl import activation as flaggems_activation
from vllm_fl.dispatch.backends.vendor.musa.impl import activation as vendor_activation


class _Platform:
    device_type = "musa"


def test_flagos_backend_has_no_vendor_kernel_reference():
    source = inspect.getsource(flaggems_activation)
    assert "swish_glu" not in source
    assert "torch.ops.aten" not in source


def test_flagos_backend_dispatches_to_flaggems(monkeypatch):
    recorded = {}

    def fake_silu_and_mul(x1, x2):
        recorded["shapes"] = (tuple(x1.shape), tuple(x2.shape))
        return torch.nn.functional.silu(x1) * x2

    fake_module = types.ModuleType("flaggems_vllm")
    fake_module.silu_and_mul = fake_silu_and_mul
    monkeypatch.setitem(sys.modules, "flaggems_vllm", fake_module)
    monkeypatch.setattr(flaggems_activation, "current_platform", _Platform())
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

    x = torch.randn(2, 8, dtype=torch.float32)
    out = flaggems_activation.silu_and_mul_flaggems(None, x)

    assert recorded["shapes"] == ((2, 4), (2, 4))
    assert torch.allclose(out, torch.nn.functional.silu(x[..., :4]) * x[..., 4:])


@pytest.mark.parametrize("shape", [(2, 7), (5,)])
def test_vendor_backend_rejects_unsupported_split_without_fallback(shape):
    x = torch.randn(*shape, dtype=torch.float32)
    with pytest.raises((ValueError, RuntimeError)):
        vendor_activation.silu_and_mul_musa(None, x)
