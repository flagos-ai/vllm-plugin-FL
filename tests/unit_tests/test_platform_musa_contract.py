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

"""MUSA runtime contract selection.

The contract decides the graph wrapper and the compilation backend for MUSA.
Both sides of the boundary are asserted here so that the TorchMUSA 2.9
compatibility path cannot silently switch to the 2.11 path or vice versa.
"""

from __future__ import annotations

import pytest
import torch

from vllm_fl import platform as platform_fl


@pytest.fixture()
def musa_platform(monkeypatch):
    monkeypatch.setattr(platform_fl.PlatformFL, "device_type", "musa")
    return platform_fl.PlatformFL


@pytest.mark.parametrize(
    "version, native, backend, wrapper",
    [
        (
            "2.9.0+musa4.3.5",
            False,
            "eager",
            "vllm_fl.dispatch.backends.vendor.musa.graph.MUSAGraphWrapper",
        ),
        (
            "2.11.0.post2+musa5.2.0",
            True,
            "inductor",
            "vllm.compilation.cuda_graph.CUDAGraphWrapper",
        ),
    ],
)
def test_musa_contract_selects_graph_wrapper_and_backend(
    monkeypatch, musa_platform, version, native, backend, wrapper
):
    monkeypatch.setattr(torch, "__version__", version)
    assert musa_platform.get_compile_backend() == backend
    assert musa_platform.get_static_graph_wrapper_cls() == wrapper


def test_musa_contract_tolerates_unparseable_version(monkeypatch):
    monkeypatch.setattr(torch, "__version__", "unknown-build")
    musa_platform = platform_fl.PlatformFL
    monkeypatch.setattr(musa_platform, "device_type", "musa")
    assert musa_platform.get_compile_backend() == "eager"
    assert (
        musa_platform.get_static_graph_wrapper_cls()
        == "vllm_fl.dispatch.backends.vendor.musa.graph.MUSAGraphWrapper"
    )
