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

"""Profiler activity selection must expose device kernels on PrivateUse1."""

import pytest

from vllm_fl.worker.worker import _torch_profiler_activities


@pytest.mark.parametrize(
    "device_type, expected",
    [
        ("musa", ["CPU", "PrivateUse1"]),
        ("xpu", ["CPU", "XPU"]),
        ("cuda", ["CPU", "CUDA"]),
        ("cpu", ["CPU"]),
    ],
)
def test_torch_profiler_activities(monkeypatch, device_type, expected):
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "device_type", device_type)
    assert _torch_profiler_activities() == expected
