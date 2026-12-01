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

"""Expose Python 3.11 typing names to the Python 3.10 Kunlunxin Runtime.

The vendor republished vllm 0.32.0+flagos in place on 2026-11-30. That wheel
imports Never/Required/NotRequired/Self/assert_never from ``typing`` without
declaring Requires-Python, while this image pins the Python 3.10 Runtime
because xtorch_ops ships only for cp310. This module is imported by
zz_typing_compat.pth at interpreter start-up, so every process sees the names.
"""

import typing

import typing_extensions as _typing_extensions

for _name in ("Never", "Required", "NotRequired", "Self", "assert_never"):
    if not hasattr(typing, _name):
        setattr(typing, _name, getattr(_typing_extensions, _name))
