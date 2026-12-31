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

import triton.language as tl
from triton.language.extra.cuda import libdevice

# Scoped compatibility helper for mcoplib dynamic INT8; not a global reciprocal replacement.
# Preserve the hardware intrinsic through FlagTree's MetaX name mapping.
tl.core.nv_to_maca_map["llvm.mxc.rcp.f32"] = "llvm.mxc.rcp.f32"


@tl.core.extern
def hardware_rcp(x, _builder=None):
    return tl.core.extern_elementwise(
        "",
        "",
        [x],
        {(tl.float32,): ("llvm.mxc.rcp.f32", tl.float32)},
        is_pure=True,
        _builder=_builder,
    )


hardware_rcp.__module__ = libdevice.__name__
