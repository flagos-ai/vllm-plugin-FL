# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Apply the validated C550 first-layer split only to the pinned native source."""

import ast
import hashlib

SOURCE = "d3d9e825d13b1689f3aa8d0633b4329c870ea5047f302af45122b14e42edb37d"
MODULE = "vllm_metax/model_executor/kernels/mhc/tilelang.py"
FUNCTION = "mhc_pre_broadcast_tilelang"


def patch(raw):
    if hashlib.sha256(raw).hexdigest() != SOURCE:
        raise ValueError("Unexpected native mHC source")
    src = raw.decode()
    tree = ast.parse(src)
    (target,) = [
        f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == FUNCTION
    ]
    lines = src.splitlines(keepends=True)
    (where,) = [
        i
        for i in range(target.lineno - 1, target.end_lineno)
        if lines[i] == "    n_splits = compute_num_split(num_tokens)\n"
    ]
    lines[where + 1 : where + 1] = [
        "    if hidden_size == 7168 and n_splits == 64:\n",
        "        # The C550 64-way kernel omits 16 of 112 columns per split.\n",
        "        n_splits = 16\n",
    ]
    result = "".join(lines)
    compile(result, MODULE, "exec")
    return result.encode()
