# Copyright (c) 2026 BAAI. All rights reserved.
"""Static consistency between patch modules and ``_PATCH_MODULES``."""

from __future__ import annotations

import ast
from pathlib import Path

from vllm_fl.dispatch.backends.vendor.evas import patches


def test_patch_registry_matches_patch_functions():
    excluded = {
        "__init__",
        "_patch_utils",
        "platform_compat",
        "uva_compat",
        "evas_triton_guard",
        "sum_dtype_guard",
    }
    patch_dir = Path(patches.__file__).parent
    entries = list(patches._PATCH_MODULES)
    assert len(entries) == len(set(entries))
    assert not ({name for name, _ in entries} & excluded)
    for module_name, function_name in entries:
        path = patch_dir / f"{module_name}.py"
        assert path.is_file()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        functions = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        assert function_name in functions
    discovered = set()
    for path in patch_dir.glob("*.py"):
        if path.stem in excluded:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef)
            ) and node.name.startswith("patch_"):
                discovered.add((path.stem, node.name))
    assert set(entries) == discovered
