# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the metax KTHS AST-rewrite boot shim.

``vllm_fl/dispatch/backends/vendor/metax/shims/_fl_metax_kths_compat.py``
rewrites ``triton_unified_attention.py`` at import time: triton 3.0 does
not leak names assigned inside one constexpr-if into a later one, so the
defining assignments are copied into every later gated block that uses
the names without assigning them. The rewrite is pure AST work and is
tested here against the unmodified production functions:

* ``_is_flag_if`` / ``_assign_names`` — the AST predicates;
* ``rewrite_src`` — a minimal kernel source with two gated blocks gets
  the defining assignments hoisted into the second block (verified by
  re-parsing the rewritten source), a single-block source is unchanged,
  and a source without the flag never matches;
* ``_gated`` — both gate tokens must appear;
* ``install`` / ``status`` — disabled, already-imported skip, arming,
  and the already-armed result (meta_path restored).
"""

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

_STUB_ROOTS = ("vllm", "vllm_fl")
_MISSING = object()


@pytest.fixture(autouse=True)
def _fl_sys_modules():
    """Snapshot sys.modules around the fabricated modules and restore."""
    saved = {}
    for name in list(sys.modules):
        if name.split(".")[0] in _STUB_ROOTS:
            saved[name] = sys.modules.get(name, _MISSING)
    try:
        yield saved
    finally:
        for name in [
            name
            for name in list(sys.modules)
            if name.split(".")[0] in _STUB_ROOTS and name not in saved
        ]:
            mod = sys.modules.get(name)
            if mod is not None and getattr(mod, "__spec__", None) is not None:
                # A REAL module imported during the test (e.g. through a
                # loader chain) stays registered: evicting it makes a later
                # re-import re-run torch.library registrations (duplicate
                # op/type asserts on CI). Only fabricated stubs are removed.
                continue
            del sys.modules[name]
        for name, module in saved.items():
            if module is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


@pytest.fixture
def kths_shim(monkeypatch):
    """Load the real kths shim with a clean environment."""
    monkeypatch.delenv("FL_METAX_KTHS_PATCH", raising=False)

    source = (
        Path(__file__).resolve().parents[4]
        / "vllm_fl/dispatch/backends/vendor/metax/shims/"
        "_fl_metax_kths_compat.py"
    )
    import importlib.util

    fq = "vllm_fl.dispatch.backends.vendor.metax.shims._fl_metax_kths_compat"
    spec = importlib.util.spec_from_file_location(fq, source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, fq, module)
    spec.loader.exec_module(module)
    module._detach()
    return module


KERNEL_TWO_BLOCKS = """
import triton
import triton.language as tl


@triton.jit
def kernel_unified_attention(x_ptr, USE_PER_TOKEN_HEAD_SCALES: tl.constexpr):
    if USE_PER_TOKEN_HEAD_SCALES:
        k_token_head_scales = tl.load(x_ptr)
        v_token_head_scales = tl.load(x_ptr)
        total = k_token_head_scales + v_token_head_scales
    if USE_PER_TOKEN_HEAD_SCALES:
        out = total + k_token_head_scales
    return out
"""

KERNEL_ONE_BLOCK = """
import triton
import triton.language as tl


@triton.jit
def kernel_unified_attention(x_ptr, USE_PER_TOKEN_HEAD_SCALES: tl.constexpr):
    if USE_PER_TOKEN_HEAD_SCALES:
        k_token_head_scales = tl.load(x_ptr)
        out = k_token_head_scales
    return out
"""

KERNEL_NO_FLAG = """
import triton
import triton.language as tl


@triton.jit
def other_kernel(x_ptr):
    return tl.load(x_ptr)
"""


class TestAstPredicates:
    """The AST helpers."""

    def test_is_flag_if(self, kths_shim):
        tree = ast.parse("if USE_PER_TOKEN_HEAD_SCALES:\n    pass")
        assert kths_shim._is_flag_if(tree.body[0]) is True
        other = ast.parse("if OTHER:\n    pass")
        assert kths_shim._is_flag_if(other.body[0]) is False

    def test_assign_names(self, kths_shim):
        stmt = ast.parse("a = 1\nb, c = 2, 3").body[0]
        assert kths_shim._assign_names(stmt) == {"a"}
        # Tuple targets are not simple names.
        stmt2 = ast.parse("b, c = 2, 3").body[0]
        assert kths_shim._assign_names(stmt2) == set()


class TestRewriteSrc:
    """The AST transformation contract."""

    def _first_function_body(self, src):
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                return node
        return tree.body[-1]

    def test_definitions_hoisted_into_later_block(self, kths_shim):
        rewritten = kths_shim.rewrite_src(KERNEL_TWO_BLOCKS)
        func = self._first_function_body(rewritten)
        # Collect every gated-if block.
        ifs = [
            n
            for n in ast.walk(func)
            if isinstance(n, ast.If) and kths_shim._is_flag_if(n)
        ]
        assert len(ifs) == 2
        # The second block now assigns both scale names at its head.
        second_names = set()
        for stmt in ifs[1].body:
            second_names |= kths_shim._assign_names(stmt)
        assert {"k_token_head_scales", "v_token_head_scales"} <= second_names

    def test_first_block_keeps_original(self, kths_shim):
        rewritten = kths_shim.rewrite_src(KERNEL_TWO_BLOCKS)
        func = self._first_function_body(rewritten)
        ifs = [
            n
            for n in ast.walk(func)
            if isinstance(n, ast.If) and kths_shim._is_flag_if(n)
        ]
        first = ifs[0]
        first_stmts = [ast.unparse(s) for s in first.body]
        # The original defining statements are still there.
        assert any("k_token_head_scales = tl.load" in s for s in first_stmts)
        assert any("v_token_head_scales = tl.load" in s for s in first_stmts)

    def test_single_block_unchanged(self, kths_shim):
        rewritten = kths_shim.rewrite_src(KERNEL_ONE_BLOCK)
        # Only one gated block: nothing hoisted anywhere.
        func = self._first_function_body(rewritten)
        ifs = [
            n
            for n in ast.walk(func)
            if isinstance(n, ast.If) and kths_shim._is_flag_if(n)
        ]
        assert len(ifs) == 1
        assert len(ifs[0].body) == 2  # exactly the original statements

    def test_no_flag_no_change(self, kths_shim):
        # Without a defining block the transformer returns the tree unchanged.
        rewritten = kths_shim.rewrite_src(KERNEL_NO_FLAG)
        func = self._first_function_body(rewritten)
        assert isinstance(func.body[0], ast.Return)


class TestGated:
    """The source gate."""

    def test_both_tokens_required(self, kths_shim):
        assert kths_shim._gated(KERNEL_TWO_BLOCKS) is True
        assert kths_shim._gated("k_token_head_scales only") is False
        assert kths_shim._gated("USE_PER_TOKEN_HEAD_SCALES only") is False


class TestInstall:
    """install()'s decision table."""

    def test_disabled(self, kths_shim, monkeypatch):
        monkeypatch.setenv("FL_METAX_KTHS_PATCH", "0")
        assert kths_shim.install() == "disabled"

    def test_already_imported_skips(self, kths_shim, monkeypatch):
        monkeypatch.setitem(
            sys.modules,
            "vllm.v1.attention.ops.triton_unified_attention",
            ModuleType("already"),
        )
        assert kths_shim.install() == "skip: already imported"

    def test_arms_finder(self, kths_shim, monkeypatch):
        monkeypatch.setitem(
            sys.modules,
            "vllm.v1.attention.ops.triton_unified_attention",
            None,
        )
        before = list(sys.meta_path)
        assert kths_shim.install() == "armed"
        try:
            assert any(isinstance(f, kths_shim._Finder) for f in sys.meta_path)
            assert kths_shim.install() == "armed (already)"
        finally:
            kths_shim._detach()
            assert sys.meta_path == before


class TestLoaderRewrite:
    """The loader's gated rewrite path (sidecar generation)."""

    def test_exec_rewrites_gated_source(self, kths_shim, monkeypatch, tmp_path):
        """A gated source file gets rewritten and executed with the mark."""
        target_file = tmp_path / "triton_unified_attention.py"
        target_file.write_text(KERNEL_TWO_BLOCKS, encoding="utf-8")

        class _Inner:
            called = False

            def create_module(self, spec):
                return ModuleType(spec.name)

            def exec_module(self, module):
                _Inner.called = True  # must NOT run: rewrite replaces it

        # The production loader writes its sidecar next to the SHIM
        # MODULE's __file__ — which is the production _kths_triton_
        # unified_attention.py itself (the kths rewrite's sidecar IS
        # that file on the real install). Redirect the shim module's
        # __file__ into tmp so the rewrite stays out of the source tree.
        monkeypatch.setattr(
            kths_shim, "__file__", str(tmp_path / "_fl_metax_kths_compat.py")
        )

        loader = kths_shim._Loader(_Inner(), str(target_file))
        spec = SimpleNamespace(name="rewritten_target")
        module = loader.create_module(spec)
        loader.exec_module(module)
        # The original loader never ran.
        assert _Inner.called is False
        # The module carries the mark and a sidecar __file__.
        assert getattr(module, "_fl_metax_kths_patched", False) is True
        assert str(module.__file__).endswith("_kths_triton_unified_attention.py")
        # The sidecar's content has both blocks self-contained.
        sidecar = Path(module.__file__).read_text(encoding="utf-8")
        tree = ast.parse(sidecar)
        ifs = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.If) and kths_shim._is_flag_if(n)
        ]
        second_names = set()
        for stmt in ifs[1].body:
            second_names |= kths_shim._assign_names(stmt)
        assert "k_token_head_scales" in second_names

    def test_ungated_source_falls_through(self, kths_shim, tmp_path):
        """An ungated file runs the original loader (no rewrite)."""
        target_file = tmp_path / "plain_module.py"
        target_file.write_text("value = 1\n", encoding="utf-8")

        ran = []

        class _Inner:
            def create_module(self, spec):
                return ModuleType(spec.name)

            def exec_module(self, module):
                ran.append(module)
                module.value = 1

        loader = kths_shim._Loader(_Inner(), str(target_file))
        spec = SimpleNamespace(name="plain_target")
        module = loader.create_module(spec)
        loader.exec_module(module)
        # The original loader ran.
        assert ran == [module]
        assert module.value == 1
        assert getattr(module, "_fl_metax_kths_patched", False) is False


class TestStatus:
    """status()'s snapshot."""

    def test_status_clean(self, kths_shim, monkeypatch):
        monkeypatch.setitem(
            sys.modules,
            "vllm.v1.attention.ops.triton_unified_attention",
            None,
        )
        assert kths_shim.status() == {
            "enabled": True,
            "armed": False,
            "patched": False,
        }
