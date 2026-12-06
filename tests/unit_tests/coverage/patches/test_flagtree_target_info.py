# Copyright (c) 2026 BAAI. All rights reserved.
"""FlagTree target_info AMD-predicate patch on a fake triton module."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("vllm", reason="requires real vllm")

import vllm_fl.patches.flagtree_target_info as fti  # noqa: E402


def _fake_target_info(arch="gfx1250", hip=True, with_constexpr=False):
    """A FlagTree-shaped triton.language.target_info stand-in."""
    mod = ModuleType("triton.language.target_info")

    def is_hip():
        return hip

    mod.is_hip = is_hip
    mod.current_target = lambda: SimpleNamespace(arch=arch)
    if with_constexpr:
        # FlagTree's constexpr decorator shape.
        def constexpr_function(fn):
            fn._fl_constexpr = True
            return fn

        mod.constexpr_function = constexpr_function
    return mod


@pytest.fixture
def fake_triton(monkeypatch):
    """Install a fake triton package the patch resolves through.

    ``import triton.language.target_info`` resolves through the parent
    package's attribute when the real package (with __path__) is already
    imported, so both sys.modules and the parent attr must point at the
    fake. On hosts without real triton, the sys.modules entry alone is
    enough; rebind the parent defensively either way.
    """
    target_info = _fake_target_info()
    monkeypatch.setitem(sys.modules, "triton.language.target_info", target_info)
    try:
        import triton.language as _real_lang

        monkeypatch.setattr(_real_lang, "target_info", target_info)
    except ImportError:
        pass
    fti.apply_flagtree_target_info.cache_clear()
    result = fti.apply_flagtree_target_info()
    assert result is True, "apply must succeed against the fake"
    assert hasattr(target_info, "is_hip_gfx1250"), "predicate installed"
    return target_info


class TestPredicateFamilies:
    @pytest.mark.parametrize(
        "name,arch,expected",
        [
            ("is_hip_gfx1250", "gfx1250", True),
            ("is_hip_gfx1250", "gfx1251", True),
            ("is_hip_gfx1250", "gfx1100", False),
            ("is_hip_cdna", "gfx90a", True),
            ("is_hip_cdna1", "gfx908", True),
            ("is_hip_cdna1", "gfx90a", False),
            ("is_hip_cdna2", "gfx90a", True),
            ("is_hip_rdna", "gfx1100", True),
            ("is_hip_gfx11", "gfx1101", True),
            ("is_hip_gfx12", "gfx1200", True),
            ("is_hip_gfx12", "gfx1100", False),
        ],
    )
    def test_arch_prefix_families(self, fake_triton, name, arch, expected):
        fake_triton.current_target = lambda: SimpleNamespace(arch=arch)
        assert getattr(fake_triton, name)() is expected

    def test_non_hip_targets_answer_false(self, fake_triton):
        fake_triton.is_hip = lambda: False
        assert fake_triton.is_hip_gfx1250() is False
        assert fake_triton.is_hip_cdna() is False

    def test_undeterminable_arch_answers_false(self, fake_triton):
        def raise_target():
            raise RuntimeError("no target")

        fake_triton.current_target = raise_target
        assert fake_triton.is_hip_gfx1250() is False

    def test_non_string_arch_answers_false(self, fake_triton):
        fake_triton.current_target = lambda: SimpleNamespace(arch=None)
        assert fake_triton.is_hip_rdna() is False

    def test_predicate_names(self, fake_triton):
        for name in fti._ARCH_PREDICATES:
            assert getattr(fake_triton, name).__name__ == name


class TestApplyContract:
    def test_adds_only_missing_names(self, fake_triton):
        # is_hip_gfx1250 family was added; is_hip was already present.
        assert hasattr(fake_triton, "is_hip_gfx1250")
        assert hasattr(fake_triton, "is_hip_cdna")

    def test_idempotent_when_names_exist(self, fake_triton):
        sentinel = fake_triton.is_hip_gfx1250
        fti.apply_flagtree_target_info()  # second call: everything present
        assert fake_triton.is_hip_gfx1250 is sentinel

    def test_cached_apply_is_free(self, fake_triton):
        assert fti.apply_flagtree_target_info() is True

    def test_constexpr_decorator_is_applied_when_offered(self, monkeypatch):
        target_info = _fake_target_info(with_constexpr=True)
        triton = ModuleType("triton")
        language = ModuleType("triton.language")
        monkeypatch.setitem(sys.modules, "triton", triton)
        monkeypatch.setitem(sys.modules, "triton.language", language)
        monkeypatch.setitem(sys.modules, "triton.language.target_info", target_info)
        fti.apply_flagtree_target_info.cache_clear()
        assert fti.apply_flagtree_target_info() is True
        assert target_info.is_hip_gfx1250._fl_constexpr is True

    def test_constexpr_decorator_failure_falls_back(self, monkeypatch):
        target_info = _fake_target_info()
        target_info.constexpr_function = lambda fn: (_ for _ in ()).throw(
            ValueError("bad decorator")
        )
        triton = ModuleType("triton")
        language = ModuleType("triton.language")
        monkeypatch.setitem(sys.modules, "triton", triton)
        monkeypatch.setitem(sys.modules, "triton.language", language)
        monkeypatch.setitem(sys.modules, "triton.language.target_info", target_info)
        fti.apply_flagtree_target_info.cache_clear()
        assert fti.apply_flagtree_target_info() is True
        # The plain predicate is installed despite the failing decorator.
        assert callable(target_info.is_hip_gfx1250)

    def test_triton_unavailable_returns_false(self, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def _blocked(name, *a, **k):
            if name.startswith("triton"):
                raise ImportError(name)
            return real_import(name, *a, **k)

        monkeypatch.setattr(builtins, "__import__", _blocked)
        fti.apply_flagtree_target_info.cache_clear()
        assert fti.apply_flagtree_target_info() is False
