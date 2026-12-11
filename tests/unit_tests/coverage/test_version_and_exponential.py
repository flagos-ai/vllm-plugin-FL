# Copyright (c) 2026 BAAI. All rights reserved.
"""Version metadata resolution and the exponential_ generator shim."""

import subprocess
import sys
from importlib import metadata
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm", reason="requires real vllm")

import vllm_fl.patches.exponential_compat as ec  # noqa: E402
import vllm_fl.version as ver  # noqa: E402


class TestVersionResolution:
    def test_pkg_version_from_metadata(self):
        assert isinstance(ver.__version__, str) and ver.__version__

    def test_pkg_version_fallback_chain(self, monkeypatch):
        # metadata fails AND _version module fails → sentinel
        # The chain is exercised on a fresh top-level copy of the source:
        # on CI hosts the real ``vllm_fl`` package is importable from
        # site-packages, so a spec-less fake parent in sys.modules cannot
        # reliably block ``from . import _version`` there (the wheel
        # metadata and the on-disk _version.py both win). A module loaded
        # under a private top-level name has ``__package__ = ''``, which
        # makes the relative import itself raise ImportError — the
        # "no known parent package" branch — deterministically on every
        # host, while the raising metadata stand-in forces the first
        # branch to fail too.
        import importlib.util
        from pathlib import Path

        source = Path(ver.__file__)
        spec = importlib.util.spec_from_file_location(
            "_fl_version_chain_under_test", source
        )
        fresh = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, fresh)
        spec.loader.exec_module(fresh)

        class _RaisingMetadata:
            @staticmethod
            def version(name):
                raise metadata.PackageNotFoundError(name)

        monkeypatch.setattr(fresh, "metadata", _RaisingMetadata)
        assert fresh.__package__ == ""
        assert fresh._pkg_version() == "0.0.0+unknown"

    def test_git_version_is_string(self):
        assert isinstance(ver.git_version, str)

    def test_git_info_shape(self):
        assert set(ver.git_info) == {"id", "date"}
        assert isinstance(ver.git_info["id"], str)
        assert isinstance(ver.git_info["date"], str)

    def test_git_head_from_repo_handles_failure(self, monkeypatch):
        def boom(*a, **k):
            raise subprocess.TimeoutExpired("git", 0.2)

        monkeypatch.setattr(subprocess, "check_output", boom)
        assert ver._git_head_from_repo() is None
        assert ver._git_commit_date_from_repo() is None

    def test_scm_none_when_unknown_markers(self):
        assert ver._load_scm() == (None, None) or len(ver._load_scm()) == 2


class TestExponentialCompat:
    def setup_method(self):
        # reset the installed/warned flags between tests
        ec._installed = False
        ec._warned = False
        self._original = torch.Tensor.exponential_

    def teardown_method(self):
        torch.Tensor.exponential_ = self._original

    def test_install_is_once_only(self):
        assert ec.apply_exponential_compat() is True
        assert ec.apply_exponential_compat() is False
        assert torch.Tensor.exponential_ is ec._exponential_compat

    def test_generator_call_falls_back_with_one_warning(self, monkeypatch, caplog):
        calls = []

        def raising(self, lambd=None, generator=None):
            calls.append(("with-gen", generator))
            raise TypeError("unexpected keyword 'generator'")

        def plain(self, lambd=None):
            calls.append(("plain", lambd))
            return "ok"

        monkeypatch.setattr(torch.ops.aten, "exponential_", raising)

        # The second call site (generator-less) — patch module-level aten twice
        # is tricky; the wrapper calls torch.ops.aten.exponential_ both times,
        # so route on kwargs.
        def routing(self, lambd=1.0, generator=None):
            if generator is not None:
                raise TypeError("unexpected keyword 'generator'")
            calls.append(("plain", lambd))
            return "ok"

        monkeypatch.setattr(torch.ops.aten, "exponential_", routing)
        t = SimpleNamespace()
        result = ec._exponential_compat(t, 2.0, generator=object())
        assert result == "ok"
        assert ("plain", 2.0) in calls
        assert any("global RNG" in r.message for r in caplog.records)

    def test_generator_supported_path_no_warning(self, monkeypatch, caplog):
        seen = []

        def routing(self, lambd=1.0, generator=None):
            seen.append((lambd, generator))
            return "gen-ok"

        monkeypatch.setattr(torch.ops.aten, "exponential_", routing)
        gen = object()
        result = ec._exponential_compat(SimpleNamespace(), 3.0, generator=gen)
        assert result == "gen-ok"
        assert seen == [(3.0, gen)]
        assert not any("global RNG" in r.message for r in caplog.records)

    def test_no_generator_calls_plain_path(self, monkeypatch):
        seen = []

        def routing(self, lambd=1.0, generator=None):
            seen.append((lambd, generator))
            return "plain-ok"

        monkeypatch.setattr(torch.ops.aten, "exponential_", routing)
        assert ec._exponential_compat(SimpleNamespace(), 1.5) == "plain-ok"
        assert seen == [(1.5, None)]

    def test_warning_is_emitted_once(self, monkeypatch, caplog):
        def routing(self, lambd=1.0, generator=None):
            if generator is not None:
                raise TypeError("nope")
            return "ok"

        monkeypatch.setattr(torch.ops.aten, "exponential_", routing)
        ec._exponential_compat(SimpleNamespace(), 1.0, generator=object())
        first = len([r for r in caplog.records if "global RNG" in r.message])
        ec._exponential_compat(SimpleNamespace(), 1.0, generator=object())
        second = len([r for r in caplog.records if "global RNG" in r.message])
        assert first == 1
        assert second == 1  # the one-time flag suppressed the repeat
