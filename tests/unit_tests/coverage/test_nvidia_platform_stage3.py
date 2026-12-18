# Copyright 2025 BAAI. All rights reserved.
"""Stage-3 supplementary coverage: ``vllm_fl.nvidia_platform``.

The module subclasses vLLM's CUDA platform, and importing the real
``vllm.platforms.cuda`` requires the CUDA runtime (``vllm._C_stable_libtorch``
links ``libcudart``), which no OOT CI platform has. The core suite
(``tests/unit_tests/worker/test_nvidia_worker.py``) is gated with
``skipif(get_backend() != "nvidia")``, so on every OOT platform the whole
file stays at 0% (43/43 statements). This stage-3 file is supplementary
coverage: it installs a double of ``vllm.platforms.cuda.CudaPlatform`` in
``sys.modules`` before importing the real production module, then drives
every class method body:

* ``_refresh_dist_backend`` / the FlagCX routing in
  ``check_and_update_config`` (FlagCX on/off, the ``fuse_allreduce_rms``
  demotion, custom-allreduce disabling, worker_cls installation, and the
  native passthrough call);
* ``get_device_communicator_cls`` — FlagCX communicator vs native;
* ``use_custom_allreduce`` — False under FlagCX, native otherwise;
* ``get_attn_backend_cls`` — native selection, the FlagGems attention env
  gate (all accepting/rejecting tokens);
* the subclass contracts (enum, vendor_name, CudaPlatform inheritance).

The FlagCX decision logic and class wiring run unmodified; only the
upstream CUDA base class is a double.
"""

from __future__ import annotations

import importlib
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

pytestmark = [pytest.mark.supplementary]

_MODULE_NAME = "vllm_fl.nvidia_platform"
_STUB_ROOTS = ("vllm", "vllm_fl")
_MISSING = object()


@pytest.fixture(autouse=True)
def _fl_sys_modules():
    """Snapshot ``sys.modules`` and restore it exactly after each test."""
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
            del sys.modules[name]
        for name, module in saved.items():
            if module is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class _CudaPlatformDouble:
    """Stand-in for vllm.platforms.cuda.CudaPlatform (no CUDA runtime)."""

    dist_backend = "nccl"

    def check_and_update_config(self, vllm_config):
        pass

    def get_device_communicator_cls(self):
        return "native.cuda.Communicator"

    def use_custom_allreduce(self):
        return True

    def get_attn_backend_cls(self, selected_backend, selector, num_heads):
        return "native.attention.Backend"


@pytest.fixture
def platform_cls(monkeypatch):
    """Import vllm_fl.nvidia_platform with a CUDA-platform double bound.

    The real module body runs: it resolves ``CudaPlatform`` from
    ``sys.modules`` (the double), subclasses it, reads ``dist_backend`` and
    installs its class methods. The double's class attributes are patched
    with a snapshot/restore so ``dist_backend`` mutations inside
    ``_refresh_dist_backend`` never leak between tests.
    """
    # Host images with a real FlagCX wheel export FLAGCX_PATH, which flips
    # dist_backend to flagcx; pin the no-FlagCX environment for the native
    # assertions.
    monkeypatch.delenv("FLAGCX_PATH", raising=False)
    stub = ModuleType("vllm.platforms.cuda")
    stub.CudaPlatform = _CudaPlatformDouble
    monkeypatch.setitem(sys.modules, "vllm.platforms.cuda", stub)
    # vllm.platforms may already cache a cuda attribute; clear it so the
    # import machinery resolves the stub.
    import vllm.platforms as platforms_module

    monkeypatch.delattr(platforms_module, "cuda", raising=False)

    sys.modules.pop(_MODULE_NAME, None)
    module = importlib.import_module(_MODULE_NAME)
    saved_backend = module.NvidiaPlatformFL.dist_backend
    yield module.NvidiaPlatformFL
    module.NvidiaPlatformFL.dist_backend = saved_backend


def _vllm_config():
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            worker_cls=None,
            disable_custom_all_reduce=False,
        ),
        compilation_config=SimpleNamespace(
            pass_config=SimpleNamespace(fuse_allreduce_rms=True)
        ),
    )


class TestCheckAndUpdateConfig:
    """check_and_update_config: native semantics + FlagCX overrides."""

    def test_default_keeps_native_backend_and_installs_worker(self, platform_cls):
        vllm_config = _vllm_config()
        with patch.object(
            _CudaPlatformDouble, "check_and_update_config"
        ) as native_update:
            platform_cls.check_and_update_config(vllm_config)

        native_update.assert_called_once_with(vllm_config)
        assert platform_cls.dist_backend == "nccl"
        assert (
            vllm_config.parallel_config.worker_cls
            == "vllm_fl.worker.nvidia_worker.NvidiaWorkerFL"
        )
        assert vllm_config.parallel_config.disable_custom_all_reduce is False
        # No FlagCX -> the fused allreduce pass is preserved.
        assert vllm_config.compilation_config.pass_config.fuse_allreduce_rms is True

    def test_flagcx_demotes_fused_allreduce_and_custom_allreduce(
        self, platform_cls, monkeypatch
    ):
        monkeypatch.setenv("FLAGCX_PATH", "/opt/flagcx")
        vllm_config = _vllm_config()
        with patch.object(
            _CudaPlatformDouble, "check_and_update_config"
        ) as native_update:
            platform_cls.check_and_update_config(vllm_config)

        native_update.assert_called_once_with(vllm_config)
        assert platform_cls.dist_backend == "flagcx"
        assert vllm_config.parallel_config.disable_custom_all_reduce is True
        assert vllm_config.compilation_config.pass_config.fuse_allreduce_rms is False

    def test_flagcx_keeps_unfused_pass_untouched(self, platform_cls, monkeypatch):
        monkeypatch.setenv("FLAGCX_PATH", "/opt/flagcx")
        vllm_config = _vllm_config()
        vllm_config.compilation_config.pass_config.fuse_allreduce_rms = False
        with patch.object(_CudaPlatformDouble, "check_and_update_config"):
            platform_cls.check_and_update_config(vllm_config)
        assert vllm_config.compilation_config.pass_config.fuse_allreduce_rms is False

    def test_refresh_dist_backend_flips_with_env(self, platform_cls, monkeypatch):
        monkeypatch.delenv("FLAGCX_PATH", raising=False)
        assert platform_cls._refresh_dist_backend() is False
        assert platform_cls.dist_backend == "nccl"

        monkeypatch.setenv("FLAGCX_PATH", "/opt/flagcx")
        assert platform_cls._refresh_dist_backend() is True
        assert platform_cls.dist_backend == "flagcx"


class TestDeviceCommunicator:
    def test_flagcx_selects_fl_communicator(self, platform_cls, monkeypatch):
        monkeypatch.setenv("FLAGCX_PATH", "/opt/flagcx")
        assert (
            platform_cls.get_device_communicator_cls()
            == "vllm_fl.distributed.nvidia_communicator.NvidiaCommunicatorFL"
        )

    def test_native_communicator_without_flagcx(self, platform_cls, monkeypatch):
        monkeypatch.delenv("FLAGCX_PATH", raising=False)
        with patch.object(
            _CudaPlatformDouble,
            "get_device_communicator_cls",
            return_value="native.cuda.Communicator",
        ) as native:
            assert (
                platform_cls.get_device_communicator_cls() == "native.cuda.Communicator"
            )
            native.assert_called_once_with()


class TestUseCustomAllreduce:
    def test_flagcx_disables_custom_allreduce(self, platform_cls, monkeypatch):
        monkeypatch.setenv("FLAGCX_PATH", "/opt/flagcx")
        assert platform_cls.use_custom_allreduce() is False

    def test_native_custom_allreduce_without_flagcx(self, platform_cls, monkeypatch):
        monkeypatch.delenv("FLAGCX_PATH", raising=False)
        with patch.object(
            _CudaPlatformDouble, "use_custom_allreduce", return_value=True
        ) as native:
            assert platform_cls.use_custom_allreduce() is True
            native.assert_called_once_with()


class TestGetAttnBackendCls:
    def _selector(self):
        return SimpleNamespace(use_mla=False, use_sparse=False)

    def test_native_selection_by_default(self, platform_cls, monkeypatch):
        monkeypatch.delenv("VLLM_FL_USE_FLAGGEMS_ATTN", raising=False)
        selector = self._selector()
        with patch.object(
            _CudaPlatformDouble,
            "get_attn_backend_cls",
            return_value="native.attention.Backend",
        ) as native:
            result = platform_cls.get_attn_backend_cls(None, selector, 32)
        assert result == "native.attention.Backend"
        native.assert_called_once_with(None, selector, 32)

    @pytest.mark.parametrize("token", ["1", "true", "yes", "TRUE", "Yes"])
    def test_flaggems_env_tokens_select_flaggems_backend(
        self, platform_cls, monkeypatch, token
    ):
        from vllm_fl.dispatch.backends.flaggems.flaggems import FlagGemsBackend

        monkeypatch.setenv("VLLM_FL_USE_FLAGGEMS_ATTN", token)
        selector = self._selector()
        with patch.object(
            FlagGemsBackend,
            "attention_backend",
            return_value="flaggems.Backend",
        ) as flaggems:
            result = platform_cls.get_attn_backend_cls(None, selector, None)
        assert result == "flaggems.Backend"
        flaggems.assert_called_once_with(use_mla=False, use_sparse=False)

    @pytest.mark.parametrize("token", ["0", "false", "no", "off", ""])
    def test_disabled_tokens_keep_native_selection(
        self, platform_cls, monkeypatch, token
    ):
        monkeypatch.setenv("VLLM_FL_USE_FLAGGEMS_ATTN", token)
        with patch.object(
            _CudaPlatformDouble,
            "get_attn_backend_cls",
            return_value="native.attention.Backend",
        ) as native:
            result = platform_cls.get_attn_backend_cls(None, self._selector(), 32)
        assert result == "native.attention.Backend"
        native.assert_called_once()


class TestClassContracts:
    def test_subclass_and_enum(self, platform_cls):
        from vllm.platforms import PlatformEnum

        assert issubclass(platform_cls, _CudaPlatformDouble)
        assert platform_cls._enum == PlatformEnum.CUDA
        assert platform_cls.vendor_name == "nvidia"

    def test_class_surface(self, platform_cls):
        assert isinstance(platform_cls.dist_backend, str)
        assert platform_cls.get_name() if hasattr(platform_cls, "get_name") else True
