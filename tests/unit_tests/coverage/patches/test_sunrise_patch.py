# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the Sunrise/PTPU vendor patch orchestrator.

``vllm_fl/dispatch/backends/vendor/sunrise/patch.py`` wires the Sunrise
(PTPU) runtime into vLLM 0.32 before model construction.  The module's
top level only imports the stdlib and torch, so the real source is loaded
under its package name against a fabricated ``vllm`` graph (the
``test_iluvatar_backend_patches`` loader-restore idiom); the ``vllm_fl``
package chain keeps the real ``__path__`` so the module's relative
``.impl`` imports resolve without executing the real package inits.

Coverage targets, all CPU and deterministic:

* ``apply_sunrise_patches`` — the ``ptpu`` device gate, the six-patch
  application order and the ``_patches_applied`` idempotence flag;
* ``patch_graph_capture_runtime`` — delegation to ``.impl.graph_capture``
  and the propagating ImportError when the impl package is unavailable;
* ``patch_flagcx_stream_adapter`` — the device gate, the ``FLAGCX_PATH``
  directory test before the ``sys.path`` append (real dir, missing dir,
  empty string, already present), the ``plugin.interservice.flagcx_wrapper``
  → ``flagcx.api`` importlib fallback, both-imports-failure degradation to
  a warning, the ``_sunrise_stream_patch_applied`` idempotence marker, the
  saved-original rollback contract, and the ``_StreamView`` pointer
  extraction arms (``c_void_p``, int, ``ptpu_stream``/``cuda_stream``
  attributes, nested pointers, callable ``stream()``, None and unsupported
  rejections, attribute delegation to the original);
* ``patch_distributed_runtime`` — the device gate, the ``flagcx``
  ``dist_backend`` pinning on platform instance and class (including a
  class-type ``current_platform``), the ``_sunrise_all_gather_patched``
  marker, import-failure degradation, and the installed ``_all_gather``
  closure (world-size-1 passthrough, dim assertions, pyflagcx-comm
  disabled/absent fallback to ``DeviceCommunicatorBase.all_gather``, the
  ``all_gatherv`` dim-0 direct return and the movedim/reshape reduction
  checked against a ``torch.cat`` oracle);
* ``patch_op_cls`` — the OOT registration of
  ``SunriseVocabParallelEmbedding``, register-failure and import-failure
  warnings;
* ``patch_accelerator_memory_api`` — the device gate, the seven
  torch.ptpu → torch.accelerator function mappings (including the
  ``get_memory_info`` ← ``mem_get_info`` rename), the idempotence marker
  and the missing-function warning;
* ``patch_accelerator_memory_stats`` — the device gate, the native
  ``memory_stats`` preservation, the idempotence marker, the installed
  snapshot dict (peak clamped to the current allocation, device
  passthrough) and the frozen-namespace warning.
"""

import ctypes
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[4]
_SOURCE = (
    _ROOT / "vllm_fl" / "dispatch" / "backends" / "vendor" / "sunrise" / "patch.py"
)

_PATCH_ORDER = [
    "patch_accelerator_memory_stats",
    "patch_accelerator_memory_api",
    "patch_graph_capture_runtime",
    "patch_flagcx_stream_adapter",
    "patch_distributed_runtime",
    "patch_op_cls",
]


def _leaf(name, **attrs):
    """A fabricated leaf module (no ``__path``, no on-disk backing)."""
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _pkg(name, **attrs):
    """A fabricated package with an empty ``__path__``."""
    module = _leaf(name, **attrs)
    module.__path__ = []
    return module


def _install_platform(monkeypatch, device_type="ptpu"):
    """Point the fabricated ``vllm.platforms`` at a fresh platform object.

    A new class per call keeps the class-level ``dist_backend`` writes of
    ``patch_distributed_runtime`` local to one test.
    """

    class _Platform:
        def __init__(self, device_type):
            self.device_type = device_type

    platform = _Platform(device_type)
    monkeypatch.setattr(sys.modules["vllm.platforms"], "current_platform", platform)
    return platform


def _recorder(value):
    """A torch.ptpu counter double returning ``value`` and logging devices."""
    log = []

    def fn(device=None):
        log.append(device)
        return value

    return fn, log


@pytest.fixture
def sunrise(monkeypatch):
    """Load the real sunrise ``patch.py`` under its package path.

    Only the ``vllm`` graph is fabricated; the ``vllm_fl`` chain points
    ``__path__`` at the real source tree without executing the real
    package ``__init__`` files, so the module's relative ``.impl``
    imports resolve exactly as in production.
    """
    monkeypatch.setitem(sys.modules, "vllm", _pkg("vllm"))
    monkeypatch.setitem(
        sys.modules,
        "vllm.platforms",
        _leaf("vllm.platforms", current_platform=SimpleNamespace(device_type="cpu")),
    )
    for name, path in (
        ("vllm_fl", _ROOT / "vllm_fl"),
        ("vllm_fl.dispatch", _ROOT / "vllm_fl" / "dispatch"),
        ("vllm_fl.dispatch.backends", _ROOT / "vllm_fl" / "dispatch" / "backends"),
        (
            "vllm_fl.dispatch.backends.vendor",
            _ROOT / "vllm_fl" / "dispatch" / "backends" / "vendor",
        ),
        (
            "vllm_fl.dispatch.backends.vendor.sunrise",
            _ROOT / "vllm_fl" / "dispatch" / "backends" / "vendor" / "sunrise",
        ),
    ):
        package = ModuleType(name)
        package.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, package)
    spec = importlib.util.spec_from_file_location(
        "vllm_fl.dispatch.backends.vendor.sunrise.patch", _SOURCE
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(
        sys.modules, "vllm_fl.dispatch.backends.vendor.sunrise.patch", module
    )
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# apply_sunrise_patches
# ---------------------------------------------------------------------------


class TestApplySunrisePatches:
    """The orchestrator gate, patch order and idempotence flag."""

    def test_non_ptpu_platform_applies_nothing(self, sunrise, monkeypatch):
        _install_platform(monkeypatch, "cuda")

        def _boom():
            raise AssertionError("patch must not run outside ptpu")

        for name in _PATCH_ORDER:
            monkeypatch.setattr(sunrise, name, _boom)
        sunrise.apply_sunrise_patches()
        assert sunrise._patches_applied is False

    def test_ptpu_platform_applies_every_patch_in_order(self, sunrise, monkeypatch):
        _install_platform(monkeypatch, "ptpu")
        order = []
        for name in _PATCH_ORDER:
            monkeypatch.setattr(sunrise, name, lambda n=name: order.append(n))
        sunrise.apply_sunrise_patches()
        assert order == _PATCH_ORDER
        assert sunrise._patches_applied is True

    def test_second_call_short_circuits_on_flag(self, sunrise, monkeypatch):
        _install_platform(monkeypatch, "ptpu")
        order = []
        for name in _PATCH_ORDER:
            monkeypatch.setattr(sunrise, name, lambda n=name: order.append(n))
        sunrise.apply_sunrise_patches()
        assert sunrise._patches_applied is True
        order.clear()

        def _boom():
            raise AssertionError("second apply must be a no-op")

        for name in _PATCH_ORDER:
            monkeypatch.setattr(sunrise, name, _boom)
        sunrise.apply_sunrise_patches()
        assert order == []


# ---------------------------------------------------------------------------
# patch_graph_capture_runtime
# ---------------------------------------------------------------------------


class TestPatchGraphCaptureRuntime:
    """The delegation to the impl module and its failure propagation."""

    def test_delegates_to_the_impl_module(self, sunrise, monkeypatch):
        calls = []
        monkeypatch.setitem(
            sys.modules,
            "vllm_fl.dispatch.backends.vendor.sunrise.impl",
            _pkg("vllm_fl.dispatch.backends.vendor.sunrise.impl"),
        )
        monkeypatch.setitem(
            sys.modules,
            "vllm_fl.dispatch.backends.vendor.sunrise.impl.graph_capture",
            _leaf(
                "vllm_fl.dispatch.backends.vendor.sunrise.impl.graph_capture",
                patch_graph_capture_runtime=lambda: calls.append("patched"),
            ),
        )
        sunrise.patch_graph_capture_runtime()
        assert calls == ["patched"]

    def test_impl_import_failure_propagates(self, sunrise, monkeypatch):
        """The delegation has no except arm: an ImportError must escape."""
        monkeypatch.setitem(
            sys.modules, "vllm_fl.dispatch.backends.vendor.sunrise.impl", None
        )
        with pytest.raises(ImportError):
            sunrise.patch_graph_capture_runtime()


# ---------------------------------------------------------------------------
# patch_flagcx_stream_adapter
# ---------------------------------------------------------------------------


def _make_flagcx_library():
    """A fresh FLAGCXLibrary double recording native stream copies."""
    native_calls = []

    def _native_stream_copy(lib_self, stream):
        native_calls.append((lib_self, stream))
        return "native-copy-result"

    class _Library:
        adaptor_stream_copy = staticmethod(_native_stream_copy)

    _Library.native_calls = native_calls
    return _Library


def _install_flagcx_wrapper(monkeypatch, library_cls):
    """Install the plugin.interservice wrapper tree carrying ``library_cls``."""
    monkeypatch.setitem(sys.modules, "plugin", ModuleType("plugin"))
    monkeypatch.setitem(
        sys.modules, "plugin.interservice", ModuleType("plugin.interservice")
    )
    monkeypatch.setitem(
        sys.modules,
        "plugin.interservice.flagcx_wrapper",
        _leaf("plugin.interservice.flagcx_wrapper", FLAGCXLibrary=library_cls),
    )


@pytest.fixture
def flagcx_baseline(monkeypatch):
    """Deterministic FLAGCX_PATH and a rolled-back sys.path for one test.

    The production ``sys.path`` append has no rollback of its own; the
    snapshot both makes the observation exact and undoes the mutation.
    """
    monkeypatch.delenv("FLAGCX_PATH", raising=False)
    monkeypatch.setattr(sys, "path", sys.path.copy())


class TestPatchFlagcxStreamAdapter:
    """The FlagCX stream adapter ABI patch."""

    def _apply(self, sunrise, monkeypatch):
        """Install the wrapper tree on a ptpu platform and run the patch."""
        library = _make_flagcx_library()
        _install_flagcx_wrapper(monkeypatch, library)
        _install_platform(monkeypatch, "ptpu")
        sunrise.patch_flagcx_stream_adapter()
        return library

    def _copy(self, library, stream):
        """Invoke the patched copy; return (result, native view)."""
        instance = library()
        result = instance.adaptor_stream_copy(stream)
        lib_self, view = library.native_calls[-1]
        assert lib_self is instance
        return result, view

    def test_non_ptpu_platform_returns_untouched(
        self, sunrise, monkeypatch, flagcx_baseline, tmp_path
    ):
        flagcx_root = tmp_path / "flagcx-root"
        flagcx_root.mkdir()
        monkeypatch.setenv("FLAGCX_PATH", str(flagcx_root))
        library = _make_flagcx_library()
        _install_flagcx_wrapper(monkeypatch, library)
        _install_platform(monkeypatch, "cpu")
        sunrise.patch_flagcx_stream_adapter()
        assert str(flagcx_root) not in sys.path
        assert not hasattr(library, "_sunrise_stream_patch_applied")

    def test_platform_without_device_type_returns(
        self, sunrise, monkeypatch, flagcx_baseline
    ):
        library = _make_flagcx_library()
        _install_flagcx_wrapper(monkeypatch, library)
        monkeypatch.setattr(
            sys.modules["vllm.platforms"], "current_platform", SimpleNamespace()
        )
        sunrise.patch_flagcx_stream_adapter()
        assert not hasattr(library, "_sunrise_stream_patch_applied")

    def test_flagcx_path_dir_appended_to_sys_path(
        self, sunrise, monkeypatch, flagcx_baseline, tmp_path
    ):
        flagcx_root = tmp_path / "flagcx-root"
        flagcx_root.mkdir()
        monkeypatch.setenv("FLAGCX_PATH", str(flagcx_root))
        library = self._apply(sunrise, monkeypatch)
        assert sys.path[-1] == str(flagcx_root)
        assert library._sunrise_stream_patch_applied is True

    def test_flagcx_path_missing_dir_not_appended(
        self, sunrise, monkeypatch, flagcx_baseline, tmp_path
    ):
        missing = tmp_path / "does-not-exist"
        monkeypatch.setenv("FLAGCX_PATH", str(missing))
        library = self._apply(sunrise, monkeypatch)
        assert str(missing) not in sys.path
        assert library._sunrise_stream_patch_applied is True

    def test_empty_flagcx_path_not_appended(
        self, sunrise, monkeypatch, flagcx_baseline
    ):
        before = list(sys.path)
        monkeypatch.setenv("FLAGCX_PATH", "")
        library = self._apply(sunrise, monkeypatch)
        assert sys.path == before
        assert library._sunrise_stream_patch_applied is True

    def test_flagcx_path_already_on_path_not_duplicated(
        self, sunrise, monkeypatch, flagcx_baseline, tmp_path
    ):
        flagcx_root = tmp_path / "flagcx-root"
        flagcx_root.mkdir()
        sys.path.append(str(flagcx_root))
        monkeypatch.setenv("FLAGCX_PATH", str(flagcx_root))
        library = self._apply(sunrise, monkeypatch)
        assert sys.path.count(str(flagcx_root)) == 1
        assert library._sunrise_stream_patch_applied is True

    def test_patch_saves_original_and_marks_applied(
        self, sunrise, monkeypatch, flagcx_baseline, caplog
    ):
        library = _make_flagcx_library()
        original = library.adaptor_stream_copy
        _install_flagcx_wrapper(monkeypatch, library)
        _install_platform(monkeypatch, "ptpu")
        with caplog.at_level("INFO"):
            sunrise.patch_flagcx_stream_adapter()
        assert library._sunrise_original_stream_copy is original
        assert library.adaptor_stream_copy is not original
        assert library._sunrise_stream_patch_applied is True
        assert any("Patched FlagCX stream adapter" in r.message for r in caplog.records)
        # Rollback contract: the saved original restores the pre-patch ABI.
        library.adaptor_stream_copy = library._sunrise_original_stream_copy
        assert library.adaptor_stream_copy is original

    def test_second_application_is_idempotent(
        self, sunrise, monkeypatch, flagcx_baseline
    ):
        library = self._apply(sunrise, monkeypatch)
        first = library.adaptor_stream_copy
        sunrise.patch_flagcx_stream_adapter()
        assert library.adaptor_stream_copy is first

    def test_wrapper_import_failure_falls_back_to_flagcx_api(
        self, sunrise, monkeypatch, flagcx_baseline
    ):
        monkeypatch.setitem(sys.modules, "plugin.interservice.flagcx_wrapper", None)
        api_library = _make_flagcx_library()
        monkeypatch.setitem(sys.modules, "flagcx", _pkg("flagcx"))
        monkeypatch.setitem(
            sys.modules,
            "flagcx.api",
            _leaf("flagcx.api", FLAGCXLibrary=api_library),
        )
        _install_platform(monkeypatch, "ptpu")
        sunrise.patch_flagcx_stream_adapter()
        assert api_library._sunrise_stream_patch_applied is True

    def test_both_imports_fail_only_warns(
        self, sunrise, monkeypatch, flagcx_baseline, caplog
    ):
        monkeypatch.setitem(sys.modules, "plugin.interservice.flagcx_wrapper", None)
        monkeypatch.setitem(sys.modules, "flagcx", None)
        monkeypatch.setitem(sys.modules, "flagcx.api", None)
        _install_platform(monkeypatch, "ptpu")
        with caplog.at_level("WARNING"):
            sunrise.patch_flagcx_stream_adapter()  # must not raise
        assert any(
            "Failed to patch FlagCX stream adapter" in r.message for r in caplog.records
        )

    def test_library_without_adaptor_stream_copy_only_warns(
        self, sunrise, monkeypatch, flagcx_baseline, caplog
    ):
        class _Bare:
            pass

        _install_flagcx_wrapper(monkeypatch, _Bare)
        _install_platform(monkeypatch, "ptpu")
        with caplog.at_level("WARNING"):
            sunrise.patch_flagcx_stream_adapter()  # must not raise
        assert any(
            "Failed to patch FlagCX stream adapter" in r.message for r in caplog.records
        )


class TestStreamViewExtraction:
    """The ``_StreamView`` pointer extraction installed by the adapter."""

    def _apply(self, sunrise, monkeypatch):
        library = _make_flagcx_library()
        _install_flagcx_wrapper(monkeypatch, library)
        _install_platform(monkeypatch, "ptpu")
        sunrise.patch_flagcx_stream_adapter()
        return library

    def _copy(self, library, stream):
        instance = library()
        result = instance.adaptor_stream_copy(stream)
        lib_self, view = library.native_calls[-1]
        assert lib_self is instance
        return result, view

    def test_c_void_p_pointer_is_unwrapped(self, sunrise, monkeypatch, flagcx_baseline):
        library = self._apply(sunrise, monkeypatch)
        result, view = self._copy(library, ctypes.c_void_p(0x1234))
        assert result == "native-copy-result"
        assert view.cuda_stream == 0x1234
        assert view.ptpu_stream == 0x1234

    def test_c_void_p_none_pointer_raises(self, sunrise, monkeypatch, flagcx_baseline):
        library = self._apply(sunrise, monkeypatch)
        with pytest.raises(ValueError, match="Stream pointer is None"):
            library().adaptor_stream_copy(ctypes.c_void_p())

    def test_int_stream_pointer_passes_through(
        self, sunrise, monkeypatch, flagcx_baseline
    ):
        library = self._apply(sunrise, monkeypatch)
        _, view = self._copy(library, 555)
        assert view.cuda_stream == 555
        assert view.ptpu_stream == 555

    def test_ptpu_stream_attribute_is_extracted(
        self, sunrise, monkeypatch, flagcx_baseline
    ):
        library = self._apply(sunrise, monkeypatch)

        class _Stream:
            ptpu_stream = 777

        _, view = self._copy(library, _Stream())
        assert view.cuda_stream == 777

    def test_cuda_stream_attribute_is_extracted(
        self, sunrise, monkeypatch, flagcx_baseline
    ):
        library = self._apply(sunrise, monkeypatch)

        class _Stream:
            ptpu_stream = None
            cuda_stream = 888

        _, view = self._copy(library, _Stream())
        assert view.cuda_stream == 888

    def test_nested_stream_pointer_recurses(
        self, sunrise, monkeypatch, flagcx_baseline
    ):
        library = self._apply(sunrise, monkeypatch)

        class _Inner:
            cuda_stream = 999

        class _Stream:
            ptpu_stream = _Inner()

        _, view = self._copy(library, _Stream())
        assert view.cuda_stream == 999

    def test_callable_stream_method_is_extracted(
        self, sunrise, monkeypatch, flagcx_baseline
    ):
        library = self._apply(sunrise, monkeypatch)

        class _Stream:
            def stream(self):
                return ctypes.c_void_p(4242)

        _, view = self._copy(library, _Stream())
        assert view.cuda_stream == 4242

    def test_callable_stream_returning_none_is_rejected(
        self, sunrise, monkeypatch, flagcx_baseline
    ):
        library = self._apply(sunrise, monkeypatch)

        class _Stream:
            def stream(self):
                return None

        with pytest.raises(AttributeError, match="Unsupported PTPU stream"):
            library().adaptor_stream_copy(_Stream())

    def test_non_callable_stream_attribute_is_rejected(
        self, sunrise, monkeypatch, flagcx_baseline
    ):
        library = self._apply(sunrise, monkeypatch)

        class _Stream:
            stream = 123  # present but not callable

        with pytest.raises(AttributeError, match="Unsupported PTPU stream"):
            library().adaptor_stream_copy(_Stream())

    def test_unsupported_stream_object_is_rejected(
        self, sunrise, monkeypatch, flagcx_baseline
    ):
        library = self._apply(sunrise, monkeypatch)
        with pytest.raises(AttributeError, match="Unsupported PTPU stream"):
            library().adaptor_stream_copy(object())

    def test_view_delegates_unknown_attributes_to_original(
        self, sunrise, monkeypatch, flagcx_baseline
    ):
        library = self._apply(sunrise, monkeypatch)

        class _Stream:
            def __init__(self):
                self.ptpu_stream = 4242
                self.label = "original-stream"

        stream = _Stream()
        _, view = self._copy(library, stream)
        assert view._original is stream
        assert view.label == "original-stream"
        # Resolved attributes stay the extracted pointer pair.
        assert view.cuda_stream == 4242
        assert view.ptpu_stream == 4242


# ---------------------------------------------------------------------------
# patch_distributed_runtime
# ---------------------------------------------------------------------------


def _distributed_env(monkeypatch):
    """Fabricate the imports ``patch_distributed_runtime`` needs.

    Returns fresh ``(DeviceCommunicatorBase, CommunicatorFL, base_calls)``
    per call so class-level markers never leak between tests.
    """
    base_calls = []

    class DeviceCommunicatorBase:
        def all_gather(self, input_, dim):
            base_calls.append((input_, dim))
            return ("base-all-gather", input_, dim)

    monkeypatch.setitem(sys.modules, "vllm.distributed", _pkg("vllm.distributed"))
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.device_communicators",
        _pkg("vllm.distributed.device_communicators"),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.device_communicators.base_device_communicator",
        _leaf(
            "vllm.distributed.device_communicators.base_device_communicator",
            DeviceCommunicatorBase=DeviceCommunicatorBase,
        ),
    )
    monkeypatch.setitem(sys.modules, "vllm_fl.distributed", _pkg("vllm_fl.distributed"))

    class CommunicatorFL:
        pass

    monkeypatch.setitem(
        sys.modules,
        "vllm_fl.distributed.communicator",
        _leaf("vllm_fl.distributed.communicator", CommunicatorFL=CommunicatorFL),
    )
    return DeviceCommunicatorBase, CommunicatorFL, base_calls


class TestPatchDistributedRuntime:
    """The FlagCX/pccl communicator selection patch."""

    def test_non_ptpu_platform_installs_nothing(self, sunrise, monkeypatch):
        _, communicator, base_calls = _distributed_env(monkeypatch)
        platform = _install_platform(monkeypatch, "cpu")
        sunrise.patch_distributed_runtime()
        assert not hasattr(communicator, "all_gather")
        assert not hasattr(platform, "dist_backend")
        assert not hasattr(type(platform), "dist_backend")
        assert base_calls == []

    def test_dist_backend_pinned_on_instance_and_class(self, sunrise, monkeypatch):
        _, communicator, _ = _distributed_env(monkeypatch)
        platform = _install_platform(monkeypatch, "ptpu")
        sunrise.patch_distributed_runtime()
        assert platform.dist_backend == "flagcx"
        assert type(platform).dist_backend == "flagcx"
        assert communicator._sunrise_all_gather_patched is True

    def test_platform_class_identity_when_current_platform_is_type(
        self, sunrise, monkeypatch
    ):
        _, communicator, _ = _distributed_env(monkeypatch)

        class _PlatformClass:
            device_type = "ptpu"

        monkeypatch.setattr(
            sys.modules["vllm.platforms"], "current_platform", _PlatformClass
        )
        sunrise.patch_distributed_runtime()
        assert _PlatformClass.dist_backend == "flagcx"
        assert communicator._sunrise_all_gather_patched is True

    def test_existing_marker_prevents_repatch(self, sunrise, monkeypatch):
        _, communicator, _ = _distributed_env(monkeypatch)
        sentinel = object()
        communicator.all_gather = sentinel
        communicator._sunrise_all_gather_patched = True
        platform = _install_platform(monkeypatch, "ptpu")
        sunrise.patch_distributed_runtime()
        assert communicator.all_gather is sentinel
        # The backend flag is still refreshed on every application.
        assert platform.dist_backend == "flagcx"

    def test_import_failure_only_warns(self, sunrise, monkeypatch, caplog):
        _distributed_env(monkeypatch)
        monkeypatch.setitem(sys.modules, "vllm_fl.distributed.communicator", None)
        _install_platform(monkeypatch, "ptpu")
        with caplog.at_level("WARNING"):
            sunrise.patch_distributed_runtime()  # must not raise
        assert any(
            "Failed to configure Sunrise distributed runtime" in r.message
            for r in caplog.records
        )

    def test_info_log_on_success(self, sunrise, monkeypatch, caplog):
        _, _, _ = _distributed_env(monkeypatch)
        _install_platform(monkeypatch, "ptpu")
        with caplog.at_level("INFO"):
            sunrise.patch_distributed_runtime()
        assert any(
            "Configured Sunrise/PTPU to use FlagCX communicator" in r.message
            for r in caplog.records
        )


class _FakeCommunicator:
    """Self double for the installed ``_all_gather`` closure."""

    def __init__(self, world_size, pyflagcx_comm=None, gatherv_result=None):
        self.world_size = world_size
        self.pyflagcx_comm = pyflagcx_comm
        self.gatherv_calls = []
        self._gatherv_result = gatherv_result

    def all_gatherv(self, input_, dim=0, sizes=None):
        self.gatherv_calls.append((input_, dim, sizes))
        return self._gatherv_result


class TestSunriseAllGather:
    """The ``_all_gather`` closure installed onto ``CommunicatorFL``."""

    def _installed(self, sunrise, monkeypatch):
        _, communicator, base_calls = _distributed_env(monkeypatch)
        _install_platform(monkeypatch, "ptpu")
        sunrise.patch_distributed_runtime()
        return communicator, base_calls

    def test_world_size_one_returns_input_unchanged(self, sunrise, monkeypatch):
        communicator, _ = self._installed(sunrise, monkeypatch)
        tensor = torch.arange(6).reshape(2, 3)
        comm = _FakeCommunicator(world_size=1)
        assert communicator.all_gather(comm, tensor) is tensor
        assert comm.gatherv_calls == []

    def test_invalid_positive_dim_asserts(self, sunrise, monkeypatch):
        communicator, _ = self._installed(sunrise, monkeypatch)
        comm = _FakeCommunicator(world_size=2)
        with pytest.raises(AssertionError, match="Invalid dim"):
            communicator.all_gather(comm, torch.arange(6).reshape(2, 3), dim=2)

    def test_too_negative_dim_asserts(self, sunrise, monkeypatch):
        communicator, _ = self._installed(sunrise, monkeypatch)
        comm = _FakeCommunicator(world_size=2)
        with pytest.raises(AssertionError, match="Invalid dim"):
            communicator.all_gather(comm, torch.arange(6).reshape(2, 3), dim=-3)

    def test_missing_pyflagcx_comm_delegates_to_base(self, sunrise, monkeypatch):
        communicator, base_calls = self._installed(sunrise, monkeypatch)
        comm = _FakeCommunicator(world_size=2, pyflagcx_comm=None)
        tensor = torch.arange(6).reshape(2, 3)
        result = communicator.all_gather(comm, tensor, dim=1)
        assert base_calls == [(tensor, 1)]
        assert result == ("base-all-gather", tensor, 1)

    def test_disabled_pyflagcx_comm_delegates_to_base(self, sunrise, monkeypatch):
        communicator, base_calls = self._installed(sunrise, monkeypatch)
        comm = _FakeCommunicator(
            world_size=2, pyflagcx_comm=SimpleNamespace(disabled=True)
        )
        tensor = torch.arange(6).reshape(2, 3)
        result = communicator.all_gather(comm, tensor, dim=0)
        assert base_calls == [(tensor, 0)]
        assert result == ("base-all-gather", tensor, 0)

    def test_dim_zero_returns_gatherv_output_directly(self, sunrise, monkeypatch):
        communicator, _ = self._installed(sunrise, monkeypatch)
        tensor = torch.arange(6).reshape(2, 3)
        gatherv = torch.cat([tensor] * 2, dim=0)
        comm = _FakeCommunicator(
            world_size=2,
            pyflagcx_comm=SimpleNamespace(disabled=False),
            gatherv_result=gatherv,
        )
        result = communicator.all_gather(comm, tensor, dim=0)
        assert result is gatherv
        assert comm.gatherv_calls == [(tensor, 0, None)]

    def test_negative_dim_reduces_like_cat(self, sunrise, monkeypatch):
        communicator, _ = self._installed(sunrise, monkeypatch)
        tensor = torch.arange(6).reshape(2, 3)
        comm = _FakeCommunicator(
            world_size=2,
            pyflagcx_comm=SimpleNamespace(disabled=False),
            gatherv_result=torch.cat([tensor] * 2, dim=0),
        )
        result = communicator.all_gather(comm, tensor, dim=-1)
        assert torch.equal(result, torch.cat([tensor] * 2, dim=-1))
        assert result.dim() == 2

    def test_positive_dim_reduces_like_cat(self, sunrise, monkeypatch):
        communicator, _ = self._installed(sunrise, monkeypatch)
        tensor = torch.arange(6).reshape(2, 3)
        comm = _FakeCommunicator(
            world_size=2,
            pyflagcx_comm=SimpleNamespace(disabled=False),
            gatherv_result=torch.cat([tensor] * 2, dim=0),
        )
        result = communicator.all_gather(comm, tensor, dim=1)
        assert torch.equal(result, torch.cat([tensor] * 2, dim=1))
        assert comm.gatherv_calls == [(tensor, 0, None)]


# ---------------------------------------------------------------------------
# patch_op_cls
# ---------------------------------------------------------------------------


def _op_cls_env(monkeypatch, register=None):
    """Fabricate the imports ``patch_op_cls`` needs.

    Returns ``(registrations, embedding_cls)`` where ``registrations``
    records every ``PluggableLayer.register_oot`` call.
    """
    registrations = []

    if register is None:

        def register(_decorated_layer_cls=None, name=None):
            registrations.append((_decorated_layer_cls, name))

    class PluggableLayer:
        register_oot = staticmethod(register)

    monkeypatch.setitem(sys.modules, "vllm.model_executor", _pkg("vllm.model_executor"))
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.custom_op",
        _leaf("vllm.model_executor.custom_op", PluggableLayer=PluggableLayer),
    )

    class SunriseVocabParallelEmbedding:
        pass

    monkeypatch.setitem(
        sys.modules,
        "vllm_fl.dispatch.backends.vendor.sunrise.impl",
        _pkg("vllm_fl.dispatch.backends.vendor.sunrise.impl"),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_fl.dispatch.backends.vendor.sunrise.impl.vocab_parallel_embedding",
        _leaf(
            "vllm_fl.dispatch.backends.vendor.sunrise.impl.vocab_parallel_embedding",
            SunriseVocabParallelEmbedding=SunriseVocabParallelEmbedding,
        ),
    )
    return registrations, SunriseVocabParallelEmbedding


class TestPatchOpCls:
    """The OOT registration of the Sunrise embedding layer."""

    def test_registers_sunrise_vocab_parallel_embedding(
        self, sunrise, monkeypatch, caplog
    ):
        registrations, embedding = _op_cls_env(monkeypatch)
        with caplog.at_level("INFO"):
            sunrise.patch_op_cls()
        assert registrations == [(embedding, "VocabParallelEmbedding")]
        assert any(
            "Patched VocabParallelEmbedding" in r.message for r in caplog.records
        )

    def test_register_failure_only_warns(self, sunrise, monkeypatch, caplog):
        def _raising(_decorated_layer_cls=None, name=None):
            raise RuntimeError("registry closed")

        _op_cls_env(monkeypatch, register=_raising)
        with caplog.at_level("WARNING"):
            sunrise.patch_op_cls()  # must not raise
        assert any(
            "Failed to patch VocabParallelEmbedding" in r.message
            for r in caplog.records
        )

    def test_custom_op_import_failure_only_warns(self, sunrise, monkeypatch, caplog):
        monkeypatch.setitem(
            sys.modules, "vllm.model_executor", _pkg("vllm.model_executor")
        )
        monkeypatch.setitem(sys.modules, "vllm.model_executor.custom_op", None)
        with caplog.at_level("WARNING"):
            sunrise.patch_op_cls()  # must not raise
        assert any(
            "Failed to patch VocabParallelEmbedding" in r.message
            for r in caplog.records
        )


# ---------------------------------------------------------------------------
# patch_accelerator_memory_api
# ---------------------------------------------------------------------------


def _fake_accelerator(monkeypatch):
    """A fabricated ``torch.accelerator`` module the patch installs onto.

    ``import torch.accelerator as _accel`` may bind through the real
    torch package attribute rather than the sys.modules entry, so both
    the entry and the ``torch.accelerator`` attribute must point at the
    fabrication for the patch (and the assertions) to see the same
    module.
    """
    accel = ModuleType("torch.accelerator")
    monkeypatch.setitem(sys.modules, "torch.accelerator", accel)
    monkeypatch.setattr(torch, "accelerator", accel, raising=False)
    return accel


def _fake_ptpu(monkeypatch, **attrs):
    """Replace ``torch.ptpu`` with a per-test double (CPU torch has none)."""
    ptpu = SimpleNamespace(**attrs)
    monkeypatch.setattr(torch, "ptpu", ptpu, raising=False)
    return ptpu


class TestPatchAcceleratorMemoryApi:
    """The torch.accelerator memory API remap onto torch.ptpu."""

    def test_non_ptpu_platform_returns_untouched(self, sunrise, monkeypatch):
        accel = _fake_accelerator(monkeypatch)
        _fake_ptpu(monkeypatch)
        _install_platform(monkeypatch, "cpu")
        sunrise.patch_accelerator_memory_api()
        assert not hasattr(accel, "_sunrise_memory_api_patched")
        assert not hasattr(accel, "empty_cache")

    def test_ptpu_runtime_functions_are_mapped(self, sunrise, monkeypatch, caplog):
        accel = _fake_accelerator(monkeypatch)
        ptpu = _fake_ptpu(
            monkeypatch,
            empty_cache=object(),
            memory_stats=object(),
            memory_allocated=object(),
            memory_reserved=object(),
            max_memory_allocated=object(),
            reset_peak_memory_stats=object(),
            mem_get_info=object(),
        )
        _install_platform(monkeypatch, "ptpu")
        with caplog.at_level("INFO"):
            sunrise.patch_accelerator_memory_api()
        assert accel.empty_cache is ptpu.empty_cache
        assert accel.memory_stats is ptpu.memory_stats
        assert accel.memory_allocated is ptpu.memory_allocated
        assert accel.memory_reserved is ptpu.memory_reserved
        assert accel.max_memory_allocated is ptpu.max_memory_allocated
        assert accel.reset_peak_memory_stats is ptpu.reset_peak_memory_stats
        assert accel.get_memory_info is ptpu.mem_get_info
        assert accel._sunrise_memory_api_patched is True
        assert any(
            "Patched torch.accelerator memory APIs" in r.message for r in caplog.records
        )

    def test_marker_makes_second_call_idempotent(self, sunrise, monkeypatch):
        accel = _fake_accelerator(monkeypatch)
        accel._sunrise_memory_api_patched = True
        sentinel = object()
        accel.empty_cache = sentinel
        _fake_ptpu(monkeypatch)
        _install_platform(monkeypatch, "ptpu")
        sunrise.patch_accelerator_memory_api()
        assert accel.empty_cache is sentinel

    def test_missing_runtime_function_only_warns(self, sunrise, monkeypatch, caplog):
        accel = _fake_accelerator(monkeypatch)
        _fake_ptpu(monkeypatch)
        _install_platform(monkeypatch, "ptpu")
        with caplog.at_level("WARNING"):
            sunrise.patch_accelerator_memory_api()  # must not raise
        assert not hasattr(accel, "_sunrise_memory_api_patched")
        assert any(
            "Failed to patch torch.accelerator memory APIs" in r.message
            for r in caplog.records
        )


# ---------------------------------------------------------------------------
# patch_accelerator_memory_stats
# ---------------------------------------------------------------------------


class TestPatchAcceleratorMemoryStats:
    """The torch.ptpu.memory_stats snapshot installer."""

    def test_non_ptpu_platform_returns_untouched(self, sunrise, monkeypatch):
        ptpu = _fake_ptpu(monkeypatch)
        _install_platform(monkeypatch, "cpu")
        sunrise.patch_accelerator_memory_stats()
        assert not hasattr(ptpu, "_sunrise_memory_stats_patched")
        assert not hasattr(ptpu, "memory_stats")

    def test_native_memory_stats_present_is_kept(self, sunrise, monkeypatch):
        native_stats = object()
        ptpu = _fake_ptpu(monkeypatch, memory_stats=native_stats)
        _install_platform(monkeypatch, "ptpu")
        sunrise.patch_accelerator_memory_stats()
        assert ptpu.memory_stats is native_stats
        assert not hasattr(ptpu, "_sunrise_memory_stats_patched")

    def test_marker_makes_call_idempotent(self, sunrise, monkeypatch):
        ptpu = _fake_ptpu(monkeypatch)
        ptpu._sunrise_memory_stats_patched = True
        _install_platform(monkeypatch, "ptpu")
        sunrise.patch_accelerator_memory_stats()
        assert not hasattr(ptpu, "memory_stats")

    def test_installs_stats_snapshot(self, sunrise, monkeypatch, caplog):
        alloc_fn, alloc_log = _recorder(10)
        max_fn, _ = _recorder(25)
        reserved_fn, _ = _recorder(40)
        ptpu = _fake_ptpu(
            monkeypatch,
            memory_allocated=alloc_fn,
            max_memory_allocated=max_fn,
            memory_reserved=reserved_fn,
        )
        _install_platform(monkeypatch, "ptpu")
        with caplog.at_level("INFO"):
            sunrise.patch_accelerator_memory_stats()
        assert ptpu._sunrise_memory_stats_patched is True
        assert ptpu.memory_stats("ptpu:0") == {
            "allocated_bytes.all.peak": 25,
            "allocated_bytes.all.current": 10,
            "reserved_bytes.all.peak": 40,
            "reserved_bytes.all.current": 40,
        }
        assert alloc_log == ["ptpu:0"]
        assert any(
            "Patched torch.ptpu.memory_stats" in r.message for r in caplog.records
        )

    def test_peak_never_falls_below_current_allocation(self, sunrise, monkeypatch):
        ptpu = _fake_ptpu(
            monkeypatch,
            memory_allocated=lambda device=None: 30,
            max_memory_allocated=lambda device=None: 25,
            memory_reserved=lambda device=None: 40,
        )
        _install_platform(monkeypatch, "ptpu")
        sunrise.patch_accelerator_memory_stats()
        assert ptpu.memory_stats()["allocated_bytes.all.peak"] == 30

    def test_frozen_ptpu_namespace_only_warns(self, sunrise, monkeypatch, caplog):
        class _Frozen:
            def __setattr__(self, name, value):
                raise RuntimeError("ptpu namespace is read-only")

        monkeypatch.setattr(torch, "ptpu", _Frozen(), raising=False)
        _install_platform(monkeypatch, "ptpu")
        with caplog.at_level("WARNING"):
            sunrise.patch_accelerator_memory_stats()  # must not raise
        assert any(
            "Failed to patch torch.ptpu.memory_stats" in r.message
            for r in caplog.records
        )
