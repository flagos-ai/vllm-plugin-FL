# Copyright (c) 2026 BAAI. All rights reserved.

"""Corner-branch tests for ``vllm_fl.ops._C_ops_registry``.

The core suite (``tests/unit_tests/test_op_schema_registry.py``) drives the
fresh-loaded module through the happy-path registration, the native-extension
skip and the optional-op exclusion.  The helpers file in this directory
(test_C_ops_registry_helpers.py) covers the
repetition-penalty oracle and the non-AMD view stub.  Still uncovered:

* ``_accelerator_view_from_cpu_tensor`` AMD delegation (with the
  ``_log_amd_host_view_once`` one-shot log) and its double-fallback vendor
  probe when both DeviceInfo and current_platform raise;
* ``_is_metax_backend`` resolved-platform hook raising, missing hook, and the
  ``find_spec`` mcoplib probe (present / raising);
* ``register_op_schemas`` mcoplib preload branch (successful import and
  ImportError warning), the empty-SCHEMAS warning, and the schema-define
  RuntimeError chain.

The fresh-load + unique-namespace pattern follows the core suite's
``_load_registry``; the module under test is loaded through
``spec_from_file_location`` with stubbed ``sys.modules`` entries so real
extensions and a possibly-registered ``torch.ops._C`` never interfere.
"""

import gc
import importlib.util
import logging
import sys
import types
import uuid
from pathlib import Path

import pytest
import torch

_REGISTRY_PATH = (
    Path(__file__).resolve().parents[4] / "vllm_fl" / "ops" / "_C_ops_registry.py"
)


def _make_module(name: str, **attrs):
    module = types.ModuleType(name)
    module.__path__ = []
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _load_registry(monkeypatch, schemas, *, native=False, pin_present=True):
    """Load a fresh registry copy against stubbed vllm/mcoplib/schema modules.

    Mirrors the core suite's loader: ``vllm._C`` is importable when *native*
    else a None entry (ImportError); ``mcoplib`` is absent by default.
    """
    vllm = _make_module("vllm")
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(
        sys.modules, "vllm._C", types.ModuleType("vllm._C") if native else None
    )
    monkeypatch.setitem(sys.modules, "mcoplib", None)
    schema_module = _make_module("vllm_fl.ops._C_ops_schemas", SCHEMAS=schemas)
    monkeypatch.setitem(sys.modules, schema_module.__name__, schema_module)
    spec = importlib.util.spec_from_file_location(
        "supp_c_ops_registry_" + uuid.uuid4().hex[:8], _REGISTRY_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if pin_present:
        monkeypatch.setattr(module, "_C_ops_present", lambda: False)
    monkeypatch.setattr(module, "_is_metax_backend", lambda: False)
    return module


def _destroy(libs):
    """Destroy torch Library objects created by a registration run."""
    for lib in (libs or {}).values():
        lib._destroy()


class TestAcceleratorViewAmd:
    """``_accelerator_view_from_cpu_tensor`` AMD path and vendor probe."""

    def _install_vllm_platforms(self, monkeypatch, current_platform=None):
        vllm = _make_module("vllm")
        platforms = _make_module("vllm.platforms")
        if current_platform is not None:
            platforms.current_platform = current_platform
        vllm.platforms = platforms
        monkeypatch.setitem(sys.modules, "vllm", vllm)
        monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)

    def test_amd_delegates_to_vendor_view(self, monkeypatch, caplog):
        """The AMD vendor resolves to the ROCm zero-copy host mapping.

        The vendor is pinned through the ``vllm_fl.utils.DeviceInfo`` seam —
        the same attribute the unavailable-view tests below patch — because
        with flag_gems installed the real DeviceInfo answers with the host
        vendor (``nvidia`` on the CUDA CI container) instead of raising, and
        the call would fall through to the unavailable-view stub. The
        ``current_platform`` stub keeps steering the fallback probe.
        """
        calls = []

        def fake_amd_view(tensor):
            calls.append(tensor)
            return "amd-view"

        amd_mod = _make_module(
            "vllm_fl.dispatch.backends.vendor.amd.impl.uva",
            get_cuda_view_from_cpu_tensor_amd=fake_amd_view,
        )
        saved = sys.modules.get(amd_mod.__name__)
        sys.modules[amd_mod.__name__] = amd_mod
        import vllm_fl.utils as utils

        class _AmdDeviceInfo:
            def __init__(self):
                self.vendor_name = "amd"

        monkeypatch.setattr(utils, "DeviceInfo", _AmdDeviceInfo)
        self._install_vllm_platforms(
            monkeypatch, types.SimpleNamespace(vendor_name="amd")
        )
        try:
            import vllm_fl.ops._C_ops_registry as registry

            monkeypatch.setattr(registry, "_log_amd_host_view_once", lambda: None)
            tensor = torch.zeros(2)
            with caplog.at_level(logging.INFO, logger=registry.logger.name):
                result = registry._accelerator_view_from_cpu_tensor(tensor)
        finally:
            if saved is None:
                sys.modules.pop(amd_mod.__name__, None)
            else:
                sys.modules[amd_mod.__name__] = saved
        assert result == "amd-view"
        assert calls == [tensor]

    def test_amd_logs_once_message(self, monkeypatch):
        """The one-shot INFO log names the ROCm host mapping."""
        import vllm_fl.ops._C_ops_registry as registry

        registry._log_amd_host_view_once.cache_clear()
        records = []

        class _Handler(logging.Handler):
            def emit(self, record):
                records.append(record.getMessage())

        handler = _Handler()
        logger = logging.getLogger(registry.__name__)
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
        try:
            registry._log_amd_host_view_once()
            registry._log_amd_host_view_once()  # second call is cached
        finally:
            logger.removeHandler(handler)
        assert records == [
            (
                "Using the AMD ROCm zero-copy host mapping for "
                "_C::get_cuda_view_from_cpu_tensor."
            )
        ]

    def test_both_probes_failing_raises_unavailable(self, monkeypatch):
        """When DeviceInfo and current_platform both raise, the stub raises."""
        import vllm_fl.utils as utils

        class _ExplodingDeviceInfo:
            def __init__(self):
                raise RuntimeError("flag_gems missing")

        monkeypatch.setattr(utils, "DeviceInfo", _ExplodingDeviceInfo)
        # current_platform import fails: vllm.platforms is a None entry.
        monkeypatch.setitem(sys.modules, "vllm.platforms", None)
        import vllm_fl.ops._C_ops_registry as registry

        with pytest.raises(RuntimeError, match="do not provide a mapped CUDA view"):
            registry._accelerator_view_from_cpu_tensor(torch.zeros(2))

    def test_no_vendor_attribute_raises_unavailable(self, monkeypatch):
        """A current_platform without vendor_name falls to the stub."""
        import vllm_fl.utils as utils

        class _ExplodingDeviceInfo:
            def __init__(self):
                raise RuntimeError("flag_gems missing")

        monkeypatch.setattr(utils, "DeviceInfo", _ExplodingDeviceInfo)
        vllm = _make_module("vllm")
        platforms = _make_module("vllm.platforms")
        platforms.current_platform = types.SimpleNamespace()
        vllm.platforms = platforms
        monkeypatch.setitem(sys.modules, "vllm", vllm)
        monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
        import vllm_fl.ops._C_ops_registry as registry

        with pytest.raises(RuntimeError, match="do not provide a mapped CUDA view"):
            registry._accelerator_view_from_cpu_tensor(torch.zeros(2))


class TestIsMetaxBackendProbe:
    """``_is_metax_backend`` resolved-hook and find_spec branches."""

    def _fresh_registry(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "flag_gems.runtime", None)
        spec = importlib.util.spec_from_file_location(
            "supp_metax_probe_" + uuid.uuid4().hex[:8], _REGISTRY_PATH
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_resolved_hook_raising_falls_through(self, monkeypatch):
        """A raising is_metax hook degrades to the env/spec probes."""

        class _Platform:
            @staticmethod
            def is_metax(self):
                raise RuntimeError("platform not ready")

        platforms = _make_module("vllm.platforms")
        platforms._current_platform = _Platform()
        monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
        monkeypatch.delenv("GEMS_VENDOR", raising=False)
        monkeypatch.setitem(sys.modules, "mcoplib", None)
        registry = self._fresh_registry(monkeypatch)
        assert registry._is_metax_backend() is False

    def test_resolved_hook_non_callable_falls_through(self, monkeypatch):
        """A non-callable is_metax attribute degrades to the env/spec probes."""

        class _Platform:
            is_metax = "not-callable"

        platforms = _make_module("vllm.platforms")
        platforms._current_platform = _Platform()
        monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
        monkeypatch.delenv("GEMS_VENDOR", raising=False)
        monkeypatch.setitem(sys.modules, "mcoplib", None)
        registry = self._fresh_registry(monkeypatch)
        assert registry._is_metax_backend() is False

    def test_find_spec_mcoplib_present(self, monkeypatch):
        """An importable mcoplib package makes the probe True."""
        platforms = _make_module("vllm.platforms")
        monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
        monkeypatch.delenv("GEMS_VENDOR", raising=False)
        monkeypatch.setitem(sys.modules, "mcoplib", None)
        # find_spec consults sys.modules first; emulate presence via a finder.
        saved_find_spec = importlib.util.find_spec

        def fake_find_spec(name, *args, **kwargs):
            if name == "mcoplib":
                # Simulate the real finder discovering the stub package.
                class _Spec:
                    pass

                return _Spec()
            return saved_find_spec(name, *args, **kwargs)

        monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
        registry = self._fresh_registry(monkeypatch)
        assert registry._is_metax_backend() is True

    def test_find_spec_raising_returns_false(self, monkeypatch):
        """A raising find_spec degrades to False."""
        platforms = _make_module("vllm.platforms")
        monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
        monkeypatch.delenv("GEMS_VENDOR", raising=False)

        def raising_find_spec(name, *args, **kwargs):
            raise ValueError(" finder broken")

        monkeypatch.setattr(importlib.util, "find_spec", raising_find_spec)
        registry = self._fresh_registry(monkeypatch)
        assert registry._is_metax_backend() is False


class TestRegisterOpSchemasCorners:
    """``register_op_schemas`` mcoplib / empty / define-failure branches."""

    def test_mcoplib_preload_success(self, monkeypatch):
        """An importable mcoplib._C is preloaded before schema definition."""
        prefix = "supp_mcop_preload_" + uuid.uuid4().hex[:8]
        schemas = [(prefix, "copy(Tensor input) -> Tensor")]
        registry = _load_registry(monkeypatch, schemas)
        # Remove the None mcoplib entry and make find_spec see it.
        monkeypatch.setitem(sys.modules, "mcoplib", _make_module("mcoplib"))
        monkeypatch.setitem(sys.modules, "mcoplib._C", _make_module("mcoplib._C"))
        saved_find_spec = importlib.util.find_spec

        def fake_find_spec(name, *args, **kwargs):
            if name == "mcoplib":
                return object()  # truthy spec
            return saved_find_spec(name, *args, **kwargs)

        monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
        try:
            registry.register_op_schemas()
            assert prefix in registry.register_op_schemas._libs
        finally:
            _destroy(registry.register_op_schemas._libs)

    def test_mcoplib_preload_import_error_warns(self, monkeypatch, caplog):
        """An ImportError from mcoplib._C logs a warning and continues."""
        prefix = "supp_mcop_fail_" + uuid.uuid4().hex[:8]
        schemas = [(prefix, "copy(Tensor input) -> Tensor")]
        registry = _load_registry(monkeypatch, schemas)
        monkeypatch.setitem(sys.modules, "mcoplib", _make_module("mcoplib"))
        # mcoplib._C as a None entry raises ImportError on import.
        monkeypatch.setitem(sys.modules, "mcoplib._C", None)
        saved_find_spec = importlib.util.find_spec

        def fake_find_spec(name, *args, **kwargs):
            if name == "mcoplib":
                return object()
            return saved_find_spec(name, *args, **kwargs)

        monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
        try:
            with caplog.at_level(logging.WARNING, logger=registry.logger.name):
                registry.register_op_schemas()
            assert any(
                "Failed to import mcoplib._C" in r.message for r in caplog.records
            )
            assert prefix in registry.register_op_schemas._libs
        finally:
            _destroy(registry.register_op_schemas._libs)

    def test_empty_schemas_warns(self, monkeypatch, caplog):
        """An empty SCHEMAS list logs the torch.compile warning and stops."""
        registry = _load_registry(monkeypatch, [])
        try:
            with caplog.at_level(logging.WARNING, logger=registry.logger.name):
                registry.register_op_schemas()
            assert any("No op schemas found" in r.message for r in caplog.records)
            assert getattr(registry.register_op_schemas, "_libs", None) is None
        finally:
            _destroy(getattr(registry.register_op_schemas, "_libs", None))

    def test_invalid_schema_raises_runtime_error(self, monkeypatch):
        """A schema torch cannot define raises the chained RuntimeError."""
        prefix = "supp_bad_schema_" + uuid.uuid4().hex[:8]
        # Missing return type: torch.library rejects this.
        schemas = [(prefix, "copy(Tensor input)")]
        registry = _load_registry(monkeypatch, schemas)
        try:
            with pytest.raises(RuntimeError, match="Failed to register"):
                registry.register_op_schemas()
        finally:
            _destroy(getattr(registry.register_op_schemas, "_libs", None))
        gc.collect()


class TestCOpsPresentNone:
    """``_C_ops_present`` with the ``_C`` namespace itself absent."""

    def test_absent_namespace_reports_false(self, monkeypatch):
        """A torch build whose torch.ops carries no _C namespace at all."""
        registry = _load_registry(monkeypatch, [], pin_present=False)
        # _C_ops_present reads getattr(torch.ops, "_C", None): hide it.
        monkeypatch.setattr(torch.ops, "_C", None, raising=False)
        assert registry._C_ops_present() is False

    def test_absent_namespace_still_registers(self, monkeypatch):
        """Registration proceeds when no _C namespace exists to skip it."""
        prefix = "supp_cops_absent_reg_" + uuid.uuid4().hex[:8]
        schemas = [(prefix, "copy(Tensor input) -> Tensor")]
        registry = _load_registry(monkeypatch, schemas)
        monkeypatch.setattr(torch.ops, "_C", None, raising=False)
        try:
            registry.register_op_schemas()
            assert prefix in registry.register_op_schemas._libs
        finally:
            _destroy(registry.register_op_schemas._libs)


class TestCpuViewImplGuard:
    """The suppress(RuntimeError) around the CPU host-view registration."""

    def test_cpu_view_rejection_is_suppressed(self, monkeypatch):
        """A Library rejecting the CPU host-view impl does not abort the
        registration of the remaining fallback kernels.

        The registration defines the real _CPU_VIEW_OP schema through a
        real torch Library (so hasattr(torch.ops._C, name) turns true), then
        the CPU impl registration is made to raise: the production
        contextlib.suppress must swallow it while the query ops still
        register their CompositeImplicitAutograd kernels.
        """
        from vllm_fl.ops._C_ops_schemas import SCHEMAS as real_schemas

        view_schema = next(
            (
                schema
                for namespace, schema in real_schemas
                if schema.startswith("get_cuda_view_from_cpu_tensor")
            ),
            None,
        )
        if view_schema is None:
            pytest.skip("the view op is absent from the current schema table")

        # The CPU host-view registration runs on NON-metax hosts whose
        # schema table still defines the view op; _load_registry already
        # pins _is_metax_backend False.
        # One query-op schema joins the view op so the query impl loop has a
        # name to register its CompositeImplicitAutograd kernel for.
        query_schema = "cutlass_scaled_mm_supports_fp8(int capability) -> bool"
        registry = _load_registry(
            monkeypatch, [("_C", view_schema), ("_C", query_schema)]
        )
        attempts = []
        real_impl = torch.library.Library.impl

        def recording_impl(self_lib, name, fn, key="CompositeImplicitAutograd"):
            attempts.append((name, key))
            if key == "CPU":
                raise RuntimeError("CPU impl rejected")
            return real_impl(self_lib, name, fn, key)

        # On hosts with a real vllm import, torch may already hold native
        # kernels for the query ops under ANY dispatch key (h20's empty CUDA
        # wheel registers some, none of them CompositeImplicitAutograd); the
        # production has_native gate then skips re-registering them, so the
        # suppression contract under test (a rejecting CPU impl not aborting
        # the CompositeImplicitAutograd registrations) cannot be observed.
        # Mirror the production probe exactly: any key in the full keyset.
        try:
            has_native_kernel = torch._C._dispatch_has_kernel_for_any_dispatch_key(
                "_C::cutlass_scaled_mm_supports_fp8",
                torch._C._dispatch_keyset_full(),
            )
        except (RuntimeError, AttributeError):
            has_native_kernel = False
        if has_native_kernel:
            pytest.skip("real vllm already registered the query op kernel")

        # The production has_native gate consults the LIVE dispatch tables;
        # on real-vllm hosts vllm_fl's startup (or the vendor wheel) may
        # already hold kernels for the query ops, in which case torch's
        # library guard rejects any re-registration and the suppression
        # contract cannot be observed — the same collision the production
        # gate exists to avoid. Pin the fresh copy's probes to "absent" so
        # the loop attempts every impl, and convert a mid-test collision
        # with a pre-registered kernel into a skip.
        monkeypatch.setattr(
            registry, "_has_composite_kernel", lambda name: False, raising=False
        )
        monkeypatch.setattr(
            torch._C,
            "_dispatch_has_kernel_for_any_dispatch_key",
            lambda name, keyset: False,
            raising=False,
        )

        def recording_impl_or_skip(self_lib, name, fn, key="CompositeImplicitAutograd"):
            try:
                attempts.append((name, key))
                if key == "CPU":
                    raise RuntimeError("CPU impl rejected")
                return real_impl(self_lib, name, fn, key)
            except RuntimeError as exc:
                if "already a kernel registered" in str(exc):
                    pytest.skip("real vllm already registered the query op kernel")
                raise

        monkeypatch.setattr(torch.library.Library, "impl", recording_impl_or_skip)
        libs = None
        try:
            registry.register_op_schemas()
            libs = registry.register_op_schemas._libs
            # The CPU registration was attempted and its rejection did not
            # propagate: the metax-path query ops still registered.
            assert ("get_cuda_view_from_cpu_tensor", "CPU") in attempts
            assert any(key == "CompositeImplicitAutograd" for _, key in attempts)
        finally:
            _destroy(libs)


def registry_name():
    """The first query-op name from the production table."""
    import vllm_fl.ops._C_ops_registry as registry_module

    return registry_module._QUERY_OP_IMPLS[0][0]
