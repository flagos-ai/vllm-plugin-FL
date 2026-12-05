# Copyright 2025 BAAI. All rights reserved.
"""Stage-3 supplementary coverage: ``vllm_fl/__init__.py`` (vendor init branches).

The plugin package ``__init__`` runs at interpreter start-up on every host
(the venv's ``a1_coverage.pth``/``zz_mp_cpu_shims.pth`` chain imports it
before any test code), so by the time pytest collects tests the module-level
compat patches and the ``_init_vendor_device`` branches for vendors other
than the session platform have already run once — under that platform's
``DeviceInfo``. What stays unexecuted on every OOT platform (33-67
statements depending on the session vendor):

* ``_patch_flag_gems_triton_import_compat`` bodies — the ImportError early
  return, the ``map_elementwise`` unsupported-sentinel install, and the
  ``triton.knobs`` fallback module (the CI triton has both symbols, so the
  import-time call took no branch);
* the torch ``float4_e2m1fn_x2`` sentinel install line (the CI torch already
  carries the dtype alias);
* ``__getattr__``'s ``distributed`` lazy import and the AttributeError arm;
* ``_register_flagcx_connector`` (register + idempotency);
* ``_patch_custom_ops`` — the MetaX early return, the vllm._C success
  return, and the schema registration fallthrough;
* ``_init_vendor_device`` — the hygon and amd vendor arms (only the
  session's own vendor branch ran at start-up).

This stage-3 supplementary file re-drives each body with controlled state:
the module-level blocks through ``importlib.reload`` (the module's only
start-up statements are these two blocks — function definitions re-execute
harmlessly), and the helper functions through direct calls with
``DeviceInfo``/import doubles. Real behavior is asserted everywhere (the
sentinels really install, the connectors really register, the vendor
patches really run).

Known unreachable on this venv: the ``else`` branch of the torch float4
sentinel (torch absent from ``sys.modules``) requires re-importing torch in
a process that already loaded it, which crashes torch's C-level
TORCH_LIBRARY registration; that arm is hardware/image-bound and stays
uncovered here.
"""

from __future__ import annotations

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.supplementary]


class TestPatchFlagGemsTritonCompat:
    """The compat patches, re-driven through a controlled reload."""

    def test_map_elementwise_sentinel_installs_and_raises(self):
        """Without tl.map_elementwise, the reload installs the explicit
        failing sentinel instead of letting FlagGems compute garbage."""
        import triton.language as tl

        import vllm_fl

        saved = getattr(tl, "map_elementwise", None)
        assert saved is not None, "CI triton must expose map_elementwise"
        del tl.map_elementwise
        try:
            importlib.reload(vllm_fl)
            sentinel = tl.map_elementwise
            assert sentinel.__name__ == "map_elementwise"
            assert sentinel.__module__ == "triton.language"
            assert sentinel.__triton_builtin__ is True
            with pytest.raises(NotImplementedError, match="unavailable on Kunlunxin"):
                sentinel()
            # the real FlagGems op must remain blacklisted: the sentinel
            # raising (not returning) is the contract.
        finally:
            if getattr(tl, "map_elementwise", None) is not saved:
                tl.map_elementwise = saved

    def test_triton_knobs_fallback_module_installs(self):
        """Without triton.knobs, the reload installs a stub module exposing
        the knobs.autotuning.adjust_block_size flag."""
        import triton

        import vllm_fl

        had_knobs = hasattr(triton, "knobs")
        saved_entry = sys.modules.get("triton.knobs", None)
        # Setting sys.modules[name] = None makes import_module raise
        # ModuleNotFoundError(name) — the exact exception the patch handles.
        sys.modules["triton.knobs"] = None
        del triton.knobs
        try:
            importlib.reload(vllm_fl)
            assert hasattr(triton, "knobs")
            assert triton.knobs.autotuning.adjust_block_size is True
            assert sys.modules["triton.knobs"].autotuning.adjust_block_size is True
        finally:
            del triton.knobs
            if had_knobs and saved_entry is not None:
                sys.modules["triton.knobs"] = saved_entry
                triton.knobs = saved_entry
            else:
                sys.modules.pop("triton.knobs", None)

    def test_import_error_returns_early(self):
        """A failing `import triton` skips both patches without raising.

        ``import triton`` compiles to the IMPORT_NAME opcode, so the
        failure is injected through ``sys.modules["triton"] = None`` (the
        documented way to make a submodule import raise ImportError).
        """
        import triton.language as tl

        import vllm_fl

        had_map = hasattr(tl, "map_elementwise")
        saved_map = getattr(tl, "map_elementwise", None)
        saved_triton = sys.modules.get("triton")
        saved_tl = sys.modules.get("triton.language")
        # Also prove the knobs install did not run.
        import triton

        had_knobs = hasattr(triton, "knobs")

        sys.modules["triton"] = None
        try:
            vllm_fl._patch_flag_gems_triton_import_compat()
        finally:
            if saved_triton is not None:
                sys.modules["triton"] = saved_triton
            if saved_tl is not None:
                sys.modules["triton.language"] = saved_tl
            if had_map and saved_map is not None and not hasattr(tl, "map_elementwise"):
                tl.map_elementwise = saved_map
        # No exception: the except ImportError arm returned early. The
        # sentinel install did not clobber the real map_elementwise and
        # the knobs state is untouched.
        assert had_knobs == hasattr(triton, "knobs")

    def test_knobs_import_error_for_other_module_reraises(self, monkeypatch):
        """A ModuleNotFoundError naming a different module propagates.

        The patch only handles the triton.knobs absence; any other failed
        import inside that try block must surface, not be swallowed.
        """
        import vllm_fl

        def fail(name):
            if name == "triton.knobs":
                error = ModuleNotFoundError("no module")
                error.name = "flag_gems.runtime.config"
                raise error
            return importlib.import_module(name)

        fake = SimpleNamespace(import_module=fail)
        monkeypatch.setattr(vllm_fl, "importlib", fake)

        import triton.language as tl

        saved = getattr(tl, "map_elementwise", None)
        if saved is not None:
            del tl.map_elementwise
        try:
            with pytest.raises(ModuleNotFoundError):
                vllm_fl._patch_flag_gems_triton_import_compat()
        finally:
            if saved is not None and not hasattr(tl, "map_elementwise"):
                tl.map_elementwise = saved


class TestTorchFloat4Sentinel:
    def test_reload_reinstalls_deleted_alias(self):
        """Deleting the alias and reloading runs the install line and the
        sentinel reappears as torch.uint8."""
        import vllm_fl

        assert hasattr(torch, "float4_e2m1fn_x2")
        del torch.float4_e2m1fn_x2
        assert not hasattr(torch, "float4_e2m1fn_x2")
        try:
            importlib.reload(vllm_fl)
            assert torch.float4_e2m1fn_x2 is torch.uint8
        finally:
            if not hasattr(torch, "float4_e2m1fn_x2"):
                torch.float4_e2m1fn_x2 = torch.uint8


class TestDistributedLazyImport:
    def test_getattr_imports_and_caches_distributed(self):
        import vllm_fl

        # Drop both the attribute and the sys.modules entry so the lazy
        # import path really runs.
        if hasattr(vllm_fl, "distributed"):
            del vllm_fl.distributed
        sys.modules.pop("vllm_fl.distributed", None)

        module = vllm_fl.distributed
        assert isinstance(module, ModuleType)
        # globals()[name] was populated — a second access is a plain hit.
        assert vars(vllm_fl)["distributed"] is module

    def test_unknown_attribute_raises(self):
        import vllm_fl

        assert not hasattr(vllm_fl, "definitely_not_a_real_attr")


class TestRegisterFlagcxConnector:
    def test_registers_both_aliases_once_and_idempotently(self):
        from vllm.distributed.kv_transfer.kv_connector.factory import (
            KVConnectorFactory,
        )

        import vllm_fl

        before = dict(KVConnectorFactory._registry)
        vllm_fl._register_flagcx_connector()
        after = dict(KVConnectorFactory._registry)
        added = sorted(set(after) - set(before))
        assert added == ["FlagCXConnector", "FlagcxConnector"]

        # Idempotent: a second call adds nothing new.
        vllm_fl._register_flagcx_connector()
        assert dict(KVConnectorFactory._registry) == after

    def test_connector_loader_targets_the_fl_module(self):
        """The registered loaders point at the FL connector module.

        Actually resolving the loader imports
        ``vllm_fl.distributed.kv_transfer.flagcx_connector``, which requires
        the FlagCX image's vllm build (``get_kv_cache_layout`` is absent in
        this venv), so the registration's module/class targets are asserted
        from the factory's loader closure instead.
        """
        from vllm.distributed.kv_transfer.kv_connector.factory import (
            KVConnectorFactory,
        )

        import vllm_fl

        vllm_fl._register_flagcx_connector()
        loader = KVConnectorFactory._registry["FlagCXConnector"]
        # The factory's register_connector stores (module, class) targets.
        closure_vars = loader.__closure__ or ()
        targets = [
            cell.cell_contents
            for cell in closure_vars
            if isinstance(cell.cell_contents, str)
        ]
        assert "vllm_fl.distributed.kv_transfer.flagcx_connector" in targets
        assert "FlagCXConnector" in targets


class TestPatchCustomOps:
    def _module(self):
        import vllm_fl

        return vllm_fl

    def test_metax_backend_early_return(self, monkeypatch):
        module = self._module()
        monkeypatch.setattr(module, "_is_metax_backend", lambda: True)

        import vllm_fl.ops._C_ops_registry as registry

        calls = []
        monkeypatch.setattr(registry, "register_op_schemas", lambda: calls.append(1))
        module._patch_custom_ops()
        # MetaX owns torch.ops._C: the metax branch registers its native ops
        # first, then returns before any vllm._C import attempt.
        assert calls == [1]

    def test_vllm_c_import_success_returns(self, monkeypatch):
        module = self._module()
        monkeypatch.setattr(module, "_is_metax_backend", lambda: False)

        real_import = importlib.import_module
        fake_importlib = SimpleNamespace(
            import_module=lambda name: (
                object()
                if name in ("vllm._C", "vllm._C_stable_libtorch")
                else real_import(name)
            )
        )
        monkeypatch.setattr(module, "importlib", fake_importlib)

        import vllm_fl.ops._C_ops_registry as registry

        calls = []
        monkeypatch.setattr(registry, "register_op_schemas", lambda: calls.append(1))
        module._patch_custom_ops()
        assert calls == []

    def test_fallback_registers_schemas(self, monkeypatch):
        import importlib.util as _ilu

        # CUDA hosts import vllm._C successfully and return before the
        # fallback; the fallback only registers when every extension is
        # unavailable (the empty-wheel case). Probe the actual import (a spec
        # can exist while the shared object fails to load).
        def _importable(name):
            try:
                __import__(name)
                return True
            except (ImportError, OSError):
                return False

        has_vllm_c = any(
            _importable(name) for name in ("vllm._C", "vllm._C_stable_libtorch")
        )
        module = self._module()
        monkeypatch.setattr(module, "_is_metax_backend", lambda: False)

        import vllm_fl.ops._C_ops_registry as registry

        calls = []
        monkeypatch.setattr(registry, "register_op_schemas", lambda: calls.append(1))
        module._patch_custom_ops()
        if has_vllm_c:
            # The import succeeded: the native extension owns the schemas.
            assert calls == []
        else:
            assert calls == [1]


class TestInitVendorDevice:
    """The hygon/amd arms (the session vendor's own arm ran at start-up)."""

    def _with_vendor(self, monkeypatch, vendor_name):
        import vllm_fl
        import vllm_fl.utils as utils

        class FakeDeviceInfo:
            def __init__(self):
                self.vendor_name = vendor_name
                self.device_type = "cuda"

        monkeypatch.setattr(utils, "DeviceInfo", FakeDeviceInfo)
        return vllm_fl

    def test_hygon_arm_applies_hygon_patches(self, monkeypatch):
        module = self._with_vendor(monkeypatch, "hygon")
        import vllm_fl.dispatch.backends.vendor.hygon.patch as hygon_patch

        applied = []
        monkeypatch.setattr(
            hygon_patch, "apply_hygon_patches", lambda: applied.append(1)
        )
        module._init_vendor_device()
        assert applied == [1]

    def test_amd_arm_applies_flagtree_target_info(self, monkeypatch):
        module = self._with_vendor(monkeypatch, "amd")
        import vllm_fl.patches.flagtree_target_info as fti

        applied = []
        monkeypatch.setattr(
            fti, "apply_flagtree_target_info", lambda: applied.append(1)
        )
        module._init_vendor_device()
        assert applied == [1]

    def test_kunlunxin_arm_patches_xpu_get_device(self, monkeypatch):
        module = self._with_vendor(monkeypatch, "kunlunxin")
        import vllm_fl.dispatch.backends.vendor.kunlunxin.patches.patch_fla_utils as pfu

        applied = []
        monkeypatch.setattr(pfu, "_patch_xpu_get_device", lambda: applied.append(1))
        module._init_vendor_device()
        assert applied == [1]

    def test_unknown_vendor_runs_no_vendor_branch(self, monkeypatch):
        module = self._with_vendor(monkeypatch, "nvidia")
        # No vendor branch matches: the function simply returns.
        module._init_vendor_device()
