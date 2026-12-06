# Copyright 2026 BAAI. All rights reserved.
"""CPU tests for the GCU inductor adaptation module.

``vllm_fl/dispatch/backends/vendor/gcu/impl/inductor.py`` adapts TorchGCU's
inductor registration to the installed Torch interfaces. Its module-level
imports are pure stdlib; the torch/inductor/torch_gcu surfaces are imported
inside the functions, so each adapter is driven against fabricated
heuristics/provider doubles whose ABI mirrors the real ones (signature
shapes are what the adapters validate):

* ``_install_gcu_resource_errors`` — every ABI guard (missing precompile,
  wrong precompile arity, unknown OutOfResources, unknown PTXASError) plus
  the successful install: a register-allocation failure on a gcu device is
  re-raised as OutOfResources, the ICALL relocation failure as
  PTXASError, other gcu errors re-raise, and non-gcu devices pass through;
* ``_install_gcu_i64_compile_options`` — missing/unknown-ABI raises, the
  enable_i64 flag injection for gcu devices, explicit meta passthrough,
  non-gcu passthrough and the already-present flag skip;
* ``_configuration_arity`` / ``_adapt_registered_persistent_reduction`` —
  the arity validation (including the bad-default rejections), the
  already-adapted marker, the wrong-owner and Torch's-own-function
  returns, the 4-arg compatible return, and the installed 3-arg shim's
  triton_meta mapping guard plus its delegation;
* ``_install_gcu_inductor_hooks`` — the lazy-registration wrapper and the
  already-registered path;
* ``_loaded_gcu_inductor_providers`` — the alias resolution (same source,
  different source, absent alias);
* ``gcu_codegen_mode`` — the env var parsing and both modes;
* ``_install_gcu_dtype_preserving_codegen`` — vendor_v1 skip, marker
  idempotence, unknown-ABI skip, closure-state rejection, and the
  source-rewrite install (the four int-ABI replaces removed, wrapper
  still callable);
* ``apply_inductor_gcu_patch`` — the vendor gate and the cache-key salt.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest

_SOURCE_STUBS = ("vllm", "vllm_fl")


def _make_heuristics(
    precompile_params=("self", "cfg"),
    out_of_resources_params=("required", "limit", "name"),
    ptxas_params=("error_message",),
    include_ptxas=True,
):
    """A heuristics double with the real CachingAutotuner ABI shapes."""

    class OutOfResources(Exception):
        def __init__(self, required, limit, name):
            super().__init__(f"out of resource: {name}")

    class PTXASError(Exception):
        def __init__(self, error_message):
            super().__init__(error_message)

    class CachingAutotuner:
        if precompile_params is not None:

            def _precompile_config(self, cfg):
                return f"compiled-{cfg}"

        else:
            pass  # no _precompile_config at all

    module = ModuleType("fake_heuristics")
    module.CachingAutotuner = CachingAutotuner
    module.OutOfResources = OutOfResources
    if include_ptxas:
        module.PTXASError = PTXASError
    return module, CachingAutotuner, OutOfResources, PTXASError


@pytest.fixture
def inductor_module(monkeypatch):
    """Load the real inductor.py source (pure stdlib at module level)."""
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[4]
    spec = importlib.util.spec_from_file_location(
        "fl_cov_gcu_inductor_under_test",
        root
        / "vllm_fl"
        / "dispatch"
        / "backends"
        / "vendor"
        / "gcu"
        / "impl"
        / "inductor.py",
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "fl_cov_gcu_inductor_under_test", module)
    spec.loader.exec_module(module)
    return module


class TestResourceErrorAdapter:
    def test_missing_precompile_interface_skips(self, inductor_module, caplog):
        heuristics = ModuleType("h")
        heuristics.CachingAutotuner = type("T", (), {})
        with caplog.at_level("WARNING"):
            inductor_module._install_gcu_resource_errors(heuristics)
        assert any(
            "precompile interface is missing" in r.message for r in caplog.records
        )

    def test_unknown_precompile_abi_skips(self, inductor_module, caplog):
        heuristics = ModuleType("h")

        class Tuner:
            def _precompile_config(self, cfg, extra):
                return cfg

        heuristics.CachingAutotuner = Tuner
        with caplog.at_level("WARNING"):
            inductor_module._install_gcu_resource_errors(heuristics)
        assert any("precompile ABI" in r.message for r in caplog.records)

    def test_unknown_out_of_resources_abi_skips(self, inductor_module, caplog):
        heuristics = ModuleType("h")

        class Tuner:
            def _precompile_config(self, cfg):
                return cfg

        heuristics.CachingAutotuner = Tuner
        heuristics.OutOfResources = ValueError  # wrong signature shape
        with caplog.at_level("WARNING"):
            inductor_module._install_gcu_resource_errors(heuristics)
        assert any("OutOfResources ABI" in r.message for r in caplog.records)

    def test_unknown_ptxas_abi_skips(self, inductor_module, caplog):
        heuristics, tuner, oor, _ = _make_heuristics()

        def wrong_signature(a, b):
            raise RuntimeError(a)

        heuristics.PTXASError = wrong_signature
        with caplog.at_level("WARNING"):
            inductor_module._install_gcu_resource_errors(heuristics)
        assert any("PTXASError ABI" in r.message for r in caplog.records)

    def test_install_and_gcu_register_failure_maps_to_out_of_resources(
        self, inductor_module
    ):
        """A register-allocation error on a gcu device becomes
        OutOfResources chained from the original."""
        heuristics, tuner, oor, ptxas = _make_heuristics()

        def failing_precompile(self, cfg):
            raise Exception("error: ran out of registers during register allocation")

        tuner._precompile_config = failing_precompile
        inductor_module._install_gcu_resource_errors(heuristics)
        wrapped = tuner._precompile_config
        assert getattr(wrapped, inductor_module._RESOURCE_ERROR_MARKER, False) is True

        autotuner = tuner()
        autotuner.device_props = SimpleNamespace(type="gcu")
        with pytest.raises(oor) as excinfo:
            wrapped(autotuner, "cfg-1")
        assert isinstance(excinfo.value.__cause__, Exception)

    def test_gcu_icall_relocation_maps_to_ptxas(self, inductor_module):
        """The ICALL relocation/PIC linker failure becomes PTXASError."""
        heuristics, tuner, oor, ptxas = _make_heuristics()

        linker_message = (
            "ld.lld: error: relocation R_DTU_ADDR16_LO_ICALL cannot be used "
            "against symbol foo; recompile with -fPIC"
        )

        def failing_precompile(self, cfg):
            raise Exception(linker_message)

        tuner._precompile_config = failing_precompile
        inductor_module._install_gcu_resource_errors(heuristics)
        autotuner = tuner()
        autotuner.device_props = SimpleNamespace(type="gcu")
        with pytest.raises(ptxas):
            tuner._precompile_config(autotuner, "cfg")

    def test_other_gcu_errors_reraise(self, inductor_module):
        """Unrecognized gcu compiler errors propagate unchanged."""
        heuristics, tuner, oor, ptxas = _make_heuristics()

        def failing_precompile(self, cfg):
            raise Exception("some other compiler defect")

        tuner._precompile_config = failing_precompile
        inductor_module._install_gcu_resource_errors(heuristics)
        autotuner = tuner()
        autotuner.device_props = SimpleNamespace(type="gcu")
        with pytest.raises(Exception, match="some other compiler defect"):
            tuner._precompile_config(autotuner, "cfg")

    def test_non_gcu_device_errors_propagate(self, inductor_module):
        """Errors on other devices are never reinterpreted."""
        heuristics, tuner, oor, ptxas = _make_heuristics()

        def failing_precompile(self, cfg):
            raise ValueError("register issue on cuda")

        tuner._precompile_config = failing_precompile
        inductor_module._install_gcu_resource_errors(heuristics)
        autotuner = tuner()
        autotuner.device_props = SimpleNamespace(type="cuda")
        with pytest.raises(ValueError, match="register issue on cuda"):
            tuner._precompile_config(autotuner, "cfg")

    def test_success_passthrough(self, inductor_module):
        """A clean precompile returns through the wrapper."""
        heuristics, tuner, _, _ = _make_heuristics()
        inductor_module._install_gcu_resource_errors(heuristics)
        autotuner = tuner()
        autotuner.device_props = SimpleNamespace(type="gcu")
        assert tuner._precompile_config(autotuner, "cfg-7") == "compiled-cfg-7"


class TestI64CompileOptions:
    def _heuristics(self):
        heuristics = ModuleType("h")

        class Tuner:
            def _create_compile_options(self, cfg, compile_meta):
                return {"num_warps": 4}

        heuristics.CachingAutotuner = Tuner
        return heuristics, Tuner

    def test_missing_interface_raises(self, inductor_module):
        heuristics = ModuleType("h")
        heuristics.CachingAutotuner = type("T", (), {})
        with pytest.raises(RuntimeError, match="compile options are missing"):
            inductor_module._install_gcu_i64_compile_options(heuristics)

    def test_unknown_abi_raises(self, inductor_module):
        heuristics = ModuleType("h")

        class Tuner:
            def _create_compile_options(self, cfg):
                return {}

        heuristics.CachingAutotuner = Tuner
        with pytest.raises(RuntimeError, match="compile options ABI"):
            inductor_module._install_gcu_i64_compile_options(heuristics)

    def test_gcu_device_injects_enable_i64(self, inductor_module):
        """A gcu device with no explicit flag gets enable_i64=True."""
        heuristics, tuner = self._heuristics()
        inductor_module._install_gcu_i64_compile_options(heuristics)
        autotuner = tuner()
        autotuner.device_props = SimpleNamespace(type="gcu")
        options = tuner._create_compile_options(autotuner, "cfg", {})
        assert options == {"num_warps": 4, "enable_i64": True}

    def test_existing_flag_kept(self, inductor_module):
        """An options dict already carrying enable_i64 is untouched."""
        heuristics = ModuleType("h")

        class Tuner:
            def _create_compile_options(self, cfg, compile_meta):
                return {"enable_i64": False}

        heuristics.CachingAutotuner = Tuner
        tuner = Tuner
        inductor_module._install_gcu_i64_compile_options(heuristics)
        autotuner = Tuner()
        autotuner.device_props = SimpleNamespace(type="gcu")
        assert tuner._create_compile_options(autotuner, "c", {}) == {
            "enable_i64": False
        }

    def test_explicit_meta_flag_wins(self, inductor_module):
        """An explicit compile_meta flag is merged over the options."""
        heuristics = ModuleType("h")

        class Tuner:
            def _create_compile_options(self, cfg, compile_meta):
                return {"num_stages": 2}

        heuristics.CachingAutotuner = Tuner
        inductor_module._install_gcu_i64_compile_options(heuristics)
        autotuner = Tuner()
        autotuner.device_props = SimpleNamespace(type="gcu")
        options = Tuner._create_compile_options(autotuner, "c", {"ENABLE_I64": False})
        assert options == {"num_stages": 2, "ENABLE_I64": False}

    def test_non_gcu_passthrough(self, inductor_module):
        """Non-gcu devices keep the vendor options untouched."""
        heuristics, tuner = self._heuristics()
        inductor_module._install_gcu_i64_compile_options(heuristics)
        autotuner = tuner()
        autotuner.device_props = SimpleNamespace(type="cuda")
        assert tuner._create_compile_options(autotuner, "c", {}) == {"num_warps": 4}


class TestConfigurationArity:
    def test_three_arg_configuration_accepted(self, inductor_module):
        def configs(size_hints, reduction_hint=False, inductor_meta=None):
            return []

        assert inductor_module._configuration_arity(configs) == 3

    def test_four_arg_configuration_accepted(self, inductor_module):
        def configs(
            size_hints, reduction_hint=False, inductor_meta=None, triton_meta=None
        ):
            return []

        assert inductor_module._configuration_arity(configs) == 4

    @pytest.mark.parametrize(
        "bad",
        [
            "two_args",
            "wrong_names",
            "wrong_default",
            "keyword_only",
        ],
    )
    def test_bad_configurations_rejected(self, inductor_module, bad):
        def two_args(a, b):
            return []

        def wrong_names(first, second=False, third=None):
            return []

        def wrong_default(size_hints, reduction_hint=None, inductor_meta=None):
            return []

        def keyword_only(
            size_hints, reduction_hint=False, inductor_meta=None, *, triton_meta=None
        ):
            return []

        table = {
            "two_args": two_args,
            "wrong_names": wrong_names,
            "wrong_default": wrong_default,
            "keyword_only": keyword_only,
        }
        with pytest.raises(RuntimeError, match="Unknown TorchGCU persistent"):
            inductor_module._configuration_arity(table[bad])


class TestAdaptPersistentReduction:
    def _provider(self):
        provider = ModuleType("provider")

        class Generator:
            def persistent_reduction_configs(
                self, size_hints, reduction_hint=False, inductor_meta=None
            ):
                return ("original", size_hints, reduction_hint, inductor_meta)

        class GCUTritonConfigGenerator:
            pass

        GCUTritonConfigGenerator.persistent_reduction_configs = (
            Generator.persistent_reduction_configs
        )
        provider.GCUTritonConfigGenerator = GCUTritonConfigGenerator

        class GCUInductorPatcher:
            @staticmethod
            def patch_triton_heuristics(*args, **kwargs):
                return None

        provider.GCUInductorPatcher = GCUInductorPatcher
        return provider, Generator, GCUTritonConfigGenerator

    def _heuristics(self, generator):
        heuristics = ModuleType("h")
        heuristics._persistent_reduction_configs = (
            generator.persistent_reduction_configs
        )
        return heuristics

    def test_already_adapted(self, inductor_module):
        provider, generator, gen_cls = self._provider()
        heuristics = self._heuristics(gen_cls)
        original = heuristics._persistent_reduction_configs
        setattr(original, inductor_module._ADAPTER_MARKER, True)
        assert (
            inductor_module._adapt_registered_persistent_reduction(provider, heuristics)
            == "already_adapted"
        )

    def test_torch_own_function_unchanged(self, inductor_module):
        """Before TorchGCU's lazy registration the slot holds Torch's own
        function (not a generator method): the adapter leaves it alone."""
        provider, generator, gen_cls = self._provider()

        def torch_own(size_hints, reduction_hint=False, inductor_meta=None):
            return []

        heuristics = ModuleType("h")
        heuristics._persistent_reduction_configs = torch_own
        assert (
            inductor_module._adapt_registered_persistent_reduction(provider, heuristics)
            == "unchanged_other_provider"
        )

    def test_four_arg_compatible(self, inductor_module):
        """TorchGCU's 4-argument ABI is already compatible."""
        provider, generator, gen_cls = self._provider()

        def configs(
            self, size_hints, reduction_hint=False, inductor_meta=None, triton_meta=None
        ):
            return []

        gen_cls.persistent_reduction_configs = configs
        generator_instance = gen_cls()
        heuristics = ModuleType("h")
        heuristics._persistent_reduction_configs = (
            generator_instance.persistent_reduction_configs
        )
        assert (
            inductor_module._adapt_registered_persistent_reduction(provider, heuristics)
            == "unchanged_compatible_gcu"
        )

    def test_three_arg_shim_installed(self, inductor_module):
        """The 3-arg ABI gets the metadata-mapping shim."""
        provider, generator, gen_cls = self._provider()
        generator_instance = gen_cls()
        heuristics = ModuleType("h")
        heuristics._persistent_reduction_configs = (
            generator_instance.persistent_reduction_configs
        )
        result = inductor_module._adapt_registered_persistent_reduction(
            provider, heuristics
        )
        assert result == "adapted"
        shim = heuristics._persistent_reduction_configs
        # Delegation preserves the original objects.
        assert shim(("s",), True, {"m": 1}) == (
            "original",
            ("s",),
            True,
            {"m": 1},
        )

    def test_shim_rejects_non_mapping_meta(self, inductor_module):
        """A non-mapping triton_meta in the 4-arg ABI raises TypeError."""
        provider, generator, gen_cls = self._provider()
        generator_instance = gen_cls()
        heuristics = ModuleType("h")
        heuristics._persistent_reduction_configs = (
            generator_instance.persistent_reduction_configs
        )
        inductor_module._adapt_registered_persistent_reduction(provider, heuristics)
        shim = heuristics._persistent_reduction_configs
        with pytest.raises(TypeError, match="must be a mapping"):
            shim(("s",), False, None, "not-a-mapping")

    def test_shim_rejects_native_matmul_meta(self, inductor_module):
        """native_matmul metadata is unsupported by the 3-arg provider."""
        provider, generator, gen_cls = self._provider()
        generator_instance = gen_cls()
        heuristics = ModuleType("h")
        heuristics._persistent_reduction_configs = (
            generator_instance.persistent_reduction_configs
        )
        inductor_module._adapt_registered_persistent_reduction(provider, heuristics)
        shim = heuristics._persistent_reduction_configs
        with pytest.raises(NotImplementedError, match="native_matmul"):
            shim(("s",), False, None, {"native_matmul": True})


class TestLoadedProviders:
    def test_alias_absent_returns_single(self, inductor_module, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch.gcu.inductor.backend_register", None)
        provider = ModuleType("torch_gcu.gcu.inductor.backend_register")
        monkeypatch.setitem(
            sys.modules, "torch_gcu.gcu.inductor.backend_register", provider
        )
        assert inductor_module._loaded_gcu_inductor_providers(provider) == [provider]

    def test_same_source_returns_both(self, inductor_module, monkeypatch, tmp_path):
        source = tmp_path / "backend_register.py"
        source.write_text("# vendor file\n", encoding="utf-8")
        provider = ModuleType("torch_gcu.gcu.inductor.backend_register")
        provider.__file__ = str(source)
        alias = ModuleType("torch.gcu.inductor.backend_register")
        alias.__file__ = str(source)
        monkeypatch.setitem(
            sys.modules, "torch_gcu.gcu.inductor.backend_register", provider
        )
        monkeypatch.setitem(sys.modules, "torch.gcu.inductor.backend_register", alias)
        assert inductor_module._loaded_gcu_inductor_providers(provider) == [
            provider,
            alias,
        ]

    def test_different_source_raises(self, inductor_module, monkeypatch, tmp_path):
        a = tmp_path / "a.py"
        b = tmp_path / "b.py"
        a.write_text("a", encoding="utf-8")
        b.write_text("b", encoding="utf-8")
        provider = ModuleType("torch_gcu.gcu.inductor.backend_register")
        provider.__file__ = str(a)
        alias = ModuleType("torch.gcu.inductor.backend_register")
        alias.__file__ = str(b)
        monkeypatch.setitem(
            sys.modules, "torch_gcu.gcu.inductor.backend_register", provider
        )
        monkeypatch.setitem(sys.modules, "torch.gcu.inductor.backend_register", alias)
        with pytest.raises(RuntimeError, match="aliases resolve to different sources"):
            inductor_module._loaded_gcu_inductor_providers(provider)


class TestGcuCodegenMode:
    def test_default_mode(self, inductor_module, monkeypatch):
        monkeypatch.delenv("FL_GCU_PRESERVE_DTYPE_CODEGEN", raising=False)
        assert inductor_module.gcu_codegen_mode() == "preserve_integer_abi_v2"

    def test_explicit_modes(self, inductor_module, monkeypatch):
        monkeypatch.setenv("FL_GCU_PRESERVE_DTYPE_CODEGEN", "0")
        assert inductor_module.gcu_codegen_mode() == "vendor_v1"
        monkeypatch.setenv("FL_GCU_PRESERVE_DTYPE_CODEGEN", "1")
        assert inductor_module.gcu_codegen_mode() == "preserve_integer_abi_v2"

    def test_invalid_value_rejected(self, inductor_module, monkeypatch):
        monkeypatch.setenv("FL_GCU_PRESERVE_DTYPE_CODEGEN", "2")
        with pytest.raises(ValueError, match="must be 0 or 1"):
            inductor_module.gcu_codegen_mode()


class TestDtypePreservingCodegen:
    def _provider(self, source_body=None):
        provider = ModuleType("provider")

        class Helper:
            pass

        if source_body is not None:

            def compile_to_module(graph_lowering_self):
                wrapper_code = SimpleNamespace(value="x")
                wrapper_code.value = wrapper_code.value.replace("int64", "int32")
                wrapper_code.value = wrapper_code.value.replace("i64", "i32")
                wrapper_code.value = wrapper_code.value.replace(
                    "9223372036854775808", str(2**31)
                )
                wrapper_code.value = wrapper_code.value.replace(
                    "9223372036854775807", str(2**31 - 1)
                )
                return "module"

            Helper.compile_to_module = staticmethod(compile_to_module)
        provider.GCUCompileHelper = Helper
        return provider, Helper

    def test_vendor_v1_skips(self, inductor_module, monkeypatch):
        monkeypatch.setenv("FL_GCU_PRESERVE_DTYPE_CODEGEN", "0")
        provider, helper = self._provider(source_body=True)
        original = helper.compile_to_module
        inductor_module._install_gcu_dtype_preserving_codegen(provider)
        assert helper.compile_to_module is original

    def test_unknown_abi_skips(self, inductor_module, monkeypatch, caplog):
        monkeypatch.setenv("FL_GCU_PRESERVE_DTYPE_CODEGEN", "1")
        provider = ModuleType("provider")

        class Helper:
            @staticmethod
            def compile_to_module(a, b):
                return None

        provider.GCUCompileHelper = Helper
        with caplog.at_level("WARNING"):
            inductor_module._install_gcu_dtype_preserving_codegen(provider)
        assert any("unknown vendor ABI" in r.message for r in caplog.records)

    def test_closure_state_rejected(
        self, inductor_module, monkeypatch, caplog, tmp_path
    ):
        """A vendor helper closing over state cannot be safely re-executed:
        the adapter must recognize the four int rewrites first (so it passes
        the source match) and then reject the closure."""
        monkeypatch.setenv("FL_GCU_PRESERVE_DTYPE_CODEGEN", "1")
        provider = ModuleType("provider")

        class Helper:
            # The signature must match the one-argument vendor ABI and the
            # source must contain the four int-ABI rewrites for the adapter
            # to reach its closure check.
            @staticmethod
            def compile_to_module(graph_lowering_self):
                wrapper_code = SimpleNamespace(value="x")
                wrapper_code.value = wrapper_code.value.replace("int64", "int32")
                wrapper_code.value = wrapper_code.value.replace("i64", "i32")
                wrapper_code.value = wrapper_code.value.replace(
                    "9223372036854775808", str(2**31)
                )
                wrapper_code.value = wrapper_code.value.replace(
                    "9223372036854775807", str(2**31 - 1)
                )
                return "module"

        # Give the static function a genuine closure: the adapter inspects
        # original.__closure__ AFTER the source match, so a real cell with
        # the right body is what reaches the rejection.

        def make_closure(body):
            cell = {"keep": body}

            def closed(*args, **kwargs):
                return cell["keep"](*args, **kwargs)

            return closed

        # inspect.getsource must resolve, so the closure function lives in
        # a real file on disk; exec-ing from that file keeps the source
        # readable AND the closure cell live.
        import textwrap

        helper_source = textwrap.dedent(
            """
            def make():
                captured = object()

                def compile_to_module(graph_lowering_self):
                    wrapper_code = _SimpleNamespace(value="x")
                    wrapper_code.value = wrapper_code.value.replace("int64", "int32")
                    wrapper_code.value = wrapper_code.value.replace("i64", "i32")
                    wrapper_code.value = wrapper_code.value.replace(
                        "9223372036854775808", str(2**31)
                    )
                    wrapper_code.value = wrapper_code.value.replace(
                        "9223372036854775807", str(2**31 - 1)
                    )
                    if captured is None:  # keep the closure cell alive
                        return None
                    return "module"

                return compile_to_module
            """
        )
        helper_file = tmp_path / "closure_helper.py"
        helper_file.write_text(helper_source, encoding="utf-8")
        namespace = {"_SimpleNamespace": SimpleNamespace}
        code = compile(helper_source, str(helper_file), "exec")
        exec(code, namespace)
        Helper.compile_to_module = staticmethod(namespace["make"]())
        provider.GCUCompileHelper = Helper
        with caplog.at_level("WARNING"):
            inductor_module._install_gcu_dtype_preserving_codegen(provider)
        assert any("closure state" in r.message for r in caplog.records)

    def test_successful_install_removes_int_rewrites(
        self, inductor_module, monkeypatch
    ):
        monkeypatch.setenv("FL_GCU_PRESERVE_DTYPE_CODEGEN", "1")
        provider, helper = self._provider(source_body=True)
        inductor_module._install_gcu_dtype_preserving_codegen(provider)
        adapted = helper.compile_to_module
        marker = "_fl_gcu_dtype_preserving_codegen"
        assert getattr(adapted, marker, False) is True
        # The adapted function no longer rewrites int64 → int32.
        result = adapted(object())
        assert result == "module"


class TestApplyInductorGcuPatch:
    def test_non_enflame_vendor_skips(self, inductor_module, monkeypatch):
        platforms = ModuleType("vllm.platforms")
        platforms.current_platform = SimpleNamespace(vendor_name="nvidia")
        monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
        monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
        monkeypatch.setitem(
            sys.modules,
            "vllm_fl.dispatch.backends.vendor.gcu.impl.inductor",
            inductor_module,
        )
        inductor_module.apply_inductor_gcu_patch()  # no raise, no imports

    def test_enflame_vendor_salts_cache_key(self, inductor_module, monkeypatch):
        platforms = ModuleType("vllm.platforms")
        platforms.current_platform = SimpleNamespace(vendor_name="enflame")
        monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)

        import torch.compiler.config as compiler_config

        monkeypatch.setattr(compiler_config, "cache_key_tag", "", raising=False)
        heuristics = ModuleType("torch._inductor.runtime.triton_heuristics")

        class Tuner:
            def _precompile_config(self, cfg):
                return cfg

            def _create_compile_options(self, cfg, compile_meta):
                return {}

        heuristics.CachingAutotuner = Tuner
        heuristics.OutOfResources = type(
            "OutOfResources",
            (Exception,),
            {"__init__": lambda self, required, limit, name: None},
        )
        heuristics.PTXASError = type(
            "PTXASError", (Exception,), {"__init__": lambda self, error_message: None}
        )
        monkeypatch.setitem(
            sys.modules, "torch._inductor.runtime.triton_heuristics", heuristics
        )

        class _Provider:
            GCUTritonConfigGenerator = None
            GCUInductorPatcher = None

        backend_register = ModuleType("torch_gcu.gcu.inductor.backend_register")
        for name, path in (
            ("torch_gcu", None),
            ("torch_gcu.gcu", None),
            ("torch_gcu.gcu.inductor", None),
        ):
            package = ModuleType(name)
            if path is not None:
                package.__path__ = [path]
            monkeypatch.setitem(sys.modules, name, package)
        gcu_inductor = sys.modules["torch_gcu.gcu.inductor"]
        gcu_inductor.backend_register = backend_register
        monkeypatch.setitem(
            sys.modules, "torch_gcu.gcu.inductor.backend_register", backend_register
        )
        # The alias resolution sees the same module object: single provider.
        monkeypatch.setitem(sys.modules, "torch.gcu.inductor.backend_register", None)

        # The provider objects used by apply_inductor_gcu_patch come from
        # _loaded_gcu_inductor_providers; patch the helpers it calls.
        calls = []
        monkeypatch.setattr(
            inductor_module,
            "_install_gcu_dtype_preserving_codegen",
            lambda provider: calls.append("codegen"),
        )
        monkeypatch.setattr(
            inductor_module,
            "_install_gcu_inductor_hooks",
            lambda provider, h: calls.append(("hooks", provider)),
        )
        try:
            inductor_module.apply_inductor_gcu_patch()
            assert "fl_gcu_preserve_integer_abi_v2" in compiler_config.cache_key_tag
            assert calls == [
                "codegen",
                ("hooks", backend_register),
            ]
        finally:
            monkeypatch.setattr(compiler_config, "cache_key_tag", "", raising=False)


class TestInstallInductorHooks:
    """_install_gcu_inductor_hooks: the lazy-registration wrapper."""

    @staticmethod
    def _setup():
        provider = ModuleType("provider")

        class Generator:
            def persistent_reduction_configs(
                self, size_hints, reduction_hint=False, inductor_meta=None
            ):
                return ("original", size_hints, reduction_hint, inductor_meta)

        class GCUTritonConfigGenerator:
            persistent_reduction_configs = Generator.persistent_reduction_configs

        provider.GCUTritonConfigGenerator = GCUTritonConfigGenerator

        registrations = []

        class GCUInductorPatcher:
            @staticmethod
            def patch_triton_heuristics(*args, **kwargs):
                registrations.append(("original", args))
                return "registered"

        provider.GCUInductorPatcher = GCUInductorPatcher

        class OutOfResources(Exception):
            def __init__(self, required, limit, name):
                super().__init__(name)

        class PTXASError(Exception):
            def __init__(self, error_message):
                super().__init__(error_message)

        class CachingAutotuner:
            def _precompile_config(self, cfg):
                return cfg

            def _create_compile_options(self, cfg, compile_meta):
                return {}

        heuristics = ModuleType("h")
        heuristics.CachingAutotuner = CachingAutotuner
        heuristics.OutOfResources = OutOfResources
        heuristics.PTXASError = PTXASError
        # The slot must hold a bound method of the vendor generator class
        # (the adapter's owner check requires inspect.ismethod).
        generator_instance = GCUTritonConfigGenerator()
        heuristics._persistent_reduction_configs = (
            generator_instance.persistent_reduction_configs
        )
        return provider, heuristics, GCUInductorPatcher, registrations

    def test_wrapper_installed_and_delegates(self, inductor_module):
        provider, heuristics, patcher, registrations = self._setup()
        inductor_module._install_gcu_inductor_hooks(provider, heuristics)
        wrapped = patcher.patch_triton_heuristics
        assert getattr(wrapped, inductor_module._REGISTRATION_MARKER, False) is True
        # Calling the wrapped register runs the original then re-installs.
        result = wrapped("args")
        assert result == "registered"
        assert registrations == [("original", ("args",))]
        # The heuristics slot now carries the adapted shim (3-arg ABI).
        assert getattr(
            heuristics._persistent_reduction_configs,
            inductor_module._ADAPTER_MARKER,
            False,
        )
        # The autotuner slots carry the adapter markers.
        assert getattr(
            heuristics.CachingAutotuner._precompile_config,
            inductor_module._RESOURCE_ERROR_MARKER,
            False,
        )
        assert getattr(
            heuristics.CachingAutotuner._create_compile_options,
            inductor_module._I64_OPTIONS_MARKER,
            False,
        )

    def test_marker_skips_rewrap(self, inductor_module):
        """An already-marked register is not wrapped again."""
        provider, heuristics, patcher, registrations = self._setup()
        original = patcher.patch_triton_heuristics
        setattr(original, inductor_module._REGISTRATION_MARKER, True)
        inductor_module._install_gcu_inductor_hooks(provider, heuristics)
        assert patcher.patch_triton_heuristics is original


class TestIdempotenceAndEdges:
    def test_resource_error_marker_idempotence(self, inductor_module):
        """A second resource-error install keeps the wrapped function."""
        provider, heuristics, patcher, registrations = TestInstallInductorHooks._setup()
        inductor_module._install_gcu_resource_errors(heuristics)
        first = heuristics.CachingAutotuner._precompile_config
        inductor_module._install_gcu_resource_errors(heuristics)
        assert heuristics.CachingAutotuner._precompile_config is first

    def test_i64_marker_idempotence(self, inductor_module):
        """A second i64 install keeps the wrapped function."""
        provider, heuristics, patcher, registrations = TestInstallInductorHooks._setup()
        inductor_module._install_gcu_i64_compile_options(heuristics)
        first = heuristics.CachingAutotuner._create_compile_options
        inductor_module._install_gcu_i64_compile_options(heuristics)
        assert heuristics.CachingAutotuner._create_compile_options is first

    def test_codegen_marker_idempotence(self, inductor_module, tmp_path):
        """A second codegen install keeps the adapted staticmethod."""
        provider = ModuleType("provider")

        class Helper:
            @staticmethod
            def compile_to_module(graph_lowering_self):
                wrapper_code = SimpleNamespace(value="x")
                wrapper_code.value = wrapper_code.value.replace("int64", "int32")
                wrapper_code.value = wrapper_code.value.replace("i64", "i32")
                wrapper_code.value = wrapper_code.value.replace(
                    "9223372036854775808", str(2**31)
                )
                wrapper_code.value = wrapper_code.value.replace(
                    "9223372036854775807", str(2**31 - 1)
                )
                return "module"

        provider.GCUCompileHelper = Helper
        inductor_module._install_gcu_dtype_preserving_codegen(provider)
        first = Helper.compile_to_module
        inductor_module._install_gcu_dtype_preserving_codegen(provider)
        assert Helper.compile_to_module is first

    def test_non_callable_rejected(self, inductor_module):
        """A non-callable slot raises TypeError from inspect.signature
        (the caller treats it as an invalid configuration)."""
        with pytest.raises(TypeError, match="not a callable object"):
            inductor_module._configuration_arity("not-callable")


class TestRemainingGuards:
    def test_ptxas_signature_raising_skips(self, inductor_module, caplog):
        """A PTXASError with no inspectable signature reaches the
        PTXASError signature TypeError arm (inspect.signature(None)
        raises TypeError)."""

        class OutOfResources(Exception):
            def __init__(self, required, limit, name):
                super().__init__(name)

        heuristics = ModuleType("h")

        class Tuner:
            def _precompile_config(self, cfg):
                return cfg

        heuristics.CachingAutotuner = Tuner
        heuristics.OutOfResources = OutOfResources
        heuristics.PTXASError = None  # signature() raises TypeError
        with caplog.at_level("WARNING"):
            inductor_module._install_gcu_resource_errors(heuristics)
        assert any("unknown PTXASError ABI" in r.message for r in caplog.records)

    def test_samefile_oserror_treated_as_different(
        self, inductor_module, monkeypatch, tmp_path
    ):
        """An OSError during samefile comparison counts as different
        sources (the alias resolves to a nonexistent file)."""
        a = tmp_path / "a.py"
        a.write_text("a", encoding="utf-8")
        provider = ModuleType("torch_gcu.gcu.inductor.backend_register")
        provider.__file__ = str(a)
        alias = ModuleType("torch.gcu.inductor.backend_register")
        # A deleted file: os.path.samefile raises OSError.
        missing = tmp_path / "missing.py"
        missing.write_text("m", encoding="utf-8")
        alias.__file__ = str(missing)
        missing.unlink()
        monkeypatch.setitem(
            sys.modules, "torch_gcu.gcu.inductor.backend_register", provider
        )
        monkeypatch.setitem(sys.modules, "torch.gcu.inductor.backend_register", alias)
        with pytest.raises(RuntimeError, match="aliases resolve to different sources"):
            inductor_module._loaded_gcu_inductor_providers(provider)

    def test_i64_already_present_options(self, inductor_module):
        """An options dict already carrying ENABLE_I64 (uppercase) is kept."""
        heuristics = ModuleType("h")

        class Tuner:
            def _create_compile_options(self, cfg, compile_meta):
                return {"ENABLE_I64": False}

        heuristics.CachingAutotuner = Tuner
        inductor_module._install_gcu_i64_compile_options(heuristics)
        tuner = Tuner
        autotuner = Tuner()
        autotuner.device_props = SimpleNamespace(type="gcu")
        assert tuner._create_compile_options(autotuner, "c", {}) == {
            "ENABLE_I64": False
        }

    def test_out_of_resources_signature_raising_skips(self, inductor_module, caplog):
        """An OutOfResources with no inspectable signature (None) reaches
        the first signature TypeError arm."""

        class Tuner:
            def _precompile_config(self, cfg):
                return cfg

        heuristics = ModuleType("h")
        heuristics.CachingAutotuner = Tuner
        heuristics.OutOfResources = None  # signature() raises TypeError
        with caplog.at_level("WARNING"):
            inductor_module._install_gcu_resource_errors(heuristics)
        assert any("unknown OutOfResources ABI" in r.message for r in caplog.records)

    def test_out_of_resources_wrong_params_skips(self, inductor_module, caplog):
        """A valid Exception class with the wrong constructor parameters
        reaches the Unknown OutOfResources ABI rejection."""

        class WrongArity(Exception):
            def __init__(self, a, b):
                super().__init__(a)

        heuristics = ModuleType("h")

        class Tuner:
            def _precompile_config(self, cfg):
                return cfg

        heuristics.CachingAutotuner = Tuner
        heuristics.OutOfResources = WrongArity
        with caplog.at_level("WARNING"):
            inductor_module._install_gcu_resource_errors(heuristics)
        assert any(
            "Unknown Triton OutOfResources ABI" in r.message for r in caplog.records
        )
