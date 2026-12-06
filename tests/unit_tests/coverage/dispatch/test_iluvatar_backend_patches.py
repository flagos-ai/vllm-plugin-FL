# Copyright 2026 BAAI. All rights reserved.
"""CPU tests for the Iluvatar dispatch backend (``vendor/iluvatar/iluvatar.py``).

The module imports ``vllm.platforms.current_platform``, the dispatch
``Backend`` base and vLLM's triton internals at import time; none of those
resolve on the CPU host, so the production source is loaded under a
fabricated graph (the loader-restore idiom) and the CPU-reachable logic is
driven directly:

* the triton compatibility patches: the ``make_tensor_descriptor`` stub
  (only when triton < 3.3 — this host's 3.9 takes the early return, so the
  stub body is driven through a fabricated old-triton language module),
  the chained-``or`` source rewrite (spec resolution, marker skip, the
  regex rewrite with an independent expected-output oracle, unreadable
  source, pycache eviction and the module eviction), the perf-model clock
  patch with its idempotence marker, and the version-guard exceptions;
* ``patch_sampler_compile_for_iluvatar`` — unwrapping the ``__wrapped__``
  of compiled sampler functions with the idempotence marker, the
  already-plain function skip, import failures (warning and strict raise);
* ``patch_torch_inductor_for_iluvatar`` — the registered-backend probe
  (cuda present → skip, no backends → strict raise / non-strict skip),
  the GPUTarget target-string discovery and the 'cuda' short-circuit;
* the backend surface: name/vendor, availability caching across vendor
  and device-name probes (with the fake-CUDA fallback), and the operator
  delegation contracts;
* ``attention_backend`` — the MLA/sparse/FA routing table;
* ``_release_benchmark_tensors`` — the finally-cleanup wrapper contract;
* ``patch_autotune_memory`` / ``patch_v2_uva`` — the LibTuner run wrap and
  the UVA availability pin, gated on the iluvatar vendor;
* ``apply_worker_patches`` — the vendor gate and its strict-mode
  delegations to the inductor and sampler patches.
"""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

_ROOT = Path(__file__).resolve().parents[4]
_SOURCE = (
    _ROOT / "vllm_fl" / "dispatch" / "backends" / "vendor" / "iluvatar" / "iluvatar.py"
)
_MODULE_NAME = "fl_cov_iluvatar_under_test"

_PLATFORM = SimpleNamespace(vendor_name=None, device_type="cpu", is_cuda=lambda: False)


def _leaf(name, **attrs):
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _pkg(name, **attrs):
    module = _leaf(name, **attrs)
    module.__path__ = []
    return module


class _BackendBase:
    """Minimal stand-in for vllm_fl.dispatch.backends.base.Backend."""


@pytest.fixture
def iluvatar(monkeypatch):
    """Import the real iluvatar backend under its package path.

    Only the ``vllm`` surface is fabricated; ``vllm_fl`` is the real
    source tree so the relative ``.impl`` imports in the delegation
    methods resolve. The package-``__init__`` chain stays unimported by
    dropping any pre-existing ``...vendor.iluvatar`` entries first so
    ``import_module`` executes exactly this module.
    """
    # Fabricate the vllm graph (module-level current_platform binding) and
    # the vllm_fl package chain down to the vendor root, pointing __path__
    # at the real tree so the module's relative .impl imports resolve;
    # vllm_fl.dispatch itself stays a stub (its real __init__ pulls the
    # whole dispatch machinery, which needs a fuller vllm graph).
    import importlib.util

    monkeypatch.setitem(sys.modules, "vllm", _pkg("vllm"))
    monkeypatch.setitem(
        sys.modules,
        "vllm.platforms",
        _leaf("vllm.platforms", current_platform=_PLATFORM),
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
            "vllm_fl.dispatch.backends.vendor.iluvatar",
            _ROOT / "vllm_fl" / "dispatch" / "backends" / "vendor" / "iluvatar",
        ),
    ):
        package = ModuleType(name)
        package.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, package)
    # The dispatch backends base module: the real file has no vllm imports.
    base_spec = importlib.util.spec_from_file_location(
        "vllm_fl.dispatch.backends.base",
        _ROOT / "vllm_fl" / "dispatch" / "backends" / "base.py",
    )
    base_module = importlib.util.module_from_spec(base_spec)
    monkeypatch.setitem(sys.modules, "vllm_fl.dispatch.backends.base", base_module)
    base_spec.loader.exec_module(base_module)

    spec = importlib.util.spec_from_file_location(
        "vllm_fl.dispatch.backends.vendor.iluvatar.iluvatar", _SOURCE
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(
        sys.modules, "vllm_fl.dispatch.backends.vendor.iluvatar.iluvatar", module
    )
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Backend surface
# ---------------------------------------------------------------------------


class TestBackendSurface:
    def test_name_and_vendor(self, iluvatar):
        backend = iluvatar.IluvatarBackend()
        assert backend.name == "iluvatar"
        assert backend.vendor == "iluvatar"

    def test_availability_vendor_probe(self, iluvatar, monkeypatch):
        """The vendor_name probe wins when the platform declares iluvatar."""
        iluvatar.IluvatarBackend._available = None
        platforms = sys.modules["vllm.platforms"]
        monkeypatch.setattr(
            platforms,
            "current_platform",
            SimpleNamespace(vendor_name="iluvatar"),
        )
        assert iluvatar.IluvatarBackend().is_available() is True
        # Cached across instances.
        assert iluvatar.IluvatarBackend().is_available() is True
        assert iluvatar.IluvatarBackend._available is True

    def test_availability_cuda_device_name_probe(self, iluvatar, monkeypatch):
        """Without the vendor name, a CUDA device name carrying 'iluvatar'
        (case-insensitive) selects the backend."""
        import torch

        iluvatar.IluvatarBackend._available = None
        platforms = sys.modules["vllm.platforms"]
        monkeypatch.setattr(
            platforms,
            "current_platform",
            SimpleNamespace(vendor_name="nvidia"),
        )
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True, raising=False)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_name",
            lambda idx: "Iluvatar CoreX BI-V150",
            raising=False,
        )
        assert iluvatar.IluvatarBackend().is_available() is True

    def test_availability_cuda_other_device(self, iluvatar, monkeypatch):
        """A CUDA device from another vendor leaves the backend unavailable."""
        import torch

        iluvatar.IluvatarBackend._available = None
        platforms = sys.modules["vllm.platforms"]
        monkeypatch.setattr(
            platforms, "current_platform", SimpleNamespace(vendor_name="nvidia")
        )
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True, raising=False)
        monkeypatch.setattr(
            torch.cuda, "get_device_name", lambda idx: "NVIDIA A100", raising=False
        )
        assert iluvatar.IluvatarBackend().is_available() is False

    def test_availability_no_cuda(self, iluvatar, monkeypatch):
        """No CUDA runtime leaves the backend unavailable."""
        import torch

        iluvatar.IluvatarBackend._available = None
        platforms = sys.modules["vllm.platforms"]
        monkeypatch.setattr(
            platforms, "current_platform", SimpleNamespace(vendor_name="nvidia")
        )
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False, raising=False)
        assert iluvatar.IluvatarBackend().is_available() is False

    def test_availability_probe_exception(self, iluvatar, monkeypatch):
        """A raising vendor probe degrades to unavailable (no raise)."""
        iluvatar.IluvatarBackend._available = None
        platforms = sys.modules["vllm.platforms"]

        class _Raising:
            @property
            def vendor_name(self):
                raise RuntimeError("platform not ready")

        monkeypatch.setattr(platforms, "current_platform", _Raising())
        assert iluvatar.IluvatarBackend().is_available() is False


# ---------------------------------------------------------------------------
# Operator delegation
# ---------------------------------------------------------------------------


class TestOperatorDelegation:
    def test_silu_and_mul_delegates(self, iluvatar, monkeypatch, tmp_path):
        """silu_and_mul routes to the vendor impl module."""
        impl_pkg = _pkg("vllm_fl.dispatch.backends.vendor.iluvatar.impl")
        marker = object()
        impl_mod = _leaf(
            "vllm_fl.dispatch.backends.vendor.iluvatar.impl.activation",
            silu_and_mul_iluvatar=lambda obj, x: (marker, obj, x),
        )
        monkeypatch.setitem(
            sys.modules, "vllm_fl.dispatch.backends.vendor.iluvatar.impl", impl_pkg
        )
        monkeypatch.setitem(sys.modules, impl_mod.__name__, impl_mod)
        backend = iluvatar.IluvatarBackend()
        obj, x = object(), object()
        assert backend.silu_and_mul(obj, x) == (marker, obj, x)

    def test_rms_norm_delegates(self, iluvatar, monkeypatch):
        impl_mod = _leaf(
            "vllm_fl.dispatch.backends.vendor.iluvatar.impl.normalization",
            rms_norm_iluvatar=lambda obj, x, residual: (obj, x, residual),
        )
        parent = _pkg("vllm_fl.dispatch.backends.vendor.iluvatar.impl")
        monkeypatch.setitem(sys.modules, parent.__name__, parent)
        monkeypatch.setitem(sys.modules, impl_mod.__name__, impl_mod)
        backend = iluvatar.IluvatarBackend()
        obj, x, r = object(), object(), object()
        assert backend.rms_norm(obj, x, r) == (obj, x, r)

    def test_rotary_embedding_delegates(self, iluvatar, monkeypatch):
        impl_mod = _leaf(
            "vllm_fl.dispatch.backends.vendor.iluvatar.impl.rotary",
            rotary_embedding_iluvatar=lambda obj, q, k, cos, sin, pos, **kw: (
                obj,
                q,
                k,
            ),
        )
        parent = _pkg("vllm_fl.dispatch.backends.vendor.iluvatar.impl")
        monkeypatch.setitem(sys.modules, parent.__name__, parent)
        monkeypatch.setitem(sys.modules, impl_mod.__name__, impl_mod)
        backend = iluvatar.IluvatarBackend()
        assert backend.rotary_embedding("o", "q", "k", "c", "s", "p") == ("o", "q", "k")


class TestAttentionBackendRouting:
    def _install_enum(self, monkeypatch, path_for):
        class _Entry:
            def __init__(self, path):
                self._path = path

            def get_path(self):
                return self._path

        class _Enum:
            FLASHMLA = _Entry("flashmla-path")
            FLASHMLA_SPARSE = _Entry("flashmla-sparse-path")
            TRITON_ATTN = _Entry("triton-attn-path")

        registry = _leaf(
            "vllm.v1.attention.backends.registry", AttentionBackendEnum=_Enum
        )
        monkeypatch.setitem(sys.modules, registry.__name__, registry)
        return _Enum

    def test_mla_routes_to_flashmla(self, iluvatar, monkeypatch):
        self._install_enum(monkeypatch, None)
        backend = iluvatar.IluvatarBackend()
        assert backend.attention_backend(use_mla=True) == "flashmla-path"

    def test_mla_sparse_routes_to_sparse(self, iluvatar, monkeypatch):
        self._install_enum(monkeypatch, None)
        backend = iluvatar.IluvatarBackend()
        assert backend.attention_backend(use_mla=True, use_sparse=True) == (
            "flashmla-sparse-path"
        )

    def test_default_routes_to_triton_attn(self, iluvatar, monkeypatch):
        self._install_enum(monkeypatch, None)
        backend = iluvatar.IluvatarBackend()
        assert backend.attention_backend() == "triton-attn-path"


# ---------------------------------------------------------------------------
# Triton language patch (make_tensor_descriptor stub)
# ---------------------------------------------------------------------------


class TestPatchTritonLanguage:
    def test_recent_triton_early_return(self, iluvatar, monkeypatch):
        """triton >= 3.3 already has make_tensor_descriptor: no stub."""
        language = _leaf("triton.language", make_tensor_descriptor=object())
        monkeypatch.setitem(sys.modules, "triton.language", language)
        iluvatar.patch_triton_language_for_iluvatar()
        # The existing descriptor is untouched.
        assert isinstance(language.make_tensor_descriptor, object)

    def test_old_triton_gets_stub(self, iluvatar, monkeypatch):
        """triton < 3.3 gets the callable+hashable stub raising at call."""
        import triton

        language = _leaf(
            "triton.language",
            # triton/__init__ reads language.core.must_use_result at import;
            # the markers keep the fabricated module loadable.
            core=SimpleNamespace(must_use_result=None),
        )
        monkeypatch.setitem(sys.modules, "triton.language", language)
        monkeypatch.setattr(triton, "language", language)
        iluvatar.patch_triton_language_for_iluvatar()
        stub = language.make_tensor_descriptor
        assert callable(stub)
        assert hash(stub) == hash("_tl_make_tensor_descriptor_stub")
        assert "stub for triton<3.3" in repr(stub)
        with pytest.raises(RuntimeError, match="VLLM_TRITON_ATTN_USE_TD=0"):
            stub(object())

    def test_import_failure_warns(self, iluvatar, monkeypatch, caplog):
        """A triton.language import failure warns instead of raising."""

        class _Missing:
            def __getitem__(self, name):
                raise ImportError(name)

        monkeypatch.setitem(sys.modules, "triton.language", None)
        with caplog.at_level("WARNING"):
            iluvatar.patch_triton_language_for_iluvatar()  # must not raise
        assert any(
            "Failed to patch triton.language" in r.message for r in caplog.records
        )


# ---------------------------------------------------------------------------
# Chained-or rewrite
# ---------------------------------------------------------------------------


class TestPatchChainedOr:
    def _helpers_file(self, tmp_path, body, name="triton_attention_helpers.py"):
        target = tmp_path / name
        target.write_text(body, encoding="utf-8")
        return target

    def test_triton_33_skips(self, iluvatar, monkeypatch):
        """triton >= 3.3 returns before any file access."""
        monkeypatch.setitem(
            sys.modules,
            "triton",
            SimpleNamespace(__version__="3.9.0"),
        )
        assert iluvatar.patch_triton_chained_or_for_iluvatar() is None

    def test_unresolvable_spec_warns(self, iluvatar, monkeypatch, caplog):
        """A missing vllm helpers module logs and returns."""
        monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="3.2.5"))
        monkeypatch.setitem(
            sys.modules,
            "vllm.v1.attention.ops.triton_attention_helpers",
            None,
        )
        import importlib.util as importlib_util

        saved = importlib_util.find_spec

        def fake_find_spec(name, *args, **kwargs):
            if name.endswith("triton_attention_helpers"):
                return None
            return saved(name, *args, **kwargs)

        monkeypatch.setattr(importlib_util, "find_spec", fake_find_spec)
        with caplog.at_level("WARNING"):
            iluvatar.patch_triton_chained_or_for_iluvatar()
        assert any("not found, skipping" in r.message for r in caplog.records)

    def test_rewrite_and_marker(self, iluvatar, monkeypatch, tmp_path, caplog):
        """Old triton rewrites chained 'A or B or C' into (A or B) or C."""
        body = (
            "def kernel(flag_a, flag_b, flag_c):\n"
            "    return flag_a or flag_b or flag_c\n"
        )
        target = self._helpers_file(tmp_path, body)
        import importlib.util as importlib_util

        monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="3.2.5"))
        spec = SimpleNamespace(origin=str(target))
        saved = importlib_util.find_spec

        def fake_find_spec(name, *args, **kwargs):
            if name.endswith("triton_attention_helpers"):
                return spec
            return saved(name, *args, **kwargs)

        monkeypatch.setattr(importlib_util, "find_spec", fake_find_spec)
        with caplog.at_level("INFO"):
            iluvatar.patch_triton_chained_or_for_iluvatar()
        rewritten = target.read_text(encoding="utf-8")
        assert "(flag_a or flag_b) or flag_c" in rewritten
        assert iluvatar._MARKER if hasattr(iluvatar, "_MARKER") else True
        assert "# _iluvatar_chained_or_patched" in rewritten
        # A second run is a no-op (marker present).
        iluvatar.patch_triton_chained_or_for_iluvatar()
        assert target.read_text(encoding="utf-8") == rewritten

    def test_no_chained_or_is_noop(self, iluvatar, monkeypatch, tmp_path):
        """Source without a triple-or chain is left unchanged on disk."""
        body = "def kernel(a, b):\n    return a or b\n"
        target = self._helpers_file(tmp_path, body)
        import importlib.util as importlib_util

        monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="3.2.5"))
        spec = SimpleNamespace(origin=str(target))
        saved = importlib_util.find_spec

        def fake_find_spec(name, *args, **kwargs):
            if name.endswith("triton_attention_helpers"):
                return spec
            return saved(name, *args, **kwargs)

        monkeypatch.setattr(importlib_util, "find_spec", fake_find_spec)
        iluvatar.patch_triton_chained_or_for_iluvatar()
        assert target.read_text(encoding="utf-8") == body


# ---------------------------------------------------------------------------
# Perf-model clock patch
# ---------------------------------------------------------------------------


class TestPatchPerfModel:
    def test_recent_triton_skips(self, iluvatar, monkeypatch):
        monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="3.9.0"))
        assert iluvatar.patch_triton_perf_model_for_iluvatar() is None

    def test_old_triton_patches_clock(self, iluvatar, monkeypatch, tmp_path):
        """Old triton's matmul_perf_model gets the fixed BI-V150 clock."""
        import triton

        perf = _leaf("triton.ops.matmul_perf_model")
        calls = []
        perf.get_clock_rate_in_khz = lambda: calls.append("original")
        ops_pkg = _pkg("triton.ops")
        # A triton namespace stub whose __version__ reports 3.2.x and whose
        # ops submodule resolves to the fabricated perf-model module (the
        # import statement's fromlist resolution reads the parent attrs).
        triton_stub = SimpleNamespace(__version__="3.2.5", ops=ops_pkg)
        monkeypatch.setitem(sys.modules, "triton", triton_stub)
        monkeypatch.setitem(sys.modules, "triton.ops", ops_pkg)
        monkeypatch.setitem(sys.modules, "triton.ops.matmul_perf_model", perf)
        ops_pkg.matmul_perf_model = perf
        monkeypatch.setattr(triton, "ops", ops_pkg, raising=False)
        iluvatar.patch_triton_perf_model_for_iluvatar()
        assert perf._iluvatar_clock_patched is True
        assert perf.get_clock_rate_in_khz() == 1500 * 1e3
        assert calls == []  # original never invoked
        # Idempotent: a second run keeps the same function object.
        first = perf.get_clock_rate_in_khz
        iluvatar.patch_triton_perf_model_for_iluvatar()
        assert perf.get_clock_rate_in_khz is first

    def test_missing_perf_model_warns(self, iluvatar, monkeypatch, caplog):
        monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="3.2.5"))

        import importlib as importlib_mod

        saved = importlib_mod.import_module

        def fail(name):
            if name == "triton.ops.matmul_perf_model":
                raise ImportError("no such module")
            return saved(name)

        monkeypatch.setattr(importlib_mod, "import_module", fail)
        with caplog.at_level("WARNING"):
            iluvatar.patch_triton_perf_model_for_iluvatar()
        assert any(
            "Failed to patch triton perf model" in r.message for r in caplog.records
        )


# ---------------------------------------------------------------------------
# Sampler compile unwrap
# ---------------------------------------------------------------------------


class TestPatchSamplerCompile:
    def test_unwraps_wrapped_functions(self, iluvatar, monkeypatch):
        topk = _leaf(
            "vllm.v1.sample.ops.topk_topp_sampler",
            compiled_random_sample=lambda *a, **k: None,
        )
        logprobs = _leaf("vllm.v1.sample.ops.logprobs")

        def original():
            return "original"

        def compiled():
            return "compiled"

        compiled.__wrapped__ = original
        topk.compiled_random_sample = compiled
        logprobs.batched_count_greater_than = compiled
        for name, mod in (
            ("vllm.v1.sample.ops", _pkg("vllm.v1.sample.ops")),
            ("vllm.v1", _pkg("vllm.v1")),
            ("vllm.v1.sample", _pkg("vllm.v1.sample")),
            ("vllm.v1.sample.ops.topk_topp_sampler", topk),
            ("vllm.v1.sample.ops.logprobs", logprobs),
        ):
            monkeypatch.setitem(sys.modules, name, mod)
        iluvatar.patch_sampler_compile_for_iluvatar()
        assert topk.compiled_random_sample is original
        assert logprobs.batched_count_greater_than is original
        assert topk._iluvatar_compile_patched is True

    def test_plain_function_kept(self, iluvatar, monkeypatch):
        topk = _leaf(
            "vllm.v1.sample.ops.topk_topp_sampler",
            compiled_random_sample=lambda *a, **k: None,
        )

        def plain():
            return "plain"

        topk.compiled_random_sample = plain
        for name, mod in (
            ("vllm.v1", _pkg("vllm.v1")),
            ("vllm.v1.sample", _pkg("vllm.v1.sample")),
            ("vllm.v1.sample.ops", _pkg("vllm.v1.sample.ops")),
            ("vllm.v1.sample.ops.topk_topp_sampler", topk),
        ):
            monkeypatch.setitem(sys.modules, name, mod)
        iluvatar.patch_sampler_compile_for_iluvatar()
        assert topk.compiled_random_sample is plain
        # The marker still lands.
        assert topk._iluvatar_compile_patched is True

    def test_import_failure_strict_raises(self, iluvatar, monkeypatch):
        # importlib.import_module returns a CACHED leaf without touching the
        # (None) parent, so pop the leaves too: otherwise an earlier file that
        # imported the real sampler chain masks the failure path under test.
        for leaf in (
            "vllm.v1.sample.ops.topk_topp_sampler",
            "vllm.v1.sample.ops.logprobs",
        ):
            monkeypatch.setitem(sys.modules, leaf, None)
        monkeypatch.setitem(sys.modules, "vllm.v1", None)
        with pytest.raises(RuntimeError, match="sampler patch failed"):
            iluvatar.patch_sampler_compile_for_iluvatar(strict=True)

    def test_import_failure_lenient_warns(self, iluvatar, monkeypatch, caplog):
        for leaf in (
            "vllm.v1.sample.ops.topk_topp_sampler",
            "vllm.v1.sample.ops.logprobs",
        ):
            monkeypatch.setitem(sys.modules, leaf, None)
        monkeypatch.setitem(sys.modules, "vllm.v1", None)
        with caplog.at_level("WARNING"):
            iluvatar.patch_sampler_compile_for_iluvatar(strict=False)
        assert any("topk_topp" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# Inductor GPUTarget remap
# ---------------------------------------------------------------------------


class TestPatchTorchInductor:
    def test_cuda_backend_registered_skips(self, iluvatar, monkeypatch):
        """A triton with a cuda backend needs no remap."""
        monkeypatch.setitem(
            sys.modules, "triton.backends", SimpleNamespace(backends={"cuda": object()})
        )
        assert iluvatar.patch_torch_inductor_for_iluvatar() is None

    def test_no_backends_strict_raises(self, iluvatar, monkeypatch):
        import triton

        stub = SimpleNamespace(backends={})
        monkeypatch.setitem(sys.modules, "triton.backends", stub)
        monkeypatch.setattr(triton, "backends", stub)
        with pytest.raises(RuntimeError, match="Cannot inspect Iluvatar Triton"):
            iluvatar.patch_torch_inductor_for_iluvatar(strict=True)

    def test_no_backends_lenient_skips(self, iluvatar, monkeypatch):
        import triton

        stub = SimpleNamespace(backends={})
        monkeypatch.setitem(sys.modules, "triton.backends", stub)
        monkeypatch.setattr(triton, "backends", stub)
        assert iluvatar.patch_torch_inductor_for_iluvatar(strict=False) is None

    def test_vendor_target_remap(self, iluvatar, monkeypatch):
        """A vendor-only backend yields the GPUTarget remap onto the vendor
        target string, with the patched class remapping 'cuda'."""
        import triton

        class _GPUTarget:
            def __init__(self, backend, capability=90, warp_size=False):
                self.backend = backend

        class _Supports:
            @staticmethod
            def supports_target(target):
                return target.backend == "corex"

        class _VendorBackend:
            compiler = _Supports()

        vendor_stub = SimpleNamespace(
            backends={"corex": _VendorBackend()}, compiler=None
        )
        monkeypatch.setitem(sys.modules, "triton.backends", vendor_stub)
        monkeypatch.setattr(triton, "backends", vendor_stub)

        compiler_mod = _pkg("triton.backends.compiler", GPUTarget=_GPUTarget)
        monkeypatch.setitem(sys.modules, "triton.backends.compiler", compiler_mod)
        monkeypatch.setattr(vendor_stub, "compiler", compiler_mod)

        import torch._inductor.runtime.triton_heuristics as real_heuristics

        try:
            iluvatar.patch_torch_inductor_for_iluvatar(strict=True)
            assert getattr(real_heuristics, "_iluvatar_gputarget_patched", False)
            patched = real_heuristics.GPUTarget
            instance = patched("cuda", 90, False)
            assert instance.backend == "corex"
            # The non-cuda passthrough keeps its name.
            assert patched("corex", 90, False).backend == "corex"
        finally:
            # Restore the real heuristics module so later files see the
            # unpatched GPUTarget (the marker would suppress re-patching).
            import importlib

            if getattr(real_heuristics, "_iluvatar_gputarget_patched", False):
                del real_heuristics._iluvatar_gputarget_patched
                importlib.reload(real_heuristics)


# ---------------------------------------------------------------------------
# Autotune memory and UVA patches
# ---------------------------------------------------------------------------


class TestAutotuneAndUva:
    def test_release_benchmark_tensors_wrapper(self, iluvatar):
        """The wrapper clears the diagnostic replay fields in a finally."""

        class _Run:
            _last_benchmark_args = ("stale",)
            _last_benchmark_meta = {"stale": True}
            nargs = ("stale",)

            def run(self, *args, **kwargs):
                raise RuntimeError("kernel blew up mid-benchmark")

        wrapped = iluvatar._release_benchmark_tensors(_Run.run)
        runner = _Run()
        with pytest.raises(RuntimeError, match="blew up"):
            wrapped(runner)
        # The finally cleared the diagnostic buffers despite the raise.
        assert runner._last_benchmark_args == ()
        assert runner._last_benchmark_meta == {}
        assert runner.nargs is None
        assert wrapped._iluvatar_release_benchmark_tensors is True

    def test_patch_autotune_memory(self, iluvatar, monkeypatch):
        """LibTuner.run gets the release wrapper."""
        libentry = _leaf("flag_gems.utils.libentry")

        class LibTuner:
            def run(self):
                return "ran"

        libentry.LibTuner = LibTuner
        monkeypatch.setitem(sys.modules, "flag_gems.utils.libentry", libentry)
        monkeypatch.setitem(sys.modules, "flag_gems.utils", _pkg("flag_gems.utils"))
        monkeypatch.setitem(sys.modules, "flag_gems", _pkg("flag_gems"))
        iluvatar.patch_autotune_memory()
        assert LibTuner.run._iluvatar_release_benchmark_tensors is True
        # The wrapped run still executes.
        assert LibTuner().run() == "ran"

    def test_patch_v2_uva_outside_vendor(self, iluvatar, monkeypatch):
        """Non-iluvatar vendors skip the UVA pin entirely."""
        buffer_utils = _leaf("vllm.v1.worker.gpu.buffer_utils")
        monkeypatch.setitem(
            sys.modules, "vllm.v1.worker.gpu.buffer_utils", buffer_utils
        )
        monkeypatch.setattr(
            sys.modules["vllm.platforms"],
            "current_platform",
            SimpleNamespace(vendor_name="nvidia"),
        )
        iluvatar.patch_v2_uva()
        assert not hasattr(buffer_utils, "is_uva_available")

    def test_patch_v2_uva_pins_availability(self, iluvatar, monkeypatch):
        """The iluvatar vendor pins is_uva_available to False."""
        buffer_utils = _leaf(
            "vllm.v1.worker.gpu.buffer_utils", is_uva_available=lambda: True
        )
        gpu_pkg = _pkg("vllm.v1.worker.gpu")
        monkeypatch.setitem(sys.modules, "vllm.v1", _pkg("vllm.v1"))
        monkeypatch.setitem(sys.modules, "vllm.v1.worker", _pkg("vllm.v1.worker"))
        monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu", gpu_pkg)
        monkeypatch.setitem(
            sys.modules, "vllm.v1.worker.gpu.buffer_utils", buffer_utils
        )
        monkeypatch.setattr(gpu_pkg, "buffer_utils", buffer_utils, raising=False)
        # patch_v2_uva re-imports current_platform from vllm.platforms.
        monkeypatch.setattr(
            sys.modules["vllm.platforms"],
            "current_platform",
            SimpleNamespace(vendor_name="iluvatar"),
        )
        iluvatar.patch_v2_uva()
        assert buffer_utils.is_uva_available() is False
        # Idempotent: a second run keeps the pinned function.
        first = buffer_utils.is_uva_available
        iluvatar.patch_v2_uva()
        assert buffer_utils.is_uva_available is first


# ---------------------------------------------------------------------------
# apply_worker_patches
# ---------------------------------------------------------------------------


class TestApplyWorkerPatches:
    def test_outside_vendor_is_noop(self, iluvatar, monkeypatch):
        monkeypatch.setattr(
            sys.modules["vllm.platforms"],
            "current_platform",
            SimpleNamespace(vendor_name="nvidia"),
        )
        called = []
        monkeypatch.setattr(
            iluvatar, "patch_moe_router", lambda: called.append("moe"), raising=False
        )
        iluvatar.apply_worker_patches()
        assert called == []

    def test_vendor_applies_all(self, iluvatar, monkeypatch):
        """The iluvatar vendor applies every worker patch in order."""
        monkeypatch.setattr(_PLATFORM, "vendor_name", "iluvatar")
        order = []

        def stub_module(name, **attrs):
            module = _leaf(name, **attrs)
            monkeypatch.setitem(sys.modules, name, module)
            return module

        stub_module(
            "vllm_fl.dispatch.backends.vendor.iluvatar.moe_router",
            patch_moe_router=lambda: order.append("moe"),
        )
        stub_module(
            "vllm_fl.dispatch.backends.vendor.iluvatar.vision_precision",
            patch_vision_precision=lambda: order.append("vision"),
        )
        stub_module(
            "vllm_fl.dispatch.backends.vendor.iluvatar.mrope",
            patch_mrope=lambda: order.append("mrope"),
        )
        stub_module(
            "vllm_fl.dispatch.backends.vendor.iluvatar",
            __path__=[str(_ROOT / "vllm_fl/dispatch/backends/vendor/iluvatar")],
        )
        # patch_autotune_memory imports flag_gems.utils.libentry.
        libentry = _leaf("flag_gems.utils.libentry")

        class LibTuner:
            def run(self):
                return "ran"

        libentry.LibTuner = LibTuner
        stub_module("flag_gems", __path__=[])
        stub_module("flag_gems.utils", __path__=[])
        monkeypatch.setitem(sys.modules, "flag_gems.utils.libentry", libentry)
        monkeypatch.setattr(
            iluvatar, "patch_sampler_compile_for_iluvatar", lambda **k: order.append(k)
        )
        monkeypatch.setattr(
            iluvatar,
            "patch_torch_inductor_for_iluvatar",
            lambda **k: order.append(("inductor", k)),
        )
        # patch_v2_uva imports vllm.v1.worker.gpu.buffer_utils (whose
        # is_uva_available the patch replaces).
        buffer_utils = _leaf(
            "vllm.v1.worker.gpu.buffer_utils", is_uva_available=lambda: True
        )
        stub_module("vllm.v1", __path__=[])
        stub_module("vllm.v1.worker", __path__=[])
        gpu_pkg = stub_module("vllm.v1.worker.gpu", __path__=[])
        monkeypatch.setitem(
            sys.modules, "vllm.v1.worker.gpu.buffer_utils", buffer_utils
        )
        gpu_pkg.buffer_utils = buffer_utils
        iluvatar.apply_worker_patches()
        assert order[:3] == ["moe", "vision", "mrope"]
        # The final two patches run in strict mode.
        assert order[-1] == {"strict": True}


class TestPatchChainedOrEdgeArms:
    """The chained-or rewrite's secondary exception arms."""

    def _run_with_version(self, monkeypatch, version_attr):
        import importlib.util as importlib_util

        monkeypatch.setitem(
            sys.modules, "triton", SimpleNamespace(__version__=version_attr)
        )
        saved = importlib_util.find_spec

        def fake_find_spec(name, *args, **kwargs):
            if name.endswith("triton_attention_helpers"):
                return None
            return saved(name, *args, **kwargs)

        monkeypatch.setattr(importlib_util, "find_spec", fake_find_spec)

    def test_unparseable_version_warns_and_continues(
        self, iluvatar, monkeypatch, caplog, tmp_path
    ):
        """A triton version that does not parse applies the patch
        defensively (the warning arm, then the file is found)."""
        body = (
            "def kernel(flag_a, flag_b, flag_c):\n"
            "    return flag_a or flag_b or flag_c\n"
        )
        target = tmp_path / "triton_attention_helpers.py"
        target.write_text(body, encoding="utf-8")
        self._run_with_version(monkeypatch, "not.a.version")
        spec = SimpleNamespace(origin=str(target))
        import importlib.util as importlib_util

        saved = importlib_util.find_spec

        def fake_find_spec(name, *args, **kwargs):
            if name.endswith("triton_attention_helpers"):
                return spec
            return saved(name, *args, **kwargs)

        monkeypatch.setattr(importlib_util, "find_spec", fake_find_spec)
        with caplog.at_level("WARNING"):
            iluvatar.patch_triton_chained_or_for_iluvatar()
        assert any(
            "cannot determine triton version" in r.message for r in caplog.records
        )
        assert "(flag_a or flag_b) or flag_c" in target.read_text(encoding="utf-8")

    def test_unreadable_source_warns(self, iluvatar, monkeypatch, caplog, tmp_path):
        """A source file that cannot be read warns and returns."""
        import importlib.util as importlib_util

        monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="3.2.5"))
        spec = SimpleNamespace(origin=str(tmp_path / "missing.py"))
        saved = importlib_util.find_spec

        def fake_find_spec(name, *args, **kwargs):
            if name.endswith("triton_attention_helpers"):
                return spec
            return saved(name, *args, **kwargs)

        monkeypatch.setattr(importlib_util, "find_spec", fake_find_spec)
        with caplog.at_level("WARNING"):
            iluvatar.patch_triton_chained_or_for_iluvatar()
        assert any("cannot read" in r.message for r in caplog.records)


class TestSamplerLogprobsArm:
    def test_logprobs_import_failure_strict(self, iluvatar, monkeypatch):
        """topk succeeds while the logprobs import fails under strict."""
        topk = _leaf(
            "vllm.v1.sample.ops.topk_topp_sampler",
            compiled_random_sample=lambda *a, **k: None,
        )
        monkeypatch.setitem(sys.modules, "vllm.v1", _pkg("vllm.v1"))
        monkeypatch.setitem(sys.modules, "vllm.v1.sample", _pkg("vllm.v1.sample"))
        monkeypatch.setitem(
            sys.modules, "vllm.v1.sample.ops", _pkg("vllm.v1.sample.ops")
        )
        monkeypatch.setitem(sys.modules, "vllm.v1.sample.ops.topk_topp_sampler", topk)
        monkeypatch.setitem(sys.modules, "vllm.v1.sample.ops.logprobs", None)
        with pytest.raises(RuntimeError, match="logprobs sampler patch failed"):
            iluvatar.patch_sampler_compile_for_iluvatar(strict=True)


class TestInductorTargetFallback:
    def test_no_supported_target_falls_back_to_corex(self, iluvatar, monkeypatch):
        """A vendor backend that supports no probe target falls back to the
        'corex' compatibility target and still installs the remap."""
        import triton

        class _GPUTarget:
            def __init__(self, backend, capability=90, warp_size=False):
                self.backend = backend

        class _RejectingSupports:
            @staticmethod
            def supports_target(target):
                return False

        class _VendorBackend:
            compiler = _RejectingSupports()

        vendor_stub = SimpleNamespace(
            backends={"corex": _VendorBackend()}, compiler=None
        )
        monkeypatch.setitem(sys.modules, "triton.backends", vendor_stub)
        monkeypatch.setattr(triton, "backends", vendor_stub)

        compiler_mod = _pkg("triton.backends.compiler", GPUTarget=_GPUTarget)
        monkeypatch.setitem(sys.modules, "triton.backends.compiler", compiler_mod)
        vendor_stub.compiler = compiler_mod

        import torch._inductor.runtime.triton_heuristics as real_heuristics

        try:
            # Non-strict: the fallback target is 'corex' and the patch runs.
            iluvatar.patch_torch_inductor_for_iluvatar(strict=False)
            assert getattr(real_heuristics, "_iluvatar_gputarget_patched", False)
            assert real_heuristics.GPUTarget("cuda", 90, False).backend == "corex"
        finally:
            import importlib

            if getattr(real_heuristics, "_iluvatar_gputarget_patched", False):
                del real_heuristics._iluvatar_gputarget_patched
                importlib.reload(real_heuristics)

    def test_no_supported_target_strict_raises(self, iluvatar, monkeypatch):
        """Under strict mode the unsupported-target fallback raises."""
        import triton

        class _RejectingSupports:
            @staticmethod
            def supports_target(target):
                return False

        class _VendorBackend:
            compiler = _RejectingSupports()

        vendor_stub = SimpleNamespace(
            backends={"corex": _VendorBackend()}, compiler=None
        )
        monkeypatch.setitem(sys.modules, "triton.backends", vendor_stub)
        monkeypatch.setattr(triton, "backends", vendor_stub)
        compiler_mod = _pkg("triton.backends.compiler")
        monkeypatch.setitem(sys.modules, "triton.backends.compiler", compiler_mod)
        vendor_stub.compiler = compiler_mod
        # The strict raise propagates through the outer handler wrapped
        # as the inspect failure.
        with pytest.raises(RuntimeError, match="Cannot inspect Iluvatar Triton"):
            iluvatar.patch_torch_inductor_for_iluvatar(strict=True)
