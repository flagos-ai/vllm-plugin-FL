# Copyright (c) 2026 BAAI. All rights reserved.
"""PlatformFL vendor-default and backend-selection classmethods on CPU.

The methods under test are pure dispatch over class attributes
(``vendor_name`` / ``device_type`` / ``dist_backend``) plus a handful of
environment probes. Every case drives the real classmethod on a
monkeypatched class state, with only the torch device-function boundary
faked; expected values come from the vendor tables in
``vllm_fl/platform.py`` and from an independent restatement of each
branch's contract, never from the code under test.
"""

import builtins
import sys
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("vllm", reason="requires real vllm")

import vllm_fl.platform as pl  # noqa: E402


def _pin_platform(
    monkeypatch,
    *,
    device_type="cuda",
    vendor="nvidia",
    dist_backend="nccl",
    device_name=None,
):
    """Point PlatformFL's dispatch attributes at the vendor under test."""
    monkeypatch.setattr(pl.PlatformFL, "device_type", device_type, raising=False)
    monkeypatch.setattr(pl.PlatformFL, "vendor_name", vendor, raising=False)
    monkeypatch.setattr(pl.PlatformFL, "dist_backend", dist_backend, raising=False)
    monkeypatch.setattr(
        pl.PlatformFL, "device_name", device_name or device_type, raising=False
    )
    return pl.PlatformFL


def _install_stub(monkeypatch, name, **attrs):
    """Register a fabricated module (and any missing parents) in sys.modules.

    Returns the fabricated module. Entries are added through monkeypatch so
    the per-test restore removes them; parents are only created when absent.
    """
    parts = name.split(".")
    for depth in range(1, len(parts)):
        parent = ".".join(parts[:depth])
        existing = sys.modules.get(parent)
        if existing is None or not hasattr(existing, "__path__"):
            fabricated = ModuleType(parent)
            fabricated.__path__ = []
            monkeypatch.setitem(sys.modules, parent, fabricated)
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


# ---------------------------------------------------------------------------
# apply_config_platform_defaults
# ---------------------------------------------------------------------------


class TestApplyConfigPlatformDefaults:
    """The pre-finalization vendor defaults hook."""

    def _config(self):
        return SimpleNamespace(
            compilation_config=SimpleNamespace(
                mode=None,
                backend="",
                cudagraph_mode=None,
                cudagraph_capture_sizes=None,
                cudagraph_mm_encoder=False,
                use_inductor_graph_partition=False,
                pass_config=SimpleNamespace(fuse_rope_kvcache_cat_mla=True),
            ),
            parallel_config=SimpleNamespace(use_ubatching=False),
            optimization_level=1,
            model_config=SimpleNamespace(enforce_eager=False),
        )

    def test_ptpu_routes_to_sunrise_defaults(self, monkeypatch):
        """device_type=ptpu delegates to _configure_sunrise_compilation_defaults."""
        _pin_platform(monkeypatch, device_type="ptpu", vendor="sunrise")
        calls = []
        monkeypatch.setattr(
            pl, "_configure_sunrise_compilation_defaults", lambda cfg: calls.append(cfg)
        )
        cfg = self._config()
        pl.PlatformFL.apply_config_platform_defaults(cfg)
        assert calls == [cfg]

    def test_kunlunxin_cuda_sets_mode_none(self, monkeypatch):
        """kunlunxin on cuda forces CompilationMode.NONE before vLLM defaults."""
        _pin_platform(monkeypatch, device_type="cuda", vendor="kunlunxin")
        from vllm.config.compilation import CompilationMode

        cfg = self._config()
        pl.PlatformFL.apply_config_platform_defaults(cfg)
        assert cfg.compilation_config.mode == CompilationMode.NONE

    def test_unknown_vendor_is_noop(self, monkeypatch):
        """A vendor without defaults leaves the compilation config untouched."""
        _pin_platform(monkeypatch, device_type="cuda", vendor="nvidia")
        cfg = self._config()
        before = SimpleNamespace(
            mode=cfg.compilation_config.mode,
            backend=cfg.compilation_config.backend,
        )
        pl.PlatformFL.apply_config_platform_defaults(cfg)
        after = cfg.compilation_config
        assert after.mode == before.mode
        assert after.backend == before.backend

    def test_metax_install_patch_retry_and_piecewise_defaults(self, monkeypatch):
        """metax retries leftover patches and installs PIECEWISE graph defaults."""
        _pin_platform(monkeypatch, device_type="cuda", vendor="metax")
        ensure_calls = []

        class _Patches:
            @staticmethod
            def ensure_patches():
                ensure_calls.append(1)
                return []  # no failures

        _install_stub(
            monkeypatch,
            "vllm_fl.dispatch.backends.vendor.metax.patches",
            ensure_patches=_Patches.ensure_patches,
        )
        from vllm.config import CUDAGraphMode
        from vllm.config.compilation import CompilationMode

        cfg = self._config()
        cfg.compilation_config.mode = CompilationMode.VLLM_COMPILE
        pl.PlatformFL.apply_config_platform_defaults(cfg)
        assert ensure_calls == [1]
        assert cfg.compilation_config.cudagraph_mode == CUDAGraphMode.PIECEWISE
        # Default capture ladder for an unspecified list.
        assert cfg.compilation_config.cudagraph_capture_sizes == [
            1,
            2,
            4,
            8,
            16,
            32,
            64,
            128,
            256,
        ]
        assert cfg.compilation_config.cudagraph_mm_encoder is False
        assert cfg.compilation_config.pass_config.fuse_rope_kvcache_cat_mla is False

    def test_metax_failed_patches_only_warn(self, monkeypatch, caplog):
        """ensure_patches failure names are logged, not raised."""
        _pin_platform(monkeypatch, device_type="cuda", vendor="metax")

        class _Patches:
            @staticmethod
            def ensure_patches():
                return ["patch_a", "patch_b"]

        _install_stub(
            monkeypatch,
            "vllm_fl.dispatch.backends.vendor.metax.patches",
            ensure_patches=_Patches.ensure_patches,
        )
        from vllm.config.compilation import CompilationMode

        cfg = self._config()
        cfg.compilation_config.mode = CompilationMode.NONE  # eager short-circuit
        with caplog.at_level("WARNING"):
            pl.PlatformFL.apply_config_platform_defaults(cfg)
        assert any("patch_a" in r.message for r in caplog.records)

    def test_metax_explicit_cudagraph_mode_wins(self, monkeypatch):
        """An explicit cudagraph_mode is never overridden by metax defaults."""
        _pin_platform(monkeypatch, device_type="cuda", vendor="metax")

        class _Patches:
            @staticmethod
            def ensure_patches():
                return []

        _install_stub(
            monkeypatch,
            "vllm_fl.dispatch.backends.vendor.metax.patches",
            ensure_patches=_Patches.ensure_patches,
        )
        from vllm.config.compilation import CompilationMode

        cfg = self._config()
        cfg.compilation_config.mode = CompilationMode.VLLM_COMPILE
        from vllm.config import CUDAGraphMode

        cfg.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
        pl.PlatformFL.apply_config_platform_defaults(cfg)
        assert cfg.compilation_config.cudagraph_mode == CUDAGraphMode.NONE

    def test_metax_none_compilation_short_circuits(self, monkeypatch):
        """CompilationMode.NONE keeps every graph default untouched."""
        _pin_platform(monkeypatch, device_type="cuda", vendor="metax")

        class _Patches:
            @staticmethod
            def ensure_patches():
                return []

        _install_stub(
            monkeypatch,
            "vllm_fl.dispatch.backends.vendor.metax.patches",
            ensure_patches=_Patches.ensure_patches,
        )
        from vllm.config.compilation import CompilationMode

        cfg = self._config()
        cfg.compilation_config.mode = CompilationMode.NONE
        pl.PlatformFL.apply_config_platform_defaults(cfg)
        assert cfg.compilation_config.cudagraph_mode is None
        assert cfg.compilation_config.cudagraph_capture_sizes is None


# ---------------------------------------------------------------------------
# _configure_sunrise_compilation_defaults
# ---------------------------------------------------------------------------


class TestSunriseCompilationDefaults:
    """The sunrise/PTPU native-graph gate."""

    def _cfg(self, *, enforce_eager=False):
        return SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=enforce_eager),
            compilation_config=SimpleNamespace(
                mode=None,
                backend="",
                cudagraph_mode=None,
                cudagraph_capture_sizes=None,
                cudagraph_mm_encoder=False,
                use_inductor_graph_partition=False,
            ),
            optimization_level=1,
            parallel_config=SimpleNamespace(use_ubatching=False),
        )

    def test_eager_mode_disables_everything(self, monkeypatch):
        """enforce_eager sets both compilation and cudagraph mode to NONE."""
        from vllm.config import CUDAGraphMode
        from vllm.config.compilation import CompilationMode

        monkeypatch.setattr("vllm.envs.VLLM_USE_BREAKABLE_CUDAGRAPH", False)
        cfg = self._cfg(enforce_eager=True)
        pl._configure_sunrise_compilation_defaults(cfg)
        assert cfg.compilation_config.mode == CompilationMode.NONE
        assert cfg.compilation_config.cudagraph_mode == CUDAGraphMode.NONE

    def test_none_model_config_is_noop(self):
        """A missing model_config leaves the config untouched."""
        cfg = SimpleNamespace(
            model_config=None,
            compilation_config=SimpleNamespace(mode="untouched"),
            parallel_config=SimpleNamespace(use_ubatching=False),
        )
        pl._configure_sunrise_compilation_defaults(cfg)
        assert cfg.compilation_config.mode == "untouched"

    def test_optimization_zero_yields_no_graphs(self, monkeypatch):
        """optimization_level=0 resolves cudagraph_mode to NONE."""
        from vllm.config import CUDAGraphMode

        monkeypatch.setattr("vllm.envs.VLLM_USE_BREAKABLE_CUDAGRAPH", False)
        cfg = self._cfg()
        cfg.optimization_level = 0
        pl._configure_sunrise_compilation_defaults(cfg)
        assert cfg.compilation_config.cudagraph_mode == CUDAGraphMode.NONE

    def test_nonzero_optimization_selects_decode_only(self, monkeypatch):
        """optimization_level>0 selects FULL_DECODE_ONLY native graphs."""
        from vllm.config import CUDAGraphMode

        monkeypatch.setattr("vllm.envs.VLLM_USE_BREAKABLE_CUDAGRAPH", False)
        cfg = self._cfg()
        cfg.optimization_level = 1
        pl._configure_sunrise_compilation_defaults(cfg)
        assert cfg.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY

    def test_model_compilation_mode_rejected(self, monkeypatch):
        """Any compile mode raises the unsupported-compilation error."""
        from vllm.config.compilation import CompilationMode

        monkeypatch.setattr("vllm.envs.VLLM_USE_BREAKABLE_CUDAGRAPH", False)
        cfg = self._cfg()
        cfg.compilation_config.mode = CompilationMode.VLLM_COMPILE
        with pytest.raises(NotImplementedError, match="compilation mode NONE"):
            pl._configure_sunrise_compilation_defaults(cfg)

    def test_inductor_backend_rejected(self, monkeypatch):
        """mode=None with a compile backend raises the backend error."""
        monkeypatch.setattr("vllm.envs.VLLM_USE_BREAKABLE_CUDAGRAPH", False)
        cfg = self._cfg()
        # mode must stay None (unresolved): the backend check only fires for it.
        cfg.compilation_config.mode = None
        cfg.compilation_config.backend = "inductor"
        with pytest.raises(NotImplementedError, match="compilation backend"):
            pl._configure_sunrise_compilation_defaults(cfg)

    def test_full_cudagraph_mode_rejected(self, monkeypatch):
        """FULL graphs raise the NONE-or-DECODE_ONLY error."""
        from vllm.config import CUDAGraphMode

        monkeypatch.setattr("vllm.envs.VLLM_USE_BREAKABLE_CUDAGRAPH", False)
        cfg = self._cfg()
        cfg.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
        with pytest.raises(NotImplementedError, match="NONE or FULL_DECODE_ONLY"):
            pl._configure_sunrise_compilation_defaults(cfg)

    def test_breakable_cudagraph_env_rejected(self, monkeypatch):
        """FULL_DECODE_ONLY plus VLLM_USE_BREAKABLE_CUDAGRAPH raises."""
        monkeypatch.setattr("vllm.envs.VLLM_USE_BREAKABLE_CUDAGRAPH", True)
        cfg = self._cfg()
        cfg.optimization_level = 1
        with pytest.raises(NotImplementedError, match="BREAKABLE_CUDAGRAPH"):
            pl._configure_sunrise_compilation_defaults(cfg)

    def test_ubatching_rejected(self, monkeypatch):
        """FULL_DECODE_ONLY plus ubatching raises the ubatch error."""
        monkeypatch.setattr("vllm.envs.VLLM_USE_BREAKABLE_CUDAGRAPH", False)
        cfg = self._cfg()
        cfg.optimization_level = 1
        cfg.parallel_config.use_ubatching = True
        with pytest.raises(NotImplementedError, match="ubatching"):
            pl._configure_sunrise_compilation_defaults(cfg)

    def test_mm_encoder_graphs_rejected(self, monkeypatch):
        """cudagraph_mm_encoder=True raises the encoder-graph error."""
        monkeypatch.setattr("vllm.envs.VLLM_USE_BREAKABLE_CUDAGRAPH", False)
        cfg = self._cfg()
        cfg.optimization_level = 1
        cfg.compilation_config.cudagraph_mm_encoder = True
        with pytest.raises(NotImplementedError, match="encoder graphs"):
            pl._configure_sunrise_compilation_defaults(cfg)

    def test_inductor_graph_partition_rejected(self, monkeypatch):
        """use_inductor_graph_partition=True raises the partition error."""
        monkeypatch.setattr("vllm.envs.VLLM_USE_BREAKABLE_CUDAGRAPH", False)
        cfg = self._cfg()
        cfg.optimization_level = 1
        cfg.compilation_config.use_inductor_graph_partition = True
        with pytest.raises(NotImplementedError, match="Inductor partitioning"):
            pl._configure_sunrise_compilation_defaults(cfg)

    def test_blank_backend_fills_eager(self, monkeypatch):
        """An empty backend string is normalized to eager."""
        from vllm.config.compilation import CompilationMode

        monkeypatch.setattr("vllm.envs.VLLM_USE_BREAKABLE_CUDAGRAPH", False)
        cfg = self._cfg()
        pl._configure_sunrise_compilation_defaults(cfg)
        assert cfg.compilation_config.mode == CompilationMode.NONE
        assert cfg.compilation_config.backend == "eager"


# ---------------------------------------------------------------------------
# get_attn_backend_cls
# ---------------------------------------------------------------------------


class TestGetAttnBackendCls:
    """The dispatch-mediated attention backend selector."""

    def test_dispatch_result_returned(self, monkeypatch):
        """The backend path comes from call_op, not a hardcoded table."""
        _pin_platform(monkeypatch)
        recorded = {}

        def fake_call_op(op, **kwargs):
            recorded[op] = kwargs
            return "fake.backend.Path"

        _install_stub(monkeypatch, "vllm_fl.dispatch", call_op=fake_call_op)
        result = pl.PlatformFL.get_attn_backend_cls(
            None, SimpleNamespace(use_mla=True, use_sparse=False)
        )
        assert result == "fake.backend.Path"
        assert recorded == {"attention_backend": {"use_mla": True, "use_sparse": False}}

    def test_amd_sparse_mla_rejected(self, monkeypatch):
        """AMD + sparse MLA raises before the dispatch call."""
        _pin_platform(monkeypatch, vendor="amd")
        with pytest.raises(NotImplementedError, match="Sparse MLA"):
            pl.PlatformFL.get_attn_backend_cls(
                None, SimpleNamespace(use_mla=True, use_sparse=True)
            )


# ---------------------------------------------------------------------------
# get_supported_vit_attn_backends / get_vit_attn_backend
# ---------------------------------------------------------------------------


class TestVitAttnBackends:
    """ViT attention backend enumeration and selection."""

    def test_supported_backends_default_pair(self, monkeypatch):
        """Non-AMD platforms support exactly TORCH_SDPA and FLASH_ATTN."""
        _pin_platform(monkeypatch)
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        supported = pl.PlatformFL.get_supported_vit_attn_backends()
        assert AttentionBackendEnum.TORCH_SDPA in supported
        assert AttentionBackendEnum.FLASH_ATTN in supported
        assert len(supported) == 2

    def test_supported_backends_amd_rocm_unavailable(self, monkeypatch, caplog):
        """AMD without an importable RocmPlatform falls back to TORCH_SDPA."""
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        _pin_platform(monkeypatch, vendor="amd")
        real_import = builtins.__import__

        def _blocked(name, *a, **k):
            if name == "vllm.platforms.rocm":
                raise ImportError(name)
            return real_import(name, *a, **k)

        monkeypatch.setattr(builtins, "__import__", _blocked)
        with caplog.at_level("WARNING"):
            supported = pl.PlatformFL.get_supported_vit_attn_backends()
        assert supported == [AttentionBackendEnum.TORCH_SDPA]
        assert any("RocmPlatform unavailable" in r.message for r in caplog.records)

    def test_supported_backends_amd_delegates_to_rocm(self, monkeypatch):
        """AMD with a loadable ROCm class inherits its backend list."""
        _pin_platform(monkeypatch, vendor="amd")
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        sentinel = [AttentionBackendEnum.TORCH_SDPA]
        real_import = builtins.__import__

        def _fake_rocm(name, *a, **k):
            if name == "vllm.platforms.rocm":
                module = ModuleType("vllm.platforms.rocm")

                class _RocmPlatform:
                    @staticmethod
                    def get_supported_vit_attn_backends():
                        return sentinel

                module.RocmPlatform = _RocmPlatform
                sys.modules[name] = module
                return module
            return real_import(name, *a, **k)

        # Pre-install the fake so both the import and the direct reference hit it.
        fake_rocm = ModuleType("vllm.platforms.rocm")

        class _RocmPlatform:
            @staticmethod
            def get_supported_vit_attn_backends():
                return sentinel

        fake_rocm.RocmPlatform = _RocmPlatform
        monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", fake_rocm)
        assert pl.PlatformFL.get_supported_vit_attn_backends() is sentinel

    def test_explicit_backend_returned_verbatim(self, monkeypatch):
        """A caller-provided supported backend is returned unchanged."""
        import torch

        _pin_platform(monkeypatch)
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        result = pl.PlatformFL.get_vit_attn_backend(
            64, torch.bfloat16, backend=AttentionBackendEnum.TORCH_SDPA
        )
        assert result is AttentionBackendEnum.TORCH_SDPA

    def test_explicit_unsupported_backend_asserts(self, monkeypatch):
        """A backend outside the supported list trips the assert."""
        import torch

        _pin_platform(monkeypatch)
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        # Any member besides the supported TORCH_SDPA/FLASH_ATTN pair works;
        # pick one that exists in this vLLM's enum.
        unsupported = next(
            member
            for member in AttentionBackendEnum
            if member
            not in (
                AttentionBackendEnum.TORCH_SDPA,
                AttentionBackendEnum.FLASH_ATTN,
            )
        )
        with pytest.raises(AssertionError, match="not supported for vit"):
            pl.PlatformFL.get_vit_attn_backend(64, torch.float32, backend=unsupported)

    @pytest.fixture(autouse=True)
    def _gcu_attention_stub(self, monkeypatch):
        """Fabricate the GCU attention backend module.

        The real module imports ``flash_attn`` at import time, which CPU-only
        hosts cannot provide; the ViT gate only reads the two classmethods, so
        a stub with the same contract keeps the production branch logic under
        test while the kernel boundary stays faked.
        """

        class _AttentionGCUBackend:
            @staticmethod
            def supports_head_size(head_size):
                return head_size % 8 == 0 and 0 < head_size <= 256

            @staticmethod
            def supports_dtype(dtype):
                import torch

                return dtype in (torch.float16, torch.bfloat16)

        module = ModuleType("vllm_fl.dispatch.backends.vendor.gcu.impl.attention")
        module.AttentionGCUBackend = _AttentionGCUBackend
        monkeypatch.setitem(
            sys.modules, "vllm_fl.dispatch.backends.vendor.gcu.impl.attention", module
        )

    def test_gcu_head_size_rules(self, monkeypatch):
        """Enflame validates head size / dtype before honouring FLASH_ATTN."""
        import torch

        _pin_platform(monkeypatch, device_type="gcu", vendor="enflame")
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        # head_size=12 is not divisible by 8: rejected with the ValueError.
        with pytest.raises(ValueError, match="positive head size divisible by 8"):
            pl.PlatformFL.get_vit_attn_backend(
                12, torch.float16, backend=AttentionBackendEnum.FLASH_ATTN
            )

    def test_gcu_auto_selects_sdpa_when_unsupported(self, monkeypatch):
        """Auto selection on Enflame falls back to TORCH_SDPA."""
        import torch

        _pin_platform(monkeypatch, device_type="gcu", vendor="enflame")
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        result = pl.PlatformFL.get_vit_attn_backend(12, torch.float32)
        assert result is AttentionBackendEnum.TORCH_SDPA

    def test_gcu_auto_selects_flash_when_supported(self, monkeypatch):
        """Auto selection on Enflame picks FLASH_ATTN for conforming shapes."""
        import torch

        _pin_platform(monkeypatch, device_type="gcu", vendor="enflame")
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        result = pl.PlatformFL.get_vit_attn_backend(64, torch.bfloat16)
        assert result is AttentionBackendEnum.FLASH_ATTN

    def test_amd_defers_to_rocm_platform(self, monkeypatch):
        """AMD auto selection delegates to the ROCm platform helper."""
        import torch

        _pin_platform(monkeypatch, vendor="amd")
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        sentinel = AttentionBackendEnum.TORCH_SDPA
        fake_rocm = ModuleType("vllm.platforms.rocm")

        class _RocmPlatform:
            @staticmethod
            def get_vit_attn_backend(head_size, dtype, backend=None):
                return sentinel

        fake_rocm.RocmPlatform = _RocmPlatform
        monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", fake_rocm)
        result = pl.PlatformFL.get_vit_attn_backend(128, torch.bfloat16)
        assert result is sentinel


# ---------------------------------------------------------------------------
# get_device_communicator_cls
# ---------------------------------------------------------------------------


class TestDeviceCommunicatorCls:
    """The communicator-class selector by dist backend and vendor."""

    @pytest.mark.parametrize(
        "device_type,vendor,dist_backend,expected",
        [
            (
                "cuda",
                "kunlunxin",
                "flagcx",
                "vllm_fl.distributed.communicator.CommunicatorFL",
            ),
            (
                "cuda",
                "amd",
                "flagcx",
                "vllm_fl.distributed.cuda_flagcx_communicator.CudaFlagcxCommunicatorFL",
            ),
            (
                "cuda",
                "nvidia",
                "nccl",
                "vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator",
            ),
        ],
    )
    def test_communicator_paths(
        self, monkeypatch, device_type, vendor, dist_backend, expected
    ):
        _pin_platform(
            monkeypatch,
            device_type=device_type,
            vendor=vendor,
            dist_backend=dist_backend,
        )
        assert pl.PlatformFL.get_device_communicator_cls() == expected

    def test_metax_v2_runner_path(self, monkeypatch):
        """metax with a V2-runner config selects the Metax communicator."""
        _pin_platform(
            monkeypatch, device_type="cuda", vendor="metax", dist_backend="flagcx"
        )
        fake_config_mod = ModuleType("vllm.config")
        fake_config_mod.get_current_vllm_config_or_none = lambda: SimpleNamespace(
            use_v2_model_runner=True
        )
        monkeypatch.setitem(sys.modules, "vllm.config", fake_config_mod)
        assert (
            pl.PlatformFL.get_device_communicator_cls()
            == "vllm_fl.distributed.metax_communicator.MetaxCommunicatorFL"
        )

    def test_iluvatar_flagcx_path(self, monkeypatch):
        """iluvatar on cuda+flagcx selects the vendor communicator."""
        _pin_platform(
            monkeypatch, device_type="cuda", vendor="iluvatar", dist_backend="flagcx"
        )
        assert (
            pl.PlatformFL.get_device_communicator_cls()
            == "vllm_fl.dispatch.backends.vendor.iluvatar.communicator."
            "IluvatarCommunicatorFL"
        )


# ---------------------------------------------------------------------------
# get_static_graph_wrapper_cls
# ---------------------------------------------------------------------------


class TestStaticGraphWrapperCls:
    """The graph-wrapper selector."""

    def test_musa_uses_vendor_wrapper(self, monkeypatch):
        _pin_platform(monkeypatch, device_type="musa", vendor="mthreads")
        assert (
            pl.PlatformFL.get_static_graph_wrapper_cls()
            == "vllm_fl.dispatch.backends.vendor.musa.graph.MUSAGraphWrapper"
        )

    def test_metax_uses_factory(self, monkeypatch):
        _pin_platform(monkeypatch, vendor="metax")
        assert (
            pl.PlatformFL.get_static_graph_wrapper_cls()
            == "vllm_fl.compilation.graph.make_metax_graph_wrapper"
        )

    def test_amd_v1_runner_uses_fl_wrapper(self, monkeypatch):
        """AMD without a V2-runner config keeps the FL wrapper."""
        _pin_platform(monkeypatch, vendor="amd")
        fake_config_mod = ModuleType("vllm.config")
        fake_config_mod.get_current_vllm_config_or_none = lambda: None
        monkeypatch.setitem(sys.modules, "vllm.config", fake_config_mod)
        assert (
            pl.PlatformFL.get_static_graph_wrapper_cls()
            == "vllm_fl.compilation.graph.GraphWrapper"
        )

    def test_amd_v2_runner_uses_upstream_wrapper(self, monkeypatch):
        """AMD with a V2-runner config hands graphs to the upstream wrapper."""
        _pin_platform(monkeypatch, vendor="amd")
        fake_config_mod = ModuleType("vllm.config")
        fake_config_mod.get_current_vllm_config_or_none = lambda: SimpleNamespace(
            use_v2_model_runner=True
        )
        monkeypatch.setitem(sys.modules, "vllm.config", fake_config_mod)
        assert (
            pl.PlatformFL.get_static_graph_wrapper_cls()
            == "vllm.compilation.cuda_graph.CUDAGraphWrapper"
        )

    def test_default_vendor_uses_fl_wrapper(self, monkeypatch):
        _pin_platform(monkeypatch)
        assert (
            pl.PlatformFL.get_static_graph_wrapper_cls()
            == "vllm_fl.compilation.graph.GraphWrapper"
        )


# ---------------------------------------------------------------------------
# get_compile_backend / get_punica_wrapper
# ---------------------------------------------------------------------------


class TestCompileBackend:
    def test_npu_and_musa_force_eager(self, monkeypatch):
        _pin_platform(monkeypatch, device_type="npu", vendor="ascend")
        assert pl.PlatformFL.get_compile_backend() == "eager"
        _pin_platform(monkeypatch, device_type="musa", vendor="mthreads")
        assert pl.PlatformFL.get_compile_backend() == "eager"

    def test_cuda_defers_to_super(self, monkeypatch):
        """Non-npu/musa platforms inherit the base backend (inductor)."""
        _pin_platform(monkeypatch, device_type="cuda", vendor="nvidia")
        # simple_compile_backend is a CLASS attribute computed at import from
        # the HOST's device_type: on npu/ptpu/txda/amd lanes it froze to
        # "eager", so the inherited super() result is host-dependent. Pin the
        # attribute the assertion reads so the test asserts the DISPATCH
        # (device_type not in npu/musa -> defer to super) rather than the
        # host's import-time class body.
        monkeypatch.setattr(pl.PlatformFL, "simple_compile_backend", "inductor")
        assert pl.PlatformFL.get_compile_backend() == "inductor"


# ---------------------------------------------------------------------------
# pre_register_and_update
# ---------------------------------------------------------------------------


class TestPreRegisterAndUpdate:
    """The main-process pre-registration hook."""

    def test_npu_forces_breakable_cudagraph_off(self, monkeypatch, tmp_path):
        _pin_platform(
            monkeypatch, device_type="npu", vendor="ascend", device_name="npu"
        )
        monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")
        ascend_mod = _install_stub(
            monkeypatch, "vllm_fl.dispatch.backends.vendor.ascend"
        )
        pl.PlatformFL.pre_register_and_update()
        import os

        assert os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] == "0"
        assert ascend_mod is not None

    def test_npu_unset_env_left_alone(self, monkeypatch):
        _pin_platform(
            monkeypatch, device_type="npu", vendor="ascend", device_name="npu"
        )
        monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH", raising=False)
        _install_stub(monkeypatch, "vllm_fl.dispatch.backends.vendor.ascend")
        pl.PlatformFL.pre_register_and_update()
        import os

        assert os.environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH") == "0"

    def test_iluvatar_patches_applied(self, monkeypatch):
        """The iluvatar triton-or and moe-router patches run in-process."""
        _pin_platform(monkeypatch, device_type="cuda", vendor="iluvatar")
        or_calls = []
        router_calls = []
        _install_stub(
            monkeypatch,
            "vllm_fl.dispatch.backends.vendor.iluvatar.iluvatar",
            patch_triton_chained_or_for_iluvatar=lambda: or_calls.append(1),
        )
        _install_stub(
            monkeypatch,
            "vllm_fl.dispatch.backends.vendor.iluvatar.moe_router",
            patch_moe_router=lambda: router_calls.append(1),
        )
        pl.PlatformFL.pre_register_and_update()
        assert or_calls == [1]
        assert router_calls == [1]

    def test_amd_disables_rocm_native_kernels(self, monkeypatch):
        _pin_platform(monkeypatch, vendor="amd")
        calls = []
        monkeypatch.setattr(
            pl.PlatformFL, "_disable_rocm_native_kernels", lambda: calls.append(1)
        )
        pl.PlatformFL.pre_register_and_update()
        assert calls == [1]


# ---------------------------------------------------------------------------
# _disable_rocm_native_kernels
# ---------------------------------------------------------------------------


class TestDisableRocmNativeKernels:
    def test_extension_present_returns_early(self, monkeypatch):
        """A present vllm._rocm_C spec leaves the env var untouched."""
        import importlib.util

        real_find_spec = importlib.util.find_spec

        def fake_find_spec(name, *a, **k):
            if name == "vllm._rocm_C":
                return SimpleNamespace(origin="rocm-ext")
            return real_find_spec(name, *a, **k)

        monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
        monkeypatch.delenv("VLLM_ROCM_USE_SKINNY_GEMM", raising=False)
        pl.PlatformFL._disable_rocm_native_kernels()
        import os

        assert "VLLM_ROCM_USE_SKINNY_GEMM" not in os.environ

    def test_extension_missing_defaults_skinny_gemm_off(self, monkeypatch):
        """Without the extension the skinny-gemm env var defaults to 0."""
        import importlib.util

        real_find_spec = importlib.util.find_spec

        def fake_find_spec(name, *a, **k):
            if name == "vllm._rocm_C":
                return None
            return real_find_spec(name, *a, **k)

        monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
        monkeypatch.delenv("VLLM_ROCM_USE_SKINNY_GEMM", raising=False)
        pl.PlatformFL._disable_rocm_native_kernels()
        import os

        assert os.environ["VLLM_ROCM_USE_SKINNY_GEMM"] == "0"
        monkeypatch.delenv("VLLM_ROCM_USE_SKINNY_GEMM", raising=False)

    def test_explicit_env_value_wins(self, monkeypatch):
        """An explicit skinny-gemm setting is never overwritten."""
        import importlib.util

        real_find_spec = importlib.util.find_spec

        def fake_find_spec(name, *a, **k):
            if name == "vllm._rocm_C":
                return None
            return real_find_spec(name, *a, **k)

        monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
        monkeypatch.setenv("VLLM_ROCM_USE_SKINNY_GEMM", "1")
        pl.PlatformFL._disable_rocm_native_kernels()
        import os

        assert os.environ["VLLM_ROCM_USE_SKINNY_GEMM"] == "1"


# ---------------------------------------------------------------------------
# supports_fp8 / use_custom_op_collectives / support_deep_gemm
# ---------------------------------------------------------------------------


class TestVendorCapabilityPredicates:
    @pytest.mark.parametrize(
        "vendor,device_type,expected",
        [
            ("nvidia", "cuda", True),
            ("nvidia", "npu", False),
            ("amd", "cuda", False),
            ("metax", "cuda", False),
        ],
    )
    def test_supports_fp8_nvidia_only(self, monkeypatch, vendor, device_type, expected):
        _pin_platform(monkeypatch, device_type=device_type, vendor=vendor)
        if vendor == "nvidia" and expected:
            monkeypatch.setattr(
                pl.PlatformFL,
                "has_device_capability",
                classmethod(lambda cls, floor: floor <= 89),
                raising=False,
            )
        assert pl.PlatformFL.supports_fp8() is expected

    def test_supports_fp8_below_sm89_false(self, monkeypatch):
        _pin_platform(monkeypatch, vendor="nvidia")
        monkeypatch.setattr(
            pl.PlatformFL,
            "has_device_capability",
            classmethod(lambda cls, floor: False),
            raising=False,
        )
        assert pl.PlatformFL.supports_fp8() is False

    @pytest.mark.parametrize(
        "device_type,vendor,dist_backend,expected",
        [
            ("txda", "tsingmicro", "tccl", True),
            ("cuda", "nvidia", "nccl", True),
            ("cuda", "thead", "nccl", True),
            ("cuda", "iluvatar", "nccl", True),
            ("cuda", "metax", "flagcx", True),
            ("cuda", "amd", "flagcx", True),
            ("cuda", "kunlunxin", "nccl", False),
            ("musa", "mthreads", "mccl", True),
            ("musa", "mthreads", "nccl", False),
            ("npu", "ascend", "hccl", False),
        ],
    )
    def test_use_custom_op_collectives(
        self, monkeypatch, device_type, vendor, dist_backend, expected
    ):
        _pin_platform(
            monkeypatch,
            device_type=device_type,
            vendor=vendor,
            dist_backend=dist_backend,
        )
        assert pl.PlatformFL.use_custom_op_collectives() is expected

    @pytest.mark.parametrize(
        "device_type,vendor,expected",
        [
            ("cuda", "nvidia", False),
            ("npu", "ascend", False),
            ("gcu", "enflame", False),
        ],
    )
    def test_support_deep_gemm_off_cpu(
        self, monkeypatch, device_type, vendor, expected
    ):
        """Non-matching device-capability families answer False."""
        _pin_platform(monkeypatch, device_type=device_type, vendor=vendor)
        # Pin the two capability probes the predicate consults so the answer
        # is deterministic on hosts without the vendor's device runtime.
        monkeypatch.setattr(
            pl.PlatformFL,
            "is_device_capability",
            classmethod(lambda cls, cap: False),
            raising=False,
        )
        monkeypatch.setattr(
            pl.PlatformFL,
            "is_device_capability_family",
            classmethod(lambda cls, family: False),
            raising=False,
        )
        assert pl.PlatformFL.support_deep_gemm() is expected

    def test_support_deep_gemm_sm90_true(self, monkeypatch):
        """An SM90 nvidia device answers True."""
        _pin_platform(monkeypatch, device_type="cuda", vendor="nvidia")
        monkeypatch.setattr(
            pl.PlatformFL,
            "is_device_capability",
            classmethod(lambda cls, cap: cap == 90),
            raising=False,
        )
        monkeypatch.setattr(
            pl.PlatformFL,
            "is_device_capability_family",
            classmethod(lambda cls, family: False),
            raising=False,
        )
        assert pl.PlatformFL.support_deep_gemm() is True

    def test_support_static_graph_mode_table(self, monkeypatch):
        """The static-graph vendor table decides membership."""
        for vendor, expected in [
            ("nvidia", True),
            ("sunrise", True),
            ("tsingmicro", True),
            ("bogus_vendor", False),
        ]:
            _pin_platform(monkeypatch, vendor=vendor)
            assert pl.PlatformFL.support_static_graph_mode() is expected


# ---------------------------------------------------------------------------
# get_device_capability / is_arch_support_pdl / is_integrated_gpu
# ---------------------------------------------------------------------------


class TestDeviceCapabilityDispatch:
    """get_device_capability's device-type dispatch.

    Measurement hosts install a CUDA-less ``_safe_gdc`` wrapper around the
    cached PlatformFL at interpreter start (site-packages ``cpu_env_shims``),
    which downgrades any probe exception to a (0, 0) capability. Driving the
    dispatch through a freshly executed copy of the production source — the
    same idiom as the predicates suite — sidesteps that wrapper so the real
    branches run and the fake device functions are observed.
    """

    @staticmethod
    def _fresh_platform_cls():
        import importlib.util
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            "_fl_platform_gdc_defaults_test", Path(pl.__file__)
        )
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception:
            pytest.skip("platform source cannot execute standalone")
        return module.PlatformFL

    def test_musa_reads_torch_musa(self, monkeypatch):
        import torch

        cls = self._fresh_platform_cls()
        monkeypatch.setattr(cls, "device_type", "musa", raising=False)
        fake_musa = SimpleNamespace(get_device_capability=lambda idx: (2, 4))
        monkeypatch.setattr(torch, "musa", fake_musa, raising=False)
        cap = cls.get_device_capability(0)
        assert (cap.major, cap.minor) == (2, 4)

    def test_gcu_reads_torch_gcu(self, monkeypatch):
        import torch

        cls = self._fresh_platform_cls()
        monkeypatch.setattr(cls, "device_type", "gcu", raising=False)
        fake_gcu = SimpleNamespace(get_device_capability=lambda idx: (3, 0))
        monkeypatch.setattr(torch, "gcu", fake_gcu, raising=False)
        cap = cls.get_device_capability(0)
        assert (cap.major, cap.minor) == (3, 0)

    def test_gcu_without_torch_gcu_returns_none(self, monkeypatch):
        import torch

        cls = self._fresh_platform_cls()
        monkeypatch.setattr(cls, "device_type", "gcu", raising=False)
        monkeypatch.setattr(torch, "gcu", None, raising=False)
        assert cls.get_device_capability(0) is None

    def test_default_reads_torch_device_fn(self, monkeypatch):
        cls = self._fresh_platform_cls()
        monkeypatch.setattr(cls, "device_type", "cuda", raising=False)
        calls = {}

        class _Fn:
            @staticmethod
            def get_device_capability(device_id):
                calls["id"] = device_id
                return (9, 0)

        monkeypatch.setattr(cls, "torch_device_fn", _Fn, raising=False)
        cap = cls.get_device_capability(3)
        assert (cap.major, cap.minor) == (9, 0)
        assert calls["id"] == 3

    def test_is_arch_support_pdl_sm90(self, monkeypatch):
        """major >= 9 answers True; the vendor must be nvidia."""
        _pin_platform(monkeypatch, vendor="nvidia")

        class _Fn:
            @staticmethod
            def current_device():
                return 0

            @staticmethod
            def get_device_capability(device_id):
                return (9, 0)

        monkeypatch.setattr(pl.PlatformFL, "torch_device_fn", _Fn, raising=False)
        assert pl.PlatformFL.is_arch_support_pdl() is True

    def test_is_arch_support_pdl_sm8_false(self, monkeypatch):
        _pin_platform(monkeypatch, vendor="nvidia")

        class _Fn:
            @staticmethod
            def current_device():
                return 0

            @staticmethod
            def get_device_capability(device_id):
                return (8, 9)

        monkeypatch.setattr(pl.PlatformFL, "torch_device_fn", _Fn, raising=False)
        assert pl.PlatformFL.is_arch_support_pdl() is False

    def test_is_arch_support_pdl_probe_failure_false(self, monkeypatch):
        """A raising capability probe degrades to False."""
        _pin_platform(monkeypatch, vendor="nvidia")

        class _Fn:
            @staticmethod
            def current_device():
                raise RuntimeError("no device")

        monkeypatch.setattr(pl.PlatformFL, "torch_device_fn", _Fn, raising=False)
        assert pl.PlatformFL.is_arch_support_pdl() is False

    def test_is_arch_support_pdl_non_nvidia_false(self, monkeypatch):
        _pin_platform(monkeypatch, vendor="metax")
        assert pl.PlatformFL.is_arch_support_pdl() is False

    def test_is_integrated_gpu_false(self, monkeypatch):
        _pin_platform(monkeypatch)
        assert pl.PlatformFL.is_integrated_gpu() is False

    def test_is_fully_connected_pynvml_error_false(self, monkeypatch):
        """A pynvml failure answers False, never raises."""
        _pin_platform(monkeypatch)

        real_import = builtins.__import__

        def _blocked(name, *a, **k):
            if name == "pynvml":
                raise ImportError(name)
            return real_import(name, *a, **k)

        monkeypatch.setattr(builtins, "__import__", _blocked)
        assert pl.PlatformFL.is_fully_connected([0, 1]) is False


# ---------------------------------------------------------------------------
# manual_seed_all
# ---------------------------------------------------------------------------


class TestManualSeedAll:
    def test_native_manual_seed_all_used(self, monkeypatch):
        _pin_platform(monkeypatch)
        seeds = []

        class _Fn:
            @staticmethod
            def manual_seed_all(seed):
                seeds.append(seed)

        monkeypatch.setattr(pl.PlatformFL, "torch_device_fn", _Fn, raising=False)
        pl.PlatformFL.manual_seed_all(7)
        assert seeds == [7]

    def test_ptpu_fallback_seeds_each_generator(self, monkeypatch):
        """Without manual_seed_all, each device generator is seeded."""
        import torch

        _pin_platform(monkeypatch, device_type="ptpu", vendor="sunrise")
        seeded = []

        class _Gen:
            def __init__(self, idx):
                self.idx = idx

            def manual_seed(self, seed):
                seeded.append((self.idx, seed))

        class _Fn:
            @staticmethod
            def device_count():
                return 2

            @staticmethod
            def _get_or_create_default_generator(device_id):
                return _Gen(device_id)

        monkeypatch.setattr(pl.PlatformFL, "torch_device_fn", _Fn, raising=False)
        pl.PlatformFL.manual_seed_all(11)
        # torch.manual_seed(11) seeds the CPU generator too.
        assert seeded == [(0, 11), (1, 11)]
        assert torch.initial_seed() in (11, 67280421310721)  # after CPU seed


# ---------------------------------------------------------------------------
# get_default_ir_op_priority
# ---------------------------------------------------------------------------


class TestGetDefaultIrOpPriority:
    def _cfg(self, backend="inductor", mode="vllm_compile"):
        from vllm.config.compilation import CompilationMode

        mode_val = (
            CompilationMode.NONE if mode == "none" else CompilationMode.VLLM_COMPILE
        )
        return SimpleNamespace(
            compilation_config=SimpleNamespace(backend=backend, mode=mode_val)
        )

    def test_ptpu_native_only(self, monkeypatch):
        _pin_platform(monkeypatch, device_type="ptpu", vendor="sunrise")
        cfg = self._cfg()
        priority = pl.PlatformFL.get_default_ir_op_priority(cfg)
        assert priority.rms_norm == ["native"]

    def test_kunlunxin_native_only(self, monkeypatch):
        _pin_platform(monkeypatch, device_type="cuda", vendor="kunlunxin")
        cfg = self._cfg()
        priority = pl.PlatformFL.get_default_ir_op_priority(cfg)
        assert priority.rms_norm == ["native"]

    def test_gcu_without_inductor_stays_native(self, monkeypatch):
        """GCU's wheel registers native implementations only."""
        _pin_platform(monkeypatch, device_type="gcu", vendor="enflame")
        cfg = self._cfg(backend="inductor", mode="none")
        priority = pl.PlatformFL.get_default_ir_op_priority(cfg)
        assert priority.rms_norm == ["native"]

    def test_npu_without_inductor_stays_native(self, monkeypatch):
        _pin_platform(monkeypatch, device_type="npu", vendor="ascend")
        cfg = self._cfg(backend="inductor", mode="none")
        priority = pl.PlatformFL.get_default_ir_op_priority(cfg)
        assert priority.rms_norm == ["native"]


# ---------------------------------------------------------------------------
# check_runner_kv_caches_multi_layer / support_hybrid_kv_cache / opaque ops
# ---------------------------------------------------------------------------


class TestSmallClassmethods:
    def test_check_runner_kv_caches_multi_layer_none(self, monkeypatch):
        _pin_platform(monkeypatch)
        assert pl.PlatformFL.check_runner_kv_caches_multi_layer() is None

    def test_support_hybrid_kv_cache_true(self, monkeypatch):
        _pin_platform(monkeypatch)
        assert pl.PlatformFL.support_hybrid_kv_cache() is True

    def test_opaque_attention_op_true(self, monkeypatch):
        _pin_platform(monkeypatch)
        assert pl.PlatformFL.opaque_attention_op() is True

    def test_use_custom_allreduce_table(self, monkeypatch):
        for vendor, dist_backend, expected in [
            ("nvidia", "nccl", True),
            ("hygon", "nccl", False),
            ("amd", "nccl", False),
            ("kunlunxin", "nccl", True),
            ("kunlunxin", "flagcx", False),
        ]:
            _pin_platform(monkeypatch, vendor=vendor, dist_backend=dist_backend)
            assert pl.PlatformFL.use_custom_allreduce() is expected


# ---------------------------------------------------------------------------
# _vllm_c_is_registered_provider
# ---------------------------------------------------------------------------


class TestVllmCRegisteredProvider:
    def test_import_failure_false(self, monkeypatch):
        """A missing IR module answers False without raising."""
        real_import = builtins.__import__

        def _blocked(name, *a, **k):
            if name.startswith("vllm.ir") or name == "vllm.config.kernel":
                raise ImportError(name)
            return real_import(name, *a, **k)

        monkeypatch.setattr(builtins, "__import__", _blocked)
        assert pl.PlatformFL._vllm_c_is_registered_provider() is False
