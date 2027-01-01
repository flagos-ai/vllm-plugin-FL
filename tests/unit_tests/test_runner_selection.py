# Copyright (c) 2025 BAAI. All rights reserved.

"""Runner-selection contracts for vLLM 0.32.0."""

from types import SimpleNamespace

import pytest


def test_amd_sparse_mla_rejected_before_dispatch(monkeypatch):
    import vllm_fl.dispatch as fl_dispatch
    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(PlatformFL, "vendor_name", "amd")

    def fake_dispatch(op_name, *, use_mla, use_sparse):
        assert (op_name, use_mla, use_sparse) == ("attention_backend", True, False)
        return "dense_backend"

    monkeypatch.setattr(fl_dispatch, "call_op", fake_dispatch)
    with pytest.raises(NotImplementedError, match="Sparse MLA"):
        PlatformFL.get_attn_backend_cls(
            None, SimpleNamespace(use_mla=True, use_sparse=True)
        )

    assert (
        PlatformFL.get_attn_backend_cls(
            None, SimpleNamespace(use_mla=True, use_sparse=False)
        )
        == "dense_backend"
    )


@pytest.mark.parametrize(
    ("use_rswa", "vendor_supports_rswa", "requested", "block_size", "expected"),
    [
        (False, False, "TRITON_ATTN", 16, "vendor"),
        (True, True, None, 16, "vendor"),
        (True, False, None, 16, "triton"),
        (True, False, "TRITON_ATTN", 16, "triton"),
        (True, False, "TRITON_ATTN", 8, None),
        (True, False, "FLASH_ATTN", 16, None),
    ],
)
def test_metax_attention_dispatch_respects_rswa(
    monkeypatch, use_rswa, vendor_supports_rswa, requested, block_size, expected
):
    import torch

    from vllm.platforms.interface import DeviceCapability
    from vllm.utils import import_utils
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig

    from vllm_fl import dispatch
    from vllm_fl.platform import PlatformFL

    vendor_path = "configured.vendor.AttentionBackend"
    vendor_backend = SimpleNamespace(
        supports_rswa=lambda: vendor_supports_rswa,
        validate_configuration=lambda **kwargs: [],
    )
    resolve_backend = import_utils.resolve_obj_by_qualname

    def resolve(path):
        if path == vendor_path:
            return vendor_backend
        return resolve_backend(path)

    def select_configured_backend(op_name, *, use_mla, use_sparse, **extras):
        assert (op_name, use_mla, use_sparse) == ("attention_backend", False, False)
        assert extras == (
            {"use_rswa": True}
            if use_rswa and requested in (None, "TRITON_ATTN")
            else {}
        )
        return vendor_path

    monkeypatch.setattr(PlatformFL, "vendor_name", "metax")
    monkeypatch.setattr(
        PlatformFL, "get_device_capability", lambda device_id=0: DeviceCapability(8, 0)
    )
    monkeypatch.setattr(dispatch, "call_op", select_configured_backend)
    monkeypatch.setattr(import_utils, "resolve_obj_by_qualname", resolve)
    selector = AttentionSelectorConfig(
        head_size=128,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        block_size=block_size,
        use_rswa=use_rswa,
    )
    selected_backend = AttentionBackendEnum[requested] if requested else None
    if selected_backend == AttentionBackendEnum.FLASH_ATTN:
        from vllm_fl.dispatch.backends.vendor.metax.impl.attention.flash_attn import (
            MacaFlashAttentionBackend,
        )

        monkeypatch.setattr(
            AttentionBackendEnum, "get_class", lambda backend: MacaFlashAttentionBackend
        )
    if expected is None:
        with pytest.raises(ValueError, match="cannot satisfy R-SWA requirements"):
            PlatformFL.get_attn_backend_cls(selected_backend, selector)
    else:
        expected_path = (
            vendor_path
            if expected == "vendor"
            else AttentionBackendEnum.TRITON_ATTN.get_path()
        )
        assert (
            PlatformFL.get_attn_backend_cls(selected_backend, selector) == expected_path
        )


def test_non_metax_attention_keeps_dispatch_for_rswa(monkeypatch):
    from vllm_fl import dispatch
    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(PlatformFL, "vendor_name", "mthreads")
    monkeypatch.setattr(dispatch, "call_op", lambda *args, **kwargs: "existing.backend")
    selector = SimpleNamespace(use_mla=False, use_sparse=False, use_rswa=True)
    assert PlatformFL.get_attn_backend_cls(None, selector) == "existing.backend"


def _make_ascend_vllm_config(
    *, backend="eager", compilation_mode=None, cudagraph_mode=None, enforce_eager=False
):
    from types import SimpleNamespace

    from vllm.config import CUDAGraphMode
    from vllm.config.compilation import CompilationMode

    if compilation_mode is None:
        compilation_mode = CompilationMode.VLLM_COMPILE
    if cudagraph_mode is None:
        cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    return SimpleNamespace(
        use_v2_model_runner=False,
        additional_config={},
        model_config=SimpleNamespace(
            enforce_eager=enforce_eager,
            hf_text_config=SimpleNamespace(model_type="test"),
            is_mm_prefix_lm=False,
            is_hybrid=False,
            use_mla=False,
        ),
        parallel_config=SimpleNamespace(
            worker_cls=None,
            all2all_backend=None,
            use_ubatching=False,
            data_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(
            is_multimodal_model=False,
            disable_chunked_mm_input=False,
            enable_chunked_prefill=False,
        ),
        cache_config=SimpleNamespace(block_size=128),
        compilation_config=SimpleNamespace(
            backend=backend,
            mode=compilation_mode,
            compile_sizes=None,
            inductor_compile_config={},
            cudagraph_mode=cudagraph_mode,
            pass_config=SimpleNamespace(
                fuse_norm_quant=True,
                fuse_act_quant=True,
                fuse_attn_quant=True,
            ),
        ),
        attention_config=None,
    )


@pytest.mark.parametrize("vendor", ["ascend", "enflame", "gcu", "tsingmicro"])
@pytest.mark.parametrize("requested, expected", [(None, "0"), ("0", "0"), ("1", "1")])
def test_accelerator_defaults_to_fl_runner(monkeypatch, vendor, requested, expected):
    import os
    from types import SimpleNamespace

    import vllm_fl
    import vllm_fl.utils

    if requested is None:
        monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    else:
        monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", requested)
    monkeypatch.setattr(vllm_fl, "_arm_cpu_platform", lambda: None)
    monkeypatch.setattr(vllm_fl, "_init_vendor_device", lambda: None)
    monkeypatch.setattr(vllm_fl, "_patch_custom_ops", lambda: None)
    monkeypatch.setattr(vllm_fl, "_patch_flash_attn_import", lambda: None)
    monkeypatch.setattr(vllm_fl, "_get_op_config", lambda: None)
    monkeypatch.setattr(
        vllm_fl.utils, "DeviceInfo", lambda: SimpleNamespace(vendor_name=vendor)
    )

    assert vllm_fl.register() == "vllm_fl.platform.PlatformFL"
    if vendor in ("ascend", "enflame", "gcu"):
        # These vendors preserve upstream runner selection.
        expected = requested
    assert os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == expected


def test_musa_keeps_the_upstream_v2_default(monkeypatch):
    """MUSA runs V2 through the torch.cuda -> torch.musa shim, so it must not
    rewrite VLLM_USE_V2_MODEL_RUNNER at registration time."""
    import os
    from types import SimpleNamespace

    import vllm_fl
    import vllm_fl.utils

    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    monkeypatch.setattr(vllm_fl, "_arm_cpu_platform", lambda: None)
    monkeypatch.setattr(vllm_fl, "_init_vendor_device", lambda: None)
    monkeypatch.setattr(vllm_fl, "_patch_custom_ops", lambda: None)
    monkeypatch.setattr(vllm_fl, "_patch_flash_attn_import", lambda: None)
    monkeypatch.setattr(vllm_fl, "_get_op_config", lambda: None)
    monkeypatch.setattr(
        vllm_fl.utils, "DeviceInfo", lambda: SimpleNamespace(vendor_name="mthreads")
    )

    assert vllm_fl.register() == "vllm_fl.platform.PlatformFL"
    assert "VLLM_USE_V2_MODEL_RUNNER" not in os.environ


@pytest.mark.parametrize("requested", [None, "0", "1"])
def test_hygon_preserves_upstream_runner_selection(monkeypatch, requested):
    """Hygon follows upstream's default (V2) and never pins the env var.

    Unlike the vendors above, Hygon runs the upstream V2 runner, so
    ``register()`` must leave ``VLLM_USE_V2_MODEL_RUNNER`` untouched: unset
    stays unset (upstream picks V2), and explicit requests are honoured.
    """
    import os
    from types import SimpleNamespace

    import vllm_fl
    import vllm_fl.utils

    if requested is None:
        monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    else:
        monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", requested)
    monkeypatch.setattr(vllm_fl, "_arm_cpu_platform", lambda: None)
    # Stub out the real vendor hooks: applying the Hygon patches would rebind
    # process-global vLLM helpers and leak state into other tests.
    monkeypatch.setattr(vllm_fl, "_init_vendor_device", lambda: None)
    monkeypatch.setattr(vllm_fl, "_patch_custom_ops", lambda: None)
    monkeypatch.setattr(vllm_fl, "_patch_flash_attn_import", lambda: None)
    monkeypatch.setattr(vllm_fl, "_get_op_config", lambda: None)
    monkeypatch.setattr(
        vllm_fl.utils, "DeviceInfo", lambda: SimpleNamespace(vendor_name="hygon")
    )

    assert vllm_fl.register() == "vllm_fl.platform.PlatformFL"
    if requested is None:
        assert "VLLM_USE_V2_MODEL_RUNNER" not in os.environ
    else:
        assert os.environ["VLLM_USE_V2_MODEL_RUNNER"] == requested


def test_kunlunxin_accepts_v2_model_runner(monkeypatch):
    """Kunlunxin P800 supports the V2 model runner as of vLLM 0.32."""
    from types import SimpleNamespace

    from vllm.config import CUDAGraphMode

    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(PlatformFL, "device_type", "cuda")
    monkeypatch.setattr(PlatformFL, "vendor_name", "kunlunxin")
    parallel_config = SimpleNamespace(
        worker_cls=None,
        all2all_backend=None,
        data_parallel_size=1,
        tensor_parallel_size=1,
    )
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        model_config=None,
        scheduler_config=SimpleNamespace(),
        cache_config=None,
        compilation_config=SimpleNamespace(
            compile_sizes=[],
            cudagraph_mode=CUDAGraphMode.NONE,
        ),
        attention_config=None,
        use_v2_model_runner=True,
    )
    # Must not raise; kunlunxin no longer blocks the upstream V2 runner.
    PlatformFL.check_and_update_config(vllm_config)
    assert parallel_config.worker_cls == "vllm_fl.worker.worker.WorkerFL"


@pytest.mark.parametrize("requested, expected", [(None, None), ("0", "0"), ("1", "1")])
def test_kunlunxin_register_preserves_v2_default(monkeypatch, requested, expected):
    """Kunlunxin no longer forces VLLM_USE_V2_MODEL_RUNNER=0 at registration."""
    import os
    from types import SimpleNamespace

    import vllm_fl
    import vllm_fl.utils

    if requested is None:
        monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    else:
        monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", requested)
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
    monkeypatch.setattr(vllm_fl, "_arm_cpu_platform", lambda: None)
    monkeypatch.setattr(vllm_fl, "_init_vendor_device", lambda: None)
    monkeypatch.setattr(vllm_fl, "_patch_custom_ops", lambda: None)
    monkeypatch.setattr(vllm_fl, "_patch_flash_attn_import", lambda: None)
    monkeypatch.setattr(vllm_fl, "_get_op_config", lambda: None)
    monkeypatch.setattr(vllm_fl, "_install_kunlunxin_fla_alias", lambda: None)
    monkeypatch.setattr(
        vllm_fl.utils, "DeviceInfo", lambda: SimpleNamespace(vendor_name="kunlunxin")
    )

    assert vllm_fl.register() == "vllm_fl.platform.PlatformFL"
    assert os.environ["VLLM_MOE_SKIP_PADDING"] == "0"
    if expected is None:
        assert "VLLM_USE_V2_MODEL_RUNNER" not in os.environ
    else:
        assert os.environ["VLLM_USE_V2_MODEL_RUNNER"] == expected


@pytest.mark.parametrize(
    ("requested", "sizes", "expected_mode", "expected_sizes"),
    [
        ("FULL_AND_PIECEWISE", [1, 2, 4, 8, 16, 32], "FULL_DECODE_ONLY", [1, 2, 4, 8]),
        ("FULL_AND_PIECEWISE", [16, 32], "NONE", []),
        ("PIECEWISE", [1, 2, 4, 8], "NONE", []),
        ("NONE", [], "NONE", []),
    ],
)
def test_kunlunxin_uses_bounded_native_decode_graphs(
    monkeypatch, caplog, requested, sizes, expected_mode, expected_sizes
):
    from types import SimpleNamespace

    from vllm.config import CUDAGraphMode
    from vllm.config.compilation import CompilationMode

    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(PlatformFL, "device_type", "cuda")
    monkeypatch.setattr(PlatformFL, "vendor_name", "kunlunxin")
    config = _make_ascend_vllm_config(cudagraph_mode=CUDAGraphMode[requested])
    config.compilation_config.cudagraph_capture_sizes = sizes
    config.compilation_config.max_cudagraph_capture_size = max(sizes, default=0)
    config.kernel_config = SimpleNamespace(enable_jit_warmup=True)

    PlatformFL.apply_config_platform_defaults(config)
    assert config.compilation_config.mode == CompilationMode.NONE

    PlatformFL.check_and_update_config(config)

    assert config.compilation_config.cudagraph_mode == CUDAGraphMode[expected_mode]
    assert config.kernel_config.enable_jit_warmup is False
    assert config.compilation_config.cudagraph_capture_sizes == expected_sizes
    assert config.compilation_config.max_cudagraph_capture_size == max(
        expected_sizes, default=0
    )
    warned = "Kunlunxin graph capture disabled" in caplog.text
    assert warned is (requested == "FULL_AND_PIECEWISE" and not expected_sizes)
    if warned:
        assert str(sizes) in caplog.text


@pytest.mark.parametrize("tp", [1, 4])
def test_musa_accepts_fl_runner_for_single_and_multiple_devices(monkeypatch, tp):
    from vllm.config import CUDAGraphMode
    from vllm.config.compilation import CompilationMode

    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(PlatformFL, "device_type", "musa")
    monkeypatch.setattr(PlatformFL, "vendor_name", "mthreads")
    monkeypatch.setattr(PlatformFL, "dist_backend", "mccl")
    config = _make_ascend_vllm_config(
        compilation_mode=CompilationMode.NONE,
        cudagraph_mode=CUDAGraphMode.NONE,
        enforce_eager=True,
    )
    config.parallel_config.tensor_parallel_size = tp

    PlatformFL.check_and_update_config(config)

    assert config.use_v2_model_runner is False
    assert config.parallel_config.worker_cls == "vllm_fl.worker.worker.WorkerFL"


@pytest.mark.parametrize("vendor", ["enflame", "gcu", "iluvatar"])
@pytest.mark.parametrize("is_hybrid", [False, True])
@pytest.mark.parametrize("has_speculative_config", [False, True])
@pytest.mark.parametrize("mamba_cache_mode", ["none", "all", "align"])
def test_enflame_rejects_only_hybrid_speculative_align_cache(
    monkeypatch, vendor, is_hybrid, has_speculative_config, mamba_cache_mode
):
    from types import SimpleNamespace

    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(PlatformFL, "vendor_name", vendor)
    monkeypatch.setattr(
        PlatformFL, "device_type", "cuda" if vendor == "iluvatar" else "gcu"
    )
    # Encoder registration is unrelated to config acceptance and requires
    # importing device-specific attention modules.
    monkeypatch.setattr(
        "vllm_fl.attention.utils.patch_mm_encoder_attention", lambda: None
    )
    if vendor in ("enflame", "gcu"):
        monkeypatch.setattr(
            "vllm_fl.dispatch.backends.vendor.gcu.impl.device_arch.get_gcu_arch",
            lambda: "gcu300",
        )
    config = _make_ascend_vllm_config()
    config.model_config.is_hybrid = is_hybrid
    config.speculative_config = (
        SimpleNamespace(method="ngram") if has_speculative_config else None
    )
    config.cache_config.mamba_cache_mode = mamba_cache_mode

    if (
        vendor in ("enflame", "gcu")
        and is_hybrid
        and has_speculative_config
        and mamba_cache_mode == "align"
    ):
        with pytest.raises(ValueError, match="fused Mamba state copy kernels"):
            PlatformFL.check_and_update_config(config)
        assert config.parallel_config.worker_cls is None
    else:
        PlatformFL.check_and_update_config(config)
        expected_worker = (
            "vllm_fl.dispatch.backends.vendor.gcu.worker.worker.WorkerGCU"
            if vendor in ("enflame", "gcu")
            else "vllm_fl.dispatch.backends.vendor.iluvatar.worker.worker.IluvatarWorkerFL"
            if vendor == "iluvatar"
            else "vllm_fl.worker.worker.WorkerFL"
        )
        assert config.parallel_config.worker_cls == expected_worker

    # Validation must not silently disable speculative decoding or change the
    # requested Mamba cache policy to avoid the unsupported fused-copy path.
    assert (config.speculative_config is not None) == has_speculative_config
    assert config.cache_config.mamba_cache_mode == mamba_cache_mode


def test_sunrise_selects_ptpu_worker_for_native_v2(monkeypatch):
    from vllm.config import CUDAGraphMode
    from vllm.config.compilation import CompilationMode

    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(PlatformFL, "device_type", "ptpu")
    monkeypatch.setattr(PlatformFL, "vendor_name", "sunrise")
    config = _make_ascend_vllm_config(
        compilation_mode=CompilationMode.NONE,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
    )
    config.use_v2_model_runner = True
    config.is_mm_encoder_only = False

    PlatformFL.check_and_update_config(config)

    assert config.use_v2_model_runner is True
    assert config.parallel_config.worker_cls == (
        "vllm_fl.worker.sunrise_worker.SunriseWorker"
    )


@pytest.mark.parametrize("use_v2", [False, True])
def test_ascend_preserves_full_decode_graphs(monkeypatch, use_v2):
    from vllm.config import CUDAGraphMode

    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(PlatformFL, "device_type", "npu")
    monkeypatch.setattr(PlatformFL, "vendor_name", "ascend")
    config = _make_ascend_vllm_config(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    config.use_v2_model_runner = use_v2

    PlatformFL.check_and_update_config(config)

    assert config.parallel_config.worker_cls == "vllm_fl.worker.worker.WorkerFL"
    from vllm.config.compilation import CompilationMode

    assert config.compilation_config.mode is (
        CompilationMode.NONE if use_v2 else CompilationMode.VLLM_COMPILE
    )
    assert config.compilation_config.backend == "eager"
    assert config.compilation_config.compile_sizes == []
    assert config.compilation_config.cudagraph_mode is CUDAGraphMode.FULL_DECODE_ONLY
    assert config.compilation_config.pass_config.fuse_norm_quant is False
    assert config.compilation_config.pass_config.fuse_act_quant is False
    assert config.compilation_config.pass_config.fuse_attn_quant is False


def test_ascend_rejects_inductor_backend(monkeypatch):
    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(PlatformFL, "device_type", "npu")
    monkeypatch.setattr(PlatformFL, "vendor_name", "ascend")
    config = _make_ascend_vllm_config(backend="inductor")

    with pytest.raises(ValueError, match="backend='eager'"):
        PlatformFL.check_and_update_config(config)


def test_ascend_eager_mode_accepts_inductor_backend(monkeypatch):
    from vllm.config import CUDAGraphMode
    from vllm.config.compilation import CompilationMode

    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(PlatformFL, "device_type", "npu")
    monkeypatch.setattr(PlatformFL, "vendor_name", "ascend")
    config = _make_ascend_vllm_config(
        backend="inductor",
        compilation_mode=CompilationMode.NONE,
        cudagraph_mode=CUDAGraphMode.NONE,
        enforce_eager=True,
    )

    PlatformFL.check_and_update_config(config)

    assert config.compilation_config.backend == "inductor"
    assert config.compilation_config.mode is CompilationMode.NONE
    assert config.compilation_config.pass_config.fuse_norm_quant is True
    assert config.compilation_config.pass_config.fuse_act_quant is True
    assert config.compilation_config.pass_config.fuse_attn_quant is True


@pytest.mark.parametrize("requested", [None, "0", "1"])
@pytest.mark.parametrize("use_v2", [False, True])
def test_iluvatar_keeps_vendor_graph_config(monkeypatch, requested, use_v2):
    import os

    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(PlatformFL, "vendor_name", "iluvatar")
    monkeypatch.setattr(PlatformFL, "device_type", "cuda")
    if requested is None:
        monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    else:
        monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", requested)
    config = _make_ascend_vllm_config(backend="inductor")
    config.use_v2_model_runner = use_v2

    PlatformFL.check_and_update_config(config)

    assert config.use_v2_model_runner is use_v2
    assert config.compilation_config.cudagraph_mm_encoder is False
    assert config.compilation_config.use_inductor_graph_partition is True
    assert config.compilation_config.pass_config.fuse_rope_kvcache_cat_mla is False
    assert os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == requested
    # 0.32 does not import these CUDA-only passes for the OOT CoreX platform.
    assert config.compilation_config.pass_config.fuse_norm_quant is False
    assert config.compilation_config.pass_config.fuse_act_quant is False
    assert config.compilation_config.pass_config.fuse_attn_quant is False


def test_ascend_revalidates_parallelism_after_glm_dense_fallback(monkeypatch):
    from types import SimpleNamespace

    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(PlatformFL, "device_type", "npu")
    monkeypatch.setattr(PlatformFL, "vendor_name", "ascend")
    hf_config = SimpleNamespace(
        model_type="glm_moe_dsa",
        index_topk=128,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        num_attention_heads=64,
    )
    arch_config = SimpleNamespace(
        is_deepseek_mla=True,
        head_size=576,
        total_num_kv_heads=1,
    )

    class ModelConfig:
        def __init__(self):
            self.enforce_eager = True
            self.hf_text_config = hf_config
            self.max_model_len = 128
            self.model_arch_config = arch_config

        @property
        def use_mla(self):
            return self.model_arch_config.is_deepseek_mla

        def verify_with_parallel_config(self, parallel_config):
            assert parallel_config.decode_context_parallel_size == 2
            assert self.use_mla is False
            assert self.model_arch_config.head_size == 256
            assert self.model_arch_config.total_num_kv_heads == 64
            raise RuntimeError("dense parallelism revalidated")

    config = SimpleNamespace(
        use_v2_model_runner=False,
        model_config=ModelConfig(),
        parallel_config=SimpleNamespace(decode_context_parallel_size=2),
    )

    with pytest.raises(RuntimeError, match="dense parallelism revalidated"):
        PlatformFL.check_and_update_config(config)


def test_ascend_advertises_piecewise_static_graph_support(monkeypatch):
    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(PlatformFL, "device_type", "npu")
    monkeypatch.setattr(PlatformFL, "vendor_name", "ascend")

    assert PlatformFL.support_static_graph_mode()
    assert PlatformFL.get_compile_backend() == "eager"


@pytest.mark.parametrize("existing", [None, "0", "1"])
def test_ascend_forces_breakable_graph_off(monkeypatch, existing):
    import os

    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(PlatformFL, "device_name", "npu")
    monkeypatch.setattr(PlatformFL, "vendor_name", "ascend")
    monkeypatch.setattr("vllm_fl.platform.importlib.import_module", lambda _: None)
    if existing is None:
        monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH", raising=False)
    else:
        monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", existing)

    PlatformFL.pre_register_and_update()

    assert os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] == "0"


@pytest.mark.parametrize("vendor", ["metax", "iluvatar", "musa"])
@pytest.mark.parametrize("requested", [None, "0", "1"])
def test_register_preserves_upstream_runner_selection(monkeypatch, vendor, requested):
    from types import SimpleNamespace

    import vllm_fl
    import vllm_fl.utils

    if requested is None:
        monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    else:
        monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", requested)
    monkeypatch.setattr(vllm_fl, "_arm_cpu_platform", lambda: None)
    monkeypatch.setattr(vllm_fl, "_init_vendor_device", lambda: None)
    monkeypatch.setattr(vllm_fl, "_patch_custom_ops", lambda: None)
    monkeypatch.setattr(vllm_fl, "_patch_flash_attn_import", lambda: None)
    monkeypatch.setattr(vllm_fl, "_get_op_config", lambda: None)
    monkeypatch.setattr(
        vllm_fl.utils,
        "DeviceInfo",
        lambda: SimpleNamespace(vendor_name=vendor),
    )

    assert vllm_fl.register() == "vllm_fl.platform.PlatformFL"
    assert __import__("os").environ.get("VLLM_USE_V2_MODEL_RUNNER") == requested


def test_register_preserves_explicit_v1_request(monkeypatch):
    from types import SimpleNamespace

    import vllm_fl
    import vllm_fl.utils

    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    monkeypatch.setattr(vllm_fl, "_patch_custom_ops", lambda: None)
    monkeypatch.setattr(vllm_fl, "_patch_flash_attn_import", lambda: None)
    monkeypatch.setattr(vllm_fl, "_get_op_config", lambda: None)
    monkeypatch.setattr(
        vllm_fl.utils,
        "DeviceInfo",
        lambda: SimpleNamespace(vendor_name="metax"),
    )

    vllm_fl.register()

    assert __import__("os").environ["VLLM_USE_V2_MODEL_RUNNER"] == "0"


def test_register_selects_native_cuda_semantics_for_nvidia(monkeypatch):
    from types import SimpleNamespace

    import vllm_fl
    import vllm_fl.utils

    def reject_empty_fallback():
        raise AssertionError("NVIDIA must use native CUDA imports")

    monkeypatch.setattr(vllm_fl, "_patch_custom_ops", reject_empty_fallback)
    monkeypatch.setattr(vllm_fl, "_patch_flash_attn_import", reject_empty_fallback)
    monkeypatch.setattr(vllm_fl, "_get_op_config", lambda: None)
    monkeypatch.setattr(
        vllm_fl.utils,
        "DeviceInfo",
        lambda: SimpleNamespace(vendor_name="nvidia"),
    )

    assert vllm_fl.register() == "vllm_fl.nvidia_platform.NvidiaPlatformFL"


@pytest.mark.parametrize("vendor", ["iluvatar", "nvidia"])
@pytest.mark.parametrize("cuda_kernels_available", [False, True])
def test_ir_defaults_follow_kernel_availability(
    monkeypatch, vendor, cuda_kernels_available
):
    from vllm.config.compilation import CompilationMode

    import vllm_fl.platform as platform_module
    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(
        platform_module, "_vllm_c_available", lambda: cuda_kernels_available
    )
    monkeypatch.setattr(PlatformFL, "vendor_name", vendor)
    monkeypatch.setattr(PlatformFL, "device_type", "cuda")
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            backend="inductor", mode=CompilationMode.NONE
        )
    )
    priorities = PlatformFL.get_default_ir_op_priority(config)
    expected = ["vllm_c", "native"] if cuda_kernels_available else ["native"]
    assert priorities.rms_norm == expected
    assert priorities.fused_add_rms_norm == expected


def test_ascend_allows_layer_only_vllm_config(monkeypatch):
    from vllm.config import CompilationMode, CUDAGraphMode, DeviceConfig, VllmConfig
    from vllm.platforms import current_platform

    from vllm_fl.platform import PlatformFL

    # Match Ascend registration even when the host CI image selects V2.
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    monkeypatch.setattr(PlatformFL, "device_type", "npu")
    monkeypatch.setattr(PlatformFL, "vendor_name", "ascend")
    monkeypatch.setattr(
        current_platform, "check_and_update_config", PlatformFL.check_and_update_config
    )
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    assert config.use_v2_model_runner is False
    assert config.model_config is None
    assert config.compilation_config.mode is CompilationMode.NONE
    assert config.compilation_config.cudagraph_mode is CUDAGraphMode.NONE


@pytest.mark.parametrize("requested", [None, "0", "1"])
def test_sunrise_preserves_upstream_v2_runner_selection(monkeypatch, requested):
    import os
    from importlib import import_module
    from types import SimpleNamespace

    plugin = import_module("vllm_fl")
    plugin_utils = import_module("vllm_fl.utils")

    if requested is None:
        monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    else:
        monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", requested)
    for name in (
        "_arm_cpu_platform",
        "_init_vendor_device",
        "_patch_custom_ops",
        "_patch_flash_attn_import",
        "_get_op_config",
    ):
        monkeypatch.setattr(plugin, name, lambda: None)
    monkeypatch.setattr(
        plugin_utils, "DeviceInfo", lambda: SimpleNamespace(vendor_name="sunrise")
    )
    assert plugin.register() == "vllm_fl.platform.PlatformFL"
    assert os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == requested


@pytest.mark.parametrize("vendor", ["enflame", "gcu"])
@pytest.mark.parametrize("requested", [None, "0", "1"])
def test_gcu_registration_preserves_upstream_v2_selection(
    monkeypatch, vendor, requested
):
    import os
    from types import SimpleNamespace

    import vllm_fl
    import vllm_fl.utils

    if requested is None:
        monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    else:
        monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", requested)
    for name in (
        "_arm_cpu_platform",
        "_init_vendor_device",
        "_patch_custom_ops",
        "_patch_flash_attn_import",
        "_get_op_config",
    ):
        monkeypatch.setattr(vllm_fl, name, lambda: None)
    monkeypatch.setattr(
        vllm_fl.utils, "DeviceInfo", lambda: SimpleNamespace(vendor_name=vendor)
    )
    vllm_fl.register()
    assert os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == requested


@pytest.mark.parametrize(
    ("arch", "expected"),
    [
        ("gcu300", "vllm_fl.dispatch.backends.vendor.gcu.worker.worker.WorkerGCU"),
        ("gcu400", "vllm_fl.worker.worker.WorkerFL"),
    ],
)
@pytest.mark.parametrize("vendor", ["enflame", "gcu"])
def test_gcu_worker_selection_by_detected_arch(monkeypatch, vendor, arch, expected):
    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(PlatformFL, "device_type", "gcu")
    monkeypatch.setattr(PlatformFL, "vendor_name", vendor)
    monkeypatch.setattr(
        "vllm_fl.attention.utils.patch_mm_encoder_attention", lambda: None
    )
    monkeypatch.setattr(
        "vllm_fl.dispatch.backends.vendor.gcu.impl.device_arch.get_gcu_arch",
        lambda: arch,
    )
    config = _make_ascend_vllm_config()
    PlatformFL.check_and_update_config(config)
    assert config.parallel_config.worker_cls == expected


@pytest.mark.parametrize("vendor", ["enflame", "gcu"])
def test_gcu_worker_selection_unknown_arch_raises(monkeypatch, vendor):
    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(PlatformFL, "device_type", "gcu")
    monkeypatch.setattr(PlatformFL, "vendor_name", vendor)
    monkeypatch.setattr(
        "vllm_fl.attention.utils.patch_mm_encoder_attention", lambda: None
    )
    monkeypatch.setattr(
        "vllm_fl.dispatch.backends.vendor.gcu.impl.device_arch.get_gcu_arch",
        lambda: None,
    )
    config = _make_ascend_vllm_config()
    with pytest.raises(RuntimeError, match="VLLM_FL_GCU_FORCE_ARCH"):
        PlatformFL.check_and_update_config(config)


def test_force_gcu_arch_overrides_failed_probe(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.gcu.impl import device_arch

    monkeypatch.setattr(device_arch, "_detected_gcu_arch", lambda: None)
    monkeypatch.setenv("VLLM_FL_GCU_FORCE_ARCH", "gcu300")
    assert device_arch.get_gcu_arch() == "gcu300"
    monkeypatch.setenv("VLLM_FL_GCU_FORCE_ARCH", "gcu400")
    assert device_arch.get_gcu_arch() == "gcu400"


@pytest.mark.parametrize("vendor", ["enflame", "gcu"])
def test_gcu_config_accepts_v2_runner(monkeypatch, vendor):
    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(PlatformFL, "device_type", "gcu")
    monkeypatch.setattr(PlatformFL, "vendor_name", vendor)
    monkeypatch.setattr(
        "vllm_fl.attention.utils.patch_mm_encoder_attention", lambda: None
    )
    monkeypatch.setattr(
        "vllm_fl.dispatch.backends.vendor.gcu.impl.device_arch.get_gcu_arch",
        lambda: "gcu300",
    )
    config = _make_ascend_vllm_config()
    config.use_v2_model_runner = True
    PlatformFL.check_and_update_config(config)
    assert config.use_v2_model_runner is True
    assert config.parallel_config.worker_cls == (
        "vllm_fl.dispatch.backends.vendor.gcu.worker.worker.WorkerGCU"
    )
