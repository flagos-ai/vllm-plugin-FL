# Copyright (c) 2026 BAAI. All rights reserved.

"""
MUSA-specific patches for vLLM compatibility.
"""

import logging

logger = logging.getLogger(__name__)
_patches_applied = False
_moe_bias_warned = False


def apply_musa_patches():
    """Apply MUSA patches that must run before model construction."""
    global _patches_applied
    if _patches_applied:
        return

    # Every patch below is idempotent, so a retry only repeats cheap lookups.
    patch_topk_topp_sampler()
    patch_cuda_get_device_properties()
    patch_cuda_stream_for_musa()
    patch_inductor_triton_for_musa()
    patch_moe_topk_softmax_for_musa()
    patch_triton_mtgpu_alias_for_musa()
    patch_device_config_for_musa()
    patch_musa_vision_rotary_layout()
    patch_torch_profiler_activities_for_musa()
    patch_flag_gems_capture_safe_tuning()
    patch_flag_gems_disable_flagtune()

    # The allocator shim is optional: a missing torch_musa API must not gate the
    # device, MoE, or FlagGems patches above. It alone decides whether the
    # entry point is retried on the next call.
    _patches_applied = bool(patch_accelerator_missing_attrs())


def patch_topk_topp_sampler():
    """Force PyTorch-native top-k/top-p on MUSA.

    vllm's default ``apply_top_k_top_p`` calls CUDA kernels via
    ``torch.ops._C_cache_ops`` which are not available on MUSA.  Replace
    with the pure-PyTorch fallback that vllm ships alongside.
    """
    try:
        from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
        import vllm.v1.sample.ops.topk_topp_sampler as _sampler_mod

        _sampler_mod.apply_top_k_top_p = apply_top_k_top_p_pytorch
        logger.info("Patched apply_top_k_top_p to use PyTorch-native path for MUSA")
    except Exception as e:
        logger.warning("Failed to patch apply_top_k_top_p for MUSA: %s", e)


def patch_cuda_get_device_properties():
    """Patch torch.cuda.get_device_capability to return a MUSA-safe value.

    Some vllm code paths query CUDA compute capability to decide which kernels
    to use.  On MUSA the call would fail or return wrong values.  We return
    (8, 0) which is sufficient to enable bf16/fp16 paths without triggering
    Ampere/Hopper-specific code that MUSA does not support.
    """
    try:
        import torch
        import torch_musa

        if getattr(torch.cuda, "_musa_device_props_patched", False):
            return

        def _get_device_capability_musa(device=None):
            return (8, 0)

        torch.cuda.get_device_capability = _get_device_capability_musa
        logger.info("Patched torch.cuda.get_device_capability for MUSA")

        # vLLM 0.32 defines the helper in ``vllm.utils.platform_utils`` and
        # binds it into ``vllm.usage.usage_lib`` at import time. Its contract is
        # a tuple of the requested property names (not the props object), and
        # the stock implementation forks a ProcessPoolExecutor, which is
        # illegal inside the daemonized API-server workers.
        def _cuda_device_property_tuple_musa(device, names, init_cuda=False):
            props = torch_musa.get_device_properties(device)
            return tuple(getattr(props, name, None) for name in names)

        import vllm.utils.platform_utils as _platform_utils

        _platform_utils.cuda_get_device_properties = _cuda_device_property_tuple_musa
        import vllm.usage.usage_lib as _usage_lib

        if hasattr(_usage_lib, "cuda_get_device_properties"):
            # ``usage_lib`` imported the function before this patch ran.
            _usage_lib.cuda_get_device_properties = _cuda_device_property_tuple_musa
        logger.info(
            "Patched platform_utils/usage_lib cuda_get_device_properties for MUSA"
        )

        torch.cuda._musa_device_props_patched = True
    except Exception as e:
        logger.warning("Failed to patch cuda_get_device_properties for MUSA: %s", e)


def patch_accelerator_missing_attrs() -> bool:
    """Patch missing/broken torch.accelerator attributes for MUSA compatibility.

    Some vLLM modules call APIs that were added to torch.accelerator in newer
    PyTorch versions but are absent or broken on the MUSA build:

    - ``torch.accelerator.empty_cache()`` — called by gdn_linear_attn.py after
      prefill kernel warmup. The built-in impl calls
      ``_accelerator_isAllocatorInitialized()`` which asserts on MUSA.
      Delegated to ``torch_musa.empty_cache()``.

    - ``torch.accelerator.max_memory_allocated()`` — called by
      ``vllm.model_executor.model_loader.base_loader`` after model load to
      measure peak memory. Same ``_accelerator_isAllocatorInitialized()``
      assert. Delegated to ``torch_musa.max_memory_allocated()``.

    - ``memory_stats()``, ``memory_reserved()``, ``reset_peak_memory_stats()``
      and ``get_memory_info()`` — used by vLLM's MemorySnapshot and
      memory_profiling during worker startup. The vendor Torch 2.9 accelerator
      allocator APIs assert on MUSA, and ``get_memory_info`` is absent.
      Delegate to the corresponding torch_musa APIs (``mem_get_info`` for
      ``get_memory_info``), preserving the optional device argument.

    - ``torch.accelerator.synchronize(device)`` — used during graph memory
      profiling. The generic Torch accelerator implementation does not support
      synchronizing all streams on MUSA. Delegate to torch_musa.synchronize.

    - ``torch.accelerator.device_index(index)`` — used as a context manager in
      fla/ops/utils.py to pin operations to a specific device. The MUSA
      equivalent is ``torch_musa.device(index)``.

    Validate all required vendor APIs before changing bindings. Return False
    on failure so the patch entry point can retry incomplete initialization.
    """
    try:
        import torch
        import torch_musa

        if getattr(torch.accelerator, "_musa_attrs_patched", False):
            return True

        vendor_names = {
            "empty_cache": "empty_cache",
            "memory_allocated": "memory_allocated",
            "max_memory_allocated": "max_memory_allocated",
            "memory_stats": "memory_stats",
            "memory_reserved": "memory_reserved",
            "max_memory_reserved": "max_memory_reserved",
            "reset_peak_memory_stats": "reset_peak_memory_stats",
            "get_memory_info": "mem_get_info",
            "synchronize": "synchronize",
        }
        # Preserve an existing device context; older builds need MUSA's one.
        if not hasattr(torch.accelerator, "device_index"):
            vendor_names["device_index"] = "device"

        bindings = {}
        for accelerator_name, vendor_name in vendor_names.items():
            vendor_api = getattr(torch_musa, vendor_name)
            if not callable(vendor_api):
                raise TypeError(f"torch_musa.{vendor_name} must be callable")
            bindings[accelerator_name] = vendor_api

        # The built-in allocator APIs assert on MUSA. Install the complete
        # set only after all replacements have passed validation.
        for accelerator_name, vendor_api in bindings.items():
            setattr(torch.accelerator, accelerator_name, vendor_api)

        torch.accelerator._musa_attrs_patched = True
        logger.info("Patched torch.accelerator allocator APIs for MUSA")
        return True
    except Exception as e:
        logger.warning("Failed to patch torch.accelerator attrs for MUSA: %s", e)
        return False


def patch_torch_profiler_activities_for_musa() -> None:
    """Map ``ProfilerActivity.CUDA`` to MUSA/``PrivateUse1`` on MUSA builds.

    torch_musa registers ``torch.profiler.ProfilerActivity.MUSA`` as an alias
    of ``PrivateUse1`` but does not translate the ``CUDA`` activity, so callers
    that follow the standard CUDA profiling entry point capture no MUSA kernels.
    This covers the online profiler path (vLLM's ``TorchProfilerWrapper`` behind
    ``VLLM_TORCH_PROFILER_DIR``) and the V1 ``ModelRunnerFL.capture_model()``
    graph-capture profiler.

    Graph-capture traces (``profiler_config.capture_torch_profiler`` writing
    ``capture_traces``) are currently V1-only on MUSA: the default upstream V2
    ``GPUModelRunner.capture_model()`` does not create a Torch profiler. Use
    ``VLLM_USE_V2_MODEL_RUNNER=0`` when capture traces are required, and extend
    this note once V2 graph-capture profiling is wired up and verified on S5000.

    Remove this patch once torch_musa maps ``ProfilerActivity.CUDA`` itself.
    """
    try:
        import torch
        import torch.profiler

        profiler_mod = torch.profiler
        profile_cls = getattr(profiler_mod, "profile", None)
        if profile_cls is None or getattr(
            profile_cls, "_musa_activities_patched", False
        ):
            return
        activity = getattr(profiler_mod, "ProfilerActivity", None)
        cuda_activity = getattr(activity, "CUDA", None)
        musa_activity = getattr(activity, "PrivateUse1", None)
        if musa_activity is None:
            musa_activity = getattr(activity, "MUSA", None)
        if cuda_activity is None or musa_activity is None:
            return

        original_init = profile_cls.__init__

        def _init(self, *args, **kwargs):
            activities = kwargs.get("activities")
            if activities is not None:
                normalized = []
                for act in activities:
                    mapped = musa_activity if act == cuda_activity else act
                    if mapped not in normalized:
                        normalized.append(mapped)
                kwargs["activities"] = normalized
            original_init(self, *args, **kwargs)

        profile_cls.__init__ = _init
        profile_cls._musa_activities_patched = True
        logger.info("Patched torch.profiler.profile activities for MUSA")
    except Exception as e:
        logger.warning("Failed to patch torch.profiler activities for MUSA: %s", e)


def patch_cuda_stream_for_musa():
    """Patch CUDA stream APIs to use MUSA equivalents.

    vllm uses several ``torch.cuda`` stream primitives internally:

    - ``vllm.utils.torch_utils.aux_stream()`` creates a background stream for
      MoE shared-expert overlap. Patched to return a ``torch_musa.Stream()``.

    - ``torch.cuda.stream(s)`` context manager used in shared_experts.py.
      Patched to delegate to ``torch.musa.stream(s)`` on MUSA.

    - ``torch.cuda.set_stream(s)`` called by vllm's current_stream bookkeeping.
      Patched to delegate to ``torch.musa.set_stream(s)`` on MUSA.

    - ``torch.cuda.current_stream(device)`` queried by the scheduler.
      Patched to delegate to ``torch.musa.current_stream(device)`` on MUSA.
    """
    try:
        import torch
        import torch.cuda as torch_cuda
        import torch_musa

        if getattr(torch_cuda, "_musa_stream_patched", False):
            return

        # aux_stream helper used by MoE shared-expert overlap.
        # torch_musa currently does not support parallel CUDA streams for
        # compute overlap (torch.cuda.Stream() raises or returns a non-functional
        # stream on MUSA devices).  Return None so that SharedExperts falls back
        # to the synchronous (non-overlapped) path, which is guarded by
        # ``if self._stream is not None``.
        # TODO: Enable parallel stream overlap once torch_musa supports it.
        try:
            import vllm.utils.torch_utils as _tu

            def _aux_stream_musa():
                return None

            _tu.aux_stream = _aux_stream_musa

            # shared_experts.py uses `from vllm.utils.torch_utils import aux_stream`
            # which binds the function object at import time — we must also
            # patch the local reference in the module that has done so.
            # Force-import it so that sys.modules has it, then overwrite the
            # local binding. On vLLM 0.32 this is the only consumer:
            # `vllm.worker.model_runner_base` no longer exists, and neither
            # `models.utils` nor `fused_moe.runner.moe_runner` reference
            # aux_stream.
            import importlib as _il
            import sys as _sys
            _modules_using_aux_stream = [
                "vllm.model_executor.layers.fused_moe.runner.shared_experts",
            ]
            for _mod_name in _modules_using_aux_stream:
                try:
                    _mod = _sys.modules.get(_mod_name) or _il.import_module(_mod_name)
                    if hasattr(_mod, "aux_stream"):
                        _mod.aux_stream = _aux_stream_musa
                except Exception as _me:
                    logger.debug("aux_stream patch: skipped %s: %s", _mod_name, _me)
            logger.info("Patched aux_stream → None for MUSA (SharedExperts sync path)")
        except Exception as e:
            logger.warning("Failed to patch aux_stream for MUSA: %s", e)

        # --- torch.cuda.stream() context manager -> torch.musa.stream() ---
        _orig_cuda_stream_ctx = torch_cuda.stream

        def _cuda_stream_ctx_musa(stream):
            if stream is None:
                import contextlib
                return contextlib.nullcontext()
            if isinstance(stream, torch_musa.Stream):
                return torch.musa.stream(stream)
            return _orig_cuda_stream_ctx(stream)

        torch_cuda.stream = _cuda_stream_ctx_musa

        # --- torch.cuda.set_stream() -> torch.musa.set_stream() ---
        _orig_set_stream = torch_cuda.set_stream

        def _set_stream_musa(stream):
            if isinstance(stream, torch_musa.Stream):
                torch.musa.set_stream(stream)
                try:
                    from vllm.utils.torch_utils import _current_stream_tls
                    _current_stream_tls.value = stream
                except Exception:
                    pass
            else:
                _orig_set_stream(stream)

        torch_cuda.set_stream = _set_stream_musa

        # --- torch.cuda.current_stream() -> torch.musa.current_stream() ---
        _orig_current_stream = torch_cuda.current_stream

        def _current_stream_musa(device=None):
            try:
                return torch.musa.current_stream(device)
            except Exception:
                return _orig_current_stream(device)

        torch_cuda.current_stream = _current_stream_musa

        torch_cuda._musa_stream_patched = True
        logger.info("Patched torch.cuda stream APIs for MUSA")
    except Exception as e:
        logger.warning("Failed to patch torch.cuda stream APIs for MUSA: %s", e)


def patch_inductor_triton_for_musa():
    """Patch torch._inductor triton_heuristics.make_launcher for MUSA.

    flagtree 0.6.0+mthreads3.6 installs itself as the ``triton`` package but
    its mthreads backend builds ``CompiledKernel.metadata`` as a
    ``KernelMetadata`` namedtuple that does **not** include a ``cluster_dims``
    field (MUSA hardware does not support cluster launches).

    ``TritonCompileResult.make_launcher`` unconditionally accesses
    ``binary.metadata.cluster_dims`` when it takes the mthreads kernel branch,
    raising ``AttributeError`` during KV-cache profiling warmup.

    Fix: when a mthreads binary is detected (has ``metadata``, no top-level
    ``num_ctas``, no ``cluster_dims`` in metadata), rebuild the
    ``KernelMetadata`` namedtuple with a synthetic ``cluster_dims=(1,1,1)``
    before delegating to the original implementation.

    TODO: remove once flagtree mthreads adds ``cluster_dims`` to its
    ``KernelMetadata``.
    """
    try:
        import torch._inductor.runtime.triton_heuristics as _th

        if getattr(_th, "_musa_cluster_dims_patched", False):
            return

        _OrigCompileResult = _th.TritonCompileResult
        _orig_make_launcher = _OrigCompileResult.make_launcher

        def _make_launcher_musa(self):
            # TritonCompileResult uses .kernel (not .binary) in torch 2.9+
            kernel = self.kernel
            # Detect mthreads kernel: has metadata namedtuple but no cluster_dims
            if (
                kernel is not None
                and hasattr(kernel, "metadata")
                and hasattr(kernel.metadata, "_fields")
                and "cluster_dims" not in kernel.metadata._fields
            ):
                try:
                    from collections import namedtuple
                    old_meta = kernel.metadata
                    fields = old_meta._fields + ("cluster_dims",)
                    NewMeta = namedtuple(type(old_meta).__name__, fields)
                    kernel.metadata = NewMeta(*tuple(old_meta), (1, 1, 1))
                except Exception:
                    pass
            return _orig_make_launcher(self)

        _OrigCompileResult.make_launcher = _make_launcher_musa
        _th._musa_cluster_dims_patched = True
        logger.info(
            "Patched torch._inductor triton_heuristics.make_launcher "
            "for MUSA (cluster_dims fallback)")
    except Exception as e:
        logger.warning(
            "Failed to patch torch._inductor triton_heuristics for MUSA: %s",
            e)


def patch_moe_topk_softmax_for_musa():
    """Patch MoE top-k softmax for MUSA via the dispatch system.

    ``torch.ops._moe_C.topk_softmax`` is a CUDA-only extension not available
    on MUSA. vLLM 0.32 resolves the operator through
    ``vllm._custom_ops.topk_softmax``; the fused-MoE routers
    (``fused_topk_router`` and ``fused_topk_bias_router``) call the
    ``vllm_topk_softmax`` wrapper, which looks the attribute up at call time.

    The leaf ``vllm._custom_ops`` binding is patched first because it is the
    robust path. The router modules are patched afterwards as a best effort:
    importing them reaches ``vllm.model_executor.layers.utils`` while it is
    still initializing, so those imports may fail harmlessly.

    The implementation is resolved through the dispatch system's op_backends
    configuration (musa.yaml: topk_softmax -> [flagos, reference]) instead of
    importing the FlagGems backend directly.

    vLLM 0.32 passes ``is_padding`` (a padding-row mask) and
    ``e_score_correction_bias``; the dispatched kernels implement neither
    argument, so both are accepted and ignored. Padded rows are discarded by
    the caller, so only the bias needs a warning: dropping it changes which
    experts get routed to.

    TODO: remove once MUSA ships a compiled _moe_C extension.
    """
    try:
        from vllm_fl.dispatch import call_op
    except Exception as exc:
        logger.warning(
            "patch_moe_topk_softmax_for_musa: cannot import "
            "dispatch call_op — MoE models will fail on MUSA: %s", exc)
        return

    def _topk_softmax_musa(
        topk_weights,
        topk_ids,
        token_expert_indices,
        gating_output,
        renormalize=False,
        e_score_correction_bias=None,
        is_padding=None,
    ):
        # Delegate to the dispatch system which resolves the best available
        # implementation based on musa.yaml op_backends configuration.
        # The dispatch call modifies topk_weights/topk_ids in-place.
        # Must return (topk_weights, topk_ids) to match vllm_topk_softmax
        # signature which callers unpack as: topk_weights, topk_ids = topk_func(...)
        if e_score_correction_bias is not None:
            global _moe_bias_warned
            if not _moe_bias_warned:
                _moe_bias_warned = True
                logger.warning(
                    "MUSA topk_softmax ignores e_score_correction_bias: the "
                    "dispatched kernel has no bias-aware expert selection, so "
                    "routed experts are chosen without the correction bias."
                )
        call_op(
            "topk_softmax",
            topk_weights,
            topk_ids,
            token_expert_indices,
            gating_output,
            renormalize,
        )
        return topk_weights, topk_ids

    # ``vllm_topk_softmax`` resolves ``vllm._custom_ops.topk_softmax`` at call
    # time. Patching that leaf module is the robust path: the router modules
    # below import ``vllm.model_executor.layers.utils`` and can be reached
    # while it is still initializing (circular import), which used to leave the
    # patch unapplied and broke MoE models.
    custom_ops_patched = False
    try:
        import vllm._custom_ops as _vllm_ops

        _vllm_ops.topk_softmax = _topk_softmax_musa
        custom_ops_patched = True
    except Exception as exc:
        logger.warning(
            "patch_moe_topk_softmax_for_musa: cannot patch "
            "vllm._custom_ops.topk_softmax: %s", exc)

    _router_modules = [
        "vllm.model_executor.layers.fused_moe.router.fused_topk_router",
        "vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router",
    ]
    patched = []
    for mod_name in _router_modules:
        try:
            import importlib
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "vllm_topk_softmax"):
                mod.vllm_topk_softmax = _topk_softmax_musa
                patched.append(mod_name.split(".")[-1])
        except Exception as exc:
            # Harmless once ``vllm._custom_ops`` is patched: the router wrapper
            # forwards to it. Only surface this when nothing was patched.
            logger.debug(
                "patch_moe_topk_softmax_for_musa: skipped %s: %s",
                mod_name, exc)

    if custom_ops_patched:
        patched.insert(0, "vllm._custom_ops")
    if patched:
        logger.info(
            "Patched vllm_topk_softmax for MUSA (via dispatch) in: %s",
            ", ".join(patched))
    else:
        logger.warning(
            "patch_moe_topk_softmax_for_musa: no call site patched — "
            "MoE models will fail on MUSA")


def patch_triton_mtgpu_alias_for_musa():
    """Alias triton.backends.mtgpu -> triton.backends.mthreads.

    flagtree >= 3.6 renamed the mthreads backend from ``mtgpu`` to
    ``mthreads``.  torch_musa's inductor code still imports from the old
    ``triton.backends.mtgpu`` namespace (e.g.
    ``torch_musa/_inductor/utils.py`` does
    ``from triton.backends.mtgpu.musa_testing import do_bench``).

    We insert ``mtgpu`` as an alias in ``sys.modules`` and as an attribute
    on ``triton.backends`` so both attribute access and import statements
    work transparently.  We also create a ``musa_testing`` stub module that
    exposes ``do_bench`` from ``triton.testing`` so that torch_musa inductor
    code that benchmarks kernels continues to work when flagtree no longer
    ships ``triton.backends.mtgpu.musa_testing``.

    TODO: remove once torch_musa updates its inductor code to use
    ``triton.backends.mthreads`` and the current triton.testing API.
    """
    try:
        import sys
        import types
        import triton.backends as _tb

        # ------------------------------------------------------------------ #
        # 1. Alias triton.backends.mtgpu -> triton.backends.mthreads          #
        # ------------------------------------------------------------------ #
        if not hasattr(_tb, "mtgpu"):
            if hasattr(_tb, "mthreads"):
                _tb.mtgpu = _tb.mthreads
                parent = sys.modules.get("triton.backends.mthreads")
                if parent is not None:
                    sys.modules.setdefault("triton.backends.mtgpu", parent)
                    for k, v in list(sys.modules.items()):
                        if k.startswith("triton.backends.mthreads."):
                            alias = k.replace(
                                "triton.backends.mthreads.",
                                "triton.backends.mtgpu.",
                                1,
                            )
                            sys.modules.setdefault(alias, v)
                logger.info(
                    "Aliased triton.backends.mtgpu -> triton.backends.mthreads "
                    "(torch_musa inductor compatibility)")
            else:
                logger.debug(
                    "patch_triton_mtgpu_alias_for_musa: "
                    "triton.backends.mthreads not found, skipping alias")

        # ------------------------------------------------------------------ #
        # 2. Create triton.backends.mtgpu.musa_testing stub if missing        #
        # ------------------------------------------------------------------ #
        stub_key = "triton.backends.mtgpu.musa_testing"
        if stub_key not in sys.modules:
            # Try to get do_bench from triton.testing (always present)
            try:
                from triton.testing import do_bench as _do_bench
            except ImportError:
                _do_bench = None

            stub = types.ModuleType(stub_key)
            if _do_bench is not None:
                stub.do_bench = _do_bench
            sys.modules[stub_key] = stub

            # Also expose as attribute on the mtgpu package if it exists
            mtgpu_mod = sys.modules.get("triton.backends.mtgpu")
            if mtgpu_mod is not None:
                mtgpu_mod.musa_testing = stub

            logger.info(
                "Created triton.backends.mtgpu.musa_testing stub "
                "(do_bench -> triton.testing.do_bench)")

    except Exception as exc:
        logger.warning(
            "patch_triton_mtgpu_alias_for_musa failed: %s", exc)


def patch_device_config_for_musa():
    """Accept ``torch.device('musa')`` in vllm DeviceConfig on old torch_musa.

    vLLM 0.32 rebuilds the device from the type in
    ``DeviceConfig.__post_init__`` (``self.device = torch.device(device_type)``).
    torch_musa 2.9 accepts the bare ``'musa'`` string; older builds raise
    ``RuntimeError: Device string must not be empty``.

    Only those old builds need a patch, and it must keep the index out of
    ``DeviceConfig.device``: the model loader rebuilds ``torch.device(load_device)``
    and enters it as the default device, so a hard-coded ``musa:0`` puts all
    ranks on card 0 (observed as one 54 GiB card and a stalled ``vllm serve``).

    TODO: remove once the minimum torch_musa build accepts ``'musa'``.
    """
    try:
        import torch
        import torch_musa  # noqa: F401 — registers musa device type with torch
        import vllm.config.device as _dc_mod

        if getattr(_dc_mod.DeviceConfig, "_musa_post_init_patched", False):
            return

        try:
            torch.device("musa")
            return  # this build accepts the bare device string
        except RuntimeError:
            # This build rejects the bare "musa" string; fall back to the
            # (type, index) device object built below.
            pass

        def _musa_device_object() -> torch.device:
            # ``torch.device(type, None)`` builds the unindexed object without
            # parsing the string form that this build rejects.
            try:
                return torch.device("musa", None)
            except Exception as exc:
                raise RuntimeError(
                    "torch_musa is too old for vLLM 0.32: neither "
                    "torch.device('musa') nor torch.device('musa', None) is "
                    "supported. Upgrade torch_musa."
                ) from exc

        _orig_post_init = _dc_mod.DeviceConfig.__post_init__

        def _patched_post_init(self):
            # ``__post_init__`` resolves "auto" to the platform type and then
            # rebuilds the device object, so both inputs hit the bad conversion.
            raw = getattr(self, "device", None)
            if raw in ("auto", "musa"):
                if raw == "auto":
                    from vllm.platforms import current_platform

                    self.device_type = current_platform.device_type
                else:
                    self.device_type = "musa"
                if self.device_type != "musa":
                    _orig_post_init(self)
                    return
                self.device = _musa_device_object()
                return
            _orig_post_init(self)

        _dc_mod.DeviceConfig.__post_init__ = _patched_post_init
        _dc_mod.DeviceConfig._musa_post_init_patched = True
        logger.info(
            "Patched DeviceConfig.__post_init__ for MUSA "
            "(torch.device('musa') is rejected by this torch_musa build)")
    except Exception as exc:
        logger.warning(
            "patch_device_config_for_musa failed: %s", exc)


def patch_musa_vision_rotary_layout():
    """Materialize strided rotary half views before MUSA broadcast products."""
    try:
        import torch
        from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

        original = ApplyRotaryEmb.forward_native
    except Exception as exc:
        # Optional patch: a moved module or renamed attribute must not abort the
        # remaining patches in ``apply_musa_patches``.
        logger.warning("patch_musa_vision_rotary_layout failed: %s", exc)
        return

    if getattr(original, "_musa_rotary_layout_patched", False):
        return

    def forward_native(self, x, cos, sin):
        if x.device.type != "musa":
            return original(self, x, cos, sin)

        origin_dtype = x.dtype
        if self.enable_fp32_compute:
            x = x.float()
        cos = cos.unsqueeze(-2).to(x.dtype)
        sin = sin.unsqueeze(-2).to(x.dtype)
        if self.is_neox_style:
            x1, x2 = torch.chunk(x, 2, dim=-1)
        else:
            x1, x2 = x[..., ::2], x[..., 1::2]

        # Materialize non-contiguous halves before MUSA broadcast products.
        # Keep the rotary math unchanged without querying storage_offset(),
        # whose integer result cannot be traced by Dynamo.
        if not x1.is_contiguous():
            x1 = x1.contiguous()
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        if self.is_neox_style:
            output = torch.cat((o1, o2), dim=-1)
        else:
            output = torch.stack((o1, o2), dim=-1).flatten(-2)
        if self.enable_fp32_compute:
            output = output.to(origin_dtype)
        return output

    forward_native._musa_rotary_layout_patched = True
    ApplyRotaryEmb.forward_native = forward_native


def patch_flag_gems_capture_safe_tuning():
    """Make FlagGems/libentry autotuning safe inside MUSA graph capture.

    ``LibTuner.run`` benchmarks every candidate config with device events and
    synchronizes.  Running those benchmark launches while ``torch.musa.graph``
    is recording aborts the capture with
    "MUSA error: an illegal memory access was encountered"; the tuner surfaces
    it as ``[libentry] config ... failed to compile`` because it catches the
    RuntimeError and keeps benchmarking.

    Under capture, reuse the config already cached for these arguments (or the
    first static config when nothing is cached) and launch it directly, which
    mirrors what triton's own Autotuner does for the single-config case.
    """
    try:
        import importlib

        import torch
        import torch_musa  # noqa: F401 — registers the musa device type

        # NOTE: ``from flag_gems.utils import libentry`` yields the decorator
        # function, because flag_gems/utils/__init__.py re-exports it under the
        # same name and shadows the submodule.
        _libentry = importlib.import_module("flag_gems.utils.libentry")
    except Exception as exc:
        logger.debug(
            "flag_gems libentry unavailable, skipping capture-safe tuning: %s",
            exc)
        return

    tuner_cls = getattr(_libentry, "LibTuner", None)
    if tuner_cls is None or getattr(tuner_cls, "_fl_capture_safe", False):
        return

    _orig_run = tuner_cls.run

    def _run_capture_safe(self, *args, **kwargs):
        if not torch.musa.is_current_stream_capturing():
            return _orig_run(self, *args, **kwargs)

        self.seen_tuned_metas = {}
        self.nargs = dict(zip(self.arg_names, args))
        config = None
        try:
            all_args = {**self.nargs, **kwargs}
            key_args = {k: v for k, v in all_args.items() if k in self.arg_names}
            config = self.cache.get(self.get_key(key_args))
        except Exception:
            config = None
        if config is None:
            configs = list(self.configs)
            config = configs[0] if configs else None
        if config is None:
            self.nargs = None
            # Never autotune inside the captured region: benchmarking syncs the
            # device and aborts the capture. A tuner without cache and without
            # static configs cannot launch anything either, so fail loudly.
            raise RuntimeError(
                "flag_gems LibTuner has no cached or static config to launch "
                "during MUSA graph capture; refusing to benchmark inside the "
                "captured region."
            )

        self.best_config = config
        try:
            if getattr(config, "pre_hook", None) is not None:
                config.pre_hook({**self.nargs, **kwargs, **config.all_kwargs()})
            return self.fn.run(*args, **kwargs, **config.all_kwargs())
        finally:
            self.nargs = None

    tuner_cls.run = _run_capture_safe
    tuner_cls._fl_capture_safe = True
    logger.info(
        "Patched flag_gems LibTuner.run for MUSA graph capture "
        "(no autotune while capturing)")


def patch_flag_gems_disable_flagtune():
    """Stop FlagGems FlagTune from downloading its model bundle on MUSA.

    Adapted operators default to ``TuningMode.COST_MODEL``, so the first tuned
    operator makes ``flag_gems.flagtune.inference.cost_model.run_policy``
    resolve a model bundle through FlagTree. That resolver sets
    ``FLAGTUNE_MODEL_DOWNLOAD_LATEST=1`` and fetches the bundle from the
    FlagTune CDN; this host cannot reach it, so workers block on HTTPS retries
    during startup before falling back.

    ``USE_FLAGTUNE`` is FlagGems' own switch: ``USE_FLAGTUNE=0`` makes
    ``resolve_tuning_mode`` return ``TuningMode.DEFAULT`` for every operator,
    which needs neither a model nor the network.

    Set ``VLLM_FL_MUSA_FLAGTUNE=1`` to keep FlagTune enabled.
    """
    import os

    if os.environ.get("VLLM_FL_MUSA_FLAGTUNE", "0") == "1":
        return
    if os.environ.get("USE_FLAGTUNE") == "0":
        return

    os.environ["USE_FLAGTUNE"] = "0"
    logger.info(
        "Disabled FlagGems FlagTune for MUSA (USE_FLAGTUNE=0, no model "
        "download); set VLLM_FL_MUSA_FLAGTUNE=1 to keep it"
    )
