"""Set launch parameters for upstream DiffKV kernels on MetaX C550."""

import os
import threading
from functools import wraps

from vllm.logger import init_logger

logger = init_logger(__name__)
attention_logger = init_logger("vllm." + __name__)

# Keep the existing eight-warp cap for cache writes and the general launch option.
_C550_MAX_WARPS = 8
_ATTN_WARPS_ENV = "FLAGGEMS_VLLM_MIMO_ATTN_NUM_WARPS"
_ATTN_STAGES_ENV = "FLAGGEMS_VLLM_MIMO_ATTN_NUM_STAGES"
_ATTN_BLOCK_M_ENV = "FLAGGEMS_VLLM_MIMO_ATTN_BLOCK_M"
_ATTN_BLOCK_M64_WARPS_ENV = "FLAGGEMS_VLLM_MIMO_ATTN_BLOCK_M64_WARPS"
_ATTN_BLOCK_M_SCOPE_ENV = "FLAGGEMS_VLLM_MIMO_ATTN_BLOCK_M_SCOPE"
_ATTN_KV_TILE_ENV = "FLAGGEMS_VLLM_MIMO_ATTN_KV_TILE"
_ATTN_KV_TILE_SCOPE_ENV = "FLAGGEMS_VLLM_MIMO_ATTN_KV_TILE_SCOPE"

# The 64-row prefill tile was tuned with four warps on C550.
_ATTN_BLOCK_M_WARPS = {64: 4}


def _block_m_warps():
    raw = os.environ.get(_ATTN_BLOCK_M64_WARPS_ENV)
    if raw is None:
        return _ATTN_BLOCK_M_WARPS
    # The compiled C550 DiffKV kernel allows at most 512 threads (8 warps).
    if raw not in ("1", "2", "4", "8"):
        raise ValueError(f"{_ATTN_BLOCK_M64_WARPS_ENV} must be 1, 2, 4, or 8.")
    return {**_ATTN_BLOCK_M_WARPS, 64: int(raw)}


class _C550DiffKVKernel:
    def __init__(self, kernel, device_api):
        self._kernel = kernel
        self._device_api = device_api

    def __getitem__(self, grid):
        launch = self._kernel[grid]

        @wraps(launch)
        def run(*args, **kwargs):
            requested = kwargs.get("num_warps", 0)
            if requested > _C550_MAX_WARPS:
                key = kwargs["key_ptr"]
                properties = self._device_api.get_device_properties(key.device)
                if "c550" in properties.name.lower():
                    kwargs["num_warps"] = _C550_MAX_WARPS
                    logger.info_once(
                        "Capped MetaX C550 DiffKV cache writer from %d to %d warps.",
                        requested,
                        _C550_MAX_WARPS,
                    )
            return launch(*args, **kwargs)

        return run


class _C550DiffKVAttentionKernel:
    """Override only the main DiffKV attention kernel's launch options."""

    def __init__(self, kernel, device_api, options, block_m, scope, block_m_warps):
        self._kernel = kernel
        self._device_api = device_api
        self._options = options
        self._block_m = block_m
        self._scope = scope
        self._block_m_warps = block_m_warps
        self._logged_paths = set()

    def __getitem__(self, grid):
        default_launch = self._kernel[grid] if self._block_m is None else None

        def run(*args, **kwargs):
            query = kwargs["query_ptr"]
            properties = self._device_api.get_device_properties(query.device)
            if "c550" not in properties.name.lower():
                launch = default_launch if default_launch is not None else self._kernel[grid]
                return launch(*args, **kwargs)

            kwargs.update(self._options)
            is_3d = kwargs["IS_3D"]
            launch_grid = grid
            block_override = False
            if (
                self._block_m is not None
                and not is_3d
                and (self._scope == "prefill_all" or kwargs["SLIDING_WINDOW"] == 0)
            ):
                num_seqs = kwargs["num_seqs"]
                # Packed 2D batches contain at least one query per scheduled request.
                if self._scope == "always" or query.shape[0] > num_seqs:
                    group_size = kwargs["num_queries_per_kv"]
                    if self._block_m < group_size or self._block_m % group_size:
                        raise ValueError(f"{_ATTN_BLOCK_M_ENV} must be a multiple of {group_size}.")
                    block_q = self._block_m // group_size
                    launch_grid = (query.shape[0] // block_q + num_seqs, *grid[1:])
                    kwargs.update(BLOCK_M=self._block_m, BLOCK_Q=block_q)
                    if self._block_m in self._block_m_warps:
                        kwargs["num_warps"] = self._block_m_warps[self._block_m]
                    block_override = True

            launch = default_launch if default_launch is not None else self._kernel[launch_grid]
            if (block_override and not is_3d and kwargs["SLIDING_WINDOW"] == 0
                    and query.shape[0] > kwargs["num_seqs"]):
                from vllm_fl.models.mimo_v2.attention.router64 import issue
                compiled = issue(launch, launch_grid, args, kwargs)
            else:
                compiled = launch(*args, **kwargs)
            path = is_3d if self._block_m is None else (is_3d, block_override)
            if path not in self._logged_paths:
                metadata = compiled.metadata
                attention_logger.info(
                    "MetaX C550 DiffKV attention launched with num_warps=%d, num_stages=%d. IS_3D=%s",
                    metadata.num_warps,
                    metadata.num_stages,
                    is_3d,
                )
                if self._block_m is not None:
                    attention_logger.info(
                        "MetaX C550 DiffKV block scope=%s applied=%s BLOCK_M=%d BLOCK_Q=%d grid=%s.",
                        self._scope,
                        block_override,
                        kwargs["BLOCK_M"],
                        kwargs["BLOCK_Q"],
                        launch_grid,
                    )
                self._logged_paths.add(path)
            return compiled

        return wraps(default_launch)(run) if default_launch is not None else run


class _C550DiffKVDecodeTile:
    """Keep split-KV attention and reduction on the same decode tile.

    Changing the tile can change softmax rounding. The segment count, buffers,
    grids and all 2D launches remain under the upstream launcher's control.
    """

    def __init__(self, kernel, device_api, tile, *, reduction):
        self._kernel = kernel
        self._device_api = device_api
        self._tile = tile
        self._reduction = reduction
        self._logged = False

    def __getitem__(self, grid):
        launch = self._kernel[grid]

        @wraps(launch)
        def run(*args, **kwargs):
            # The reducer only runs on the split-KV path and has no IS_3D flag.
            if not self._reduction and not kwargs["IS_3D"]:
                return launch(*args, **kwargs)
            device = kwargs["output_ptr"].device
            if "c550" not in self._device_api.get_device_properties(device).name.lower():
                return launch(*args, **kwargs)
            previous = kwargs["TILE_SIZE"]
            kwargs["TILE_SIZE"] = self._tile
            compiled = launch(*args, **kwargs)
            if not self._logged:
                attention_logger.info(
                    "C550 DiffKV 3D %s launched TILE_SIZE=%d (upstream=%d) segments=%d grid=%s hash=%s",
                    "reduce" if self._reduction else "main",
                    kwargs["TILE_SIZE"], previous, kwargs["NUM_SEGMENTS_PER_SEQ"],
                    grid, compiled.hash,
                )
                self._logged = True
            return compiled

        return run


def _attention_launch_options():
    options = {}
    if warps := os.environ.get(_ATTN_WARPS_ENV):
        num_warps = int(warps)
        if num_warps not in (1, 2, 4, _C550_MAX_WARPS):
            raise ValueError(f"{_ATTN_WARPS_ENV} must be 1, 2, 4, or 8.")
        options["num_warps"] = num_warps
    if stages := os.environ.get(_ATTN_STAGES_ENV):
        num_stages = int(stages)
        if num_stages <= 0:
            raise ValueError(f"{_ATTN_STAGES_ENV} must be positive.")
        options["num_stages"] = num_stages
    return options


_patch_lock = threading.RLock()


def _require_launch(target, required):
    if not callable(getattr(target, "__getitem__", None)) or not required.issubset(
        getattr(target, "arg_names", ())
    ):
        raise RuntimeError(f"Incompatible DiffKV launch contract, expected {sorted(required)}")


def _mount(changes):
    # Called during initialization, before dispatch or Graph capture.
    touched = []
    try:
        for owner, key, before, after in changes:
            if getattr(owner, key) is not before:
                raise RuntimeError(f"Concurrent change to {key}")
            touched.append((owner, key, before))
            setattr(owner, key, after)
            if getattr(owner, key) is not after:
                raise RuntimeError(f"Failed to publish {key}")
    except BaseException as exc:
        failed = []
        for owner, key, before in reversed(touched):
            try:
                if getattr(owner, key) is not before:
                    setattr(owner, key, before)
                if getattr(owner, key) is not before:
                    failed.append(key)
            except BaseException:
                failed.append(key)
        if failed:
            raise RuntimeError(f"DiffKV rollback failed for {failed}") from exc
        raise


def apply_metax_c550_kv_warps_patch(platform) -> None:
    with _patch_lock:
        _install_validated(platform)


def _install_validated(platform):
    from vllm.v1.attention.ops import triton_reshape_and_cache_flash as cache_ops

    device = platform.torch_device_fn
    if not callable(getattr(device, "get_device_properties", None)):
        raise TypeError("Missing device property API")
    warps = _block_m_warps()
    opts = _attention_launch_options()
    block = None
    scope = "prefill_full"
    if raw := os.environ.get(_ATTN_BLOCK_M_ENV):
        block = int(raw)
        if block not in (16, 32, 64):
            raise ValueError(f"{_ATTN_BLOCK_M_ENV} must be 16, 32, or 64.")
        scope = os.environ.get(_ATTN_BLOCK_M_SCOPE_ENV, "prefill_full")
        if scope not in ("prefill_full", "always", "prefill_all"):
            raise ValueError(f"Invalid {_ATTN_BLOCK_M_SCOPE_ENV}")
    tile = os.environ.get(_ATTN_KV_TILE_ENV)
    if tile is not None:
        if tile not in ("16", "32") or os.environ.get(
            _ATTN_KV_TILE_SCOPE_ENV, "decode_only"
        ) != "decode_only":
            raise ValueError("Invalid decode tile or scope")
        tile = int(tile)
    cache_name = "reshape_and_cache_kernel_flash_diffkv"
    cache = getattr(cache_ops, cache_name)
    has_cache = isinstance(cache, _C550DiffKVKernel)
    _require_launch(cache._kernel if has_cache else cache, {"key_ptr"})
    config = (tuple(sorted(opts.items())), block, scope, tuple(sorted(warps.items())), tile)
    if has_cache and (getattr(cache, "_config", None) != config or cache._device_api != device):
        raise RuntimeError("Cannot change a live DiffKV configuration")
    if not (tile or block or opts):
        if not has_cache:
            staged = _C550DiffKVKernel(cache, device)
            staged._config = config
            _mount([(cache_ops, cache_name, cache, staged)])
        return
    from vllm.v1.attention.ops import triton_unified_attention_diffkv as attn

    main_name = "kernel_unified_attention_diffkv"
    reduce_name = "kernel_reduce_segments_diffkv"
    main = getattr(attn, main_name)
    reduce = getattr(attn, reduce_name) if tile else None
    if has_cache:
        if main is not cache._installed_main or reduce is not cache._installed_reduce:
            raise RuntimeError("Partial or foreign DiffKV installation")
        return
    if isinstance(main, (_C550DiffKVAttentionKernel, _C550DiffKVDecodeTile)) or isinstance(
        reduce, _C550DiffKVDecodeTile
    ):
        raise RuntimeError("Inconsistent DiffKV wrappers")
    required = {"output_ptr", "NUM_SEGMENTS_PER_SEQ", "TILE_SIZE"}
    _require_launch(main, required | {"query_ptr", "IS_3D", "SLIDING_WINDOW",
                     "BLOCK_M", "BLOCK_Q", "num_queries_per_kv", "num_seqs"})
    if tile:
        _require_launch(reduce, required)
    staged = _C550DiffKVKernel(cache, device)
    new_main, new_reduce = main, reduce
    if tile:
        new_main = _C550DiffKVDecodeTile(main, device, tile, reduction=False)
        new_reduce = _C550DiffKVDecodeTile(reduce, device, tile, reduction=True)
    if opts or block:
        new_main = _C550DiffKVAttentionKernel(new_main, device, opts, block, scope, warps)
    staged._config = config
    staged._installed_main = new_main
    staged._installed_reduce = new_reduce
    changes = [(cache_ops, cache_name, cache, staged), (attn, main_name, main, new_main)]
    if tile:
        changes.append((attn, reduce_name, reduce, new_reduce))
    _mount(changes)
