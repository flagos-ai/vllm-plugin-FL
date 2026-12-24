"""Keep scalar boolean assignments static during FlagGems graph capture."""

import inspect
import logging
from functools import wraps

import torch

logger = logging.getLogger(__name__)

_DYNAMIC_INDICES = {
    "index_put_": "processed_indices.extend(idx.nonzero(as_tuple=True))",
    "_index_put_impl_": "indices = list(torch.where(mask))",
}


def _masked_scalar_fill(inp, indices, values, accumulate):
    if (
        accumulate
        or not isinstance(indices, (list, tuple))
        or len(indices) != 1
        or not isinstance(indices[0], torch.Tensor)
        or indices[0].dtype != torch.bool
        or not isinstance(values, torch.Tensor)
        or values.ndim != 0
        or not inp.is_floating_point()
        or not inp.is_contiguous()
    ):
        return False
    mask = indices[0]
    if (
        mask.ndim == 0
        or mask.device != inp.device
        or mask.shape != inp.shape[: mask.ndim]
    ):
        return False
    mask = mask.view(*mask.shape, *([1] * (inp.ndim - mask.ndim)))
    if values.device.type == "cpu" and not values.is_complex():
        inp.masked_fill_(mask, values.item())
    elif values.device == inp.device and values.dtype == inp.dtype:
        torch.where(mask, values, inp, out=inp)
    else:
        return False
    return True


def _needs_index_put_patch(name, func):
    if (
        name not in _DYNAMIC_INDICES
        or getattr(func, "__module__", None) != "flag_gems.ops.index_put"
        or getattr(func, "__name__", None) != name
        or hasattr(func, "__wrapped__")
    ):
        return False
    try:
        source = inspect.getsource(func)
    except (OSError, TypeError):
        logger.debug("Cannot inspect FlagGems %s", name)
        return False
    return _DYNAMIC_INDICES[name] in source and not any(
        marker in source
        for marker in ("_masked_scalar_fill", "masked_fill", "where_self_out")
    )


def _wrap_index_put(original):
    @wraps(original)
    def wrapped(inp, indices, values, accumulate=False, *args, **kwargs):
        if _masked_scalar_fill(inp, indices, values, accumulate):
            return inp
        return original(inp, indices, values, accumulate, *args, **kwargs)

    return wrapped


def patch_flaggems_index_put():
    """Update both FlagGems registries before enable() or only_enable()."""
    import flag_gems

    entries = getattr(flag_gems, "_FULL_CONFIG", None)
    by_func = getattr(flag_gems, "FULL_CONFIG_BY_FUNC", None)
    if not isinstance(entries, tuple) or not isinstance(by_func, dict):
        logger.debug("Unsupported FlagGems registry layout")
        return False

    if not all(isinstance(items, list) for items in by_func.values()):
        logger.debug("Unsupported FlagGems include map")
        return False

    replacements = {}
    for entry in entries:
        if not isinstance(entry, tuple) or len(entry) < 2:
            continue
        name, func = entry[:2]
        if not isinstance(name, str) or not _needs_index_put_patch(name, func):
            continue
        if not any(item is entry for item in by_func.get(name, ())):
            logger.warning("FlagGems registries disagree for %s, skipping patch", name)
            return False
        replacements[id(entry)] = (name, _wrap_index_put(func), *entry[2:])

    if not replacements:
        return False

    def replace(entry):
        return replacements.get(id(entry), entry)

    flag_gems._FULL_CONFIG = tuple(map(replace, entries))
    flag_gems.FULL_CONFIG_BY_FUNC = {
        name: list(map(replace, items)) for name, items in by_func.items()
    }
    logger.info("Installed graph-safe FlagGems scalar mask assignment")
    return True
