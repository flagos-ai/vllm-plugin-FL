"""Resolve only explicitly configured FL attention providers."""

from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from .config import full_graph_requested, provider_name
from .registry import PROVIDERS, register_full_graph_gdn


def prepare_attention_backend(config):
    """The upstream CUSTOM selector cache omits additional_config."""
    if (
        getattr(getattr(config, "attention_config", None), "backend", None)
        != AttentionBackendEnum.CUSTOM
    ):
        return
    from vllm.v1.attention.selector import _cached_get_attn_backend

    _cached_get_attn_backend.cache_clear()


def resolve_attention_backend(selected, default, selector):
    if selected != AttentionBackendEnum.CUSTOM:
        return default
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    name = provider_name(config)
    if name is None:
        return default
    resolve = resolve_obj_by_qualname(PROVIDERS[name])
    path = resolve(default, selector)
    if (
        path != default
        and full_graph_requested(config)
        and config.model_config.is_hybrid
    ):
        register_full_graph_gdn()
    return path
