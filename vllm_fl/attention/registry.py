"""Lazy FL attention providers and optional graph backends."""

from vllm.v1.attention.backends.registry import (
    MambaAttentionBackendEnum,
    register_backend,
)

ALIASES = {"sage_v1": "sage"}
PROVIDERS = {"sage": "vllm_fl.attention.sage.backend.select_sage"}


def register_full_graph_gdn():
    backend = MambaAttentionBackendEnum.GDN_ATTN
    if not backend.is_overridden():
        register_backend(
            backend, "vllm_fl.attention.gdn.GDNAttentionBackendFL", is_mamba=True
        )
        from vllm.v1.attention.selector import _cached_get_mamba_attn_backend

        _cached_get_mamba_attn_backend.cache_clear()
