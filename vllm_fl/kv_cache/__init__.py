# Copyright (c) 2026 BAAI. All rights reserved.

"""Access cache layouts across the per-layer KV cache migration."""


def layer_cache_spec(group, layer_name: str):
    """Resolve a layer in a 0.36 group or a legacy uniform/mixed group."""
    if hasattr(group, "kv_cache_specs"):
        return group.kv_cache_specs[layer_name]
    spec = group.kv_cache_spec
    if hasattr(spec, "kv_cache_specs"):
        return spec.kv_cache_specs[layer_name]
    return spec
