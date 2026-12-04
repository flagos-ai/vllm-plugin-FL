# Copyright (c) 2026 BAAI. All rights reserved.

"""Pack FLA logical programs into GCU's bounded physical launch grid."""


def gcu_flat_grid(programs: int) -> tuple[int, int]:
    if programs <= 0:
        raise ValueError("FLA launch must contain at least one program")
    x = min(programs, 65535)
    y = (programs + x - 1) // x
    if y > 255:
        raise ValueError(f"FLA launch exceeds GCU grid capacity: {programs}")
    return x, y


def apply_fla_grid_gcu_patch() -> None:
    """Bound chunk_o's grid only; gating is patched by its own module."""
    import vllm.third_party.flash_linear_attention.ops.chunk as chunk
    import vllm.third_party.flash_linear_attention.ops.chunk_o as chunk_o

    from .chunk_o_gcu import chunk_fwd_o

    chunk_o.chunk_fwd_o = chunk_fwd_o
    chunk.chunk_fwd_o = chunk_fwd_o
