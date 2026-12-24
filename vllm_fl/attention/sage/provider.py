"""Independent Sage V1 prefill over paged KV and absolute query offsets."""

import torch

from vllm.config import get_current_vllm_config_or_none
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

from . import sage_attention as sage


class SageWorkspace:
    """Reserve before graph capture and reacquire views for the active microbatch."""

    def __init__(self, heads, dim):
        self.shapes = None
        config = get_current_vllm_config_or_none()
        if config is None or not is_workspace_manager_initialized():
            return
        manager = current_workspace_manager()
        if manager.is_locked():
            return
        capacity = min(
            config.model_config.max_model_len * config.scheduler_config.max_num_seqs,
            sage.SAGE_MAX_WORKSPACE_BYTES // (heads * (dim + 4)),
        )
        if capacity > 0:
            self.shapes = (
                ((capacity, heads, dim), torch.int8),
                ((capacity, heads), torch.float32),
            )
            manager.get_simultaneous(*self.shapes)

    def acquire(self):
        if self.shapes is None:
            return None
        return current_workspace_manager().get_simultaneous(*self.shapes)


class SageAttention:
    """Paged prefill provider shared by graph and eager execution."""

    supports_packed_prefill = False

    def __init__(self, scale, *, version="v1", num_kv_heads=None, head_size=None):
        if version != "v1":
            raise ValueError(f"Unsupported SageAttention version {version!r}")
        self.version = version
        self.scale = scale
        self.workspace = (
            SageWorkspace(num_kv_heads, head_size)
            if num_kv_heads and head_size
            else None
        )

    @staticmethod
    def supported(
        query, key, value, output, block_table, starts, lengths, max_q, max_k
    ):
        return block_table is not None and sage.supported(
            query,
            key,
            value,
            output,
            block_table,
            starts,
            lengths,
            max_q,
            max_k,
            "stream",
        )

    def __call__(
        self, query, key, value, output, block_table, starts, lengths, max_q, max_k
    ):
        if block_table is None:
            raise NotImplementedError("Sage prefill requires paged KV")
        workspace = self.workspace.acquire() if self.workspace is not None else None
        return sage.graph_attention(
            query,
            key,
            value,
            output,
            block_table,
            starts,
            lengths,
            max_q,
            max_k,
            self.scale,
            workspace=workspace,
        )
