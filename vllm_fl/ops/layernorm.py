# Copyright (c) 2025 BAAI. All rights reserved.

from typing import Optional, Union
import torch
from vllm.model_executor.layers.layernorm import RMSNorm

from vllm_fl.dispatch import CachedOp

_rms_norm = CachedOp("rms_norm")
_NATIVE_RMSNORM_HIDDEN_SIZES: frozenset[int] = frozenset()


def set_native_rmsnorm_hidden_sizes(hidden_sizes=()) -> None:
    """Route selected RMSNorm hidden sizes through vLLM's native IR op.

    This lets a validated model profile keep an upstream torch.compile fusion
    shape (for example, head-wise q/k RMSNorm fused with RoPE) while other
    RMSNorm shapes continue through the FlagGems dispatch route.
    """
    global _NATIVE_RMSNORM_HIDDEN_SIZES
    _NATIVE_RMSNORM_HIDDEN_SIZES = frozenset(int(size) for size in hidden_sizes)


class RMSNormFL(RMSNorm):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        var_hidden_size: Optional[int] = None,
        has_weight: bool = True,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__(hidden_size, eps, var_hidden_size, has_weight, dtype)

    def forward_oot(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if self.hidden_size in _NATIVE_RMSNORM_HIDDEN_SIZES:
            return RMSNorm.forward_native(self, x, residual)
        return _rms_norm(self, x, residual)

    def forward_cuda(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        return self.forward_oot(x, residual)


__all__ = ["RMSNormFL", "set_native_rmsnorm_hidden_sizes"]
