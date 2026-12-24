# SPDX-License-Identifier: Apache-2.0
"""Pack small BF16 queries in vLLM's sparse FlashMLA workspace on C550."""

import torch

from vllm.v1.attention.backends.mla.flashmla_sparse import (
    FlashMLASparseBackend,
    FlashMLASparseImpl,
)


def _query_writer(buffer: torch.Tensor):
    if (
        buffer.ndim != 3
        or buffer.shape[1:] != (4, 576)
        or buffer.dtype != torch.bfloat16
        or not buffer.is_cuda
        or torch.cuda.get_device_name(buffer.device) != "MetaX C550"
    ):
        return None

    from vllm_fl.dispatch.capabilities import get_flaggems_vllm_operator
    from vllm_fl.dispatch.policy import get_policy
    from vllm_fl.utils import use_flaggems_op

    name = "concat_mla_q"
    if not use_flaggems_op(name):
        return None
    policy = get_policy()
    order = policy.get_per_op_order(name) or policy.get_default_order()
    if order[0] not in ("flagos", "impl:default.flagos"):
        return None
    writer = get_flaggems_vllm_operator(name)
    return writer if callable(writer) else None


class MacaFlashMLASparseImpl(FlashMLASparseImpl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._writer = _query_writer(self.q_concat_buffer)

    def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
        # The parent already accepts packed queries. Passing it the original
        # workspace view avoids a second concat and keeps padding under vLLM.
        if self._writer is not None and isinstance(q, tuple):
            nope, rope = q
            buffer = self.q_concat_buffer
            if (
                nope.ndim == 3
                and nope.shape[1:] == (4, 512)
                and rope.shape == (nope.shape[0], 4, 64)
                and 1 <= nope.shape[0] <= min(32, buffer.shape[0])
                and nope.dtype == rope.dtype == buffer.dtype
                and nope.device == rope.device == buffer.device
                and nope.stride(-1) == rope.stride(-1) == 1
            ):
                q = buffer[: nope.shape[0]]
                self._writer(nope, rope, q)
        return super().forward_mqa(q, kv_c_and_k_pe_cache, attn_metadata, layer)


class MacaFlashMLASparseBackend(FlashMLASparseBackend):
    """Keep the upstream backend name, cache layout, and metadata builder."""

    @staticmethod
    def get_impl_cls() -> type[MacaFlashMLASparseImpl]:
        return MacaFlashMLASparseImpl
