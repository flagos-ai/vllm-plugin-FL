# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.base_device_communicator import (
    DeviceCommunicatorBase,
)
from vllm.distributed.utils import StatelessProcessGroup


class AscendMiniMaxCommunicator(DeviceCommunicatorBase):
    """Run MiniMax MoE's vLLM gather/scatter manager on the HCCL device group."""

    def __init__(
        self,
        cpu_group: dist.ProcessGroup,
        device: torch.device | None = None,
        device_group: dist.ProcessGroup | None = None,
        unique_name: str = "",
        global_ranks: list[int] | None = None,
        global_world_size: int | None = None,
        tcp_store_group: StatelessProcessGroup | None = None,
        use_all2all: bool = False,
    ):
        super().__init__(
            cpu_group,
            device,
            device_group,
            unique_name,
            global_ranks,
            global_world_size,
            use_all2all=use_all2all,
        )
        if self.use_all2all:
            from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager

            self.all2all_manager = AgRsAll2AllManager(cpu_group, tcp_store_group)

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        return super().all_reduce(input_.clone(memory_format=torch.contiguous_format))

    def _check_sizes(self, sizes):
        if len(sizes) != self.world_size or any(size < 0 for size in sizes):
            raise ValueError("Expected a nonnegative token count for every rank")

    def all_gatherv(self, input_, dim=0, sizes=None):
        if dim != 0:
            raise NotImplementedError("Only dim=0 all-gatherv is supported")
        tensors = [input_] if isinstance(input_, torch.Tensor) else input_
        if sizes is not None:
            self._check_sizes(sizes)
            if any(t.shape[0] != sizes[self.rank_in_group] for t in tensors):
                raise ValueError("Input rows must match the local rank's token count")

        def gather(tensor):
            rows = tensor.shape[0]
            if sizes is None or min(sizes) == max(sizes):
                if tensor.numel() == 0:
                    return tensor.new_empty((rows * self.world_size, *tensor.shape[1:]))
                return self.all_gather(tensor.contiguous(), dim=0)
            width = max(sizes)
            padded = tensor.new_zeros((width, *tensor.shape[1:]))
            padded[:rows].copy_(tensor)
            if padded.numel() == 0:
                return tensor.new_empty((sum(sizes), *tensor.shape[1:]))
            gathered = self.all_gather(padded, dim=0)
            return torch.cat(
                [
                    gathered.narrow(0, rank * width, size)
                    for rank, size in enumerate(sizes)
                ]
            )

        outputs = [gather(tensor) for tensor in tensors]
        return outputs[0] if isinstance(input_, torch.Tensor) else outputs

    def reduce_scatterv(self, input_, dim=-1, sizes=None):
        return self._reduce_scatterv(input_, dim, sizes, None)

    def reduce_scatterv_into_output(self, input_, output, dim=-1, sizes=None):
        return self._reduce_scatterv(input_, dim, sizes, output)

    def _reduce_scatterv(self, input_, dim, sizes, output):
        tensor = input_.movedim(dim, 0)
        rows = tensor.shape[0]
        if sizes is None:
            if rows % self.world_size:
                raise ValueError("Input rows must divide evenly across ranks")
            sizes = [rows // self.world_size] * self.world_size
        self._check_sizes(sizes)
        if sum(sizes) != rows:
            raise ValueError("Input rows must equal the sum of per-rank token counts")
        local_rows = sizes[self.rank_in_group]
        shape = (local_rows, *tensor.shape[1:])
        if output is not None and (
            dim % input_.ndim != 0
            or output.shape != shape
            or output.dtype != tensor.dtype
            or output.device != tensor.device
            or not output.is_contiguous()
        ):
            raise ValueError("Expected a contiguous matching output for dim=0")

        width = max(sizes)
        if min(sizes) == width:
            packed = tensor.contiguous()
            result = output if output is not None else tensor.new_empty(shape)
        else:
            blocks = tensor.new_zeros((self.world_size, width, *tensor.shape[1:]))
            for block, chunk in zip(blocks.unbind(0), tensor.split(sizes)):
                block[: chunk.shape[0]].copy_(chunk)
            packed = blocks.flatten(0, 1)
            result = tensor.new_empty((width, *tensor.shape[1:]))
        if packed.numel():
            dist.reduce_scatter_tensor(result, packed, group=self.device_group)
        if output is not None:
            if result is not output:
                output.copy_(result[:local_rows])
            return output
        return result[:local_rows].movedim(0, dim).contiguous()

    def dispatch_router_logits(
        self,
        hidden_states,
        router_logits,
        is_sequence_parallel=False,
        extra_tensors=None,
    ):
        return self.all2all_manager.dispatch_router_logits(
            hidden_states, router_logits, is_sequence_parallel, extra_tensors
        )

    def dispatch(
        self,
        hidden_states,
        topk_weights,
        topk_ids,
        is_sequence_parallel=False,
        extra_tensors=None,
    ):
        return self.all2all_manager.dispatch(
            hidden_states, topk_weights, topk_ids, is_sequence_parallel, extra_tensors
        )

    def combine(self, hidden_states, is_sequence_parallel=False):
        return self.all2all_manager.combine(hidden_states, is_sequence_parallel)

    def combine_into_output(self, hidden_states, output, is_sequence_parallel=False):
        return self.all2all_manager.combine_into_output(
            hidden_states, output, is_sequence_parallel
        )
