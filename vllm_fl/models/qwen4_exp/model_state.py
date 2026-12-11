# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V2 model state for the FL Qwen4Exp PLE path."""

from typing import Any

from vllm.models.qwen4_exp.nvidia.model_state import Qwen4ExpModelState
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.states import RequestState


@triton.jit
def _stage_ple_inputs_kernel(
    request_indices,
    num_computed_tokens,
    all_token_ids,
    query_start_loc,
    out_context,
    out_query_start_loc,
    num_reqs,
    num_reqs_padded,
    INDEX_STRIDE: tl.constexpr,
    COMPUTED_STRIDE: tl.constexpr,
    TOKEN_ROW_STRIDE: tl.constexpr,
    TOKEN_COL_STRIDE: tl.constexpr,
    QUERY_STRIDE: tl.constexpr,
    CONTEXT_SIZE: tl.constexpr,
    CONTEXT_WIDTH: tl.constexpr,
    QUERY_CAPACITY: tl.constexpr,
    EOS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row = i // CONTEXT_WIDTH
    col = i % CONTEXT_WIDTH
    active = row < num_reqs
    req = tl.load(request_indices + row * INDEX_STRIDE, active, 0).to(tl.int64)
    end = tl.load(num_computed_tokens + req * COMPUTED_STRIDE, active, 0)
    position = end.to(tl.int64) + col - CONTEXT_WIDTH
    token = tl.load(
        all_token_ids + req * TOKEN_ROW_STRIDE + position * TOKEN_COL_STRIDE,
        active & (position >= 0),
        EOS,
    )
    tl.store(out_context + i, token, i < CONTEXT_SIZE)

    # The padded query offsets are valid inputs. Beyond them, repeat the last
    # offset so all remaining capacity represents zero-length requests.
    query_index = tl.minimum(i, num_reqs_padded)
    query = tl.load(query_start_loc + query_index * QUERY_STRIDE, i < QUERY_CAPACITY, 0)
    tl.store(out_query_start_loc + i, query, i < QUERY_CAPACITY)


class Qwen4ExpModelStateFL(Qwen4ExpModelState):
    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, Any]:
        if not (self.uses_ngram_embedding and HAS_TRITON and self.ngram_context.is_cuda):
            return super().prepare_inputs(input_batch, req_states)

        model_inputs = MambaHybridModelState.prepare_inputs(self, input_batch, req_states)
        num_reqs_padded = input_batch.num_reqs_after_padding
        query_start_loc = self.ple_query_start_loc
        context = self.ngram_context
        batch_query_start_loc = input_batch.query_start_loc
        computed = req_states.num_computed_tokens.gpu
        token_ids = req_states.all_token_ids.gpu
        block_size = 128
        elements = max(context.numel(), query_start_loc.numel())
        _stage_ple_inputs_kernel[(triton.cdiv(elements, block_size),)](
            input_batch.idx_mapping,
            computed,
            token_ids,
            batch_query_start_loc,
            context,
            query_start_loc,
            input_batch.num_reqs,
            num_reqs_padded,
            INDEX_STRIDE=input_batch.idx_mapping.stride(0),
            COMPUTED_STRIDE=computed.stride(0),
            TOKEN_ROW_STRIDE=token_ids.stride(0),
            TOKEN_COL_STRIDE=token_ids.stride(1),
            QUERY_STRIDE=batch_query_start_loc.stride(0),
            CONTEXT_SIZE=context.numel(),
            CONTEXT_WIDTH=self.ngram_context_len,
            QUERY_CAPACITY=query_start_loc.numel(),
            EOS=self.ngram_eos_token_id,
            BLOCK_SIZE=block_size,
            num_warps=4,
        )
        model_inputs.update(query_start_loc=query_start_loc, ngram_context=context)
        return model_inputs
