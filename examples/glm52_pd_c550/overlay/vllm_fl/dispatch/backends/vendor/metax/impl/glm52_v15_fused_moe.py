# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Adapted from vLLM fused_moe/fused_moe.py (via FlagGems). Only the fused_moe
# kernel and its launcher are kept, with an INTERLEAVED_W13 layout argument
# for the GLM-5.2 W13 layout used by the mctlass SwiGLU epilogue.

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def write_zeros_to_output(
    c_ptr,
    stride_cm,
    stride_cn,
    pid_n,
    N,
    offs_token,
    token_mask,
    BLOCK_SIZE_M,
    BLOCK_SIZE_N,
    compute_type,
):
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=compute_type)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


@triton.jit
def fused_moe_kernel(
    # Pointers to matrices
    a_ptr,
    b_ptr,
    c_ptr,
    b_bias_ptr,
    a_scale_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    # Matrix dimensions
    N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_ask,
    stride_bse,
    stride_bsk,
    stride_bsn,
    stride_bbe,  # bias expert stride
    stride_bbn,  # bias N stride
    # Block size for block-wise quantization
    group_n: tl.constexpr,
    group_k: tl.constexpr,
    naive_block_assignment: tl.constexpr,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    use_fp8_w8a8: tl.constexpr,
    use_int8_w8a8: tl.constexpr,
    use_int8_w8a16: tl.constexpr,
    per_channel_quant: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SWAP_AB: tl.constexpr,
    K_DIVISIBLE_BY_BLOCK_K: tl.constexpr,
    N_DIVISIBLE_BY_BLOCK_N: tl.constexpr,
    PAIR_GATE_UP_DOT: tl.constexpr,
    DIRECT_SUM: tl.constexpr,
    OUT_TOP_K: tl.constexpr,
    FUSE_SILU: tl.constexpr,
    INTERLEAVED_W13: tl.constexpr,
):
    """Fused MoE kernel: token × expert GEMM with quantization support and optional SiLU fusion."""
    # Map pid to C block (grouped ordering for L2 reuse)
    pid = tl.program_id(axis=0)
    # Adjust N for FUSE_SILU. If fused, the actual output dimension is N // 2
    N_out = N // 2 if FUSE_SILU else N
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N_out, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # Create pointers for first blocks of A and B
    offs = tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + offs
    if not naive_block_assignment:
        offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
    else:
        offs_token = tl.where(
            offs == 0,
            pid_m,  # first element = pid_m
            num_valid_tokens,  # remaining elements = constant
        )
    offs_token = offs_token.to(tl.int64)  # prevent int32 overflow

    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
    if not N_DIVISIBLE_BY_BLOCK_N:
        offs_bn = offs_bn % N_out
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_base = a_ptr + (offs_token[:, None] // top_k * stride_am)

    if FUSE_SILU and PAIR_GATE_UP_DOT:
        if off_experts == -1:
            write_zeros_to_output(
                c_ptr,
                stride_cm,
                stride_cn,
                pid_n,
                N_out,
                offs_token,
                token_mask,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
                compute_type,
            )
            return

        offs_pair = tl.arange(0, BLOCK_SIZE_N * 2).to(tl.int64)
        offs_pair_bn = tl.where(
            offs_pair < BLOCK_SIZE_N,
            pid_n * BLOCK_SIZE_N + offs_pair,
            N_out + pid_n * BLOCK_SIZE_N + offs_pair - BLOCK_SIZE_N,
        )
        if INTERLEAVED_W13:
            pair_logical = pid_n * BLOCK_SIZE_N + offs_pair % BLOCK_SIZE_N
            offs_pair_bn = pair_logical * 2 + (offs_pair >= BLOCK_SIZE_N)
        a_ptrs = a_base + offs_k[None, :] * stride_ak
        b_pair_ptrs = (
            b_ptr
            + off_experts * stride_be
            + (offs_k[:, None] * stride_bk + offs_pair_bn[None, :] * stride_bn)
        )
        pair_acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N * 2), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            if K_DIVISIBLE_BY_BLOCK_K:
                a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
                if N_DIVISIBLE_BY_BLOCK_N:
                    b_pair = tl.load(b_pair_ptrs)
                else:
                    b_pair = tl.load(
                        b_pair_ptrs, mask=offs_pair_bn[None, :] < N, other=0.0
                    )
            else:
                k_remaining = K - k * BLOCK_SIZE_K
                a = tl.load(
                    a_ptrs,
                    mask=token_mask[:, None] & (offs_k[None, :] < k_remaining),
                    other=0.0,
                )
                b_pair = tl.load(
                    b_pair_ptrs,
                    mask=(offs_k[:, None] < k_remaining) & (offs_pair_bn[None, :] < N),
                    other=0.0,
                )
            pair_acc += tl.dot(a, b_pair)
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_pair_ptrs += BLOCK_SIZE_K * stride_bk

        if HAS_BIAS:
            pair_bias_ptrs = (
                b_bias_ptr + off_experts * stride_bbe + (offs_pair_bn * stride_bbn)
            )
            pair_bias = tl.load(pair_bias_ptrs, mask=offs_pair_bn < N, other=0.0)
            pair_acc += pair_bias[None, :]

        gate_up = tl.trans(
            tl.reshape(pair_acc, (BLOCK_SIZE_M, 2, BLOCK_SIZE_N)),
            (0, 2, 1),
        )
        gate_acc, up_acc = tl.split(gate_up)
        gate_sig = tl.sigmoid(gate_acc)
        accumulator = (
            gate_acc.to(compute_type)
            * gate_sig.to(compute_type)
            * up_acc.to(compute_type)
        )

    elif FUSE_SILU:
        if INTERLEAVED_W13:
            offs_bn_gate = offs_bn * 2
            offs_bn_up = offs_bn * 2 + 1
        else:
            offs_bn_gate = offs_bn
            offs_bn_up = offs_bn + N_out

        b_expert_base = b_ptr + off_experts * stride_be
        b_ptrs_gate = b_expert_base + (
            offs_k[:, None] * stride_bk + offs_bn_gate[None, :] * stride_bn
        )
        b_ptrs_up = b_expert_base + (
            offs_k[:, None] * stride_bk + offs_bn_up[None, :] * stride_bn
        )

        if use_fp8_w8a8 or use_int8_w8a8:
            if group_k > 0 and group_n > 0:  # block-wise
                a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm
                # Use scalar scale load for hardware broadcast when block size fits within quantization group.
                if group_n >= BLOCK_SIZE_N:
                    offs_bsn_gate_idx = (pid_n * BLOCK_SIZE_N) % N_out // group_n
                    offs_bsn_up_idx = (
                        (pid_n * BLOCK_SIZE_N) % N_out + N_out
                    ) // group_n
                else:
                    offs_bsn_gate_idx = offs_bn_gate // group_n
                    offs_bsn_up_idx = offs_bn_up // group_n
                b_scale_gate_ptrs = (
                    b_scale_ptr
                    + off_experts * stride_bse
                    + offs_bsn_gate_idx * stride_bsn
                )
                b_scale_up_ptrs = (
                    b_scale_ptr
                    + off_experts * stride_bse
                    + offs_bsn_up_idx * stride_bsn
                )
            elif per_channel_quant:  # channel-wise
                b_scale_gate_ptrs = (
                    b_scale_ptr
                    + off_experts * stride_bse
                    + offs_bn_gate[None, :] * stride_bsn
                )
                b_scale_gate = tl.load(b_scale_gate_ptrs)
                b_scale_up_ptrs = (
                    b_scale_ptr
                    + off_experts * stride_bse
                    + offs_bn_up[None, :] * stride_bsn
                )
                b_scale_up = tl.load(b_scale_up_ptrs)
                a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm
                a_scale = tl.load(a_scale_ptrs, mask=token_mask, other=0.0)[:, None]
            else:  # tensor-wise
                a_scale = tl.load(a_scale_ptr)
                b_scale_gate = tl.load(b_scale_ptr + off_experts)
                b_scale_up = b_scale_gate

        # Pass 1: Sequential execution of gate projection to minimize peak register pressure.
        a_ptrs = a_base + offs_k[None, :] * stride_ak
        acc_gate = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            # Eliminate masking overhead when K is perfectly aligned with BLOCK_SIZE_K.
            if K_DIVISIBLE_BY_BLOCK_K:
                a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
                b_gate = tl.load(b_ptrs_gate)
            else:
                k_remaining = K - k * BLOCK_SIZE_K
                a = tl.load(
                    a_ptrs,
                    mask=token_mask[:, None] & (offs_k[None, :] < k_remaining),
                    other=0.0,
                )
                b_gate = tl.load(
                    b_ptrs_gate, mask=offs_k[:, None] < k_remaining, other=0.0
                )

            if use_fp8_w8a8 or use_int8_w8a8:
                if group_k > 0 and group_n > 0:
                    k_start = k * BLOCK_SIZE_K
                    offs_ks = k_start // group_k
                    a_scale = tl.load(
                        a_scale_ptrs + offs_ks * stride_ask, mask=token_mask, other=0.0
                    )
                    b_scale_val = tl.load(b_scale_gate_ptrs + offs_ks * stride_bsk)

                    # Pre-compute combined scale to reduce arithmetic overhead via the associative property.
                    if group_n >= BLOCK_SIZE_N:
                        combined_scale = a_scale[:, None] * b_scale_val
                    else:
                        combined_scale = a_scale[:, None] * b_scale_val[None, :]
                    acc_gate += tl.dot(a, b_gate) * combined_scale
                else:
                    if use_fp8_w8a8:
                        acc_gate = tl.dot(a, b_gate, acc=acc_gate)
                    else:
                        acc_gate += tl.dot(a, b_gate)
            else:
                acc_gate += tl.dot(a, b_gate)

            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs_gate += BLOCK_SIZE_K * stride_bk

        if use_fp8_w8a8 or use_int8_w8a8:
            if group_k > 0 and group_n > 0:
                pass
            elif per_channel_quant:
                acc_gate = acc_gate * a_scale * b_scale_gate
            else:
                acc_gate = acc_gate * a_scale * b_scale_gate

        # Pass 2: Sequential up projection; operand A is reloaded with high L1 hit rate.
        a_ptrs = a_base + offs_k[None, :] * stride_ak
        acc_up = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            # Apply mask elimination during the up projection stage.
            if K_DIVISIBLE_BY_BLOCK_K:
                a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
                b_up = tl.load(b_ptrs_up)
            else:
                k_remaining = K - k * BLOCK_SIZE_K
                a = tl.load(
                    a_ptrs,
                    mask=token_mask[:, None] & (offs_k[None, :] < k_remaining),
                    other=0.0,
                )
                b_up = tl.load(b_ptrs_up, mask=offs_k[:, None] < k_remaining, other=0.0)

            if use_fp8_w8a8 or use_int8_w8a8:
                if group_k > 0 and group_n > 0:
                    k_start = k * BLOCK_SIZE_K
                    offs_ks = k_start // group_k
                    a_scale = tl.load(
                        a_scale_ptrs + offs_ks * stride_ask, mask=token_mask, other=0.0
                    )
                    b_scale_val = tl.load(b_scale_up_ptrs + offs_ks * stride_bsk)

                    # Apply pre-computed scale merging to reduce multiplication overhead.
                    if group_n >= BLOCK_SIZE_N:
                        combined_scale = a_scale[:, None] * b_scale_val
                    else:
                        combined_scale = a_scale[:, None] * b_scale_val[None, :]
                    acc_up += tl.dot(a, b_up) * combined_scale
                else:
                    if use_fp8_w8a8:
                        acc_up = tl.dot(a, b_up, acc=acc_up)
                    else:
                        acc_up += tl.dot(a, b_up)
            else:
                acc_up += tl.dot(a, b_up)

            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs_up += BLOCK_SIZE_K * stride_bk

        if use_fp8_w8a8 or use_int8_w8a8:
            if group_k > 0 and group_n > 0:
                pass
            elif per_channel_quant:
                acc_up = acc_up * a_scale * b_scale_up
            else:
                acc_up = acc_up * a_scale * b_scale_up

        # SiLU activation fusion
        accumulator = tl.fdiv(acc_gate, (1.0 + tl.exp(-acc_gate))) * acc_up

    else:
        if off_experts == -1:
            # Expert not in current EP rank, write zeros
            write_zeros_to_output(
                c_ptr,
                stride_cm,
                stride_cn,
                pid_n,
                N_out,
                offs_token,
                token_mask,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
                compute_type,
            )
            return
        a_ptrs = a_base + offs_k[None, :] * stride_ak
        offs_bn_weight = offs_bn
        if INTERLEAVED_W13:
            offs_bn_weight = tl.where(
                offs_bn < N // 2,
                offs_bn * 2,
                (offs_bn - N // 2) * 2 + 1,
            )
        b_ptrs = (
            b_ptr
            + off_experts * stride_be
            + (offs_k[:, None] * stride_bk + offs_bn_weight[None, :] * stride_bn)
        )

        if use_int8_w8a16:
            b_scale_ptrs = (
                b_scale_ptr + off_experts * stride_bse + offs_bn[None, :] * stride_bsn
            )
            b_scale = tl.load(b_scale_ptrs)

        if use_fp8_w8a8 or use_int8_w8a8:
            if group_k > 0 and group_n > 0:  # block-wise
                a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm
                # Use scalar scale load for hardware broadcast when block size fits within quantization group.
                if group_n >= BLOCK_SIZE_N:
                    offs_bsn = (pid_n * BLOCK_SIZE_N) % N_out // group_n
                else:
                    offs_bsn = offs_bn_weight // group_n
                b_scale_ptrs = (
                    b_scale_ptr + off_experts * stride_bse + offs_bsn * stride_bsn
                )
            elif per_channel_quant:  # channel-wise
                b_scale_ptrs = (
                    b_scale_ptr
                    + off_experts * stride_bse
                    + offs_bn_weight[None, :] * stride_bsn
                )
                b_scale = tl.load(b_scale_ptrs)
                a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm
                a_scale = tl.load(a_scale_ptrs, mask=token_mask, other=0.0)[:, None]
            else:  # tensor-wise
                a_scale = tl.load(a_scale_ptr)
                b_scale = tl.load(b_scale_ptr + off_experts)

        if HAS_BIAS:
            bias_ptrs = b_bias_ptr + off_experts * stride_bbe + offs_bn * stride_bbn
            bias = tl.load(bias_ptrs, mask=(offs_bn < N_out), other=0.0)

        # Accumulate C block in fp32
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        if SWAP_AB:
            accumulator_nm = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)

        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            # Eliminate masking overhead when K is perfectly aligned with BLOCK_SIZE_K.
            if K_DIVISIBLE_BY_BLOCK_K:
                a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
                b = tl.load(b_ptrs)
            else:
                k_remaining = K - k * BLOCK_SIZE_K
                a = tl.load(
                    a_ptrs,
                    mask=token_mask[:, None] & (offs_k[None, :] < k_remaining),
                    other=0.0,
                )
                b = tl.load(b_ptrs, mask=offs_k[:, None] < k_remaining, other=0.0)

            if use_int8_w8a16:
                accumulator = tl.dot(a, b.to(compute_type), acc=accumulator)
            elif use_fp8_w8a8 or use_int8_w8a8:
                if group_k > 0 and group_n > 0:
                    k_start = k * BLOCK_SIZE_K
                    offs_ks = k_start // group_k
                    a_scale = tl.load(
                        a_scale_ptrs + offs_ks * stride_ask, mask=token_mask, other=0.0
                    )
                    if SWAP_AB:
                        b_scale_val = tl.load(b_scale_ptrs + offs_ks * stride_bsk)
                        if group_n >= BLOCK_SIZE_N:
                            combined_scale_nm = b_scale_val * a_scale[None, :]
                        else:
                            combined_scale_nm = b_scale_val[:, None] * a_scale[None, :]
                        accumulator_nm += (
                            tl.dot(tl.trans(b), tl.trans(a)) * combined_scale_nm
                        )
                    else:
                        b_scale_val = tl.load(b_scale_ptrs + offs_ks * stride_bsk)
                        # Pre-compute combined scale to reduce arithmetic overhead via the associative property.
                        if group_n >= BLOCK_SIZE_N:
                            combined_scale = a_scale[:, None] * b_scale_val
                        else:
                            combined_scale = a_scale[:, None] * b_scale_val[None, :]
                        accumulator += tl.dot(a, b) * combined_scale
                else:
                    if use_fp8_w8a8:
                        if SWAP_AB:
                            accumulator_nm = tl.dot(
                                tl.trans(b), tl.trans(a), acc=accumulator_nm
                            )
                        else:
                            accumulator = tl.dot(a, b, acc=accumulator)
                    else:
                        if SWAP_AB:
                            accumulator_nm += tl.dot(tl.trans(b), tl.trans(a))
                        else:
                            accumulator += tl.dot(a, b)
            else:
                if SWAP_AB:
                    accumulator_nm += tl.dot(tl.trans(b), tl.trans(a))
                else:
                    accumulator += tl.dot(a, b)
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs += BLOCK_SIZE_K * stride_bk

        if SWAP_AB:
            accumulator = tl.trans(accumulator_nm)

        # Dequantization
        if use_int8_w8a16:
            accumulator = accumulator * b_scale
        elif (use_fp8_w8a8 or use_int8_w8a8) and not (group_k > 0 and group_n > 0):
            accumulator = accumulator * a_scale * b_scale

        if HAS_BIAS:
            accumulator += bias[None, :]

    # Router weight multiplication (must be in fp32)
    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(
            topk_weights_ptr + offs_token,
            mask=token_mask,
            other=0,
        )
        accumulator *= moe_weight[:, None]

    accumulator = accumulator.to(compute_type)

    # Write back output
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    if DIRECT_SUM:  # noqa: SIM108 - keep the Triton constexpr branch
        offs_c = offs_token // OUT_TOP_K
    else:
        offs_c = offs_token
    c_ptrs = c_ptr + stride_cm * offs_c[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None]
    if not N_DIVISIBLE_BY_BLOCK_N:
        c_mask = c_mask & (offs_cn[None, :] < N_out)
    if DIRECT_SUM:
        # Kernel completion provides the only ordering needed here.
        tl.atomic_add(c_ptrs, accumulator, sem="relaxed", mask=c_mask)
    else:
        tl.store(c_ptrs, accumulator, mask=c_mask)


def invoke_fused_moe_triton_kernel(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    A_scale: torch.Tensor | None,
    B_scale: torch.Tensor | None,
    topk_weights: torch.Tensor | None,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: dict[str, Any],
    compute_type: tl.dtype,
    use_fp8_w8a8: bool = False,
    use_int8_w8a8: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    per_channel_quant: bool = False,
    block_shape: list[int] | None = None,
    B_bias: torch.Tensor | None = None,
    FUSE_SILU: bool = False,
    direct_sum: bool = False,
    out_top_k: int = 1,
) -> None:
    """Launch the fused_moe_kernel Triton kernel."""
    assert topk_weights is not None or not mul_routed_weight
    assert topk_weights is None or topk_weights.stride(1) == 1
    assert sorted_token_ids is None or sorted_token_ids.stride(0) == 1

    if use_fp8_w8a8 or use_int8_w8a8:
        assert B_scale is not None
        assert block_shape is None or triton.cdiv(
            B.size(-2), block_shape[0]
        ) == B_scale.size(-2)
        assert block_shape is None or triton.cdiv(
            B.size(-1), block_shape[1]
        ) == B_scale.size(-1)
    elif use_int8_w8a16 or use_int4_w4a16:
        assert B_scale is not None
        assert block_shape is None or block_shape[0] == 0
    else:
        assert A_scale is None
        assert B_scale is None

    interleaved_w13 = (
        tuple(B.shape) == (256, 256, 6144)
        and use_int8_w8a8
        and per_channel_quant
        and block_shape is None
        and B_bias is None
    )

    M = A.size(0)
    num_tokens = M * top_k
    if sorted_token_ids is not None:
        EM = sorted_token_ids.size(0)
        if A.size(0) < config["BLOCK_SIZE_M"]:
            EM = min(
                sorted_token_ids.size(0), A.size(0) * top_k * config["BLOCK_SIZE_M"]
            )
    else:
        EM = num_tokens * config["BLOCK_SIZE_M"]

    #  FUSE_SILU means B.size(1) contains both Gate and Up. N is halved.
    actual_N = B.size(1) // 2 if FUSE_SILU else B.size(1)
    grid = lambda META: (
        triton.cdiv(EM, META["BLOCK_SIZE_M"])
        * triton.cdiv(actual_N, META["BLOCK_SIZE_N"]),
    )
    HAS_BIAS = B_bias is not None

    config = config.copy()
    config["SPLIT_K"] = 1
    BLOCK_SIZE_K = config.pop("BLOCK_SIZE_K")
    if block_shape is not None:
        BLOCK_SIZE_K = min(BLOCK_SIZE_K, min(block_shape[0], block_shape[1]))

    swap_AB = config.pop("SWAP_AB", False)
    pair_gate_up_dot = config.pop("PAIR_GATE_UP_DOT", False)
    # Force disable SWAP_AB in fusion mode
    if FUSE_SILU:
        swap_AB = False

    fused_moe_kernel[grid](
        A,
        B,
        C,
        B_bias,
        A_scale,
        B_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        B.size(1),  # N
        B.size(2),  # K
        EM,
        num_tokens,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(2),
        B.stride(1),
        C.stride(1),
        C.stride(2),
        A_scale.stride(0) if A_scale is not None and A_scale.ndim == 2 else 0,
        A_scale.stride(1) if A_scale is not None and A_scale.ndim == 2 else 0,
        B_scale.stride(0) if B_scale is not None and B_scale.ndim >= 2 else 0,
        B_scale.stride(2) if B_scale is not None and B_scale.ndim == 3 else 0,
        B_scale.stride(1) if B_scale is not None and B_scale.ndim >= 2 else 0,
        B_bias.stride(0) if B_bias is not None else 0,
        B_bias.stride(1) if B_bias is not None else 0,
        0 if block_shape is None else block_shape[0],
        0 if block_shape is None else block_shape[1],
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=compute_type,
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        per_channel_quant=per_channel_quant,
        naive_block_assignment=(sorted_token_ids is None),
        HAS_BIAS=HAS_BIAS,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        SWAP_AB=swap_AB,
        K_DIVISIBLE_BY_BLOCK_K=(B.size(2) % BLOCK_SIZE_K == 0),
        N_DIVISIBLE_BY_BLOCK_N=(actual_N % config["BLOCK_SIZE_N"] == 0),
        PAIR_GATE_UP_DOT=pair_gate_up_dot,
        DIRECT_SUM=direct_sum,
        OUT_TOP_K=out_top_k,
        FUSE_SILU=FUSE_SILU,
        INTERLEAVED_W13=interleaved_w13,
        **config,
    )
