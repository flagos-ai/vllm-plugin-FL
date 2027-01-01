# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Enable the V1 input-prep event when synchronous PP has multiple jobs in flight."""

import hashlib

NATIVE_SHA256 = "7f2890eefca1efe25565bf1c7e5906a87948ae922610a7aaac620b28b46f26aa"


def build_guard(source: bytes, exact_graphs: bool = False) -> str:
    if hashlib.sha256(source).hexdigest() != NATIVE_SHA256:
        raise ValueError("Expected the V1 model runner in the vLLM-MetaX 0.28.0 image")
    native = source.decode()
    before = """        if self.use_async_scheduling:
            self.async_output_copy_stream = torch.cuda.Stream()
            # Blocking (sleep) event to avoid busy-polling the CUDA driver lock;
"""
    after = """        if self.use_async_scheduling:
            self.async_output_copy_stream = torch.cuda.Stream()
        # Synchronous PP still pipelines independent requests. Each physical
        # worker can enter input preparation again while a prior H2D is pending.
        if self.use_async_scheduling or self.parallel_config.pipeline_parallel_size > 1:
            # Blocking (sleep) event to avoid busy-polling the CUDA driver lock;
"""
    if native.count(before) != 1:
        raise ValueError("Cannot identify the expected native staging event setup")
    native = native.replace(before, after)
    if exact_graphs:
        before_dispatch = """            num_tokens_padded, disable_full=use_cascade_attn or has_encoder_output
        )
        num_tokens_padded = batch_descriptor.num_tokens
"""
        after_dispatch = """            num_tokens_padded, disable_full=use_cascade_attn or has_encoder_output
        )
        # Only replay a capture when the live decode batch fills its bucket.
        # For other shapes request the native eager route with its actual size.
        if (cudagraph_mode == CUDAGraphMode.FULL
                and batch_descriptor.num_tokens != num_tokens
                and self.parallel_config.data_parallel_size == 1):
            cudagraph_mode, batch_descriptor = dispatch_cudagraph(
                num_tokens, disable_full=True
            )
        num_tokens_padded = batch_descriptor.num_tokens
"""
        if native.count(before_dispatch) != 1:
            raise ValueError("Cannot identify the expected V1 graph dispatcher")
        native = native.replace(before_dispatch, after_dispatch)
    return native
