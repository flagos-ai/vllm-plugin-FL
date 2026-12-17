# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Static weight layout for the public MetaX INT8 scaled-mm provider."""


def prepare_w8a8_linear_weight(weight):
    # FG mm_w8a8_int8 consumes B[K,N] with contiguous K (B.T contiguous).
    # The checkpoint is already [N,K]; keep this storage instead of copying
    # it to row-major [K,N] and transposing it back at every model step.
    return weight.contiguous().t()
