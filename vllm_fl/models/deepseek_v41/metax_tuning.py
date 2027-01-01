# SPDX-License-Identifier: Apache-2.0
"""Measured operator parameters for the C550 DP8/TP2 and DP2/TP8 deployments."""

import os

USE_C550_DP2_64K_TUNING = (
    os.environ.get("VLLM_FL_METAX_V41_TUNING_PROFILE") == "dp2_64k"
)
USE_C550_DP8_1K_TUNING = os.environ.get("VLLM_FL_METAX_V41_TUNING_PROFILE") in (
    "dp8_1k",
    "dp2_64k",
)
DEFAULT_SCALED_MM = (16, 32, 128)


def native_mla_packing_rows(rows, heads, compressed):
    # Only qualified TP8 packed-decode shapes select the larger gather tile.
    lower = 32 if compressed else 64
    if USE_C550_DP2_64K_TUNING and heads == 8 and lower <= rows <= 128:
        return 16
    return 8


def use_native_mhc_pre(rows):
    # N<=128 is slower and N=256 is within timing noise. Preserve the tuned
    # FlagGems decode path; native pre has a clear gain from N=512 onward.
    return USE_C550_DP2_64K_TUNING and 512 <= rows <= 8192


def use_native_mhc_post(rows):
    return USE_C550_DP2_64K_TUNING and 1 <= rows <= 8192


def use_tf32_mhc_projection(rows):
    return USE_C550_DP2_64K_TUNING and 1 <= rows <= 256


def use_native_grouped_projection(rows, input_width, weight_shape, groups):
    return (
        USE_C550_DP8_1K_TUNING
        and 1 <= rows <= 8192
        and groups == 4
        and input_width == 16384
        and weight_shape == (4096, 4096)
    )


def use_native_fp32_projection(rows, width, channels):
    return (
        USE_C550_DP8_1K_TUNING
        and 1 <= rows <= 8192
        and width == 5120
        and channels in (384, 512, 1024)
    )


def use_native_int8_projection(rows, width, channels):
    """Measured C550 eager-prefill shapes; small decode keeps its tuned path."""
    # The public FG tiled copy retains row-major decode weights while making
    # transient column-major conversion small enough for native wide Q.
    if USE_C550_DP2_64K_TUNING and (width, channels) in (
        (1280, 4096),
        (5120, 576),
        (288, 5120),
    ):
        return 2048 <= rows <= 16384
    return (
        USE_C550_DP8_1K_TUNING
        and 256 <= rows <= 8192
        and (width, channels)
        in (
            (1280, 16384),
            (1280, 4096),
            (5120, 2304),
            (1152, 5120),
            (5120, 1792),
            (2304, 5120),
        )
    )


def bf16_projection_tile(rows, width, channels):
    if (
        USE_C550_DP8_1K_TUNING
        and 1024 <= rows <= 8192
        and width == 5120
        and channels in (384, 512, 1024)
    ):
        return 64, 128, 64
    return DEFAULT_SCALED_MM


def int8_projection_tile(rows, width, channels):
    if USE_C550_DP2_64K_TUNING:
        shape = (width, channels)
        if shape == (288, 5120) and rows in (64, 128, 512, 1024):
            return 32, 64, 32
        if shape == (5120, 576) and rows in (128, 512):
            return 32, 32, 64
        if shape in ((1280, 4096), (288, 5120)):
            if rows <= 128:
                return 16, 64, 64
            return (32, 64, 64) if rows < 1024 else (64, 64, 64)
        if shape == (5120, 576):
            if rows <= 128:
                return DEFAULT_SCALED_MM
            return (16, 64, 64) if rows < 1024 else (32, 64, 64)
    if not USE_C550_DP8_1K_TUNING:
        return DEFAULT_SCALED_MM
    shape = (width, channels)
    if shape not in ((1280, 16384), (1280, 4096), (5120, 2304), (1152, 5120)):
        return DEFAULT_SCALED_MM
    if shape == (1280, 16384) and 512 <= rows < 1024:
        return 64, 64, 64
    if 1024 <= rows <= 8192:
        return 64, 64, 64
    if not 1 <= rows <= 48:
        return DEFAULT_SCALED_MM
    if shape == (1280, 16384) and rows > 16:
        return (32, 64, 64) if rows <= 32 else (64, 64, 64)
    if shape == (5120, 2304):
        return DEFAULT_SCALED_MM if rows <= 16 else (32, 32, 64)
    return 16, 64, 64
