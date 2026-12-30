# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""R11 post-load ATen routing in a dedicated, single-model process."""

import inspect

POINTWISE = [
    "abs",
    "neg",
    "sign",
    "sigmoid",
    "tanh",
    "leaky_relu",
    "relu",
    "gelu",
    "silu",
    "sqrt",
    "rsqrt",
    "reciprocal",
    "sin",
    "cos",
    "exp",
    "expm1",
    "log",
    "log1p",
    "ceil",
    "floor",
    "round",
    "trunc",
    "clamp",
    "clamp_",
    "clamp_min",
    "clamp_max",
    "minimum",
    "maximum",
    "where",
    "masked_fill",
    "masked_fill_",
    "gt",
    "ge",
    "lt",
    "le",
    "eq",
    "ne",
    "logical_not",
    "logical_and",
    "logical_or",
    "bitwise_not",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "isinf",
    "isnan",
    "floor_divide",
    "remainder",
    "pow",
    "div",
    "sub",
    "rsub",
    "arange",
    "linspace",
    "triu",
    "tril",
    "flip",
    "roll",
    "index_select",
    "gather",
    "scatter_",
    "cumsum",
    "argmax",
    "amax",
    "amin",
    "any",
    "all",
    "sum",
    "mean",
    "max",
    "min",
    "embedding",
    "constant_pad_nd",
    "reflection_pad1d",
    "repeat_interleave",
    "cat",
]
ARITH = ["add", "add_", "mul", "mul_", "div_", "sub_"]
FACTORIES = [
    "fill_",
    "zero_",
    "full",
    "full_like",
    "ones",
    "ones_like",
    "zeros",
    "zeros_like",
]

EXCLUDE = set(
    [
        "sort",
        "mm",
        "addmm",
        "mul_",
        "zero_",
        "zeros",
        "zeros_like",
        "ones",
        "ones_like",
        "full",
        "full_like",
        "constant_pad_nd",
        "repeat_interleave",
        "masked_fill",
        "cat",
        "gelu",
        "index",
        "fill_",
    ]
)
ADD = set(
    [
        "exponential_",
        "_softmax",
        "_index_put_impl_",
        "mish",
        "elu",
        "linalg_vector_norm",
        "equal",
    ]
)
AUDIO = set(
    [
        "complex",
        "_fft_r2c",
        "_fft_c2r",
        "bmm",
        "upsample_linear1d",
        "masked_fill_",
        "upsample_nearest1d",
        "leaky_relu",
        "unfold_backward",
        "native_layer_norm",
        "logical_not",
        "bitwise_not",
        "neg",
        "silu",
        "add",
        "mul",
        "sum",
        "cumsum",
        "ge",
        "add_",
    ]
)
_RETAIN = []


def requested():
    return (set(POINTWISE + ARITH + FACTORIES) | ADD) - EXCLUDE - AUDIO


def resolve(config, target):
    pairs = {}
    for item in config:
        if not item or len(item) < 2 or not isinstance(item[0], str):
            continue
        key, fn = item[:2]
        if key.split(".")[0] not in target:
            continue
        name = getattr(fn, "__name__", None)
        if name and name != "<lambda>":
            pairs[key] = name
    return pairs


def resolve_include(fg, pairs):
    """Retain all overloads, removing overlap introduced by a broad alias such as softmax."""
    names = sorted(set(pairs.values()))
    config = getattr(fg, "FULL_CONFIG_BY_FUNC", {})
    keys = {name: {row[0] for row in config.get(name, [])} for name in names}
    covered, result = set(), []
    for name in sorted(names, key=lambda n: (-len(keys[n]), n)):
        if keys[name] and keys[name].issubset(covered):
            continue
        covered.update(keys[name])
        result.append(name)
    return sorted(result)


def kernel_table():
    from . import audio, binary, dit, inplace, overlap, reduce, resample

    table = {
        **audio.KERNELS,
        **resample.CUSTOM,
        **dit.CUSTOM,
        **binary.schema_map(),
        **reduce.CUSTOM,
        **inplace.CUSTOM,
        "unfold_backward": overlap.overlap,
    }
    if {k.split(".")[0] for k in table} != AUDIO:
        raise RuntimeError("The acoustic kernels do not match the R11 operator set")
    return table


def install(*, capture=None):
    import flag_gems as fg
    import torch

    from . import audio

    config = getattr(fg, "_FULL_CONFIG", getattr(fg, "FULL_CONFIG", None))
    if not config:
        raise RuntimeError("The R11 profile needs the FlagGems registration table")
    pairs = resolve(config, requested())
    if not pairs:
        raise RuntimeError("No matching FlagGems audio registrations")
    names = resolve_include(fg, pairs)
    table = kernel_table()
    # Keep library objects alive until process exit. Workers and acoustic
    # threads share the same CUDA dispatcher after vLLM graph capture.
    shared = torch.library.Library("aten", "IMPL")
    _RETAIN.extend([shared, getattr(fg, "current_work_registrar", None)])
    if capture is not None:
        shared = capture.instrument(shared)
    kwargs = (
        {"lib": shared} if "lib" in inspect.signature(fg.only_enable).parameters else {}
    )
    fg.only_enable(include=names, **kwargs)
    _RETAIN.append(getattr(fg, "current_work_registrar", None))
    audio.make_twiddles("cuda")
    acoustic = torch.library.Library("aten", "IMPL")
    _RETAIN.append(acoustic)
    if capture is not None:
        acoustic = capture.instrument(acoustic)
    for key, fn in table.items():
        acoustic.impl(key, fn, "CUDA")
    return len(names), len(table)
