# SPDX-License-Identifier: Apache-2.0
"""Model-local FP16 audio convolutions for the C550 Whisper encoder."""

from collections.abc import Callable

import torch
from torch import Tensor, nn


def _as_conv2d(
    conv2d: Callable[..., Tensor], x: Tensor, weight: Tensor, bias: Tensor, step: int
) -> Tensor:
    """Add a height of one, keeping stride and padding on the time axis."""
    unbatched = x.ndim == 2
    if unbatched:
        x = x.unsqueeze(0)
    y = conv2d(
        x.unsqueeze(-2),
        weight.unsqueeze(-2),
        bias,
        stride=(1, step),
        padding=(0, 1),
        dilation=(1, 1),
        groups=1,
    ).squeeze(-2)
    return y.squeeze(0) if unbatched else y


def _matches(layer: nn.Conv1d, channels: int, step: int) -> bool:
    return (
        type(layer) is nn.Conv1d
        and layer.weight.shape == (1280, channels, 3)
        and layer.bias is not None
        and layer.bias.shape == (1280,)
        and layer.stride == (step,)
        and layer.groups == 1
        and layer.padding_mode == "zeros"
        and layer.padding == (1,)
        and layer.dilation == (1,)
    )


class _AudioConv(nn.Conv1d):
    def __init__(self, source: nn.Conv1d) -> None:
        # Avoid allocating a second set of weights. Keep the original parameters
        # and names so that vLLM's checkpoint loader still sees conv{1,2}.weight.
        super().__init__(
            source.in_channels,
            source.out_channels,
            kernel_size=3,
            stride=source.stride,
            padding=1,
            device="meta",
            dtype=source.weight.dtype,
        )
        self.weight = source.weight
        self.bias = source.bias
        self.train(source.training)

    def forward(self, input: Tensor) -> Tensor:
        bias = self.bias
        if (
            not torch.is_grad_enabled()
            and input.is_cuda
            and input.ndim in (2, 3)
            and input.shape[-2:] == (self.in_channels, 3000)
            and input.numel() > 0
            and bias is not None
            and all(
                t.device == input.device
                and t.dtype == torch.float16
                and t.is_contiguous()
                and not t.is_neg()
                for t in (input, self.weight, bias)
            )
        ):
            from flag_gems import conv2d

            return _as_conv2d(conv2d, input, self.weight, bias, self.stride[0])
        return super().forward(input)


def adapt_encoder(encoder: nn.Module) -> None:
    """Convert the two standard Whisper-large-v3 layers as a pair."""
    if _matches(encoder.conv1, 128, 1) and _matches(encoder.conv2, 1280, 2):
        encoder.conv1 = _AudioConv(encoder.conv1)
        encoder.conv2 = _AudioConv(encoder.conv2)
