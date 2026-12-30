# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from vllm_fl.patches.nvidia_gems import inference_registrar
from vllm_fl.patches.qwen4_vision_norm import _vision_parameters


class _Capture:
    def register_impl(self, key, fn, extra_dispatch_keys=()):
        return fn


class _Worker:
    def __init__(self):
        self.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="qwen4_exp",
                architectures=["Qwen4MoeForConditionalGeneration"],
                vision_config=SimpleNamespace(hidden_size=1152),
                quantization_config=None,
            ),
            dtype=torch.bfloat16,
            quantization=None,
        )


@pytest.mark.parametrize(
    "path,value",
    [
        ("dtype", torch.float16),
        ("quantization", "fp8"),
        ("hf_config.quantization_config", {}),
        ("hf_config.architectures", ["OtherForConditionalGeneration"]),
        ("hf_config.model_type", "other"),
        ("hf_config.vision_config.hidden_size", 1024),
    ],
)
def test_other_configs_keep_original_registration(path, value):
    worker = _Worker()
    target = worker.model_config
    *parents, name = path.split(".")
    for parent in parents:
        target = getattr(target, parent)
    setattr(target, name, value)
    original = torch.ops.aten.native_layer_norm.default
    registrar = inference_registrar(_Capture, worker=worker)()
    assert registrar.register_impl("native_layer_norm", original) is original


def test_only_visual_affine_parameters_match_after_load_and_reload():
    worker = _Worker()
    belongs = _vision_parameters(worker)
    vision = torch.nn.LayerNorm(1152)
    other = torch.nn.LayerNorm(1152)
    assert not belongs(vision.weight, vision.bias)
    model = SimpleNamespace(visual=torch.nn.Sequential(vision), text=other)
    worker.model_runner = SimpleNamespace(model=model)
    assert belongs(vision.weight, vision.bias)
    assert not belongs(vision.weight, other.bias)
    assert not belongs(other.weight, other.bias)
    model.visual = torch.nn.Sequential(other)
    assert not belongs(vision.weight, vision.bias)
    assert belongs(other.weight, other.bias)
    del worker
    assert not belongs(other.weight, other.bias)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.cuda,
    reason="Requires NVIDIA CUDA",
)
@pytest.mark.parametrize("model_type,rows", [("qwen4_moe", 17), ("qwen4_exp", 4096)])
def test_vision_norm_replay(model_type, rows):
    from tests.utils.device_utils import get_backend

    if get_backend() != "nvidia":
        pytest.skip("Requires the FlagGems NVIDIA backend")

    worker = _Worker()
    worker.model_config.hf_config.model_type = model_type
    calls = []
    registrar = inference_registrar(_Capture, worker=worker)()
    fn = registrar.register_impl("native_layer_norm", lambda *args: calls.append(args))
    norm = torch.nn.LayerNorm(1152, device="cuda", dtype=torch.bfloat16)
    worker.model_runner = SimpleNamespace(model=SimpleNamespace(visual=norm))
    gen = torch.Generator().manual_seed(158)

    def features():
        return torch.randn(1, rows, 1152, generator=gen).to("cuda", torch.bfloat16)

    x = features()
    weight, bias = norm.weight, norm.bias

    def run():
        return fn(x, (1152,), weight, bias, 1e-6)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()
    for _ in range(2):
        x.copy_(features())
        graph.replay()
        expected = torch.ops.aten.native_layer_norm.default(
            x, (1152,), weight, bias, 1e-6
        )
        for value, eager, reference in zip(captured, run(), expected):
            torch.testing.assert_close(value, eager, rtol=0, atol=0)
            torch.testing.assert_close(value, reference)
    assert not calls
    for i, (arg, scale, offset) in enumerate(
        [
            (x, weight.detach().clone(), bias),
            (x, weight, None),
            (x.float(), weight, bias),
            (x.transpose(0, 2).contiguous().transpose(0, 2), weight, bias),
            (x[:, :0], weight, bias),
        ],
        start=1,
    ):
        fn(arg, (1152,), scale, offset, 1e-6)
        assert len(calls) == i
        assert calls[-1][0] is arg and calls[-1][-1] == 1e-6
