# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the C550 Whisper adapter and launch configuration."""

import importlib.util
import json
import os
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F


def _load(name: str, path: str):
    # Keep CPU tests independent of vLLM's accelerator plugin discovery.
    filename = Path(__file__).resolve().parents[3] / path
    spec = importlib.util.spec_from_file_location(name, filename)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


conv = _load("whisper_conv", "vllm_fl/models/whisper_c550/conv.py")
serve = _load("whisper_serve", "examples/whisper_c550/serve.py")


@pytest.mark.parametrize("shape", [(3, 17), (1, 3, 18), (2, 3, 17)])
@pytest.mark.parametrize("step", [1, 2])
def test_unit_height_convolution_matches_conv1d(shape, step):
    gen = torch.Generator().manual_seed(13)
    x = torch.randn(shape, generator=gen)
    weight = torch.randn(5, 3, 3, generator=gen)
    bias = torch.randn(5, generator=gen)
    expected = F.conv1d(x, weight, bias, stride=step, padding=1)
    actual = conv._as_conv2d(F.conv2d, x, weight, bias, step)
    torch.testing.assert_close(actual, expected)


def _encoder():
    model = nn.Module()
    model.conv1 = nn.Conv1d(128, 1280, 3, padding=1)
    model.conv2 = nn.Conv1d(1280, 1280, 3, stride=2, padding=1)
    return model.eval()


def test_local_replacement_preserves_parameters_and_cpu_fallback():
    encoder = _encoder()
    params = dict(encoder.named_parameters())
    before = F.conv1d
    x = torch.randn(128, 22)[:, ::2]
    with torch.inference_mode():
        expected = encoder.conv2(encoder.conv1(x))
        conv.adapt_encoder(encoder)
        assert isinstance(encoder.conv1, conv._AudioConv)
        assert isinstance(encoder.conv2, conv._AudioConv)
        assert not encoder.conv1.training
        assert F.conv1d is before
        assert set(encoder.state_dict()) == set(params)
        for name, param in encoder.named_parameters():
            assert param is params[name]
        torch.testing.assert_close(encoder.conv2(encoder.conv1(x)), expected)


def test_incompatible_second_layer_keeps_both_originals():
    encoder = _encoder()
    encoder.conv2.stride = (1,)
    original = encoder.conv1, encoder.conv2
    conv.adapt_encoder(encoder)
    assert (encoder.conv1, encoder.conv2) == original


@pytest.fixture
def args(tmp_path, monkeypatch):
    monkeypatch.delenv("VLLM_FL_FLAGOS_WHITELIST", raising=False)
    monkeypatch.setattr(serve, "version", lambda package: "0.32.0+empty")
    for name in (
        "model.safetensors",
        "tokenizer.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "generation_config.json",
    ):
        (tmp_path / name).write_text("{}")
    config = {
        "architectures": ["WhisperForConditionalGeneration"],
        "model_type": "whisper",
        "num_mel_bins": 128,
        "d_model": 1280,
        "encoder_layers": 32,
        "decoder_layers": 32,
        "max_source_positions": 1500,
        "max_target_positions": 448,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    return ["--model-dir", str(tmp_path), "--gpu", "2"]


def test_native_uses_vendor_profile_without_fl(args, monkeypatch, tmp_path):
    monkeypatch.setattr(
        serve,
        "version",
        lambda name: (
            "0.32.0+g0962c87.maca3.9.0.31.torch2.10.0"
            if name == "vllm-metax"
            else "0.32.0+empty"
        ),
    )
    command, env = serve.build_command(
        args + ["--profile", "native", "--trace-dir", str(tmp_path)]
    )
    assert "metax" in env["VLLM_PLUGINS"].split(",")
    assert "fl" not in env["VLLM_PLUGINS"].split(",")
    assert "--disable-custom-all-reduce" not in command
    assert "--profiler-config" in command


def test_launch_selects_only_one_gpu_and_preserves_caller(args, monkeypatch):
    monkeypatch.setenv("VLLM_FL_FLAGOS_BLACKLIST_APPEND", "custom_op")
    original = os.environ.copy()
    cmd, env = serve.build_command(
        args + ["--port", "8033", "--enforce-eager", "--profile", "conv"]
    )
    assert cmd[cmd.index("serve") + 1] == str(Path(args[1]).resolve())
    assert cmd[cmd.index("--port") + 1] == "8033"
    assert cmd[cmd.index("--dtype") + 1] == "float16"
    assert "--enforce-eager" in cmd
    assert env["VLLM_PLUGINS"] == "fl"
    assert env["FL_WHISPER_C550"] == env["VLLM_USE_V2_MODEL_RUNNER"] == "1"
    assert env["MACA_VISIBLE_DEVICES"] == env["CUDA_VISIBLE_DEVICES"] == "2"
    excluded = env["VLLM_FL_FLAGOS_BLACKLIST_APPEND"].split(",")
    assert {"custom_op", "conv1d", "convolution", "stack"} <= set(excluded)
    assert original == dict(os.environ)


def test_reject_wrong_model(args, tmp_path):
    path = tmp_path / "config.json"
    config = json.loads(path.read_text())
    config["num_mel_bins"] = 80
    path.write_text(json.dumps(config))
    with pytest.raises(SystemExit):
        serve.build_command(args)


def test_reject_partial_weights(args, tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"")
    with pytest.raises(SystemExit):
        serve.build_command(args)


def test_reject_incompatible_vllm(args, monkeypatch):
    monkeypatch.setattr(serve, "version", lambda package: "0.24.0")
    with pytest.raises(SystemExit):
        serve.build_command(args)


def test_reject_conflicting_dispatch(args, monkeypatch):
    monkeypatch.setenv("VLLM_FL_FLAGOS_WHITELIST", "conv1d")
    with pytest.raises(SystemExit):
        serve.build_command(args)


@pytest.mark.parametrize(
    "option",
    [
        ["--gpu", "-1"],
        ["--port", "65536"],
        ["--max-num-seqs", "0"],
        ["--max-num-batched-tokens", "1024"],
    ],
)
def test_reject_invalid_limits(args, option):
    with pytest.raises(SystemExit):
        serve.build_command(args + option)


@pytest.mark.parametrize("batch", [(), (1,), (4,)])
def test_full_encoder_shape_without_allocating_weights(batch):
    x = torch.empty((*batch, 128, 3000), device="meta", dtype=torch.float16)
    for channels, step in ((128, 1), (1280, 2)):
        weight = x.new_empty((1280, channels, 3))
        bias = x.new_empty(1280)
        x = conv._as_conv2d(F.conv2d, x, weight, bias, step)
        assert x.shape == (*batch, 1280, 3000 // step)


@pytest.mark.parametrize(
    "vendor,opted_in", [("metax", True), ("metax", False), ("amd", True)]
)
def test_lazy_registration_is_opt_in(monkeypatch, vendor, opted_in):
    import ast
    import sys
    from types import SimpleNamespace

    source = Path(__file__).resolve().parents[3] / "vllm_fl/__init__.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "register_model"
    )
    registered = {}
    monkeypatch.setenv("FL_WHISPER_C550", str(int(opted_in)))
    monkeypatch.setitem(
        sys.modules,
        "vllm.platforms",
        SimpleNamespace(current_platform=SimpleNamespace(device_type="cuda")),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_fl.utils",
        SimpleNamespace(DeviceInfo=lambda: SimpleNamespace(vendor_name=vendor)),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.models",
        SimpleNamespace(
            ModelRegistry=SimpleNamespace(register_model=registered.__setitem__)
        ),
    )
    namespace = dict(
        os=os,
        _register_flagcx_connector=lambda: None,
        register_quant_linear=lambda: None,
        register_router=lambda: None,
        _register_gdn_packed_decode_patch=lambda: None,
    )
    exec(compile(ast.Module([fn], type_ignores=[]), str(source), "exec"), namespace)
    namespace["register_model"]()
    if vendor == "metax" and opted_in:
        assert registered == {
            "WhisperForConditionalGeneration": "vllm_fl.models.whisper_c550:WhisperForConditionalGeneration"
        }
    else:
        assert not registered


def test_default_wc81a(args, monkeypatch):
    monkeypatch.setenv("VLLM_FL_FLAGOS_BLACKLIST_APPEND", "stack")
    _, env = serve.build_command(args)
    assert env["FL_WHISPER_WC81A"] == "1"
    assert env["OMP_NUM_THREADS"] == "16"
    assert "stack" not in env["VLLM_FL_FLAGOS_BLACKLIST_APPEND"].split(",")


wc = _load("whisper_wc81a", "vllm_fl/models/whisper_wc81a.py")


def test_wc81a_registrar_preserves_fallback():
    def stack(tensors, dim):
        return torch.stack(tensors, dim)

    def norm(*args):
        return args

    cfg = (("stack", stack), ("native_layer_norm", norm), ("untouched", stack))
    reg = wc.wc81a_registrar(lambda config: config)(cfg)
    assert reg[2] == cfg[2] and cfg[0][1] is stack
    assert reg[0][1].__name__ == "stack" and reg[1][1].__name__ == "norm"
    x = torch.arange(20).view(5, 4).T
    assert torch.equal(reg[0][1]([x, x], 1), torch.stack([x, x], 1))
    assert reg[1][1](x, (4,))[0] is x
    with pytest.raises(RuntimeError):
        wc.wc81a_registrar(lambda config: config)(cfg[1:])


def test_slot_bounds_layout_and_dtype():
    from types import SimpleNamespace

    def fake(*shape, dtype=torch.float16):
        return SimpleNamespace(
            device="cuda",
            dtype=dtype,
            layout=torch.strided,
            shape=shape,
            ndim=len(shape),
            is_cuda=True,
            is_neg=lambda: False,
            is_conj=lambda: False,
            numel=lambda: shape[0],
        )

    key = fake(6, 20, 64)
    kc = fake(3, 16, 20, 64)

    def check(n, kind=torch.int64, mode="auto"):
        return wc.supports_kv(key, key, kc, kc, fake(n, dtype=kind), mode, torch)

    assert check(0) and check(5) and check(6, torch.int32)
    assert not check(7) and not check(5, torch.float32) and not check(4, mode="fp8")
    kc.shape = (2, 16, 8, 128)
    assert not check(1)
