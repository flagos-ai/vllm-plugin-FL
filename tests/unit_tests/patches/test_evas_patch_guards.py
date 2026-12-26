# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contract tests for EVAS rotation guards and capture-safe copy checks."""

import sys
import types

import pytest

from vllm_fl.dispatch.backends.vendor.evas.patches import (
    _patch_utils,
    causal_conv1d,
    nonblocking_copy,
)


def _install_fake_module_tree(monkeypatch, name, **attrs):
    """Install a module and its parent packages in ``sys.modules``."""
    parts = name.split(".")
    parent = None
    for index, part in enumerate(parts, start=1):
        prefix = ".".join(parts[:index])
        is_leaf = index == len(parts)
        if is_leaf or prefix not in sys.modules:
            module = types.ModuleType(prefix)
            if not is_leaf:
                module.__path__ = []
            monkeypatch.setitem(sys.modules, prefix, module)
        else:
            module = sys.modules[prefix]
        if parent is not None:
            monkeypatch.setattr(parent, part, module, raising=False)
        parent = module
    for key, value in attrs.items():
        setattr(parent, key, value)
    return parent


@pytest.fixture
def install_fake(monkeypatch):
    """Return a helper that installs fake modules into ``sys.modules``."""

    def install(name, **attrs):
        return _install_fake_module_tree(monkeypatch, name, **attrs)

    return install


def test_causal_conv1d_rejects_unsupported_rotation_args(monkeypatch, install_fake):
    install_fake(
        "vllm.model_executor.layers.mamba.ops.causal_conv1d",
        PAD_SLOT_ID=-1,
        NULL_BLOCK_ID=0,
        causal_conv1d_fn=lambda *args, **kwargs: None,
        causal_conv1d_update=lambda *args, **kwargs: None,
    )
    fn, update = causal_conv1d._wrap()
    rotation = object()
    for kwargs in (
        {"block_idx_first_scheduled_token": rotation},
        {"block_idx_last_scheduled_token": rotation},
        {"initial_state_idx": rotation},
        {"num_computed_tokens": rotation},
        {"block_size_to_align": 64},
    ):
        with pytest.raises(NotImplementedError, match="block-aligned prefill"):
            fn(object(), None, None, None, None, **kwargs)
    for kwargs in (
        {"block_idx_last_scheduled_token": rotation},
        {"initial_state_idx": rotation},
    ):
        with pytest.raises(NotImplementedError, match="block-aligned state"):
            update(object(), None, None, **kwargs)
    with pytest.raises(NotImplementedError, match="speculative rotation"):
        update(object(), None, None, num_accepted_tokens=rotation)


def test_causal_conv1d_requires_provider_on_lpu(monkeypatch, install_fake):
    sentinel = object()
    install_fake(
        "vllm.model_executor.layers.mamba.ops.causal_conv1d",
        PAD_SLOT_ID=-1,
        NULL_BLOCK_ID=0,
        causal_conv1d_fn=lambda *args, **kwargs: sentinel,
        causal_conv1d_update=lambda *args, **kwargs: sentinel,
    )
    fn, update = causal_conv1d._wrap()
    monkeypatch.setattr(causal_conv1d, "_evas_conv_ops", lambda: (None, None))
    lpu_x = types.SimpleNamespace(
        dtype=object(), device=types.SimpleNamespace(type="lpu")
    )
    with pytest.raises(RuntimeError, match="causal_conv1d_fn provider is required"):
        fn(lpu_x, None, None, None, None)
    with pytest.raises(RuntimeError, match="causal_conv1d_update provider is required"):
        update(lpu_x, None, None)

    cpu_x = types.SimpleNamespace(
        dtype=object(), device=types.SimpleNamespace(type="cpu")
    )
    assert fn(cpu_x, None, None, None, None) is sentinel
    assert update(cpu_x, None, None) is sentinel


def test_copy_to_gpu_skips_readback_during_capture(monkeypatch, install_fake):
    capturing = [True]
    readbacks = []

    class FakeTensor:
        copy_ = staticmethod(lambda self, *args, **kwargs: None)
        to = staticmethod(lambda self, *args, **kwargs: None)

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = FakeTensor
    fake_torch.device = type("device", (), {})
    fake_torch.int32 = object()
    fake_torch.int64 = object()
    fake_torch.bool = object()
    fake_torch.lpu = types.SimpleNamespace(
        is_current_stream_capturing=lambda: capturing[0]
    )
    fake_torch.equal = lambda lhs, rhs: readbacks.append((lhs, rhs)) or True
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    install_fake("vllm.logger", init_logger=lambda name: None)

    class Device:
        type = "lpu"

    class View:
        device = Device()
        dtype = fake_torch.int32
        shape = (4,)

        def numel(self):
            return 4

        def cpu(self):
            raise AssertionError("D2H read-back during capture")

    gpu_view = View()
    cpu_view = types.SimpleNamespace()

    def original_copy_to_gpu(self, n=None):
        return "copied"

    class CpuGpuBuffer:
        copy_to_gpu = original_copy_to_gpu

        def __init__(self):
            self.gpu = gpu_view
            self.cpu = cpu_view

    install_fake("vllm.v1.utils", CpuGpuBuffer=CpuGpuBuffer)
    monkeypatch.setattr(_patch_utils, "_UNDO_LOG", [])
    mark = _patch_utils.undo_mark()
    try:
        nonblocking_copy.patch_nonblocking_copy()
        buf = CpuGpuBuffer()
        assert CpuGpuBuffer.copy_to_gpu(buf) == "copied"
        assert readbacks == []
        assert (
            nonblocking_copy._is_verifiable_metadata_copy(
                gpu_view, cpu_view, fake_torch
            )
            is False
        )
        capturing[0] = False
        assert CpuGpuBuffer.copy_to_gpu(buf) == "copied"
        assert readbacks == []
    finally:
        _patch_utils.undo_to(mark)
