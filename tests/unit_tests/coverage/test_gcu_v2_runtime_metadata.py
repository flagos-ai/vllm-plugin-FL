# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contracts for the GCU V2 runtime metadata translation.

``vllm_fl/dispatch/backends/vendor/gcu/v2_runtime.py`` installs two
monkey-patches on Enflame hosts: a scoped ``graph_capture`` that keeps
TorchGCU's thread-local stream cache bound to the native capture, and a
``_populate_metadata`` wrapper that translates the indirect Mamba table
allocations into Triton device addresses before warmup/capture.

The source is loaded standalone; every ``vllm`` module it touches at call
time is answered by a fake module chain. All injected modules, parent
attributes and patch markers are restored by the autouse fixture.
"""

import importlib.util
import sys
from contextlib import contextmanager, suppress
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_SOURCE = _REPOSITORY_ROOT / "vllm_fl/dispatch/backends/vendor/gcu/v2_runtime.py"

_LOADED = False


def _load_under_test():
    """Load ``v2_runtime`` under test once, at test time."""
    global _LOADED, gcu_v2_runtime
    if _LOADED:
        return
    spec = importlib.util.spec_from_file_location("gcu_v2_runtime_under_test", _SOURCE)
    gcu_v2_runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gcu_v2_runtime)
    _LOADED = True


_STUB_ROOTS = ("vllm", "vllm_fl", "torch_gcu", "triton", "flag_gems", "flaggems_vllm")


@pytest.fixture(autouse=True)
def _restore_import_state():
    """Snapshot and restore ``sys.modules`` plus parent attribute links."""
    _load_under_test()
    saved_modules = {
        name: mod
        for name, mod in sys.modules.items()
        if name.split(".")[0] in _STUB_ROOTS
    }
    yield
    for name in [
        name
        for name in list(sys.modules)
        if name.split(".")[0] in _STUB_ROOTS and name not in saved_modules
    ]:
        del sys.modules[name]
    for name, module in saved_modules.items():
        sys.modules[name] = module
    for name, module in list(sys.modules.items()):
        if "." not in name or name.split(".")[0] not in _STUB_ROOTS:
            continue
        parent_name, _, child = name.rpartition(".")
        parent = sys.modules.get(parent_name)
        if parent is not None:
            with suppress(Exception):
                setattr(parent, child, module)


def _install_chain(monkeypatch, dotted, **attributes):
    """Register every level of ``dotted`` and link the parents."""
    parts = dotted.split(".")
    parent = None
    for depth in range(1, len(parts) + 1):
        module = ModuleType(".".join(parts[:depth]))
        monkeypatch.setitem(sys.modules, module.__name__, module)
        if parent is not None:
            monkeypatch.setattr(parent, parts[depth - 1], module, raising=False)
        parent = module
    for name, value in attributes.items():
        setattr(parent, name, value)
    return parent


class _FakeStream:
    def __init__(self, name):
        self.name = name
        self.waits = []

    def wait_stream(self, other):
        self.waits.append(other)


class _FakeDeviceFn:
    """Minimal ``torch_device_fn`` recording stream activity."""

    def __init__(self):
        self.events = []
        self.streams = []
        self.current = _FakeStream("previous")

    def current_stream(self):
        self.events.append("current_stream")
        return self.current

    def Stream(self, device=None):  # noqa: N802 - mirrors torch API
        self.events.append(("Stream", device))
        stream = _FakeStream(f"stream:{device}")
        self.streams.append(stream)
        return stream

    @contextmanager
    def stream(self, stream):
        self.events.append(("enter", stream.name))
        try:
            yield
        finally:
            self.events.append(("exit", stream.name))


def _install_runtime(monkeypatch, device_type="gcu", graph_capture=None):
    device_fn = _FakeDeviceFn()
    current_platform = SimpleNamespace(
        device_type=device_type, torch_device_fn=device_fn
    )
    _install_chain(
        monkeypatch,
        "vllm.platforms",
        current_platform=current_platform,
    )

    captured = []

    class GraphCaptureContext:
        def __init__(self, stream):
            self.stream = stream
            captured.append(stream)

    _install_chain(
        monkeypatch,
        "vllm.distributed.parallel_state",
        GraphCaptureContext=GraphCaptureContext,
    )

    def default_graph_capture(device):
        raise AssertionError("unpatched graph_capture must not be called")

    cudagraph_utils = _install_chain(
        monkeypatch,
        "vllm.v1.worker.gpu",
        cudagraph_utils=SimpleNamespace(
            graph_capture=graph_capture or default_graph_capture
        ),
    )
    cube = cudagraph_utils.cudagraph_utils

    class MambaSpecDecodeGPUContext:
        def __init__(self):
            self.state_base_addrs = torch.tensor([[10, 11], [12, 13]])
            self.block_table_ptrs = torch.tensor([[20, 21]])
            self.aligned_index_block_table_ptrs = torch.tensor([[30]])
            self.is_initialized = True
            self.calls = 0

        def _populate_metadata(self):
            self.calls += 1
            self.is_initialized = True

    _install_chain(
        monkeypatch,
        "vllm.v1.worker.mamba_utils",
        MambaSpecDecodeGPUContext=MambaSpecDecodeGPUContext,
    )

    tls = SimpleNamespace(value="before")
    _install_chain(
        monkeypatch,
        "vllm.utils.torch_utils",
        _current_stream_tls=tls,
    )

    translations = []

    def _device_segment_addresses(flat):
        translations.append(flat.clone())
        return flat

    _install_chain(
        monkeypatch,
        "vllm_fl.dispatch.backends.vendor.gcu.impl.kv_zeroer",
        _device_segment_addresses=_device_segment_addresses,
    )

    gcu_v2_runtime.install_gcu_v2_runtime()
    return SimpleNamespace(
        device_fn=device_fn,
        current_platform=current_platform,
        cudagraph_utils=cube,
        context_cls=MambaSpecDecodeGPUContext,
        tls=tls,
        translations=translations,
        captured=captured,
    )


def test_non_gcu_platform_is_untouched(monkeypatch):
    stub = _install_runtime(monkeypatch, device_type="cuda")

    assert stub.cudagraph_utils.graph_capture.__name__ == "default_graph_capture"
    assert not hasattr(stub.cudagraph_utils.graph_capture, "_fl_gcu_graph")
    assert (
        stub.context_cls._populate_metadata
        is stub.context_cls.__dict__["_populate_metadata"]
    )


def test_graph_capture_scopes_stream_and_restores_tls(monkeypatch):
    stub = _install_runtime(monkeypatch)

    patched = stub.cudagraph_utils.graph_capture
    assert patched._fl_gcu_graph is True
    assert [event for event in stub.device_fn.events if event != "current_stream"] == []

    with patched("gcu:0") as context:
        stream = stub.device_fn.streams[0]
        assert context.stream is stub.captured[0]
        assert context.stream is stream
        assert stub.tls.value is stream
        assert ("enter", stream.name) in stub.device_fn.events

    assert stub.tls.value == "before"
    assert ("exit", stub.device_fn.streams[0].name) in stub.device_fn.events


def test_populate_metadata_translates_three_tables_and_flips_state(monkeypatch):
    stub = _install_runtime(monkeypatch)

    instance = stub.context_cls()
    initial = {
        name: getattr(instance, name).clone()
        for name in (
            "state_base_addrs",
            "block_table_ptrs",
            "aligned_index_block_table_ptrs",
        )
    }

    instance._populate_metadata()

    assert instance.calls == 1
    assert instance.is_initialized is True
    assert len(stub.translations) == 3
    for name, translation in zip(
        (
            "state_base_addrs",
            "block_table_ptrs",
            "aligned_index_block_table_ptrs",
        ),
        stub.translations,
    ):
        assert torch.equal(translation, initial[name].view(torch.uint64).flatten())
        # The wrapper copies the translated addresses back into the table.
        assert torch.equal(getattr(instance, name), initial[name])


def test_populate_metadata_translation_uses_uint64_view(monkeypatch):
    stub = _install_runtime(monkeypatch)

    def _device_segment_addresses(flat):
        stub.translations.append(flat)
        return torch.zeros_like(flat)

    monkeypatch.setattr(
        sys.modules["vllm_fl.dispatch.backends.vendor.gcu.impl.kv_zeroer"],
        "_device_segment_addresses",
        _device_segment_addresses,
    )

    instance = stub.context_cls()
    instance._populate_metadata()

    assert torch.equal(
        instance.block_table_ptrs.view(torch.uint64).flatten(),
        torch.zeros_like(stub.translations[1]),
    )


@pytest.mark.parametrize(
    ("failing_index", "failing_name"),
    [(0, "state_base_addrs"), (1, "block_table_ptrs")],
)
def test_populate_metadata_wraps_translation_failure(
    monkeypatch, failing_index, failing_name
):
    stub = _install_runtime(monkeypatch)

    calls = {"count": 0}

    def _device_segment_addresses(flat):
        index = calls["count"]
        calls["count"] += 1
        if index == failing_index:
            raise RuntimeError("boom")
        return flat

    monkeypatch.setattr(
        sys.modules["vllm_fl.dispatch.backends.vendor.gcu.impl.kv_zeroer"],
        "_device_segment_addresses",
        _device_segment_addresses,
    )

    instance = stub.context_cls()
    with pytest.raises(RuntimeError) as error:
        instance._populate_metadata()

    assert str(error.value) == f"Mamba {failing_name} device-address translation failed"
    assert isinstance(error.value.__cause__, RuntimeError)
    assert instance.is_initialized is False


def test_install_is_idempotent(monkeypatch):
    stub = _install_runtime(monkeypatch)

    patched_capture = stub.cudagraph_utils.graph_capture
    populate_metadata = stub.context_cls._populate_metadata

    gcu_v2_runtime.install_gcu_v2_runtime()

    assert stub.cudagraph_utils.graph_capture is patched_capture
    assert stub.context_cls._populate_metadata is populate_metadata
    assert populate_metadata._fl_gcu_addresses is True


def test_install_keeps_existing_graph_capture_marker(monkeypatch):
    def preexisting(device):
        raise AssertionError("pre-marked graph_capture must be kept")

    preexisting._fl_gcu_graph = True
    stub = _install_runtime(monkeypatch, graph_capture=preexisting)

    assert stub.cudagraph_utils.graph_capture is preexisting
