import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch


def test_musa_device_config_is_index_free(monkeypatch):
    pytest.importorskip("torch_musa")

    import vllm.config.device as device_module

    from vllm_fl.dispatch.backends.vendor.musa.patch import (
        patch_device_config_for_musa,
    )

    class DeviceConfig:
        def __init__(self, device):
            self.device = device
            self.__post_init__()

        def __post_init__(self):
            self.device_type = self.device

    monkeypatch.setattr(device_module, "DeviceConfig", DeviceConfig)
    patch_device_config_for_musa()

    config = DeviceConfig("musa")
    assert config.device == torch.device("musa")
    assert config.device.index is None
    assert config.device_type == "musa"

    other = DeviceConfig("cpu")
    assert (other.device, other.device_type) == ("cpu", "cpu")


@pytest.mark.parametrize("device", [None, 0, "musa:0"])
def test_musa_current_stream_propagates_native_error_once(monkeypatch, device):
    from vllm_fl.dispatch.backends.vendor.musa.patch import patch_cuda_stream_for_musa

    error = RuntimeError("native stream query failed")
    current_stream = Mock(side_effect=error)
    torch_musa = ModuleType("torch_musa")
    torch_musa.Stream = type("Stream", (), {})
    streams = ModuleType("torch_musa.core.stream")
    streams.current_stream = current_stream
    streams.set_stream = Mock()
    streams.stream = Mock()
    monkeypatch.setitem(sys.modules, "torch_musa", torch_musa)
    monkeypatch.setitem(sys.modules, "torch_musa.core.stream", streams)
    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    monkeypatch.setattr(torch.cuda, "stream", torch.cuda.stream)
    monkeypatch.setattr(torch.cuda, "set_stream", torch.cuda.set_stream)
    monkeypatch.setattr(torch.cuda, "_musa_stream_patched", False, raising=False)

    torch_utils = ModuleType("vllm.utils.torch_utils")
    monkeypatch.setitem(sys.modules, "vllm.utils.torch_utils", torch_utils)
    monkeypatch.setattr(
        "importlib.import_module", Mock(return_value=ModuleType("empty"))
    )
    if device == "musa:0":
        monkeypatch.setattr(torch, "device", Mock(return_value=Mock(type="musa")))
    patch_cuda_stream_for_musa()

    with pytest.raises(RuntimeError, match="native stream query failed") as raised:
        torch.cuda.current_stream(device)
    assert raised.value is error
    current_stream.assert_called_once_with(device)
