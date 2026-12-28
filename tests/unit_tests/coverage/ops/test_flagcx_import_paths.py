# Copyright (c) 2026 BAAI. All rights reserved.

"""The connector uses the device communicator's FlagCX provider."""

import importlib
import sys

import pytest

pytest.importorskip("msgspec")
pytest.importorskip("numpy")
pytest.importorskip("zmq")


@pytest.fixture
def provider(monkeypatch):
    from tests.unit_tests.coverage.distributed._flagcx_stubs import FlagcxStubEnv

    FlagcxStubEnv(monkeypatch).install()
    monkeypatch.setitem(sys.modules, "plugin.interservice.flagcx_wrapper", None)
    monkeypatch.delenv("FLAGCX_LIB_PATH", raising=False)
    monkeypatch.delenv("FLAGCX_PATH", raising=False)
    yield sys.modules["vllm_fl.distributed.device_communicators.flagcx"]
    sys.modules.pop("vllm_fl.distributed.kv_transfer.flagcx_connector", None)


def load_connector():
    return importlib.import_module("vllm_fl.distributed.kv_transfer.flagcx_connector")


def test_wheel_binding_is_shared(provider, monkeypatch, tmp_path):
    from tests.unit_tests.coverage.distributed._flagcx_stubs import (
        VllmConfigDouble,
        make_kv_cache_config,
    )

    monkeypatch.setenv("FLAGCX_PATH", str(tmp_path))
    provider._flagcx_wheel_library = str(tmp_path / "lib" / "libflagcx.so")
    fc = load_connector()
    assert str(tmp_path) not in sys.path
    assert fc.FLAGCXLibrary is provider.FLAGCXLibrary
    # Stop at the native boundary, before creating threads or a network engine.
    provider.FLAGCXLibrary.side_effect = OSError("test wheel")
    with pytest.raises(OSError, match="test wheel"):
        fc.FlagCXConnectorWorker(
            VllmConfigDouble("kv_producer"), "p", make_kv_cache_config()
        )
    provider.FLAGCXLibrary.assert_called_once_with(provider._flagcx_wheel_library)


@pytest.mark.parametrize("missing_library", [False, True])
def test_unavailable_p2p_only_blocks_worker(provider, missing_library):
    from tests.unit_tests.coverage.distributed._flagcx_stubs import (
        VllmConfigDouble,
        make_kv_cache_config,
    )

    if missing_library:
        provider.FLAGCXLibrary = None
    else:
        provider.FLAGCXLibrary.return_value = object()
    fc = load_connector()
    cfg = VllmConfigDouble("kv_consumer")
    caches = make_kv_cache_config()
    scheduler = fc.FlagCXConnectorScheduler(cfg, "d", caches)
    assert scheduler.engine_id == "d"
    with pytest.raises(RuntimeError, match="FlagCX P2P bindings"):
        fc.FlagCXConnectorWorker(cfg, "d", caches)
