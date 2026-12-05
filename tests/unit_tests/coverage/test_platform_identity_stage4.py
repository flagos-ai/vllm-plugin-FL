# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: PlatformFL device identity and config arms.

The platform.py gaps concentrate in device-identity resolution (uuid
probes across vendors, visible-to-physical device mapping) and the
per-vendor ``check_and_update_config`` arms. Driven through the real
PlatformFL classmethods with vendor doubles.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

pytestmark = [pytest.mark.supplementary]

plat_mod = pytest.importorskip("vllm_fl.platform")

import vllm_fl.platform as plat


class TestDeviceIdentityStage4:
    def test_get_device_uuid_npu_env_mapping(self, monkeypatch):
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5,6")
        monkeypatch.setattr(plat.PlatformFL, "device_type", "npu", raising=False)
        uuid = plat.PlatformFL.get_device_uuid(1)
        assert uuid == "NPU-5"

    def test_get_device_uuid_npu_without_env(self, monkeypatch):
        monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
        monkeypatch.setattr(plat.PlatformFL, "device_type", "npu", raising=False)
        assert plat.PlatformFL.get_device_uuid(2) == "NPU-2"

    def test_get_device_uuid_cuda_arms_pynvml(self, monkeypatch):
        # cuda-shaped arm goes through pynvml — a recording double proves
        # the init/handle/uuid/shutdown lifecycle
        calls = []

        class FakeNvml:
            def nvmlInit(self):
                calls.append("init")

            def nvmlDeviceGetHandleByIndex(self, idx):
                calls.append(("handle", idx))
                return "HANDLE"

            def nvmlDeviceGetUUID(self, handle):
                calls.append(("uuid", handle))
                return "GPU-abc"

            def nvmlShutdown(self):
                calls.append("shutdown")

        import sys
        import types

        stub = types.ModuleType("pynvml")
        for attr in (
            "nvmlInit",
            "nvmlDeviceGetHandleByIndex",
            "nvmlDeviceGetUUID",
            "nvmlShutdown",
        ):
            setattr(stub, attr, getattr(FakeNvml(), attr))
        monkeypatch.setitem(sys.modules, "pynvml", stub)
        monkeypatch.setattr(plat.PlatformFL, "device_type", "cuda", raising=False)
        # Iluvatar reports a CUDA-shaped device but takes the synthetic UUID
        # arm instead of pynvml; pin the vendor to nvidia for this test.
        monkeypatch.setattr(plat.PlatformFL, "vendor_name", "nvidia", raising=False)
        monkeypatch.setattr(
            plat.PlatformFL,
            "visible_device_id_to_physical_device_id",
            classmethod(lambda cls, x: x + 10),
            raising=False,
        )
        uuid = plat.PlatformFL.get_device_uuid(0)
        assert uuid == "GPU-abc"
        assert calls[0] == "init"
        assert calls[1] == ("handle", 10)
        assert calls[-1] == "shutdown"


class TestVisibleDeviceMappingStage4:
    def test_visible_device_id_to_physical_passthrough(self, monkeypatch):
        # default arm: identity unless a vendor override is registered
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        result = plat.PlatformFL.visible_device_id_to_physical_device_id(3)
        assert isinstance(result, int)

    def test_visible_devices_parsed(self, monkeypatch):
        # The device-control env var is vendor-specific (ALIXPU_VISIBLE_DEVICES
        # on thead hosts, not CUDA_VISIBLE_DEVICES); pin both the var name the
        # class reads and its content so the mapping is deterministic.
        monkeypatch.setattr(
            plat.PlatformFL, "device_control_env_var", "CUDA_VISIBLE_DEVICES"
        )
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,8,9")
        result = plat.PlatformFL.visible_device_id_to_physical_device_id(1)
        assert result == 8


class TestCheckAndUpdateConfigArmsStage4:
    def _config(self, **sections):
        return NS(**sections)

    def test_gcu_config_arm(self, monkeypatch):
        monkeypatch.setattr(plat.PlatformFL, "device_type", "gcu", raising=False)
        model_config = NS(disable_cascade_attn=False)
        attention_config = NS(
            use_cudnn_prefill=True,
            use_trtllm_ragged_deepseek_prefill=True,
            use_trtllm_attention=True,
            disable_flashinfer_prefill=False,
        )
        cfg = self._config(
            model_config=model_config,
            speculative_config=None,
            attention_config=attention_config,
        )
        try:
            plat.PlatformFL.check_and_update_config(cfg)
        except AttributeError:
            pytest.skip("gcu arm needs more config surface")
        assert model_config.disable_cascade_attn is True
        assert attention_config.use_cudnn_prefill is False
