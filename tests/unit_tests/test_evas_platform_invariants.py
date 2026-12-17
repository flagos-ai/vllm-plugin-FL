# SPDX-License-Identifier: Apache-2.0

"""Pin EVAS/LPU platform invariants in shared upstream-owned modules.

These invariants live inside shared files (``vllm_fl/platform.py`` and
``vllm_fl/worker/model_runner.py``) where a careless upstream merge can drop a
branch silently without triggering an import error.
"""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from vllm.platforms.interface import DeviceCapability

import vllm_fl
from vllm_fl.platform import PlatformFL, dist_backend_dict


def test_dist_backend_dict_maps_lpu_to_zccl():
    assert dist_backend_dict.get("lpu") == "zccl"


def test_pin_memory_available_includes_lpu():
    with patch.object(PlatformFL, "device_type", "lpu"):
        assert PlatformFL.is_pin_memory_available()


def test_use_custom_allreduce_is_off_for_evas():
    for backend in ("flagcx", "nccl", "zccl"):
        with (
            patch.object(PlatformFL, "vendor_name", "evas"),
            patch.object(PlatformFL, "dist_backend", backend),
        ):
            assert not PlatformFL.use_custom_allreduce()

    with (
        patch.object(PlatformFL, "vendor_name", "nvidia"),
        patch.object(PlatformFL, "dist_backend", "nccl"),
    ):
        assert PlatformFL.use_custom_allreduce()
    with (
        patch.object(PlatformFL, "vendor_name", "nvidia"),
        patch.object(PlatformFL, "dist_backend", "flagcx"),
    ):
        assert not PlatformFL.use_custom_allreduce()


def test_supports_fp8_stays_disabled_on_evas_to_preserve_block_kernel_routing():
    """EVAS routes FP8 linear/MoE via dedicated block-FP8 selectors.

    Keeping ``supports_fp8()`` False on EVAS prevents upstream's
    ``PyTorchScaledMMKernel`` from claiming FP8 layers via ``torch._scaled_mm``.
    """
    with patch.object(PlatformFL, "vendor_name", "evas"):
        assert not PlatformFL.supports_fp8()


def test_lpu_compile_backend_stays_eager():
    tree = ast.parse(
        (Path(vllm_fl.__file__).resolve().parent / "platform.py").read_text(
            encoding="utf-8"
        )
    )
    assigns = [
        node
        for node in ast.walk(tree)
        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "simple_compile_backend"
                for t in node.targets
            )
        )
        or (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "simple_compile_backend"
            and node.value is not None
        )
    ]
    assert assigns, "simple_compile_backend assignment disappeared from platform.py"
    for node in assigns:
        value = node.value
        assert isinstance(value, ast.IfExp)
        tested = {
            c.value
            for c in ast.walk(value.test)
            if isinstance(c, ast.Constant) and isinstance(c.value, str)
        }
        assert "lpu" in tested
        assert isinstance(value.body, ast.Constant) and value.body.value == "eager"


def test_get_device_communicator_cls_uses_communicatorfl_for_evas():
    communicator = "vllm_fl.distributed.communicator.CommunicatorFL"
    for backend in ("zccl", "nccl", "flagcx"):
        with (
            patch.object(PlatformFL, "vendor_name", "evas"),
            patch.object(PlatformFL, "dist_backend", backend),
        ):
            assert PlatformFL.get_device_communicator_cls() == communicator


def test_get_device_capability_delegates_to_lpu_device_fn():
    fake_device_fn = SimpleNamespace(get_device_capability=lambda device_id: (9, 0))
    with (
        patch.object(PlatformFL, "device_type", "lpu"),
        patch.object(PlatformFL, "torch_device_fn", fake_device_fn),
    ):
        capability = PlatformFL.get_device_capability(0)

    assert capability == DeviceCapability(9, 0)


def test_lpu_cache_block_size_branch_stays_128():
    src = (Path(vllm_fl.__file__).resolve().parent / "platform.py").read_text(
        encoding="utf-8"
    )
    assert 'elif cls.device_type == "lpu":' in src
    lpu_branch = src.split('elif cls.device_type == "lpu":', 1)[1].split("else:")[0]
    assert "cache_config.block_size = 128" in lpu_branch


def test_model_runner_registers_lpu_graph_capture_and_has_no_early_slot_fill():
    runner = (
        Path(vllm_fl.__file__).resolve().parent / "worker" / "model_runner.py"
    ).read_text(encoding="utf-8")
    assert '("musa", "npu", "lpu")' in runner
    assert "sm.fill_(-1)" not in runner
