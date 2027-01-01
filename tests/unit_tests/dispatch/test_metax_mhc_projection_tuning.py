# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest
import torch


def config(tp=8, hidden=4096):
    return NS(
        model_config=NS(
            hf_text_config=NS(model_type="glm5_next_text", hidden_size=hidden)
        ),
        parallel_config=NS(tensor_parallel_size=tp, pipeline_parallel_size=1),
    )


@pytest.fixture
def setup(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.metax import kernel_tuning as kt

    calls = []

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        if kwargs.get("fail"):
            raise RuntimeError("launch failed")
        return "ok"

    k = NS(
        run=original,
        arg_names=["X", "W", "P", "rows", "BLOCK_M", "SPLITS"],
        device_caches={},
    )
    choice = dict(min_rows=256, BLOCK_M=64, num_warps=4, num_stages=1)
    monkeypatch.setattr(
        kt,
        "get_effective_config",
        lambda: {"kernel_launch_configs": {"mhc_projection": choice}},
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "MetaX C550")
    monkeypatch.setattr(
        kt, "importlib", NS(import_module=lambda _: NS(_hc4_fp32_partials=k))
    )
    return kt, k, choice, calls, original


@pytest.mark.parametrize("cfg", [config(tp=4), config(hidden=2048)])
def test_scope_keeps_other_models(setup, cfg):
    kt, k, _, _, original = setup
    assert not kt.configure_mhc_projection(cfg)
    assert k.run is original


def test_row_tile_only_and_idempotence(setup):
    kt, k, _, calls, original = setup
    assert kt.configure_mhc_projection(config())
    wrapped = k.run
    assert kt.configure_mhc_projection(config()) and k.run is wrapped
    x, w = NS(dtype=torch.bfloat16), NS(dtype=torch.float32)
    k.run(x, w, None, 4096, 16, 64, grid=(256, 64), num_warps=2, num_stages=2)
    assert calls[-1][0][4:] == (64, 64)
    assert calls[-1][1] == dict(grid=(64, 64), num_warps=4, num_stages=1)
    for rows, splits, dtype in [
        (128, 64, torch.bfloat16),
        (4096, 32, torch.bfloat16),
        (4096, 64, torch.float32),
    ]:
        k.run(NS(dtype=dtype), w, None, rows, 16, splits, grid=(9, 9))
        assert calls[-1][0][4] == 16
        assert calls[-1][1] == dict(grid=(9, 9))


def test_api_lifecycle_and_execution_errors(setup):
    kt, k, choice, calls, original = setup
    k.device_caches[0] = {"compiled": object()}
    with pytest.raises(RuntimeError, match="before the first"):
        kt.configure_mhc_projection(config())
    assert k.run is original
    k.device_caches.clear()
    k.arg_names = []
    with pytest.raises(RuntimeError, match="incompatible"):
        kt.configure_mhc_projection(config())
    k.arg_names = ["X", "W", "P", "rows", "BLOCK_M", "SPLITS"]
    kt.configure_mhc_projection(config())
    with pytest.raises(RuntimeError, match="launch failed"):
        k.run(
            NS(dtype=torch.bfloat16),
            NS(dtype=torch.float32),
            None,
            4096,
            16,
            64,
            fail=True,
        )
    assert len(calls) == 1
