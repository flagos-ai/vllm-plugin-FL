# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
from types import SimpleNamespace as NS

import pytest
import torch


@pytest.fixture
def setup(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.metax import kernel_tuning as kt

    names = [
        "gemm_out_ptr",
        "residual_ptr",
        "num_tokens",
        "num_tokens_bucket",
        "hidden_size",
        "hc_hidden_size",
        "BLOCK_H",
    ]
    old, new = [], []

    def run_old(*args, **kwargs):
        old.append((args, kwargs))
        return "old"

    def run_new(*args, **kwargs):
        new.append((args, kwargs))
        if kwargs.get("fail"):
            raise RuntimeError("launch failed")
        return "tiled"

    source = NS(fn=NS(arg_names=names), run=run_old, configs=[], cache={})
    target = NS(arg_names=names + ["TOKEN_TILE"], run=run_new, device_caches={})
    mod = NS(mhc_pre_mm_fuse_kernel=source, mhc_pre_mm_fuse_tiled_kernel=NS(fn=target))
    monkeypatch.setattr(kt, "importlib", NS(import_module=lambda _: mod))
    choice = dict(
        BLOCK_H=1024,
        num_warps=4,
        num_stages=2,
        tiled=dict(min_rows=256, TOKEN_TILE=4, BLOCK_H=512, num_warps=4, num_stages=1),
    )
    return kt, source, target, choice, old, new


def test_qualified_rows_and_small_fallback(setup):
    kt, source, _, choice, old, new = setup
    kt.configure_mhc_pre_tuning(choice)
    wrapped = source.run
    kt.configure_mhc_pre_tuning(choice)
    assert source.run is wrapped
    p, x = NS(dtype=torch.float32), NS(dtype=torch.bfloat16)
    assert source.run(p, x, 4096, 4, 4096, 16384, 1024, grid=(4096,)) == "tiled"
    assert new[-1][0][3] == 0
    assert new[-1][0][-1] == 512
    assert new[-1][1] == dict(TOKEN_TILE=4, grid=(1024,), num_warps=4, num_stages=1)
    for m, h in [(128, 4096), (4096, 2048)]:
        assert source.run(p, x, m, 1, h, 4 * h, 1024) == "old"
    assert len(old) == 2


def test_incompatible_or_late_installation_fails(setup):
    kt, _, target, choice, _, _ = setup
    target.device_caches[0] = {"compiled": object()}
    with pytest.raises(RuntimeError, match="before the first"):
        kt.configure_mhc_pre_tuning(choice)
    target.device_caches.clear()
    target.arg_names = []
    with pytest.raises(RuntimeError, match="incompatible"):
        kt.configure_mhc_pre_tuning(choice)


def test_execution_error_is_not_retried(setup):
    kt, source, _, choice, old, new = setup
    kt.configure_mhc_pre_tuning(choice)
    with pytest.raises(RuntimeError, match="launch failed"):
        source.run(
            NS(dtype=torch.float32),
            NS(dtype=torch.bfloat16),
            378,
            1,
            4096,
            16384,
            1024,
            fail=True,
        )
    assert len(new) == 1 and not old
