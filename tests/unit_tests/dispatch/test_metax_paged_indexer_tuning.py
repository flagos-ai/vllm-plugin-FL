# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
from types import SimpleNamespace

import pytest
import torch


def config(tp=8, heads=32, model="glm5_next"):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                model_type=model,
                index_n_heads=heads,
                index_head_dim=128,
            )
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp, pipeline_parallel_size=1
        ),
    )


@pytest.fixture
def tuning(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.metax import kernel_tuning as kt

    calls = []

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        if kwargs.get("fail"):
            raise RuntimeError("execution failed")
        return "launched"

    kernel = SimpleNamespace(
        run=original,
        arg_names=[
            "num_heads",
            "head_dim",
            "NATIVE_FP8",
            "block_size",
            "max_model_len",
            "total_rows",
        ],
        device_caches={},
    )
    choice = {
        "page_size": 32,
        "max_pool_len": 4352,
        "num_warps": 4,
        "num_stages": 1,
        "tiles": {8: 32, 32: 128, 128: 256},
    }
    monkeypatch.setattr(
        kt,
        "get_effective_config",
        lambda: {
            "kernel_launch_configs": {"paged_indexer": choice},
        },
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "MetaX C550")
    monkeypatch.setattr(
        kt,
        "importlib",
        SimpleNamespace(
            import_module=lambda name: SimpleNamespace(_paged_mqa_logits_kernel=kernel)
        ),
    )
    return kt, kernel, choice, calls, original


@pytest.mark.parametrize("cfg", [config(tp=4), config(heads=64), config(model="other")])
def test_unqualified_keeps_original(tuning, cfg):
    kt, kernel, choice, calls, original = tuning
    assert not kt.configure_paged_indexer(cfg)
    assert kernel.run is original


def test_scoped_launch_forwards_and_is_idempotent(tuning):
    kt, kernel, choice, calls, original = tuning
    assert kt.configure_paged_indexer(config())
    wrapper = kernel.run
    assert kt.configure_paged_indexer(config())
    assert kernel.run is wrapper
    assert kernel.run(32, 128, False, 32, 4352, 128, grid=(5, 128)) == "launched"
    assert calls[-1][1] == dict(
        grid=(17, 128), BLOCK_KV=256, NUM_BLOCKS=8, num_warps=4, num_stages=1
    )
    for rows, tile in [
        (1, 32),
        (8, 32),
        (9, 128),
        (32, 128),
        (33, 256),
        (128, 256),
        (257, 256),
    ]:
        kernel.run(
            num_heads=32,
            head_dim=128,
            NATIVE_FP8=False,
            block_size=32,
            max_model_len=4352,
            total_rows=rows,
        )
        assert calls[-1][1]["BLOCK_KV"] == tile
        assert calls[-1][1]["NUM_BLOCKS"] == tile // 32
        assert calls[-1][1]["grid"] == ((4352 + tile - 1) // tile, rows)
    for args in [
        (64, 128, False, 32, 4352, 128),
        (32, 64, False, 32, 4352, 128),
        (32, 128, True, 32, 4352, 128),
        (32, 128, False, 64, 4352, 128),
        (32, 128, False, 32, 17408, 128),
    ]:
        kernel.run(*args, num_warps=4)
        assert calls[-1][1] == dict(num_warps=4)


def test_execution_error_is_not_retried(tuning):
    kt, kernel, choice, calls, original = tuning
    kt.configure_paged_indexer(config())
    with pytest.raises(RuntimeError, match="execution failed"):
        kernel.run(32, 128, False, 32, 4352, 128, fail=True)
    assert len(calls) == 1


def test_live_kernel_and_invalid_schedule_fail_before_mutation(tuning):
    kt, kernel, choice, calls, original = tuning
    kernel.device_caches[0] = {"compiled": object()}
    with pytest.raises(RuntimeError, match="before the first launch"):
        kt.configure_paged_indexer(config())
    assert kernel.run is original
    kernel.device_caches.clear()
    choice["num_warps"] = 16
    with pytest.raises(ValueError):
        kt.configure_paged_indexer(config())
    assert kernel.run is original


def test_reconfiguration_and_incompatible_api_fail(tuning):
    kt, kernel, choice, calls, original = tuning
    kernel.arg_names = []
    with pytest.raises(RuntimeError, match="contract is incompatible"):
        kt.configure_paged_indexer(config())
    kernel.arg_names = [
        "num_heads",
        "head_dim",
        "NATIVE_FP8",
        "block_size",
        "max_model_len",
        "total_rows",
    ]
    kt.configure_paged_indexer(config())
    choice["tiles"][8] = 64
    with pytest.raises(RuntimeError, match="before the first launch"):
        kt.configure_paged_indexer(config())


def test_two_warp_row_buckets_require_public_kv_major_capability(tuning):
    kt, kernel, choice, calls, original = tuning
    choice["tiles"][32] = {"tile": 128, "num_warps": 2}
    with pytest.raises(RuntimeError, match="KV-major"):
        kt.configure_paged_indexer(config())
    assert kernel.run is original
    kernel.arg_names.append("KV_MAJOR")
    with pytest.raises(RuntimeError, match="KV-major"):
        kt.configure_paged_indexer(config())
    assert kernel.run is original


def test_two_warp_row_buckets_and_native_tail_fallback(tuning):
    kt, kernel, choice, calls, original = tuning
    kernel.arg_names.append("KV_MAJOR")
    kt.importlib.import_module = lambda _: SimpleNamespace(
        _paged_mqa_logits_kernel=kernel,
        paged_mqa_logits=SimpleNamespace(supports_kv_major_schedule=True),
    )
    choice["tiles"] = {
        8: 32,
        32: {"tile": 128, "num_warps": 2},
        128: {"tile": 256, "num_warps": 2},
    }
    assert kt.configure_paged_indexer(config())
    for rows, expected_warps in [
        (1, 4),
        (8, 4),
        (9, 2),
        (32, 2),
        (33, 2),
        (128, 2),
        (257, 4),
    ]:
        kernel.run(32, 128, False, 32, 4352, rows, KV_MAJOR=8 < rows <= 128)
        assert calls[-1][1]["num_warps"] == expected_warps
    before = len(calls)
    with pytest.raises(RuntimeError, match="requires KV-major"):
        kernel.run(32, 128, False, 32, 4352, 64, KV_MAJOR=False)
    assert len(calls) == before


def test_unknown_row_bucket_fields_fail_before_mutation(tuning):
    kt, kernel, choice, calls, original = tuning
    choice["tiles"][32] = {"tile": 128, "num_warps": 2, "unknown": True}
    with pytest.raises(ValueError, match="row-bucket fields"):
        kt.configure_paged_indexer(config())
    assert kernel.run is original
