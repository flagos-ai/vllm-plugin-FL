# Copyright (c) 2026 BAAI. All rights reserved.

"""Guard contracts for the Ascend V2 graph manager entry points.

``AscendModelGraphManager``
(vllm_fl/dispatch/backends/vendor/ascend/worker/ascend_v2_graph.py)
specializes the upstream V2 decode-graph lifecycle for the NPU. Its
capture/replay paths need a live engine, but three entry-point guards
run on plain argument objects: the uniform-decode batch validation
rejecting a batch with no active requests, the metadata bridge
rejecting a FULL batch whose worker has no graph manager installed, and
the constructor rejecting a non-NPU device. Each is triggered here
against the real module (no stub namespace).
"""

import os
from types import SimpleNamespace

import pytest

# Platform gating follows the vendor-scoped contract pattern:
# tests/run.py exports the active CI platform as FL_TEST_PLATFORM, and
# this module's run scope is the Ascend platform recorded in
# tests/platforms/ascend.yaml (device 910c) with its CI entry in
# .github/workflows/ci.yml (test-ascend). On any other recorded platform
# the module is skipped by platform name instead of probing torch_npu,
# so on Ascend itself a missing torch_npu surfaces while importing the
# vendor backend - a hard failure, not a skip. An unset variable means
# a direct pytest run, in which case the production import runs
# normally.
_platform = os.environ.get("FL_TEST_PLATFORM")
if _platform and _platform != "ascend":
    pytest.skip(
        "Ascend-only contract test; run scope recorded in "
        "tests/platforms/ascend.yaml and .github/workflows/ci.yml "
        f"test-ascend (active platform: {_platform})",
        allow_module_level=True,
    )

import torch

from vllm.config import CUDAGraphMode

from vllm_fl.dispatch.backends.vendor.ascend.worker.ascend_v2_graph import (
    AscendModelGraphManager,
    _validate_uniform_decode_batch,
    install_graph_metadata_bridge,
)


def _decode_batch(num_reqs, scheduled=None):
    if scheduled is None:
        scheduled = [1] * num_reqs
    return SimpleNamespace(
        decode_graph_eligible=True,
        num_reqs=num_reqs,
        num_scheduled_tokens=scheduled,
    )


def test_validate_rejects_batch_without_active_requests():
    with pytest.raises(ValueError, match="requires active requests"):
        _validate_uniform_decode_batch(_decode_batch(num_reqs=0, scheduled=[]))


def test_validate_accepts_one_query_per_active_request():
    _validate_uniform_decode_batch(_decode_batch(num_reqs=3, scheduled=[1, 1, 1]))


def _bridge_state(metadata):
    state = SimpleNamespace()

    def prepare_attn(input_batch, cudagraph_mode):
        return metadata

    state.prepare_attn = prepare_attn
    return state


def test_bridge_rejects_full_metadata_without_graph_manager():
    state = _bridge_state({"serial": 1})
    install_graph_metadata_bridge(state, lambda: object())

    with pytest.raises(RuntimeError, match="no graph manager"):
        state.prepare_attn(_decode_batch(num_reqs=1), cudagraph_mode=CUDAGraphMode.FULL)


def test_bridge_eager_mode_skips_graph_manager_requirement():
    metadata = {"eager": True}
    state = _bridge_state(metadata)
    install_graph_metadata_bridge(state, lambda: None)

    result = state.prepare_attn(None, cudagraph_mode=CUDAGraphMode.NONE)
    assert result is metadata


@pytest.mark.parametrize("mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY])
def test_manager_rejects_non_npu_device(mode):
    with pytest.raises(ValueError, match="requires an NPU"):
        AscendModelGraphManager(
            SimpleNamespace(
                speculative_config=None,
                parallel_config=SimpleNamespace(use_ubatching=False),
            ),
            torch.device("cpu"),
            mode,
        )
