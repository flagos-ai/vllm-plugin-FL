# Copyright (c) 2026 BAAI. All rights reserved.

"""Routing contracts for the Ascend decode paged-attention selector.

``using_paged_attention``
(vllm_fl/dispatch/backends/vendor/ascend/impl/attention.py) routes the
decode path between fused-infer-attention and paged attention. Its only
production call site sits in the decode dispatch that the unit suite
never reaches, so each routing fragment is asserted here directly.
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

from vllm.config import CUDAGraphMode

from vllm_fl.dispatch.backends.vendor.ascend.impl.attention import (
    using_paged_attention,
)


def _vllm_config(
    *,
    speculative_config=None,
    cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
    additional_config=None,
):
    """Minimal VllmConfig-like object with the fields PA routing reads."""
    return SimpleNamespace(
        speculative_config=speculative_config,
        compilation_config=SimpleNamespace(cudagraph_mode=cudagraph_mode),
        additional_config=additional_config,
    )


def test_speculative_config_takes_priority_over_paged_attention():
    config = _vllm_config(
        speculative_config=SimpleNamespace(method="ngram"),
        additional_config={"pa_shape_list": [64]},
    )
    assert using_paged_attention(64, config) is False
    assert using_paged_attention(64, config, head_size=512) is False


def test_512_head_fallback_selects_paged_attention():
    # The business contract is head_size 512 exactly: FIA TND cannot serve
    # it, so PA is forced regardless of graph mode or allowlist contents.
    assert using_paged_attention(1, _vllm_config(), head_size=512) is True
    assert (
        using_paged_attention(
            1, _vllm_config(cudagraph_mode=CUDAGraphMode.NONE), head_size=512
        )
        is True
    )


def test_non_decode_graph_mode_never_uses_paged_attention():
    config = _vllm_config(
        cudagraph_mode=CUDAGraphMode.NONE,
        additional_config={"pa_shape_list": [64]},
    )
    assert using_paged_attention(64, config) is False


def test_decode_allowlist_membership_routes_paged_attention():
    config = _vllm_config(additional_config={"pa_shape_list": [128, 192]})
    assert using_paged_attention(128, config) is True
    assert using_paged_attention(192, config, head_size=128) is True


def test_decode_shape_outside_allowlist_keeps_fia():
    config = _vllm_config(additional_config={"pa_shape_list": [128, 192]})
    assert using_paged_attention(256, config) is False


def test_pa_shape_list_rejects_bool_entries():
    # bool is an int subclass; a bool allowlist entry is misconfiguration.
    config = _vllm_config(additional_config={"pa_shape_list": [128, True]})
    with pytest.raises(TypeError, match="pa_shape_list must contain integers"):
        using_paged_attention(128, config)


def test_pa_shape_list_rejects_non_list_config():
    config = _vllm_config(additional_config={"pa_shape_list": 128})
    with pytest.raises(TypeError, match="pa_shape_list must contain integers"):
        using_paged_attention(128, config)
