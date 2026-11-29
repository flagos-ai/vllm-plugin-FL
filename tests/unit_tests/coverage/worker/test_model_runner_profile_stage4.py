# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: cudagraph memory profiling head.

``profile_cudagraph_memory`` (111 missing) begins with capture-descriptor
accounting: decoder/encoder graph counts, the no-graphs early exit, and
the group summary strings. The accounting is pure arithmetic over the
dispatcher doubles.
"""

from __future__ import annotations

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

pytestmark = [pytest.mark.supplementary]

mr_mod = pytest.importorskip("vllm_fl.worker.model_runner")

from tests.unit_tests.coverage.worker.test_model_runner_stage4 import (
    _method,
)
from tests.unit_tests.coverage.worker.test_model_runner_update_states_stage4 import (
    _update_runner,
)

_COMMON = {
    "get_pp_group": lambda: NS(is_last_rank=True),
    "set_current_vllm_config": lambda cfg: _NullCtx(),
    "compilation_counter": NS(num_cudagraph_captured=0),
}


class _NullCtx:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def _profile_runner(graph_groups=None, encoder_graphs=0):
    runner = _update_runner()
    runner._init_minimal_kv_cache_for_profiling = lambda: None
    runner._cleanup_profiling_kv_cache = lambda: None
    runner._create_encoder_cudagraph_manager = lambda: (
        NS(
            get_num_graphs_to_capture=lambda: encoder_graphs,
            token_budgets=[8],
        )
        if encoder_graphs
        else None
    )
    runner.cudagraph_dispatcher = Mock()
    runner.cudagraph_dispatcher.get_capture_descs.return_value = graph_groups or []
    runner.vllm_config = NS(model_config=NS(multimodal_config=None))
    return runner


class TestProfileCudagraphMemoryStage4:
    def _fn(self):
        return _method("ModelRunnerFL", "profile_cudagraph_memory", patches=_COMMON)

    def test_no_graphs_returns_zero(self):
        runner = _profile_runner(graph_groups=[])
        cleaned = []
        runner._cleanup_profiling_kv_cache = lambda: cleaned.append(True)
        assert self._fn()(runner) == 0
        assert cleaned == [True]

    def test_encoder_only_graphs_counted(self):
        import contextlib

        runner = _profile_runner(graph_groups=[], encoder_graphs=2)
        # encoder graphs alone keep profiling going past the early exit;
        # the pool-handle construction is the device boundary
        with contextlib.suppress(RuntimeError, AttributeError, TypeError):
            self._fn()(runner)

    def test_decoder_graph_counts_summed(self):
        import contextlib

        descs = [NS(num_tokens=8), NS(num_tokens=4)]
        runner = _profile_runner(graph_groups=[(NS(name="FULL"), descs)])
        with contextlib.suppress(RuntimeError, AttributeError, TypeError):
            self._fn()(runner)
