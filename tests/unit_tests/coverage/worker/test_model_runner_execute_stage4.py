# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: execute_model entry guards.

``execute_model`` (103 missing) begins with re-entrancy and state-copy
guards that are pure runner-state checks: the execute/sample pairing
contract, the ngram_gpu scheduler-output defensive copy, the empty-batch
early return, and the kv-transfer preemption hook delegation.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace as NS

import pytest

pytestmark = [pytest.mark.supplementary]

mr_mod = pytest.importorskip("vllm_fl.worker.model_runner")

from tests.unit_tests.coverage.worker.test_model_runner_stage4 import (
    _method,
)
from tests.unit_tests.coverage.worker.test_model_runner_update_states_stage4 import (
    _update_runner,
)

_HAS_KV = {"has_kv_transfer_group": lambda: False}
_HAS_EC = {"has_ec_transfer": lambda: False}


def _entry_fn(extra=None):
    patches = {
        "has_kv_transfer_group": lambda: False,
        "has_ec_transfer": lambda: False,
    }
    if extra:
        patches.update(extra)
    return _method("ModelRunnerFL", "execute_model", patches=patches)


class TestExecuteModelStateGuardStage4:
    def test_pending_state_raises(self):
        fn = _entry_fn()
        runner = _update_runner(execute_model_state="PENDING")
        with pytest.raises(RuntimeError, match="sample_tokens"):
            fn(runner, NS())


class TestNgramGpuDefensiveCopyStage4:
    def test_scheduler_output_copied_for_ngram_gpu(self):
        # `replace` is imported into the module namespace at line 33;
        # patching it there is visible to the extracted body.
        calls = []

        def fake_replace(so, **kw):
            calls.append(sorted(kw))
            return so

        saved = mr_mod.replace
        mr_mod.replace = fake_replace
        try:
            fn = _entry_fn()
            runner = _update_runner(
                speculative_config=NS(use_ngram_gpu=lambda: True),
                execute_model_state=None,
            )
            so = NS(
                num_scheduled_tokens={"r1": 2},
                scheduled_spec_decode_tokens={"r1": [1]},
                kv_connector_metadata=None,
                total_num_scheduled_tokens=0,
            )
            # deeper pipeline arms may need richer state; the copy is the
            # assertion target and it happens before them
            with contextlib.suppress(AttributeError):
                fn(runner, so)
        finally:
            mr_mod.replace = saved
        # replace() invoked with both copied scheduler fields
        assert calls and calls[0] == [
            "num_scheduled_tokens",
            "scheduled_spec_decode_tokens",
        ]
