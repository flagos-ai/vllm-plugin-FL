# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: OpManager failure bookkeeping.

``vllm_fl/dispatch/manager.py`` (67 missing) beyond the core resolve
path: the failed-impl tracking (mark, clear, per-op lookup), the
retry-eligibility gate, and the first-use recording dedup. Pure state
machinery, executed verbatim.
"""

from __future__ import annotations

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

pytestmark = [pytest.mark.supplementary]

mgr_mod = pytest.importorskip("vllm_fl.dispatch.manager")

import vllm_fl.dispatch.manager as m


@pytest.fixture()
def manager():
    opm = m.OpManager.__new__(m.OpManager)
    state = m._OpManagerState(init_pid=-1, initialized=True, policy_epoch=0)
    opm._state = state
    opm._registry = Mock()
    opm._failed_impls = {}
    opm._dispatch_cache = {}
    opm._called_ops = {}
    opm._first_use_records = {}
    import threading

    opm._lock = threading.Lock()
    return opm


class TestFailedImplBookkeepingStage4:
    def test_mark_and_get_failed(self, manager):
        manager._mark_failed_impl("rms_norm", "impl_a")
        failed = manager.get_failed_impls("rms_norm")
        assert failed == {"rms_norm": {"impl_a"}}

    def test_clear_failed_for_one_op(self, manager):
        manager._mark_failed_impl("rms_norm", "impl_a")
        manager._mark_failed_impl("silu", "impl_b")
        manager.clear_failed_impls("rms_norm")
        assert manager.get_failed_impls("rms_norm") == {}
        assert "impl_b" in manager.get_failed_impls("silu")["silu"]

    def test_clear_all_failed(self, manager):
        manager._mark_failed_impl("rms_norm", "impl_a")
        manager._mark_failed_impl("silu", "impl_b")
        manager.clear_failed_impls()
        assert manager.get_failed_impls() == {}

    def test_get_failed_all_ops(self, manager):
        manager._mark_failed_impl("rms_norm", "impl_a")
        manager._mark_failed_impl("silu", "impl_b")
        all_failed = manager.get_failed_impls()
        assert all_failed == {"rms_norm": {"impl_a"}, "silu": {"impl_b"}}


class TestCanRetryFailedOpStage4:
    def test_strict_policy_disables_retry(self, monkeypatch):
        from vllm_fl.dispatch.policy import SelectionPolicy

        monkeypatch.setattr(
            m, "get_policy", lambda: SelectionPolicy(prefer="flagos", strict=True)
        )
        assert m._can_retry_failed_op("silu") is False

    def test_non_strict_generic_op_retries(self, monkeypatch):
        from vllm_fl.dispatch.policy import SelectionPolicy

        monkeypatch.setattr(
            m, "get_policy", lambda: SelectionPolicy(prefer="flagos", strict=False)
        )
        assert m._can_retry_failed_op("silu") is True

    def test_rms_norm_on_amd_not_retryable(self, monkeypatch):
        from vllm_fl.dispatch.policy import SelectionPolicy

        monkeypatch.setattr(
            m, "get_policy", lambda: SelectionPolicy(prefer="flagos", strict=False)
        )
        monkeypatch.setattr("vllm.platforms.current_platform", NS(vendor_name="amd"))
        assert m._can_retry_failed_op("rms_norm") is False

    def test_rms_norm_on_kunlunxin_retryable(self, monkeypatch):
        from vllm_fl.dispatch.policy import SelectionPolicy

        monkeypatch.setattr(
            m, "get_policy", lambda: SelectionPolicy(prefer="flagos", strict=False)
        )
        monkeypatch.setattr(
            "vllm.platforms.current_platform", NS(vendor_name="kunlunxin")
        )
        assert m._can_retry_failed_op("rms_norm") is True


class TestRecordFirstUseStage4:
    def test_records_once_then_dedupes(self, manager):
        manager._first_use_records = {}
        # the real _record_first_use consults the registry snapshot;
        # drive through _record_default_flagos_op's dedup instead
        m._RECORDED_FLAGOS_OPS.discard(("silu", "impl_x"))
        try:
            # no flaggems file handlers: the write is a silent no-op
            m._record_default_flagos_op("silu", NS(impl_id="impl_x"))
            assert ("silu", "impl_x") in m._RECORDED_FLAGOS_OPS
            # second call short-circuits on the recorded key
            m._record_default_flagos_op("silu", NS(impl_id="impl_x"))
        finally:
            m._RECORDED_FLAGOS_OPS.discard(("silu", "impl_x"))
