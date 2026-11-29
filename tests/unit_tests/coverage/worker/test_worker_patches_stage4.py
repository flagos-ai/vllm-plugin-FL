# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: WorkerFL vendor patches and async tensors.

``_apply_worker_vendor_patches`` (148 missing across the vendor patch
surface), ``AsyncIntermediateTensors``' lazy comm synchronization, and
the profile annotation arms.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
import torch

pytestmark = [pytest.mark.supplementary]

worker_mod = pytest.importorskip("vllm_fl.worker.worker")

import vllm_fl.worker.worker as w


class TestApplyWorkerVendorPatchesStage4:
    def test_non_iluvatar_returns_early(self, monkeypatch):
        monkeypatch.setattr(w, "current_platform", NS(vendor_name="kunlunxin"))
        w._apply_worker_vendor_patches()  # no import attempted: no-op

    def test_iluvatar_patches_applied_in_order(self, monkeypatch):
        applied = []

        import vllm_fl.dispatch.backends.vendor.iluvatar.iluvatar as ilu

        monkeypatch.setattr(w, "current_platform", NS(vendor_name="iluvatar"))
        monkeypatch.setattr(
            ilu,
            "patch_torch_inductor_for_iluvatar",
            lambda: applied.append("inductor"),
        )
        monkeypatch.setattr(
            ilu,
            "patch_sampler_compile_for_iluvatar",
            lambda: applied.append("sampler"),
        )
        w._apply_worker_vendor_patches()
        assert applied == ["inductor", "sampler"]

    def test_iluvatar_patch_failure_warns_not_raises(self, monkeypatch):
        import vllm_fl.dispatch.backends.vendor.iluvatar.iluvatar as ilu

        monkeypatch.setattr(w, "current_platform", NS(vendor_name="iluvatar"))

        def boom():
            raise RuntimeError("patch exploded")

        monkeypatch.setattr(ilu, "patch_torch_inductor_for_iluvatar", boom)
        # the except arm logs a warning and returns cleanly
        w._apply_worker_vendor_patches()


class TestAsyncIntermediateTensorsStage4:
    def _ait(self):
        waited = []
        handles = [NS(wait=lambda: waited.append("h1"))]
        post = [lambda: waited.append("post1")]
        return (
            w.AsyncIntermediateTensors({"t": torch.ones(2)}, handles, post),
            waited,
        )

    def test_lazy_sync_on_tensors_access(self):
        ait, waited = self._ait()
        # accessing .tensors triggers the comm sync exactly once
        assert ait.tensors["t"].shape == (2,)
        assert waited == ["h1", "post1"]
        # second access: already waited, no re-sync
        _ = ait.tensors
        assert waited == ["h1", "post1"]

    def test_no_handles_wait_is_noop(self):
        ait = w.AsyncIntermediateTensors({"t": torch.ones(1)})
        assert ait.tensors["t"].shape == (1,)
        assert ait._comm_waited is True
