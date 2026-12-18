# Copyright (c) 2026 BAAI. All rights reserved.

"""MUSA graph runtime contracts from the real ``vendor/musa/graph`` module.

The existing graph tests AST-extract function bodies from
``vllm_fl/dispatch/backends/vendor/musa/graph.py`` into private
namespaces, so the real module itself was never imported: its import
block, the module-level admission budget, the output-borrowing helper
``_weak_ref_musa_tensors``, the storage-span alias check and the input
staging validator all sat at zero coverage. This module imports the real
file and exercises, on a real MUSA S5000 device and without any test
doubles inside the functions under test:

* the module exposes the live admission-budget singleton, and
  ``MUSAGraphWrapper`` binds ``torch.musa.MUSAGraph`` with
  ``MUSAGraphEntry`` as its entry type;
* the admission budget refuses a nested capture, a registration without a
  capture reservation, and a replay during capture — with fresh budget
  instances, and without poisoning the budget (the guard raises happen
  before the context manager's try block);
* ``_weak_ref_musa_tensors`` borrows plain strided musa tensors as
  storage-sharing descriptors (same data pointer, same values), passes
  non-musa tensors, non-tensor leaves and zero-byte tensors through
  unchanged, reuses the identity and storage caches within one call,
  walks nested list/tuple/dict structures and ``IntermediateTensors``,
  and refuses tensors that carry autograd state;
* ``MUSAGraphWrapper._musa_tensors_alias`` reports storage overlap for
  views, non-alias for distinct musa tensors and for mixed devices;
* ``MUSAGraphWrapper._stage_musa_inputs`` — invoked with a namespace
  holding the wrapper's own real static helpers — accepts an unchanged
  call and a fresh view of the same buffer, and rejects a changed input
  structure, a changed non-tensor leaf, and a relocated buffer (staging
  must fall back to eager instead of replaying across allocations).

There is deliberately no CPU fallback. The module is skipped on other
platforms' CI jobs and on ad-hoc machines without ``torch_musa`` or a
MUSA device, but the MUSA CI job itself fails hard — never skips green —
when the extension or the device is missing: the same
``FL_TEST_PLATFORM`` gate as
``tests/unit_tests/coverage/ops/test_musa_mla_cache_writeback.py``.

Vendor scope: MUSA-only increment under ``tests/unit_tests/coverage/``.
flagos-ai/vllm-plugin-FL#809 tracks the multi-platform vendor coverage and
the symmetric non-applicable-vendor rule; #799 tracks the shared scope.
"""

import os
import weakref

import pytest
import torch
from torch.utils._pytree import tree_flatten

# Vendor-scope gate, following
# tests/unit_tests/coverage/ops/test_musa_mla_cache_writeback.py: every
# vendor CI job runs the whole ``tests/unit_tests`` tree on hardware
# without a MUSA runtime, so non-MUSA platforms must skip this module
# before its vendor import. The MUSA CI job itself is gated hard: with
# FL_TEST_PLATFORM=musa a missing torch_musa or an unavailable device is
# a collection failure, not a skip, so a broken MUSA environment can
# never pass green. An unset FL_TEST_PLATFORM means a direct pytest run,
# and the torch_musa probes below then skip ad-hoc runs on machines
# without the MUSA extension instead of erroring.
_test_platform = os.environ.get("FL_TEST_PLATFORM")
if _test_platform and _test_platform != "musa":
    pytest.skip("MUSA-specific unit tests only run on MUSA", allow_module_level=True)

if _test_platform == "musa":
    import torch_musa  # noqa: F401

    if not torch.musa.is_available():
        raise RuntimeError(
            "FL_TEST_PLATFORM=musa but torch_musa reports no available MUSA device"
        )
else:
    pytest.importorskip("torch_musa")
    if not torch.musa.is_available():
        pytest.skip("No MUSA device available", allow_module_level=True)

from vllm.forward_context import BatchDescriptor

from vllm_fl.dispatch.backends.vendor.musa.graph import (
    MUSAGraphEntry,
    MUSAGraphWrapper,
    _musa_admission_budget,
    _MusaGraphAdmissionBudget,
    _weak_ref_musa_tensors,
)


class _CapturedGraphHandle:
    """A weak-referenceable stand-in for a native captured graph.

    ``register`` tracks graphs in a ``weakref.WeakSet``, so the stand-in
    must support weak references (plain ``object`` and ``SimpleNamespace``
    instances do not).
    """


def test_graph_module_exposes_budget_and_wrapper_types():
    assert isinstance(_musa_admission_budget, _MusaGraphAdmissionBudget)
    assert MUSAGraphWrapper.entry_type is MUSAGraphEntry
    assert MUSAGraphWrapper._graph_type is torch.musa.MUSAGraph
    snapshot = _musa_admission_budget.snapshot()
    assert snapshot["poisoned"] is False
    assert snapshot["cap"] == 1900
    assert snapshot["pending"] == 0


def test_admission_budget_rejects_nested_capture():
    budget = _MusaGraphAdmissionBudget()

    with budget.capture() as admitted:
        assert admitted is True
        with (
            pytest.raises(
                RuntimeError,
                match="Cannot admit a MUSA capture during capture or replay",
            ),
            budget.capture(),
        ):
            pass
        # Commit the reservation so the outer capture exits cleanly.
        budget.register(_CapturedGraphHandle())

    # The guard raise happens before the context manager's try block, so
    # the budget must stay healthy for later captures.
    assert budget.snapshot()["poisoned"] is False


def test_admission_budget_rejects_register_without_reservation():
    budget = _MusaGraphAdmissionBudget()

    with pytest.raises(RuntimeError, match="MUSA graph has no capture reservation"):
        budget.register(_CapturedGraphHandle())


def test_admission_budget_rejects_replay_during_capture():
    budget = _MusaGraphAdmissionBudget()

    with budget.capture():
        with (
            pytest.raises(
                RuntimeError, match="Cannot replay a MUSA graph during capture"
            ),
            budget.replay(),
        ):
            pass
        budget.register(_CapturedGraphHandle())

    assert budget.snapshot()["poisoned"] is False


@pytest.mark.gpu
def test_weak_ref_borrows_plain_musa_tensors():
    tensor = torch.arange(8, dtype=torch.float32, device="musa")

    borrowed = _weak_ref_musa_tensors([tensor])[0]

    assert borrowed is not tensor
    assert isinstance(borrowed, torch.Tensor)
    assert borrowed.device.type == "musa"
    assert borrowed.dtype == tensor.dtype
    assert borrowed.shape == tensor.shape
    # The descriptor borrows the captured graph pool's memory: same
    # storage, same address, same values.
    assert borrowed.data_ptr() == tensor.data_ptr()
    assert borrowed.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
    assert torch.equal(borrowed.cpu(), tensor.cpu())


@pytest.mark.gpu
def test_weak_ref_passes_non_musa_and_non_tensor_leaves_through():
    cpu = torch.arange(4)
    empty = torch.empty(0, device="musa")

    out = _weak_ref_musa_tensors([cpu, 7, "x", None, empty])

    # A non-musa tensor is returned unchanged, never borrowed.
    assert out[0] is cpu
    assert out[1] == 7
    assert out[2] == "x"
    assert out[3] is None
    # A zero-byte storage has nothing to borrow: the tensor passes through.
    assert out[4] is empty


@pytest.mark.gpu
def test_weak_ref_reuses_identity_and_storage_within_one_call():
    tensor = torch.arange(8, dtype=torch.float32, device="musa")

    same = _weak_ref_musa_tensors([tensor, tensor])
    assert same[0] is same[1]
    assert same[0].data_ptr() == tensor.data_ptr()

    # Two views over one storage: the storage cache must be reused and the
    # borrowed descriptors must keep their respective offsets.
    view = tensor[4:]
    pair = _weak_ref_musa_tensors([tensor, view])
    assert pair[0] is not pair[1]
    assert pair[1].data_ptr() == view.data_ptr()
    assert pair[1].storage_offset() == view.storage_offset()
    assert torch.equal(pair[1].cpu(), view.cpu())


@pytest.mark.gpu
def test_weak_ref_walks_nested_structures_and_intermediate_tensors():
    from vllm.sequence import IntermediateTensors

    tensor = torch.arange(4, dtype=torch.float32, device="musa")

    out = _weak_ref_musa_tensors(
        {"list": [tensor, (tensor, 3)], "tuple": (tensor,), "solo": tensor}
    )

    assert set(out) == {"list", "tuple", "solo"}
    assert out["list"][0] is out["list"][1][0]
    assert out["list"][1][1] == 3
    assert torch.equal(out["solo"].cpu(), tensor.cpu())

    intermediate = IntermediateTensors(tensors={"a": tensor})
    converted = _weak_ref_musa_tensors(intermediate)
    assert isinstance(converted, IntermediateTensors)
    assert converted.tensors["a"] is not tensor
    assert converted.tensors["a"].data_ptr() == tensor.data_ptr()


@pytest.mark.gpu
def test_weak_ref_rejects_non_plain_musa_tensors():
    grad_tensor = torch.arange(4, dtype=torch.float32, device="musa")
    grad_tensor = grad_tensor.clone().requires_grad_(True)

    with pytest.raises(ValueError, match="plain strided inference tensors"):
        _weak_ref_musa_tensors([grad_tensor])


@pytest.mark.gpu
def test_musa_tensors_alias_detects_shared_storage_spans():
    base = torch.arange(16, device="musa")
    view = base[:8]
    other = torch.arange(16, device="musa")
    cpu = torch.arange(4)

    # Views over one storage alias through the fast path.
    assert MUSAGraphWrapper._musa_tensors_alias(view, base) is True
    # Distinct musa allocations never overlap: the span comparison runs.
    assert MUSAGraphWrapper._musa_tensors_alias(base, other) is False
    # Mixed devices, and same-device non-musa tensors, never alias.
    assert MUSAGraphWrapper._musa_tensors_alias(base, cpu) is False
    assert MUSAGraphWrapper._musa_tensors_alias(cpu, other) is False
    assert MUSAGraphWrapper._musa_tensors_alias(cpu, torch.arange(4)) is False


def _stage_namespace():
    """A duck-typed ``self`` for the unbound staging validator.

    Only the wrapper's own real static helpers are attached; everything
    the validator consults runs production code.
    """
    return MUSAGraphWrapper.__new__(MUSAGraphWrapper)


def _capture_entry(args, kwargs):
    """Populate a real ``MUSAGraphEntry`` the way capture does."""
    leaves, spec = tree_flatten((args, kwargs))
    entry = MUSAGraphEntry(
        batch_descriptor=BatchDescriptor(num_tokens=8, num_reqs=8, uniform=True)
    )
    entry.musa_input_leaves = list(leaves)
    entry.musa_input_spec = spec
    entry.musa_input_metadata = [
        MUSAGraphWrapper._musa_tensor_metadata(leaf)
        if isinstance(leaf, torch.Tensor)
        else None
        for leaf in leaves
    ]
    entry.musa_input_addresses = [
        leaf.data_ptr() if isinstance(leaf, torch.Tensor) else None for leaf in leaves
    ]
    entry.musa_last_input_tensor_refs = [
        weakref.ref(leaf) if isinstance(leaf, torch.Tensor) else None for leaf in leaves
    ]
    return entry


@pytest.mark.gpu
def test_stage_inputs_accepts_unchanged_call():
    tensor = torch.arange(4, dtype=torch.float32, device="musa")
    entry = _capture_entry([tensor], {})
    wrapper = _stage_namespace()

    assert wrapper._stage_musa_inputs(entry, [tensor], {}) is True


@pytest.mark.gpu
def test_stage_inputs_accepts_fresh_view_of_same_buffer():
    tensor = torch.arange(4, dtype=torch.float32, device="musa")
    entry = _capture_entry([tensor], {})
    view = tensor[:]
    wrapper = _stage_namespace()

    assert wrapper._stage_musa_inputs(entry, [view], {}) is True
    # The validated identity is remembered weakly for the next call.
    assert entry.musa_last_input_tensor_refs[0]() is view


@pytest.mark.gpu
def test_stage_inputs_rejects_changed_structure():
    tensor = torch.arange(4, dtype=torch.float32, device="musa")
    entry = _capture_entry([tensor], {})
    wrapper = _stage_namespace()

    with pytest.raises(ValueError, match="MUSA graph input structure changed"):
        wrapper._stage_musa_inputs(entry, [tensor, tensor], {})


@pytest.mark.gpu
def test_stage_inputs_rejects_changed_non_tensor_leaf():
    tensor = torch.arange(4, dtype=torch.float32, device="musa")
    entry = _capture_entry([tensor, 3], {})
    wrapper = _stage_namespace()

    with pytest.raises(ValueError, match="MUSA graph non-tensor input changed"):
        wrapper._stage_musa_inputs(entry, [tensor, 4], {})


@pytest.mark.gpu
def test_stage_inputs_rejects_relocated_buffer_for_replay():
    first = torch.arange(4, dtype=torch.float32, device="musa")
    second = torch.arange(4, dtype=torch.float32, device="musa")
    entry = _capture_entry([first, second], {})
    relocated = torch.arange(4, dtype=torch.float32, device="musa")
    wrapper = _stage_namespace()

    # A fresh allocation cannot back the captured storage: the validator
    # must fall back to eager instead of staging a copy across buffers.
    assert wrapper._stage_musa_inputs(entry, [first, relocated], {}) is False
