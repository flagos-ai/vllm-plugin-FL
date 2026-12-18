# Copyright (c) 2026 BAAI. All rights reserved.

"""MUSA vendor-op registration contracts on a real MUSA S5000 device.

``register_builtins``
(``vllm_fl/dispatch/backends/vendor/musa/register_ops.py``) and
``register_mla_cache_ops``
(``vllm_fl/dispatch/backends/vendor/musa/mla_cache_ops.py``) had no test
at the coverage baseline: the registration file sat at zero coverage and
the MLA registration path (the module-level ``_library`` guard, the
native ``vllm._C`` deferral, the fragment-failure fallback and the real
``PrivateUse1`` registration) never ran. This module drives every branch:

* ``_bind_is_available`` wraps an operator function and binds the
  backend's availability probe as ``fn._is_available``, preserving the
  wrapped call and metadata (``functools.wraps``);
* ``register_builtins`` applies the MUSA patch entry point, registers
  the PyTorch MLA cache fallbacks, and hands the registry four VENDOR
  ``OpImpl`` records — ``silu_and_mul``, ``rms_norm``,
  ``rotary_embedding`` and ``attention_backend`` — each bound to the
  live ``MusaBackend`` and to its availability;
* ``register_mla_cache_ops`` is idempotent while ``_library`` is set,
  defers to a native ``vllm._C`` extension when one is importable, and
  survives a ``torch.library.Library`` failure by logging and returning
  without registering;
* on the MUSA CI stack (the empty vLLM wheel, where ``vllm._C`` does not
  exist) the production dispatch chain — schema fallback first
  (``register_op_schemas``, the idempotent registration the plugin entry
  point runs at engine startup), then the MUSA fragment — opens the
  ``_C_cache_ops`` FRAGMENT and installs ``concat_and_cache_mla`` for the
  ``PrivateUse1`` dispatch key, so
  ``torch.ops._C_cache_ops.concat_and_cache_mla`` routes musa-resident
  tensors through the PyTorch fallback — the writeback contract is
  re-checked with hand-derived rows through the real torch dispatcher;
* the width guard of ``concat_and_cache_mla`` rejects a flattened
  ``kv_c``/``k_pe`` width that disagrees with the cache row width before
  any write, so a sentinel-filled cache stays untouched.

There is deliberately no CPU fallback for the dispatch check. The module
is skipped on other platforms' CI jobs and on ad-hoc machines without
``torch_musa`` or a MUSA device, but the MUSA CI job itself fails hard —
never skips green — when the extension or the device is missing: the
same ``FL_TEST_PLATFORM`` gate as
``tests/unit_tests/coverage/ops/test_musa_mla_cache_writeback.py``.

Vendor scope: MUSA-only increment under ``tests/unit_tests/coverage/``.
flagos-ai/vllm-plugin-FL#809 tracks the multi-platform vendor coverage and
the symmetric non-applicable-vendor rule; #799 tracks the shared scope.
"""

import logging
import math
import os
import sys
import types

import pytest
import torch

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

import vllm_fl.dispatch.backends.vendor.musa.mla_cache_ops as mla_module
from vllm_fl.dispatch.backends.vendor.musa.mla_cache_ops import concat_and_cache_mla
from vllm_fl.dispatch.backends.vendor.musa.register_ops import (
    _bind_is_available,
    register_builtins,
)
from vllm_fl.dispatch.types import BackendImplKind, BackendPriority

_SENTINEL = -777.0


def test_bind_is_available_wraps_and_binds_probe():
    def add(obj, a, b):
        return a + b

    def probe():
        return True

    wrapper = _bind_is_available(add, probe)

    assert wrapper(None, 1, 2) == 3
    # functools.wraps preserves the wrapped metadata.
    assert wrapper.__name__ == "add"
    # The availability probe is reachable exactly where OpImpl.is_available
    # looks for it, and reports the live backend state.
    assert wrapper._is_available is probe
    assert wrapper._is_available() is True


@pytest.mark.gpu
def test_register_builtins_registers_four_vendor_ops(monkeypatch):
    import vllm_fl.dispatch.backends.vendor.musa.patch as musa_patch

    patch_calls = []
    mla_registrations = []
    monkeypatch.setattr(musa_patch, "apply_musa_patches", lambda: patch_calls.append(1))
    monkeypatch.setattr(
        mla_module, "register_mla_cache_ops", lambda: mla_registrations.append(1)
    )

    impls = []
    register_builtins(types.SimpleNamespace(register_many=impls.extend))

    # The patch entry point and the MLA fallback registration run exactly
    # once, before any operator record is handed to the registry.
    assert patch_calls == [1]
    assert mla_registrations == [1]
    assert [impl.op_name for impl in impls] == [
        "silu_and_mul",
        "rms_norm",
        "rotary_embedding",
        "attention_backend",
    ]
    for impl in impls:
        assert impl.impl_id == "vendor.musa"
        assert impl.kind is BackendImplKind.VENDOR
        assert impl.vendor == "musa"
        assert impl.priority == BackendPriority.VENDOR
        assert callable(impl.fn)
        assert callable(impl.fn._is_available)
        # The bound probe reports the live device on the MUSA CI stack.
        assert impl.fn._is_available() is True

    # The registered operator function is the live backend entry point:
    # drive one end-to-end on the device and compare with the plain
    # Python sigmoid oracle. The operator splits the trailing ``2 * d``
    # width in halves: the first half gates through
    # ``silu(x) = x / (1 + exp(-x))``, the second half is multiplied in.
    rows = [[2.0, -1.0, 0.5, 1.0], [-3.0, 0.25, 1.5, -0.5]]
    device = torch.device("musa")
    x = torch.tensor(rows, dtype=torch.float32, device=device)
    silu_impl = impls[0]
    out = silu_impl.fn(None, x)
    half = len(rows[0]) // 2
    expected = torch.tensor(
        [
            [
                gate / (1.0 + math.exp(-gate)) * up
                for gate, up in zip(row[:half], row[half:])
            ]
            for row in rows
        ],
        dtype=torch.float32,
    )
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("row_width", [18, 24])
def test_concat_and_cache_mla_width_mismatch_leaves_cache_untouched(row_width):
    torch.manual_seed(14)
    latent, rope = 16, 4
    device = torch.device("musa")
    scale = torch.ones(1, device=device)
    # latent + rope = 20: both parametrized widths disagree with the row.
    kv_cache = torch.full((2, 8, 1, row_width), _SENTINEL, device=device)
    before = kv_cache.clone()
    kv_c = torch.randn(3, latent, device=device) * 0.5
    k_pe = torch.randn(3, 1, rope, device=device) * 0.5
    slots = torch.tensor([2, 5, 9], dtype=torch.int64, device=device)

    with pytest.raises(ValueError, match="shape mismatch"):
        concat_and_cache_mla(kv_c, k_pe, kv_cache, slots, "auto", scale)

    # The width guard must reject the call before any row is written, so
    # the sentinel fill stays byte-identical everywhere.
    assert torch.equal(kv_cache, before)


def test_register_mla_cache_ops_is_idempotent_while_library_set(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(mla_module, "_library", sentinel)

    mla_module.register_mla_cache_ops()

    assert mla_module._library is sentinel


def test_register_mla_cache_ops_defers_to_native_vllm_c(monkeypatch):
    monkeypatch.setattr(mla_module, "_library", None)
    # A native vllm._C extension owns the operators: the fallback must
    # not open a competing fragment.
    stub = types.ModuleType("vllm._C")
    monkeypatch.setitem(sys.modules, "vllm._C", stub)

    mla_module.register_mla_cache_ops()

    assert mla_module._library is None


def test_register_mla_cache_ops_survives_fragment_failure(monkeypatch):
    monkeypatch.setattr(mla_module, "_library", None)

    def _broken_library(*args, **kwargs):
        raise RuntimeError("no fragment for this test")

    monkeypatch.setattr(torch.library, "Library", _broken_library)

    # The module logger does not propagate to the root logger on this
    # stack, so attach a collector right where the record is emitted.
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    mla_module.logger.addHandler(handler)
    try:
        mla_module.register_mla_cache_ops()
    finally:
        mla_module.logger.removeHandler(handler)

    assert mla_module._library is None
    assert any(
        "Failed to open _C_cache_ops fragment" in record.getMessage()
        for record in records
    )


@pytest.mark.gpu
def test_register_mla_cache_ops_installs_privateuse1_dispatch_on_musa():
    # The plugin entry point registers the vLLM op schemas at engine
    # startup; the schema fallback is idempotent and is part of the
    # production chain that makes torch.ops._C_cache_ops resolvable on
    # the empty wheel.
    from vllm_fl.ops._C_ops_registry import register_op_schemas

    register_op_schemas()
    mla_module.register_mla_cache_ops()

    # The empty vLLM wheel ships no vllm._C, so the MUSA fallback must be
    # active and kept alive on the module.
    assert mla_module._library is not None
    library_before = mla_module._library
    mla_module.register_mla_cache_ops()
    assert mla_module._library is library_before

    op = torch.ops._C_cache_ops.concat_and_cache_mla
    latent, rope = 4, 2
    width = latent + rope
    kv_c_rows = [
        [1.0, -2.0, 3.5, -4.25],
        [0.25, 6.0, -7.5, 8.0],
    ]
    k_pe_rows = [
        [[0.5, -0.75]],
        [[1.25, -1.5]],
    ]
    expected = {
        5: [1.0, -2.0, 3.5, -4.25, 0.5, -0.75],
        0: [0.25, 6.0, -7.5, 8.0, 1.25, -1.5],
    }
    device = torch.device("musa")
    kv_cache = torch.full((2, 4, 1, width), _SENTINEL, device=device)
    kv_c = torch.tensor(kv_c_rows, dtype=torch.float32, device=device)
    k_pe = torch.tensor(k_pe_rows, dtype=torch.float32, device=device)
    slot_mapping = torch.tensor([5, 0], dtype=torch.int32, device=device)
    for tensor in (kv_c, k_pe, kv_cache, slot_mapping):
        assert tensor.device.type == "musa"

    # The real dispatcher routes musa tensors through the registered
    # PrivateUse1 fallback: hand-derived rows must land bit-exact.
    op(kv_c, k_pe, kv_cache, slot_mapping, "auto", torch.ones(1, device=device))

    assert kv_cache.device.type == "musa"
    rows = kv_cache.view(-1, width).cpu()
    for slot, expected_row in expected.items():
        assert torch.equal(rows[slot], torch.tensor(expected_row))
    still_sentinel = rows.eq(_SENTINEL).all(dim=-1)
    assert still_sentinel.tolist() == [
        row not in expected for row in range(rows.shape[0])
    ]
