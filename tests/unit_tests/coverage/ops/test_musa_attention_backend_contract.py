# Copyright (c) 2026 BAAI. All rights reserved.

"""MUSA attention-backend selection and availability contracts.

``MusaBackend.attention_backend``
(``vllm_fl/dispatch/backends/vendor/musa/musa.py``) picks the upstream
vLLM attention backend class path for the MUSA platform and guards the
Deepseek Sparse Attention (DSA) combination, while ``is_available``
reports the live ``torch_musa`` device state. Neither branch had a test
at the coverage baseline. This module pins, on a real MUSA device:

* ``is_available()`` must return ``True`` — the S5000 CI job runs on
  hardware, so a broken ``torch_musa`` stack must fail the test rather
  than silently pass;
* the default selection is the upstream Triton attention backend
  (``AttentionBackendEnum.TRITON_ATTN``), and ``use_mla=True`` selects
  the Triton MLA backend (``AttentionBackendEnum.TRITON_MLA``) — the
  exact fully-qualified class paths, so a silent upstream rename or a
  drifted MUSA policy fails loudly;
* ``use_sparse=True`` without ``use_mla=True`` must raise ``ValueError``
  before any backend path is produced, while the sparse-plus-MLA
  combination is accepted and still selects the MLA backend.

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

import pytest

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
    import torch
    import torch_musa  # noqa: F401

    if not torch.musa.is_available():
        raise RuntimeError(
            "FL_TEST_PLATFORM=musa but torch_musa reports no available MUSA device"
        )
else:
    pytest.importorskip("torch_musa")
    import torch

    if not torch.musa.is_available():
        pytest.skip("No MUSA device available", allow_module_level=True)

from vllm_fl.dispatch.backends.vendor.musa import MusaBackend

_TRITON_ATTN_PATH = "vllm.v1.attention.backends.triton_attn.TritonAttentionBackend"
_TRITON_MLA_PATH = "vllm.v1.attention.backends.mla.triton_mla.TritonMLABackend"


@pytest.mark.gpu
def test_musa_backend_is_available_on_device():
    backend = MusaBackend()

    assert backend.is_available() is True


def test_attention_backend_selects_triton_attn_by_default():
    assert MusaBackend().attention_backend() == _TRITON_ATTN_PATH


def test_attention_backend_selects_triton_mla_for_mla():
    assert MusaBackend().attention_backend(use_mla=True) == _TRITON_MLA_PATH


def test_attention_backend_rejects_sparse_without_mla():
    backend = MusaBackend()

    with pytest.raises(ValueError, match="use_sparse=True requires use_mla=True"):
        backend.attention_backend(use_sparse=True, use_mla=False)

    # Sparse attention is only defined on the MLA path: combined with
    # use_mla=True the request is accepted and still selects MLA.
    assert backend.attention_backend(use_mla=True, use_sparse=True) == _TRITON_MLA_PATH
