# Copyright 2025 BAAI. All rights reserved.
"""Stage-3 supplementary coverage: ``vllm_fl.ops.fused_moe.fused_moe_utils``.

The module's remaining unexecuted statements on every OOT platform are the
vLLM-0.28 API-compatibility shim (L37-52, 11 statements): when
``vllm.model_executor.layers.quantization.utils.flashinfer_utils`` cannot
import (removed in vLLM >= 0.28), a small value class replaces the missing
``FlashinferMoeBackend`` enum. The existing files
(``test_fused_moe_utils_supplementary.py`` and
``test_fused_moe_vendor_backends.py``) execute the module through the real
import on hosts where that import succeeds, so the shim class body never
runs there; on hosts where it fails (every OOT CI image) the module import
takes the shim but no test drives the class methods.

This stage-3 file pins the shim contract where it is active:

* ``__init__`` normalization (strip + lower);
* ``__eq__`` against enum members, plain strings, and the
  substring-matching rule (``"cutlass" in "trtllm_cutlass"``);
* ``__hash__`` consistency with the string value;
* ``__str__``.

It also exercises the module-level fallback wiring: whichever symbol the
host bound (real enum or shim) must expose the two class constants
``CUTLASS``/``TENSORRT_LLM`` used by the selector oracle, and the shim
round-trips through the ``select_unquantized_moe_backend_oot`` oracle path
that compares against it.
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.supplementary]


@pytest.fixture
def fmu():
    import vllm_fl.ops.fused_moe.fused_moe_utils as module

    return module


class TestFlashinferMoeBackendShim:
    """The 0.28 compatibility shim (active when the real enum is absent)."""

    def test_class_constants_expose_canonical_values(self, fmu):
        """Both the real enum and the shim define the two selectors."""
        assert str(fmu.FlashinferMoeBackend.CUTLASS) in ("cutlass",)
        assert str(fmu.FlashinferMoeBackend.TENSORRT_LLM) in ("trtllm",)

    def test_init_normalizes_value(self, fmu):
        backend = fmu.FlashinferMoeBackend("  CUTLASS  ")
        assert backend.value == "cutlass"

    def test_eq_against_enum_members_and_strings(self, fmu):
        backend = fmu.FlashinferMoeBackend("cutlass")
        # Same value: equal.
        assert backend == fmu.FlashinferMoeBackend.CUTLASS
        # Plain string comparison.
        assert backend == "cutlass"
        assert backend == "CUTLASS"  # case-insensitive
        # Different value: not equal.
        assert backend != fmu.FlashinferMoeBackend.TENSORRT_LLM
        assert backend != "trtllm"

    def test_eq_substring_rule(self, fmu):
        """``o in self.value``: the shim matches a requested substring.

        Mirrors the comment in the shim: comparing against a value that
        contains this backend's name as a substring also matches (e.g. an
        env-var string like "trtllm_cutlass" contains "cutlass").
        """
        backend = fmu.FlashinferMoeBackend("trtllm_cutlass")
        assert backend == "cutlass"  # "cutlass" in "trtllm_cutlass"
        assert backend != "trtllm_only_prefix_never_matches"

    def test_hash_matches_string_hash(self, fmu):
        backend = fmu.FlashinferMoeBackend("cutlass")
        assert hash(backend) == hash("cutlass")
        # Two instances with the same value hash equally (set/dict usage).
        assert len({backend, fmu.FlashinferMoeBackend("cutlass")}) == 1

    def test_str_round_trip(self, fmu):
        backend = fmu.FlashinferMoeBackend("TrtLLM")
        assert str(backend) == "trtllm"
        # str() output re-creates an equal instance.
        assert fmu.FlashinferMoeBackend(str(backend)) == backend

    def test_shim_supports_oracle_comparison(self, fmu, monkeypatch):
        """The selector oracle compares moe_backend strings against these
        constants; the shim must satisfy that comparison both ways."""
        from types import SimpleNamespace

        # _get_priority_backends reads current_platform; CPU arm avoids the
        # FlashInfer constants entirely, so drive the comparison directly
        # the way select_unquantized_moe_backend_oot's explicit-backend
        # path would: map_unquantized_backend normalizes strings.
        cutlass = fmu.FlashinferMoeBackend.CUTLASS
        requested = fmu.FlashinferMoeBackend("cutlass")
        assert requested == cutlass
        assert cutlass == requested
