# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: SelectionPolicy contracts.

``vllm_fl/dispatch/policy.py`` (101 missing) holds the frozen policy
dataclass — validation, dict conversion, per-op order lookup, default
ordering per preference, vendor allow/deny gates, fingerprints and
hashing. Pure value logic, executed verbatim.
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.supplementary]

policy_mod = pytest.importorskip("vllm_fl.dispatch.policy")

import vllm_fl.dispatch.policy as pol


class TestSelectionPolicyValidationStage4:
    def test_invalid_prefer_rejected(self):
        with pytest.raises(ValueError, match="Invalid prefer value"):
            pol.SelectionPolicy(prefer="bogus")

    def test_valid_values_accepted(self):
        for prefer in ("flagos", "vendor", "reference"):
            p = pol.SelectionPolicy(prefer=prefer)
            assert p.prefer == prefer


class TestFromDictStage4:
    def test_round_trip_preserves_fields(self):
        p = pol.SelectionPolicy.from_dict(
            prefer="VENDOR",
            strict=True,
            per_op_order={"silu": ["vendor", "reference"]},
            deny_vendors={"amd"},
        )
        # prefer lowercased
        assert p.prefer == "vendor"
        assert p.strict is True
        assert p.get_per_op_order("silu") == ["vendor", "reference"]
        assert p.is_vendor_allowed("amd") is False

    def test_empty_dicts_become_defaults(self):
        p = pol.SelectionPolicy.from_dict(
            per_op_order=None, deny_vendors=None, allow_vendors=None
        )
        assert p.per_op_order == ()
        assert p.deny_vendors == frozenset()
        assert p.allow_vendors is None


class TestPerOpOrderStage4:
    def _p(self):
        return pol.SelectionPolicy.from_dict(
            per_op_order={"b": ["reference"], "a": ["vendor", "flagos"]}
        )

    def test_lookup_hit(self):
        assert self._p().get_per_op_order("a") == ["vendor", "flagos"]

    def test_lookup_miss_returns_none(self):
        assert self._p().get_per_op_order("zzz") is None

    def test_dict_view_matches(self):
        d = self._p().per_op_order_dict
        assert d == {"a": ["vendor", "flagos"], "b": ["reference"]}
        # mutable copies — not the frozen internals
        d["a"].append("x")
        assert self._p().get_per_op_order("a") == ["vendor", "flagos"]


class TestDefaultOrderStage4:
    @pytest.mark.parametrize(
        ("prefer", "expected"),
        [
            ("reference", ["reference", "flagos", "vendor"]),
            ("vendor", ["vendor", "flagos", "reference"]),
            ("flagos", ["flagos", "vendor", "reference"]),
        ],
    )
    def test_order_per_preference(self, prefer, expected):
        p = pol.SelectionPolicy(prefer=prefer)
        assert p.get_default_order() == expected


class TestVendorGatesStage4:
    def test_deny_blocks(self):
        p = pol.SelectionPolicy(deny_vendors=frozenset({"gcu"}))
        assert p.is_vendor_allowed("gcu") is False
        assert p.is_vendor_allowed("nvidia") is True

    def test_allow_list_restricts(self):
        p = pol.SelectionPolicy(allow_vendors=frozenset({"nvidia"}))
        assert p.is_vendor_allowed("nvidia") is True
        assert p.is_vendor_allowed("amd") is False

    def test_deny_wins_over_allow(self):
        p = pol.SelectionPolicy(
            deny_vendors=frozenset({"nvidia"}),
            allow_vendors=frozenset({"nvidia", "amd"}),
        )
        assert p.is_vendor_allowed("nvidia") is False


class TestFingerprintAndHashStage4:
    def test_fingerprint_includes_all_parts(self):
        p = pol.SelectionPolicy.from_dict(
            prefer="vendor",
            strict=True,
            per_op_order={"silu": ["vendor"]},
            deny_vendors={"gcu"},
            allow_vendors={"nvidia"},
        )
        fp = p.fingerprint()
        assert "prefer=vendor" in fp
        assert "st=1" in fp
        assert "allow=nvidia" in fp
        assert "deny=gcu" in fp
        assert "silu=vendor" in fp

    def test_equal_policies_hash_equal(self):
        kwargs = dict(
            prefer="vendor",
            strict=False,
            per_op_order=tuple((("silu", ("vendor",)),)),
            deny_vendors=frozenset({"gcu"}),
            allow_vendors=None,
        )
        a = pol.SelectionPolicy(**kwargs)
        b = pol.SelectionPolicy(**kwargs)
        assert hash(a) == hash(b)
        assert a == b


class TestPolicyManagerEpochStage4:
    def test_epoch_bumps_monotonically(self):
        mgr = pol.PolicyManager.get_instance()
        before = mgr.get_policy_epoch()
        after = mgr.bump_policy_epoch()
        assert after > before
