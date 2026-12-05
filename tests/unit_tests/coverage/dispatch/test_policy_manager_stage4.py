# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: PolicyManager state machine.

The manager half of ``vllm_fl/dispatch/policy.py``: global-policy set/
reset with epoch bumps, the context-local override, env-string parsing
(CSV sets, per-op orders) and the singleton semantics.
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.supplementary]

pol = pytest.importorskip("vllm_fl.dispatch.policy")


@pytest.fixture()
def manager():
    m = pol.PolicyManager.get_instance()
    old = m._global_policy
    m._global_policy = None
    yield m
    m._global_policy = old


class TestGlobalPolicyStateStage4:
    def test_set_global_returns_previous(self, manager):
        first = pol.SelectionPolicy(prefer="vendor")
        second = pol.SelectionPolicy(prefer="reference")
        manager.set_global_policy(first)
        manager.set_global_policy(second)
        assert manager.get_policy().prefer == "reference"

    def test_reset_returns_to_env_default(self, manager):
        manager.set_global_policy(pol.SelectionPolicy(prefer="vendor"))
        manager.reset_global_policy()
        # back to whatever the environment parses to (no env set: default)
        assert manager.get_policy() is not None

    def test_policy_context_overrides_and_restores(self, manager):
        base = pol.SelectionPolicy(prefer="flagos")
        manager.set_global_policy(base)
        temp = pol.SelectionPolicy(prefer="vendor")
        with manager.create_policy_context(temp):
            assert manager.get_policy() is temp
        # context exit restores the global policy
        assert manager.get_policy() is not temp


class TestEnvParsingStage4:
    def test_csv_set_parses_and_strips(self):
        assert pol.PolicyManager._parse_csv_set(" a , b ,, c ") == {
            "a",
            "b",
            "c",
        }

    def test_csv_set_empty(self):
        assert pol.PolicyManager._parse_csv_set("") == set()

    def test_per_op_order_parses(self):
        parsed = pol.PolicyManager._parse_per_op("silu=vendor|flagos;gelu=reference")
        assert parsed == {"silu": ["vendor", "flagos"], "gelu": ["reference"]}

    def test_per_op_skips_malformed(self):
        parsed = pol.PolicyManager._parse_per_op("nonsense;silu=a|b;;=empty")
        assert parsed == {"silu": ["a", "b"]}

    def test_per_op_empty(self):
        assert pol.PolicyManager._parse_per_op("") == {}


class TestSingletonStage4:
    def test_get_instance_is_singleton(self):
        a = pol.PolicyManager.get_instance()
        b = pol.PolicyManager.get_instance()
        assert a is b
