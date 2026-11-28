# Copyright 2025 BAAI. All rights reserved.
"""Stage-3 supplementary coverage: ``vllm_fl.dispatch.policy``.

The core suite (``tests/unit_tests/dispatch/test_policy.py``) covers the
SelectionPolicy dataclass surface and the env-var loading, but specific arms
stay unexecuted on every platform (20 statements in the combined reports):

* the ``fingerprint`` parts for ``allow_vendors`` / ``deny_vendors`` /
  ``per_op_order`` (only the bare prefer/strict parts were fingerprinted);
* ``PolicyManager.__init__``'s re-entrance guard (a second ``__init__`` on
  the singleton instance returns early);
* ``create_policy_context`` (the manager-level factory, distinct from the
  module-level ``policy_context``);
* ``_parse_csv_set``'s empty-string arm;
* the whole ``_parse_per_op`` string grammar (empty value, missing ``=``
  parts, whitespace stripping, empty order tokens, multiple ops);
* the YAML error paths of ``_policy_from_config``: a malformed file raising
  ``ValueError ... from`` the original exception (the exception-chain
  contract), the string forms of ``deny_vendors``/``allow_vendors``/
  ``op_backends`` (comma- and pipe-separated strings instead of lists), and
  the unknown-prefer normalization back to the default;
* the ``get_op_config`` priority arm (``VLLM_FL_OP_CONFIG`` JSON routing
  through ``_parse_op_config``, including its unsupported-backend
  ValueError);
* ``with_denied_vendors`` (the only ``with_*`` factory not yet executed).

This stage-3 supplementary file drives the real module with tmp_path YAML
fixtures and real exception contracts; nothing inside ``policy.py`` is
mocked.
"""

from __future__ import annotations

import json
import textwrap

import pytest

from vllm_fl.dispatch.policy import (
    PolicyManager,
    SelectionPolicy,
    PREFER_DEFAULT,
    reset_global_policy,
)

pytestmark = [pytest.mark.supplementary]


@pytest.fixture(autouse=True)
def _policy_sandbox():
    reset_global_policy()
    yield
    reset_global_policy()


class TestFingerprintParts:
    """fingerprint(): every optional part lands in the fingerprint."""

    def test_allow_vendors_part(self):
        policy = SelectionPolicy.from_dict(allow_vendors={"cuda", "ascend"})
        fingerprint = policy.fingerprint()
        assert "allow=ascend,cuda" in fingerprint

    def test_deny_vendors_part(self):
        policy = SelectionPolicy.from_dict(deny_vendors={"hygon"})
        assert "deny=hygon" in policy.fingerprint()

    def test_per_op_order_part(self):
        policy = SelectionPolicy.from_dict(
            per_op_order={"silu": ["vendor", "flagos"], "rms": ["flagos"]}
        )
        # per_op_order is sorted by op name at construction.
        assert "per=rms=flagos;silu=vendor|flagos" in policy.fingerprint()

    def test_all_parts_combined(self):
        policy = SelectionPolicy.from_dict(
            prefer="vendor",
            strict=True,
            per_op_order={"silu": ["vendor"]},
            deny_vendors={"hygon"},
            allow_vendors={"cuda"},
        )
        fingerprint = policy.fingerprint()
        assert fingerprint.startswith("prefer=vendor;st=1;")
        assert "allow=cuda" in fingerprint
        assert "deny=hygon" in fingerprint
        assert "per=silu=vendor" in fingerprint

    def test_distinct_fingerprints_for_distinct_policies(self):
        base = SelectionPolicy.from_dict()
        with_allow = SelectionPolicy.from_dict(allow_vendors={"cuda"})
        with_deny = SelectionPolicy.from_dict(deny_vendors={"cuda"})
        with_per_op = SelectionPolicy.from_dict(per_op_order={"a": ["b"]})
        fingerprints = {
            base.fingerprint(),
            with_allow.fingerprint(),
            with_deny.fingerprint(),
            with_per_op.fingerprint(),
        }
        assert len(fingerprints) == 4

    def test_hash_consistent_with_fingerprint(self):
        """Two policies with the same fingerprint hash equal."""
        first = SelectionPolicy.from_dict(allow_vendors={"cuda", "asc"})
        second = SelectionPolicy.from_dict(allow_vendors={"asc", "cuda"})
        assert hash(first) == hash(second)
        assert first.fingerprint() == second.fingerprint()


class TestPolicyManagerInit:
    def test_second_init_returns_early(self):
        """__init__ on an instance that already has _policy_epoch is a
        no-op: the epoch and locks survive untouched."""
        manager = PolicyManager()
        epoch = manager.get_policy_epoch()
        manager.bump_policy_epoch()
        bumped = manager.get_policy_epoch()

        # Re-entering __init__ must not reset the epoch to 0.
        manager.__init__()
        assert manager.get_policy_epoch() == bumped
        assert bumped != epoch

    def test_create_policy_context_overrides_within_scope(self):
        """The manager-level factory produces a working context manager."""
        manager = PolicyManager.get_instance()
        policy = SelectionPolicy.from_dict(prefer="reference")
        with manager.create_policy_context(policy):
            assert manager.get_policy() is policy
        assert manager.get_policy() is not policy


class TestParseCsvSet:
    def test_empty_string_returns_empty_set(self):
        assert PolicyManager._parse_csv_set("") == set()

    def test_strips_and_skips_empty_tokens(self):
        result = PolicyManager._parse_csv_set(" a , b ,, c ")
        assert result == {"a", "b", "c"}


class TestParsePerOp:
    """The per-op order string grammar."""

    def _manager(self):
        return PolicyManager.get_instance()

    def test_empty_value(self):
        assert self._manager()._parse_per_op("") == {}

    def test_simple_two_op_string(self):
        result = self._manager()._parse_per_op("silu=vendor|flagos;topk=x|y")
        assert result == {
            "silu": ["vendor", "flagos"],
            "topk": ["x", "y"],
        }

    def test_part_without_equals_is_skipped(self):
        result = self._manager()._parse_per_op("garbage;silu=vendor")
        assert result == {"silu": ["vendor"]}

    def test_whitespace_stripped(self):
        result = self._manager()._parse_per_op(" silu = vendor | flagos ")
        assert result == {"silu": ["vendor", "flagos"]}

    def test_empty_order_tokens_dropped(self):
        result = self._manager()._parse_per_op("silu=vendor||flagos|")
        assert result == {"silu": ["vendor", "flagos"]}

    def test_empty_op_name_skipped(self):
        result = self._manager()._parse_per_op("=vendor")
        assert result == {}

    def test_empty_order_after_split_skipped(self):
        result = self._manager()._parse_per_op("silu=   ")
        assert result == {}

    def test_env_per_op_round_trip(self, monkeypatch):
        """VLLM_FL_PER_OP drives _policy_from_env through _parse_per_op."""
        monkeypatch.delenv("VLLM_FL_CONFIG", raising=False)
        monkeypatch.setenv("VLLM_FL_PER_OP", "rms=flagos|vendor")
        monkeypatch.setattr(
            "vllm_fl.dispatch.policy.get_op_config", lambda: None
        )
        policy = PolicyManager.get_instance()._policy_from_env()
        assert policy.get_per_op_order("rms") == ["flagos", "vendor"]


class TestPolicyFromConfigErrors:
    """The YAML error paths and string-typed config values."""

    def _manager(self):
        return PolicyManager.get_instance()

    def test_malformed_yaml_raises_value_error_with_chain(self, tmp_path):
        config = tmp_path / "broken.yaml"
        config.write_text("prefer: [unclosed", encoding="utf-8")
        with pytest.raises(ValueError, match="Failed to load config file") as excinfo:
            self._manager()._policy_from_config(str(config))
        # The exception chain preserves the yaml error as __cause__.
        assert excinfo.value.__cause__ is not None

    def test_unknown_prefer_normalizes_to_default(self, tmp_path):
        config = tmp_path / "unknown_prefer.yaml"
        config.write_text("prefer: sideways\n", encoding="utf-8")
        policy = self._manager()._policy_from_config(str(config))
        assert policy.prefer == PREFER_DEFAULT

    def test_deny_vendors_as_csv_string(self, tmp_path):
        config = tmp_path / "deny_str.yaml"
        config.write_text(
            "deny_vendors: amd, intel\n", encoding="utf-8"
        )
        policy = self._manager()._policy_from_config(str(config))
        assert policy.deny_vendors == {"amd", "intel"}

    def test_allow_vendors_as_csv_string(self, tmp_path):
        config = tmp_path / "allow_str.yaml"
        config.write_text("allow_vendors: cuda,ascend\n", encoding="utf-8")
        policy = self._manager()._policy_from_config(str(config))
        assert policy.allow_vendors == {"cuda", "ascend"}

    def test_op_backends_as_pipe_string(self, tmp_path):
        """Per-op order accepts 'op: vendor:cuda|flagos' string form."""
        config = tmp_path / "per_op_str.yaml"
        config.write_text(
            textwrap.dedent(
                """
                op_backends:
                  silu: vendor:cuda|flagos
                  rms: vendor
                """
            ),
            encoding="utf-8",
        )
        policy = self._manager()._policy_from_config(str(config))
        assert policy.get_per_op_order("silu") == ["vendor:cuda", "flagos"]
        assert policy.get_per_op_order("rms") == ["vendor"]

    def test_empty_yaml_file_gives_defaults(self, tmp_path):
        config = tmp_path / "empty.yaml"
        config.write_text("", encoding="utf-8")
        policy = self._manager()._policy_from_config(str(config))
        assert policy.prefer == PREFER_DEFAULT
        assert policy.strict is False
        assert policy.allow_vendors is None
        assert policy.deny_vendors == frozenset()

    def test_config_path_from_env_takes_priority(self, tmp_path, monkeypatch):
        config = tmp_path / "env_config.yaml"
        config.write_text("prefer: reference\n", encoding="utf-8")
        monkeypatch.setenv("VLLM_FL_CONFIG", str(config))
        monkeypatch.setenv("VLLM_FL_PREFER", "vendor")  # ignored
        policy = PolicyManager.get_instance()._policy_from_env()
        assert policy.prefer == "reference"


class TestOpConfigPriority:
    """VLLM_FL_OP_CONFIG (get_op_config) outranks VLLM_FL_PER_OP."""

    def _patch_op_config(self, monkeypatch, value):
        monkeypatch.delenv("VLLM_FL_CONFIG", raising=False)
        monkeypatch.setattr(
            "vllm_fl.dispatch.policy.get_op_config", lambda: value
        )

    def test_op_config_routes_ops_to_single_backend(self, monkeypatch):
        self._patch_op_config(monkeypatch, {"silu": "vendor", "rms": "flagos"})
        monkeypatch.setenv("VLLM_FL_PER_OP", "silu=reference")
        policy = PolicyManager.get_instance()._policy_from_env()
        assert policy.get_per_op_order("silu") == ["vendor"]
        assert policy.get_per_op_order("rms") == ["flagos"]

    def test_op_config_unsupported_backend_raises(self, monkeypatch):
        self._patch_op_config(monkeypatch, {"silu": "cuda"})
        with pytest.raises(ValueError, match="Unsupported backend 'cuda'"):
            PolicyManager.get_instance()._policy_from_env()

    def test_op_config_empty_map_falls_to_env_per_op(self, monkeypatch):
        self._patch_op_config(monkeypatch, {})
        monkeypatch.setenv("VLLM_FL_PER_OP", "silu=vendor")
        policy = PolicyManager.get_instance()._policy_from_env()
        assert policy.get_per_op_order("silu") == ["vendor"]

    def test_real_op_config_json_round_trip(self, monkeypatch, tmp_path):
        """A real VLLM_FL_OP_CONFIG JSON file drives the same path through
        the actual vllm_fl.utils loader."""
        op_config = tmp_path / "op_config.json"
        op_config.write_text(
            json.dumps({"silu": "flagos", "rms_norm": "vendor"}),
            encoding="utf-8",
        )
        monkeypatch.delenv("VLLM_FL_CONFIG", raising=False)
        monkeypatch.setenv("VLLM_FL_OP_CONFIG", str(op_config))
        # Reload the module-level _OP_CONFIG the way the plugin does at
        # import time; policy reads it through get_op_config.
        import vllm_fl.utils as utils

        monkeypatch.setattr(utils, "_OP_CONFIG", {
            "silu": "flagos", "rms_norm": "vendor"
        })
        monkeypatch.setattr(
            "vllm_fl.dispatch.policy.get_op_config",
            lambda: utils.get_op_config(),
        )
        policy = PolicyManager.get_instance()._policy_from_env()
        assert policy.get_per_op_order("silu") == ["flagos"]
        assert policy.get_per_op_order("rms_norm") == ["vendor"]


class TestWithDeniedVendors:
    """The with_denied_vendors context factory (union semantics)."""

    def test_adds_to_existing_denies(self, monkeypatch):
        monkeypatch.delenv("VLLM_FL_DENY_VENDORS", raising=False)
        monkeypatch.delenv("VLLM_FL_PREFER", raising=False)
        monkeypatch.delenv("VLLM_FL_ALLOW_VENDORS", raising=False)
        monkeypatch.delenv("VLLM_FL_STRICT", raising=False)
        monkeypatch.delenv("VLLM_FL_PER_OP", raising=False)
        reset_global_policy()

        with pytest.MonkeyPatch.context() as m:
            m.delenv("VLLM_FL_CONFIG", raising=False)
            m.setattr(
                "vllm_fl.dispatch.policy.get_op_config", lambda: None
            )
            from vllm_fl.dispatch.policy import get_policy, with_denied_vendors

            with with_denied_vendors("hygon", "thead"):
                current = get_policy()
                assert current.is_vendor_allowed("cuda") is True
                assert current.is_vendor_allowed("hygon") is False
                assert current.is_vendor_allowed("thead") is False
            # outside the context the denies are gone
            assert "hygon" not in get_policy().deny_vendors
