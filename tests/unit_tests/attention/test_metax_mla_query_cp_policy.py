# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Explicit query-partition policy and unsupported topology contracts."""

import ast
from pathlib import Path

import pytest


def threshold():
    source = (
        Path(__file__).resolve().parents[3]
        / "vllm_fl/dispatch/backends/vendor/metax/impl/attention/mla/sparse.py"
    )
    tree = ast.parse(source.read_text())
    selected = [
        node
        for node in tree.body
        if getattr(node, "name", None) == "_query_partition_threshold"
    ]
    namespace = {}
    exec(
        compile(ast.Module(body=selected, type_ignores=[]), str(source), "exec"),
        namespace,
    )
    return namespace["_query_partition_threshold"]


@pytest.mark.parametrize("choice", [None, False])
def test_disabled_preserves_other_topologies(choice):
    assert threshold()(choice, False, 4096) is None


@pytest.mark.parametrize("minimum", [1, 64, 128, 1024, 4096])
def test_selected_threshold(minimum):
    assert threshold()({"min_tokens": minimum}, True, 4096) == minimum


@pytest.mark.parametrize(
    "choice",
    [
        True,
        128,
        {},
        {"enabled": True},
        {"min_tokens": 0},
        {"min_tokens": 4097},
        {"min_tokens": True},
        {"min_tokens": 1.5},
        {"min_tokens": 128, "extra": 1},
    ],
)
def test_invalid_policy_fails_before_execution(choice):
    with pytest.raises(ValueError):
        threshold()(choice, True, 4096)


def test_enabled_requires_qualified_tp8_scope():
    with pytest.raises(ValueError, match="qualified"):
        threshold()({"min_tokens": 128}, False, 4096)
