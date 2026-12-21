import inspect

import pytest
import torch

from vllm_fl.patches import index_put as patch


def _registry(monkeypatch):
    import flag_gems

    def index_put_(inp, indices, values, accumulate=False):
        return "original", accumulate

    index_put_.__module__ = "flag_gems.ops.index_put"

    def condition():
        return True

    entry = ("index_put_", index_put_, condition)
    other = ("other", torch.add)
    monkeypatch.setattr(flag_gems, "_FULL_CONFIG", (entry, other))
    monkeypatch.setattr(
        flag_gems,
        "FULL_CONFIG_BY_FUNC",
        {"index_put_": [entry], "alias": [entry], "other": [other]},
    )
    monkeypatch.setattr(
        patch.inspect,
        "getsource",
        lambda fn: "processed_indices.extend(idx.nonzero(as_tuple=True))",
    )
    return flag_gems, entry, other


def test_both_registries(monkeypatch):
    gems, original, other = _registry(monkeypatch)
    assert patch.patch_flaggems_index_put()
    wrapped = gems._FULL_CONFIG[0]
    assert wrapped[1].__wrapped__ is original[1]
    assert inspect.signature(wrapped[1]) == inspect.signature(original[1])
    assert wrapped[2] is original[2]
    assert wrapped[1](None, [], None, True) == ("original", True)
    assert gems.FULL_CONFIG_BY_FUNC["alias"][0] is wrapped
    assert gems.FULL_CONFIG_BY_FUNC["index_put_"][0] is wrapped
    assert gems._FULL_CONFIG[1] is other
    assert not patch.patch_flaggems_index_put()
    assert gems._FULL_CONFIG[0] is wrapped


@pytest.mark.parametrize("case", ["vendor", "fixed", "unknown", "stale", "missing"])
def test_skip_unknown_implementations(monkeypatch, case):
    gems, original, _ = _registry(monkeypatch)
    if case == "vendor":
        original[1].__module__ = "vendor.ops.index_put"
    elif case == "fixed":
        monkeypatch.setattr(
            patch.inspect,
            "getsource",
            lambda fn: "_masked_scalar_fill()\nprocessed_indices.extend(idx.nonzero(as_tuple=True))",
        )
    elif case == "unknown":
        monkeypatch.setattr(
            patch.inspect, "getsource", lambda fn: "new_implementation()"
        )
    elif case == "stale":
        gems.FULL_CONFIG_BY_FUNC["index_put_"] = []
    else:
        monkeypatch.delattr(gems, "FULL_CONFIG_BY_FUNC")
    assert not patch.patch_flaggems_index_put()
    assert gems._FULL_CONFIG[0] is original


@pytest.mark.parametrize("enabled", [True, False])
def test_oot_disabled(monkeypatch, enabled):
    import vllm_fl.envs as envs
    import vllm_fl.utils as utils
    from vllm_fl.ops import custom_ops
    from vllm_fl.patches import flaggems_autotune

    calls = []
    monkeypatch.setattr(envs, "USE_FLAGGEMS", enabled)
    monkeypatch.setattr(utils, "is_oot_enabled", lambda: False)
    monkeypatch.setattr(
        custom_ops, "_patch_unquantized_moe_oracle", lambda **kwargs: None
    )
    monkeypatch.setattr(
        flaggems_autotune, "patch_flaggems_autotune", lambda: calls.append("tuner")
    )
    monkeypatch.setattr(
        patch, "patch_flaggems_index_put", lambda: calls.append("index")
    )
    custom_ops.register_oot_ops()
    assert calls == (["tuner", "index"] if enabled else [])
