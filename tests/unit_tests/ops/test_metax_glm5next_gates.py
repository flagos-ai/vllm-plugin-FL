# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
import os
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("GEMS_VENDOR") != "metax", reason="requires MetaX"
)


def _config(tp=8, name="glm5_next"):
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type=name)),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp, pipeline_parallel_size=1
        ),
    )


@pytest.fixture
def aliases(monkeypatch):
    from vllm.models.glm5next.common import kda, model

    from vllm_fl.dispatch.backends.vendor.metax.patches import glm5next_gates as gates

    for mod, key in ((kda, "FusedRMSNormGated"), (model, "SiluAndMulWithClamp")):
        current = getattr(mod, key)
        monkeypatch.setattr(mod, key, getattr(current, "_metax_gate_base", current))
    return gates, kda, model


def test_install_guards_and_rollback(aliases, monkeypatch):
    gates, kda, model = aliases
    cls, act = kda.FusedRMSNormGated, model.SiluAndMulWithClamp
    assert not gates.install_glm5next_gates(_config(4))
    assert not gates.install_glm5next_gates(_config(name="other"))
    monkeypatch.setattr(gates, "_selected", lambda _: None)
    assert not gates.install_glm5next_gates(_config())
    monkeypatch.setattr(gates, "_selected", lambda _: object())

    def fail(*args, **kwargs):
        raise RuntimeError("log failure")

    monkeypatch.setattr(gates.logger, "info_once", fail)
    with pytest.raises(RuntimeError, match="log failure"):
        gates.install_glm5next_gates(_config())
    assert kda.FusedRMSNormGated is cls and model.SiluAndMulWithClamp is act


@pytest.mark.parametrize("n", [1, 16, 128, 2048, 2049, 4095, 4096, 4097, 8193])
@torch.inference_mode()
def test_registered_gates(aliases, monkeypatch, n):
    import flag_gems

    from vllm.config import VllmConfig, set_current_vllm_config

    from vllm_fl.dispatch.manager import get_default_manager

    gates, kda, model = aliases
    calls = []
    resolve = gates.resolve_op

    def record(name):
        fn = resolve(name)
        registered = get_default_manager().registry.get_implementation(
            name, "default.flagos"
        )
        assert registered.fn is fn

        def checked(*args, **kwargs):
            calls.append(name)
            return fn(*args, **kwargs)

        return checked

    monkeypatch.setattr(gates, "resolve_op", record)
    assert gates.install_glm5next_gates(_config())
    assert not gates.install_glm5next_gates(_config())
    cfg = VllmConfig()
    cfg.compilation_config.custom_ops = ["all"]
    with (
        set_current_vllm_config(cfg),
        flag_gems.use_gems(
            exclude=[
                "mm",
                "linear",
                "index_select",
                "index_copy_",
                "bmm_out",
                "full",
                "fill_scalar_",
                "masked_fill",
                "masked_fill_",
            ]
        ),
    ):
        a = kda.FusedRMSNormGated(
            128, activation="sigmoid", device="cuda", dtype=torch.bfloat16
        )
        a.weight.normal_()
        b = model.SiluAndMulWithClamp(10.0)
        x = torch.randn(1, n, 8, 128, dtype=torch.bfloat16, device="cuda")
        g = torch.randn_like(x[0])
        h = torch.randn(n, 512, device="cuda", dtype=x.dtype)
        j = torch.randn(n, 3072, device="cuda", dtype=x.dtype)
        expected_names = [
            "rms_norm_sigmoid_gate",
            "silu_and_mul_with_clamp",
            "silu_and_mul_with_clamp",
        ]
        a(x, g), b(h), b(j)
        assert calls == expected_names
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ys = a(x, g), b(h), b(j)
        assert calls == expected_names * 2
        for scale in (0.1, 4.0):
            for arg in [x, g, h, j, a.weight]:
                arg.normal_().mul_(scale)
            refs = a.forward_native(x, g), b.forward_native(h), b.forward_native(j)
            for y in ys:
                y.fill_(float("nan"))
            graph.replay()
            for y, ref in zip(ys, refs):
                torch.testing.assert_close(y, ref, atol=0, rtol=0)
        a.activation = "silu"
        torch.testing.assert_close(a(x, g), a.forward_native(x, g))
        b.beta = 1.0
        torch.testing.assert_close(b(h), b.forward_native(h))
        assert calls == expected_names * 2


@torch.inference_mode()
def test_backend_error_propagates(aliases, monkeypatch):
    from vllm.config import VllmConfig, set_current_vllm_config

    gates, _, model = aliases
    calls = []

    def fail(*args):
        calls.append(True)
        raise RuntimeError("kernel failure")

    monkeypatch.setattr(gates, "_selected", lambda _: fail)
    assert gates.install_glm5next_gates(_config())
    cfg = VllmConfig()
    cfg.compilation_config.custom_ops = ["all"]
    with set_current_vllm_config(cfg):
        op = model.SiluAndMulWithClamp(10.0)
        with pytest.raises(RuntimeError, match="kernel failure"):
            op(torch.randn(128, 512, device="cuda", dtype=torch.bfloat16))
        assert calls == [True]
