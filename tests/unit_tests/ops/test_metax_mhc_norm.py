# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import os

import pytest
import torch


def _pre_reference(residual, fn):
    # Evaluate the four-stream mixing equations independently in CPU float64.
    state = residual.cpu().double()
    flat = state.flatten(1)
    normalized = flat / (flat.square().mean(1, keepdim=True) + 1e-5).sqrt()
    pre, post, comb = (normalized @ fn.cpu().double().T).split((4, 4, 16), dim=-1)
    weights = pre.sigmoid() + 1e-6
    value = (state * weights.unsqueeze(-1)).sum(dim=1).bfloat16()
    matrix = comb.reshape(-1, 4, 4).softmax(-1) + 1e-6
    for step in range(39):  # initial column normalization, then 19 row/column pairs
        matrix = matrix / (matrix.sum(-2 if step % 2 == 0 else -1, keepdim=True) + 1e-6)
    return (2 * post.sigmoid()).unsqueeze(-1).float(), matrix.float(), value


@pytest.mark.skipif(os.getenv("GEMS_VENDOR") != "metax", reason="requires MACA")
def test_mhc_pair_rolls_back_if_second_registration_fails(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.metax.patches import mhc

    registry = {}
    monkeypatch.setattr(mhc, "op_registry_oot", registry)
    monkeypatch.setattr(
        mhc.MHCPreOp, "register_oot", lambda impl: registry.update(MHCPreOp=impl)
    )

    def fail(impl):
        raise RuntimeError("injected registration failure")

    monkeypatch.setattr(mhc.MHCFusedPostPreOp, "register_oot", fail)
    with pytest.raises(RuntimeError, match="injected registration"):
        mhc._register_mhc()
    assert not registry


@pytest.mark.skipif(os.getenv("GEMS_VENDOR") != "metax", reason="requires MACA")
def test_mhc_decode_and_k1_verify_preserve_the_first_row():
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.mhc import MHCPreOp

    from vllm_fl.dispatch.backends.vendor.metax.patches import mhc

    with set_current_vllm_config(VllmConfig()):
        op = MHCPreOp()
        assert isinstance(op, mhc.MacaMHCPreOp)
        torch.manual_seed(317)
        rows = torch.randn(4, 4, 4096, device="cuda", dtype=torch.bfloat16)
        fn = torch.randn(24, 16384, device="cuda") * 0.002
        args = (
            fn,
            torch.ones(3, device="cuda"),
            torch.zeros(24, device="cuda"),
            1e-5,
            1e-6,
            1e-6,
            2.0,
            20,
        )
        single = op(rows[:1], *args)
        for n in (2, 4, 2):
            result = op(rows[:n], *args)
            for expected, actual in zip(single, result):
                torch.testing.assert_close(actual[:1], expected, rtol=0, atol=0)


@pytest.mark.skipif(os.getenv("GEMS_VENDOR") != "metax", reason="requires MACA")
def test_mhc_optional_norm():
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.mhc import MHCFusedPostPreOp, MHCPreOp

    from vllm_fl.dispatch.backends.vendor.metax.patches import mhc

    with set_current_vllm_config(VllmConfig()):
        pre, fused = MHCPreOp(), MHCFusedPostPreOp()
        assert isinstance(pre, mhc.MacaMHCPreOp)
        assert isinstance(fused, mhc.MacaMHCFusedPostPreOp)
        torch.manual_seed(111)
        width = 128
        state = torch.randn(2, 4, width, device="cuda", dtype=torch.bfloat16)
        kwargs = dict(
            fn=torch.randn(24, 4 * width, device="cuda") * 0.002,
            hc_scale=torch.ones(3, device="cuda"),
            hc_base=torch.zeros(24, device="cuda"),
            rms_eps=1e-5,
            hc_pre_eps=1e-6,
            hc_sinkhorn_eps=1e-6,
            hc_post_mult_value=2.0,
            sinkhorn_repeat=20,
        )
        gain = torch.linspace(0.5, 1.5, width, device="cuda").bfloat16()
        post, comb, x = _pre_reference(state, kwargs["fn"])
        fused_inputs = dict(
            x=x.cuda(),
            residual=state,
            post_layer_mix=post.cuda(),
            comb_res_mix=comb.cuda(),
        )
        mixed = (
            comb.double().transpose(1, 2) @ state.cpu().double()
            + post.double() * x.double()[:, None]
        ).bfloat16()
        for op, inputs, bare in (
            (pre, {"residual": state}, (post, comb, x)),
            (fused, fused_inputs, (mixed, *_pre_reference(mixed, kwargs["fn"]))),
        ):
            actual = op(**inputs, **kwargs, norm_weight=gain, norm_eps=1e-5)
            for value, expected in zip(actual[:-1], bare[:-1]):
                torch.testing.assert_close(value.cpu(), expected)
            value = bare[-1].float()
            expected = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-5)
            torch.testing.assert_close(
                actual[-1].float().cpu(),
                expected * gain.cpu().float(),
                rtol=0.012,
                atol=0.012,
            )
