# Copyright (c) 2026 BAAI. All rights reserved.
"""Compare eager and replayed expert outputs with per-token CPU projections."""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("mode", ["bf16", "w8a8", "silu"])
@pytest.mark.gpu
def test_nvidia_moe_parity(mode):
    from tests.utils.device_utils import get_backend

    if get_backend() != "nvidia":
        pytest.skip("Requires the CUDA worker and FlagGems providers")
    # Runtime initialization registers operators globally. Keep it out of
    # the parent pytest worker, including on failure.
    subprocess.run(
        [sys.executable, __file__, mode],
        check=True,
        timeout=360,
        env=dict(os.environ, USE_FLAGGEMS="1"),
    )


def _check_silu_rounding():
    import vllm._C_stable_libtorch  # noqa: F401

    from vllm_fl.dispatch.backends.flaggems.impl.activation import silu_and_mul_flaggems
    from vllm_fl.worker.runtime import _initialize_fl_runtime

    # Qwen4 FP8 experts use BF16 activations with a 512-wide intermediate.
    torch.cuda.set_device(0)
    rng = torch.Generator().manual_seed(719)
    x = torch.randn((76, 1024), generator=rng, dtype=torch.bfloat16).cuda()
    expected = x.new_empty((76, 512))
    torch.ops._C.silu_and_mul(expected, x)

    _initialize_fl_runtime(0)
    actual = silu_and_mul_flaggems(None, x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _check_experts(quantized):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
        MoEPrepareAndFinalizeNoDPEPModular,
    )

    from vllm_fl.ops.fused_moe.fused_moe_utils import TritonExpertsFL
    from vllm_fl.quantization.w8a8.moe_experts import FlagGemsW8A8Experts
    from vllm_fl.worker.runtime import _initialize_fl_runtime

    torch.cuda.set_device(0)
    _initialize_fl_runtime(0)
    E, M, K, H = 4, 17, 128, 128
    bf = torch.bfloat16
    torch.manual_seed(992)
    prepare = MoEPrepareAndFinalizeNoDPEPModular()
    impl = FlagGemsW8A8Experts if quantized else TritonExpertsFL

    # Independent CPU reference, dynamic symmetric INT8 per input row, per-channel weights.
    def project(a, w, s, b):
        if quantized:
            scale = (a.float().abs().max() * (1.0 / 127.0)).clamp(min=1e-10)
            q = torch.round(a.float() / scale).clamp(-128, 127)
            y = torch.mv(w.float(), q) * scale * s[:, 0]
        else:
            y = torch.mv(w.float(), a.float())
        return y if b is None else y + b.float()

    def reference(x, weights, ids, pre, params, active):
        w1, w2, s1, s2, b1, b2 = params
        ans = torch.zeros(M, K, dtype=torch.float32)
        for row in range(M):
            for j in range(ids.size(1)):
                e = int(ids[row, j])
                if e < 0 or e not in active:
                    continue
                scale = weights[row, j]
                a = (x[row] * scale.to(bf)).to(bf) if pre else x[row]
                gate, up = (
                    project(
                        a,
                        w1[e],
                        None if s1 is None else s1[e],
                        None if b1 is None else b1[e],
                    )
                    .to(bf)
                    .float()
                    .chunk(2)
                )
                act = (torch.nn.functional.silu(gate) * up).to(bf)
                y = project(
                    act,
                    w2[e],
                    None if s2 is None else s2[e],
                    None if b2 is None else b2[e],
                )
                ans[row] += (y if pre else y * scale).to(bf).float()
        return ans.to(bf).float()

    def parameters(bias):
        def layer(n, k):
            if quantized:
                return torch.randint(-63, 64, (E, n, k), dtype=torch.int8), (
                    0.0008 + torch.rand(E, n, 1) * 0.001
                )
            return (torch.randn(E, n, k) * 0.05).to(bf), None

        a, sa = layer(H * 2, K)
        b, sb = layer(K, H)
        return (
            a,
            b,
            sa,
            sb,
            (torch.randn(E, H * 2) * 0.22).to(bf) if bias else None,
            (torch.randn(E, K) * 0.22).to(bf) if bias else None,
        )

    def run_case(k, pre, bias, split):
        params = parameters(bias)
        parts = [[0, 2], [1, 3]] if split else [list(range(E))]
        live = []
        for owned in parts:
            packed = [
                None if t is None else t[owned].contiguous().cuda() for t in params
            ]
            w1, w2, s1, s2, b1, b2 = packed
            cfg = SimpleNamespace(
                use_int8_w8a8=quantized,
                use_fp8_w8a8=False,
                use_int8_w8a16=False,
                use_int4_w4a16=False,
                per_act_token_quant=quantized,
                block_shape=None,
                w1_scale=s1,
                w2_scale=s2,
                w1_bias=b1,
                w2_bias=b2,
            )
            ctx = SimpleNamespace(
                _lora_context=None,
                quant_config=cfg,
                activation_config=SimpleNamespace(clamp_limit=None),
                per_act_token_quant=quantized,
                w1_scale=s1,
                w2_scale=s2,
                w1_bias=b1,
                w2_bias=b2,
                block_shape=None,
            )
            mapping = (
                torch.tensor(
                    [owned.index(i) if i in owned else -1 for i in range(E)],
                    dtype=torch.int32,
                    device="cuda",
                )
                if split
                else None
            )
            live.append(
                (ctx, w1, w2, mapping, torch.empty(M, K, dtype=bf, device="cuda"))
            )
        x = torch.empty(M, K, dtype=bf, device="cuda")
        ids = torch.empty(M, k, dtype=torch.int32, device="cuda")
        weights = torch.empty(M, k, dtype=torch.float32, device="cuda")
        workspace = torch.empty(0, device="cuda")

        def next_case(step):
            raw = torch.randn(M, K).to(bf)
            route = (
                torch.arange(M, dtype=torch.int32).view(-1, 1)
                + step
                + torch.arange(k, dtype=torch.int32)
            ) % E
            route[0, :] = -1
            route[3, 0] = -1
            scale = torch.rand(M, k) * 0.625 + 0.125
            x.copy_(raw)
            ids.copy_(route)
            weights.copy_(scale)
            for *_, out in live:
                out.fill_(float("nan"))
            return raw, scale, route

        def evaluate():
            for ctx, w1, w2, emap, out in live:
                prepared, _, _, _, _ = prepare.prepare(
                    x,
                    weights,
                    ids,
                    E,
                    emap,
                    pre,
                    ctx.quant_config,
                    defer_input_quant=True,
                )
                impl.apply(
                    ctx,
                    out,
                    prepared,
                    w1,
                    w2,
                    weights,
                    ids,
                    MoEActivation.SILU,
                    E,
                    emap,
                    None,
                    None,
                    workspace,
                    workspace,
                    None,
                    pre,
                )

        def verify(inputs):
            for a, b in zip((x, weights, ids), inputs):
                assert torch.equal(a.cpu(), b), "mutation"

            refs = []
            got = []
            for owned, (*_, out) in zip(parts, live):
                actual = out.float().cpu()
                ref = reference(*inputs, pre, params, owned)
                got.append(actual)
                refs.append(ref)
            if split:
                got.append(sum(got))
                refs.append(reference(*inputs, pre, params, list(range(E))))
            for a, b in zip(got, refs):
                assert torch.isfinite(a).all()
                assert not torch.count_nonzero(a[(b == 0).all(1)]), (
                    "absent or invalid expert contributed"
                )

                torch.testing.assert_close(
                    a,
                    b,
                    atol=0.03 if quantized else 0.02,
                    rtol=0.05 if quantized else 0.03,
                )

        fresh = next_case(0)
        evaluate()
        verify(fresh)
        for _ in range(2):
            evaluate()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            evaluate()
        for step in range(1, 5):
            fresh = next_case(step)
            graph.replay()
            torch.cuda.synchronize()
            verify(fresh)

    with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode():
        for args in [
            (1, False, True, False),
            (1, True, True, False),
            (2, False, True, False),
            (1, True, True, True),
            (2, False, True, True),
            (1, True, False, False),
            (2, False, False, False),
        ]:
            run_case(*args)


if __name__ == "__main__":
    if sys.argv[1] == "silu":
        _check_silu_rounding()
    else:
        _check_experts(sys.argv[1] == "w8a8")
