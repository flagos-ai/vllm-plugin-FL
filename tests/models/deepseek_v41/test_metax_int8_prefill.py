# SPDX-License-Identifier: Apache-2.0
"""Native INT8 prefill must preserve scales and changing-input graph replay."""

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="MetaX device test"),
]


@pytest.mark.parametrize("rows", [256, 980, 2047, 2048, 8192])
@pytest.mark.parametrize("tp8", [False, True])
@pytest.mark.parametrize("layout", ["row", "column"])
def test_native_int8_prefill_scales_and_graph_replay(rows, layout, tp8, monkeypatch):
    if torch.cuda.get_device_name().replace(" ", "_") != "MetaX_C550":
        pytest.skip("measured native C550 kernel")
    from vllm_fl.dispatch.backends.vendor.metax.impl import w8a8_linear
    from vllm_fl.models.deepseek_v41 import metax_tuning

    monkeypatch.setattr(metax_tuning, "USE_C550_DP8_1K_TUNING", True)
    monkeypatch.setattr(metax_tuning, "USE_C550_DP2_64K_TUNING", tp8)
    torch.manual_seed(1017)
    a = torch.randint(-120, 121, (rows, 1280), device="cuda", dtype=torch.int8)
    b = torch.randint(-120, 121, (1280, 4096), device="cuda", dtype=torch.int8)
    if layout == "column":
        b = b.t().contiguous().t()
    sa = (torch.rand((rows, 1), device="cuda") + 0.1) * 0.002
    sb = (torch.rand((4096, 1), device="cuda") + 0.1) * 0.003
    native = w8a8_linear._native_gemm()
    if native is None:
        pytest.skip("native prefill package is unavailable")
    calls = []

    def invoke(*args):
        calls.append(tuple(args[2].stride()))
        return native(*args)

    monkeypatch.setattr(w8a8_linear, "_native_gemm", lambda: invoke)

    def call():
        return w8a8_linear.w8a8_scaled_mm(a, b, sa, sb, out_dtype=torch.bfloat16)

    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    if tp8 and rows < 2048:
        assert not calls
    else:
        assert calls and all(strides == (1, 1280) for strides in calls)
    for value in (-17, 0, 113):
        a.fill_(value)
        sa.mul_(0.75)
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        ii, jj = [0, rows - 1], [0, 127, 4095]
        exact = a[ii].cpu().long() @ b[:, jj].cpu().long()
        expected = (exact.float() * sa[ii].cpu()) * sb[jj].cpu().reshape(1, -1)
        torch.testing.assert_close(
            output[ii][:, jj].cpu(), expected.bfloat16(), rtol=0.008, atol=0.003
        )


def test_small_decode_retains_fgv(monkeypatch):
    if torch.cuda.get_device_name().replace(" ", "_") != "MetaX_C550":
        pytest.skip("measured native C550 kernel")
    from vllm_fl.dispatch.backends.vendor.metax.impl import w8a8_linear
    from vllm_fl.models.deepseek_v41 import metax_tuning

    monkeypatch.setattr(metax_tuning, "USE_C550_DP8_1K_TUNING", True)

    def unexpected():
        raise AssertionError("small decode entered native prefill path")

    monkeypatch.setattr(w8a8_linear, "_native_gemm", unexpected)
    a = torch.zeros((24, 1280), device="cuda", dtype=torch.int8)
    b = torch.zeros((4096, 1280), device="cuda", dtype=torch.int8).t()
    output = w8a8_linear.w8a8_scaled_mm(
        a,
        b,
        torch.ones((24, 1), device="cuda"),
        torch.ones((4096, 1), device="cuda"),
        out_dtype=torch.bfloat16,
    )
    assert torch.count_nonzero(output) == 0
