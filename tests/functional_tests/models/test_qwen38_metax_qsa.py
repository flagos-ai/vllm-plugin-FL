# SPDX-License-Identifier: Apache-2.0
"""Exercise the MetaX native attention with allocator-backed planar KV pages."""

import pytest
import torch


@pytest.mark.gpu
@pytest.mark.parametrize("rows,length", [(8, 23), (64, 1027)])
def test_planar_qsa_graph_replay(rows, length):
    if not torch.cuda.is_available() or "C550" not in torch.cuda.get_device_name():
        pytest.skip("requires MetaX C550")
    from vllm_fl.dispatch.backends.vendor.metax.impl.qwen3_8_flash_next.qsa_native import (
        native_eligible,
        run_native,
    )
    from vllm_fl.models.qwen4_exp.metax.common.qsa_workspace import (
        allocate_qsa_workspace,
    )
    from vllm_fl.models.qwen4_exp.metax.gpu.qsa import _unpack_qsa_kv_cache

    pages, page_size, dim = 4, 400, 256
    width = 2 * page_size * dim
    backing = torch.full((pages, width + 1024), 43, dtype=torch.bfloat16, device="cuda")
    opaque = backing[:, :width].view(pages, 1, page_size, 2 * dim)
    keys, values = _unpack_qsa_kv_cache(opaque, dim, planar_pages=True)
    query = torch.randn((rows, 3, dim), device="cuda", dtype=torch.bfloat16)
    gate, output = torch.randn_like(query), torch.empty_like(query)
    selected = torch.full((rows, 2051), -1, device="cuda", dtype=torch.int64)
    selected[:, :length] = torch.arange(length, device="cuda")
    table = torch.arange(pages, dtype=torch.int32, device="cuda")[None, :]
    requests = torch.zeros(rows, dtype=torch.int32, device="cuda")
    workspace = allocate_qsa_workspace(rows, query.device)
    args = (query, keys, values, selected, table, requests, output, gate, workspace)
    assert native_eligible(
        query, keys, values, selected, dim**-0.5, output, gate, workspace
    )
    keys.normal_()
    values.normal_()
    run_native(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_native(*args)
    for _ in range(3):
        query.normal_()
        gate.normal_()
        keys.normal_()
        values.normal_()
        output.fill_(float("nan"))
        graph.replay()
        k = keys.cpu().double().reshape(-1, dim)[:length]
        v = values.cpu().double().reshape(-1, dim)[:length]
        probs = torch.softmax(query.cpu().double() @ k.T * dim**-0.5, dim=-1)
        expected = (probs @ v).bfloat16() * gate.cpu().double().sigmoid().bfloat16()
        torch.testing.assert_close(output.cpu(), expected, rtol=0.02, atol=0.004)
        assert bool((backing[:, width:] == 43).all())
