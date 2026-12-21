# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Hardware numerical tests for the MUSA Whisper dispatch routes.

The tests exercise the public dispatch registrations, the real MUSA ATen
call-site overlays, paged/dense varlen attention and MUSA graph replay.  Every
numerical expectation is computed independently on CPU in FP32 from the raw
inputs or gathered KV pages; no vendor or FlagGems implementation is used to
produce expected values.
"""

from __future__ import annotations

import math
import types

import pytest
import torch
import torch.nn.functional as F

from vllm_fl.patches import musa_flash_attn, musa_whisper_coverage as patch


def _musa_available() -> bool:
    try:
        import torch_musa  # noqa: F401

        return torch.musa.is_available()
    except Exception:
        return False


MUSA_AVAILABLE = _musa_available()
DEVICE = torch.device("musa") if MUSA_AVAILABLE else torch.device("cpu")

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.functional,
    pytest.mark.flaggems,
    pytest.mark.skipif(not MUSA_AVAILABLE, reason="Requires MUSA device"),
]


@pytest.fixture(autouse=True)
def _require_flag_gems():
    pytest.importorskip("flag_gems")


def _assert_close(actual: torch.Tensor, expected: torch.Tensor, *, atol: float):
    assert torch.isfinite(actual).all(), "output contains non-finite values"
    torch.testing.assert_close(
        actual.detach().to(device="cpu", dtype=torch.float32),
        expected.detach().to(device="cpu", dtype=torch.float32),
        atol=atol,
        rtol=atol,
    )


def _ceildiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _reference_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: list[int],
    cu_k: list[int] | None = None,
    seqused_k: list[int] | None = None,
    block_table: torch.Tensor | None = None,
    *,
    causal: bool,
    scale: float,
) -> torch.Tensor:
    """CPU FP32 reference over dense or paged K/V gathered from raw inputs."""
    q_cpu = q.detach().to(device="cpu", dtype=torch.float32)
    total_q, heads, dim = q_cpu.shape
    out = torch.zeros_like(q_cpu)
    batch = len(cu_q) - 1
    if block_table is not None:
        assert seqused_k is not None
        k_cache = k.detach().to(device="cpu", dtype=torch.float32)
        v_cache = v.detach().to(device="cpu", dtype=torch.float32)
        block_size = k_cache.shape[1]
        block_table_cpu = block_table.detach().to(device="cpu", dtype=torch.long)
    else:
        assert cu_k is not None
        k_flat = k.detach().to(device="cpu", dtype=torch.float32)
        v_flat = v.detach().to(device="cpu", dtype=torch.float32)

    for row in range(batch):
        q_start, q_end = cu_q[row], cu_q[row + 1]
        q_len = q_end - q_start
        if block_table is not None:
            kv_len = seqused_k[row]
            n_blocks = _ceildiv(kv_len, block_size)
            pages = block_table_cpu[row, :n_blocks]
            k_seq = (
                k_cache[pages]
                .reshape(n_blocks * block_size, heads, dim)[:kv_len]
                .transpose(0, 1)
            )
            v_seq = (
                v_cache[pages]
                .reshape(n_blocks * block_size, heads, dim)[:kv_len]
                .transpose(0, 1)
            )
        else:
            kv_len = cu_k[row + 1] - cu_k[row]
            k_seq = k_flat[cu_k[row] : cu_k[row + 1]].transpose(0, 1)
            v_seq = v_flat[cu_k[row] : cu_k[row + 1]].transpose(0, 1)

        for i in range(q_len):
            query = q_cpu[q_start + i]
            allowed = kv_len - q_len + i + 1 if causal else kv_len
            allowed = max(0, min(allowed, kv_len))
            if allowed == 0:
                continue
            scores = torch.einsum("hd,hkd->hk", query, k_seq[:, :allowed, :])
            scores *= scale
            probs = torch.softmax(scores, dim=-1)
            out[q_start + i] = torch.einsum("hk,hkd->hd", probs, v_seq[:, :allowed, :])
    return out


def _reference_paged_cross(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    q_cpu = q.detach().to(device="cpu", dtype=torch.float32)
    kv_cpu = kv_cache.detach().to(device="cpu", dtype=torch.float32)
    block_table_cpu = block_table.detach().to(device="cpu", dtype=torch.long)
    seq_lens_cpu = seq_lens.detach().to(device="cpu").tolist()
    head_size = q_cpu.shape[-1]
    outputs = []
    for row, seq_len in enumerate(seq_lens_cpu):
        pages = kv_cpu[block_table_cpu[row]]
        tokens = pages.permute(0, 2, 1, 3).reshape(-1, pages.shape[1], pages.shape[3])[
            :seq_len
        ]
        key = tokens[..., :head_size].transpose(0, 1)
        value = tokens[..., head_size:].transpose(0, 1)
        query = q_cpu[row]
        scores = torch.einsum("hd,hsd->hs", query, key) * scale
        probs = torch.softmax(scores, dim=-1)
        outputs.append(torch.einsum("hs,hsd->hd", probs, value))
    return torch.stack(outputs, dim=0)


def _make_paged_varlen_case(
    *,
    batch: int,
    q_lens: list[int],
    kv_lens: list[int],
    heads: int = 20,
    dim: int = 64,
    block_size: int = 64,
    seed: int,
) -> dict[str, object]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    max_blocks = _ceildiv(max(kv_lens), block_size) + 2
    num_pages = max(max_blocks * batch + 7, 16)
    table_storage = torch.zeros((batch, max_blocks + 1), dtype=torch.int32)
    k_cache = torch.randn(
        num_pages, block_size, heads, dim, generator=gen, dtype=torch.float16
    )
    v_cache = torch.randn_like(k_cache)
    for row in range(batch):
        n_blocks = _ceildiv(kv_lens[row], block_size)
        table_storage[row, :n_blocks] = torch.randperm(num_pages, generator=gen)[
            :n_blocks
        ].to(torch.int32)
    total_q = sum(q_lens)
    q = torch.randn(total_q, heads, dim, generator=gen, dtype=torch.float16)
    cu_q = torch.tensor(
        [0] + torch.cumsum(torch.tensor(q_lens), 0).tolist(), dtype=torch.int32
    )
    return {
        "q": q.to(DEVICE),
        "k": k_cache.to(DEVICE),
        "v": v_cache.to(DEVICE),
        "out": torch.empty(q.shape, dtype=q.dtype, device=DEVICE),
        "cu_q": cu_q.to(DEVICE),
        "cu_k": None,
        "max_q": max(q_lens),
        "max_k": max(kv_lens),
        "seqused_k": torch.tensor(kv_lens, dtype=torch.int32, device=DEVICE),
        "block_table": table_storage[:, :max_blocks].to(DEVICE),
        "q_lens": q_lens,
    }


def _make_dense_varlen_case(
    *, q_lens: list[int], heads: int = 20, dim: int = 64, seed: int
) -> dict[str, object]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total_q = sum(q_lens)
    q = torch.randn(total_q, heads, dim, generator=gen, dtype=torch.float16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    cu = torch.tensor(
        [0] + torch.cumsum(torch.tensor(q_lens), 0).tolist(), dtype=torch.int32
    )
    return {
        "q": q.to(DEVICE),
        "k": k.to(DEVICE),
        "v": v.to(DEVICE),
        "out": torch.empty(q.shape, dtype=q.dtype, device=DEVICE),
        "cu_q": cu.to(DEVICE),
        "cu_k": cu.to(DEVICE),
        "max_q": max(q_lens),
        "max_k": max(q_lens),
        "seqused_k": None,
        "block_table": None,
        "q_lens": q_lens,
    }


def _route_varlen(case: dict[str, object], *, causal: bool) -> torch.Tensor:
    scale = float(case["q"].shape[-1]) ** -0.5
    case["out"].fill_(float("nan"))
    result = patch._route_varlen_to_flaggems(
        q=case["q"],
        k=case["k"],
        v=case["v"],
        out=case["out"],
        cu_seqlens_q=case["cu_q"],
        cu_seqlens_k=case["cu_k"],
        max_seqlen_q=case["max_q"],
        max_seqlen_k=case["max_k"],
        seqused_k=case["seqused_k"],
        block_table=case["block_table"],
        softmax_scale=scale,
        causal=causal,
        window_size=(-1, -1),
        num_splits=0,
    )
    assert result is not musa_flash_attn._UNHANDLED
    torch.musa.synchronize()
    return result


def test_whisper_dispatch_ops_resolve_to_flagos():
    from vllm_fl.dispatch import get_default_manager, resolve_op

    for op_name in (
        "whisper_encoder_add",
        "whisper_encoder_addmm",
        "whisper_encoder_layer_norm",
        "whisper_encoder_sdpa",
        "whisper_flash_attn_varlen",
        "paged_cross_attention",
    ):
        assert callable(resolve_op(op_name))
        assert get_default_manager().get_selected_impl_id(op_name) == "default.flagos"


def test_whisper_encoder_add_matches_cpu_reference():
    from vllm_fl.dispatch import call_op

    gen = torch.Generator(device="cpu").manual_seed(1001)
    self_tensor = (
        torch.randn(1, 1500, 1280, generator=gen, dtype=torch.float16)
        .mul_(0.1)
        .to(DEVICE)
    )
    other = (
        torch.randn(1500, 1280, generator=gen, dtype=torch.float16).mul_(0.1).to(DEVICE)
    )
    expected = self_tensor.detach().cpu().float() + other.detach().cpu().float()
    actual = call_op("whisper_encoder_add", self_tensor, other, alpha=1)
    _assert_close(actual, expected, atol=2e-3)


@pytest.mark.parametrize("transpose_weight", [False, True])
def test_whisper_encoder_addmm_matches_cpu_reference(transpose_weight):
    from vllm_fl.dispatch import call_op

    gen = torch.Generator(device="cpu").manual_seed(1002)
    bias = torch.randn(1280, generator=gen, dtype=torch.float16).mul_(0.1).to(DEVICE)
    mat1 = (
        torch.randn(1500, 1280, generator=gen, dtype=torch.float16).mul_(0.1).to(DEVICE)
    )
    weight = (
        torch.randn(1280, 1280, generator=gen, dtype=torch.float16).mul_(0.1).to(DEVICE)
    )
    mat2 = weight.t() if transpose_weight else weight
    expected = (
        bias.detach().cpu().float()
        + mat1.detach().cpu().float() @ mat2.detach().cpu().float()
    )
    actual = call_op("whisper_encoder_addmm", bias, mat1, mat2, beta=1, alpha=1)
    _assert_close(actual, expected, atol=5e-3)


def test_whisper_encoder_layer_norm_matches_cpu_reference():
    from vllm_fl.dispatch import call_op

    gen = torch.Generator(device="cpu").manual_seed(1003)
    hidden = (
        torch.randn(1, 1500, 1280, generator=gen, dtype=torch.float16)
        .mul_(0.1)
        .to(DEVICE)
    )
    weight = torch.randn(1280, generator=gen, dtype=torch.float16).to(DEVICE)
    bias = torch.randn(1280, generator=gen, dtype=torch.float16).to(DEVICE)
    expected = F.layer_norm(
        hidden.detach().cpu().float(),
        (1280,),
        weight.detach().cpu().float(),
        bias.detach().cpu().float(),
        1e-5,
    )
    output, mean, rstd = call_op(
        "whisper_encoder_layer_norm", hidden, (1280,), weight, bias, 1e-5
    )
    _assert_close(output, expected, atol=3e-3)
    assert mean.shape == (1, 1500, 1)
    assert rstd.shape == (1, 1500, 1)
    assert torch.isfinite(mean).all() and torch.isfinite(rstd).all()


def test_whisper_encoder_sdpa_patch_matches_cpu_reference():
    gen = torch.Generator(device="cpu").manual_seed(1004)
    shape = (1, 128, 20, 64)
    query_4d = (
        torch.randn(shape, generator=gen, dtype=torch.float16).mul_(0.1).to(DEVICE)
    )
    key_4d = torch.randn(shape, generator=gen, dtype=torch.float16).mul_(0.1).to(DEVICE)
    value_4d = (
        torch.randn(shape, generator=gen, dtype=torch.float16).mul_(0.1).to(DEVICE)
    )

    class FakeAttention:
        num_heads = 20
        num_kv_heads = 20
        head_size = 64
        scale = 64**-0.5

        @staticmethod
        def view_qkv_to_4d(query, key, value, bsz, q_len, kv_len):
            return (
                query.view(bsz, q_len, 20, 64),
                key.view(bsz, kv_len, 20, 64),
                value.view(bsz, kv_len, 20, 64),
            )

        def _forward_sdpa(self, query, key, value, cu_seqlens=None):
            raise AssertionError("original SDPA must not run")

    attention = FakeAttention()
    FakeAttention._forward_sdpa = patch._make_whisper_encoder_sdpa_forward(
        FakeAttention._forward_sdpa
    )
    output = attention._forward_sdpa(
        query_4d.reshape(1, 128, -1),
        key_4d.reshape(1, 128, -1),
        value_4d.reshape(1, 128, -1),
    )
    expected = (
        F.scaled_dot_product_attention(
            query_4d.detach().cpu().float().permute(0, 2, 1, 3),
            key_4d.detach().cpu().float().permute(0, 2, 1, 3),
            value_4d.detach().cpu().float().permute(0, 2, 1, 3),
            is_causal=False,
            scale=attention.scale,
        )
        .permute(0, 2, 1, 3)
        .reshape(1, 128, -1)
    )
    _assert_close(output, expected, atol=5e-3)


def test_whisper_encoder_wrapper_preserves_upstream_and_scopes_routes(monkeypatch):
    real_dispatch_call = patch._dispatch_call
    calls: list[str] = []

    def spy_dispatch_call(op_name, *args, **kwargs):
        calls.append(op_name)
        return real_dispatch_call(op_name, *args, **kwargs)

    monkeypatch.setattr(patch, "_dispatch_call", spy_dispatch_call)
    gen = torch.Generator(device="cpu").manual_seed(1005)

    class MiniEncoder:
        def __init__(self):
            self.embed_positions = types.SimpleNamespace(
                weight=torch.randn(32, 16, generator=gen, dtype=torch.float16)
                .mul_(0.1)
                .to(DEVICE)
            )
            self.layer_norm = torch.nn.LayerNorm(16).half().to(DEVICE)
            with torch.no_grad():
                self.layer_norm.weight.copy_(
                    torch.randn(16, generator=gen, dtype=torch.float16).to(DEVICE)
                )
                self.layer_norm.bias.copy_(
                    torch.randn(16, generator=gen, dtype=torch.float16).to(DEVICE)
                )

        def forward(self, features):
            embeds = features.transpose(-1, -2)
            embeds = (embeds + self.embed_positions.weight[: embeds.size(-2), :]).to(
                embeds.dtype
            )
            # Same-shape residual add must stay on the native path.
            embeds = embeds + torch.zeros_like(embeds)
            return self.layer_norm(embeds)

    unpatched = MiniEncoder()
    features = (
        torch.randn(1, 16, 32, generator=gen, dtype=torch.float16).mul_(0.1).to(DEVICE)
    )
    expected = unpatched.forward(features)

    MiniEncoder.forward = patch._make_encoder_forward(MiniEncoder.forward)
    patched = MiniEncoder()
    with torch.no_grad():
        patched.embed_positions.weight.copy_(unpatched.embed_positions.weight)
        patched.layer_norm.weight.copy_(unpatched.layer_norm.weight)
        patched.layer_norm.bias.copy_(unpatched.layer_norm.bias)
    assert patch._install_encoder_layer_norm_site(patched)

    actual = patched.forward(features)
    _assert_close(actual, expected, atol=3e-3)
    assert calls == ["whisper_encoder_add", "whisper_encoder_layer_norm"]


def test_varlen_patch_matches_cpu_reference_for_paged_and_dense():
    heads, dim = 20, 64
    cases = [
        (
            "paged_decode_b17",
            _make_paged_varlen_case(
                batch=17,
                q_lens=[1] * 17,
                kv_lens=[1, 17, 63, 64, 65, 128, 447, 448] * 2 + [64],
                heads=heads,
                dim=dim,
                seed=301,
            ),
            True,
        ),
        (
            "paged_prefill_noncausal",
            _make_paged_varlen_case(
                batch=3,
                q_lens=[2, 4, 1],
                kv_lens=[5, 130, 448],
                heads=heads,
                dim=dim,
                seed=302,
            ),
            False,
        ),
        (
            "dense_batched_noncausal",
            _make_dense_varlen_case(
                q_lens=[2, 3, 1, 5, 9], heads=heads, dim=dim, seed=303
            ),
            False,
        ),
    ]
    for name, case, causal in cases:
        scale = float(case["q"].shape[-1]) ** -0.5
        actual = _route_varlen(case, causal=causal)
        expected = _reference_varlen(
            case["q"],
            case["k"],
            case["v"],
            case["cu_q"].detach().to("cpu").tolist(),
            case["cu_k"].detach().to("cpu").tolist()
            if case["cu_k"] is not None
            else None,
            case["seqused_k"].detach().to("cpu").tolist()
            if case["seqused_k"] is not None
            else None,
            case["block_table"],
            causal=causal,
            scale=scale,
        )
        _assert_close(actual, expected, atol=2e-3)


def test_varlen_musa_graph_replays_updated_inputs():
    case_a = _make_paged_varlen_case(
        batch=4,
        q_lens=[1, 1, 1, 1],
        kv_lens=[17, 64, 129, 448],
        seed=401,
    )
    case_b = _make_paged_varlen_case(
        batch=4,
        q_lens=[1, 1, 1, 1],
        kv_lens=[64, 65, 256, 448],
        seed=402,
    )
    static = {
        key: torch.empty_like(case_a[key])
        for key in ("q", "k", "v", "out", "cu_q", "seqused_k", "block_table")
    }
    scale = float(case_a["q"].shape[-1]) ** -0.5

    def copy_case(src):
        for key in ("q", "k", "v", "cu_q", "seqused_k", "block_table"):
            static[key].copy_(src[key])

    copy_case(case_a)
    static["out"].zero_()
    patch._route_varlen_to_flaggems(
        q=static["q"],
        k=static["k"],
        v=static["v"],
        out=static["out"],
        cu_seqlens_q=static["cu_q"],
        cu_seqlens_k=None,
        max_seqlen_q=1,
        max_seqlen_k=448,
        seqused_k=static["seqused_k"],
        block_table=static["block_table"],
        softmax_scale=scale,
        causal=True,
        window_size=(-1, -1),
        num_splits=0,
    )
    torch.musa.synchronize()

    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        patch._route_varlen_to_flaggems(
            q=static["q"],
            k=static["k"],
            v=static["v"],
            out=static["out"],
            cu_seqlens_q=static["cu_q"],
            cu_seqlens_k=None,
            max_seqlen_q=1,
            max_seqlen_k=448,
            seqused_k=static["seqused_k"],
            block_table=static["block_table"],
            softmax_scale=scale,
            causal=True,
            window_size=(-1, -1),
            num_splits=0,
        )
    torch.musa.synchronize()

    for src in (case_a, case_b, case_a):
        copy_case(src)
        static["out"].fill_(float("nan"))
        graph.replay()
        torch.musa.synchronize()
        expected = _reference_varlen(
            static["q"],
            static["k"],
            static["v"],
            static["cu_q"].detach().to("cpu").tolist(),
            seqused_k=static["seqused_k"].detach().to("cpu").tolist(),
            block_table=static["block_table"],
            causal=True,
            scale=scale,
        )
        _assert_close(static["out"], expected, atol=2e-3)


def test_varlen_unsupported_softcap_falls_back_before_dispatch(monkeypatch):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("dispatch must not run for unsupported softcap")

    monkeypatch.setattr(patch, "_dispatch_call", fail_if_called)
    q = torch.zeros(2, 20, 64, dtype=torch.float16, device=DEVICE)
    result = patch._route_varlen_to_flaggems(
        q=q,
        k=q,
        v=q,
        out=torch.empty_like(q),
        cu_seqlens_q=torch.arange(3, dtype=torch.int32, device=DEVICE),
        cu_seqlens_k=torch.arange(3, dtype=torch.int32, device=DEVICE),
        max_seqlen_q=1,
        max_seqlen_k=1,
        softcap=0.1,
    )
    assert result is musa_flash_attn._UNHANDLED


def test_paged_cross_attention_dispatch_matches_cpu_reference():
    pytest.importorskip("flaggems_vllm")
    from vllm_fl.dispatch import call_op

    gen = torch.Generator(device="cpu").manual_seed(500)
    batch, heads, head_size, block_size, kv_len = 4, 20, 64, 64, 1500
    pages = math.ceil(kv_len / block_size)
    width = pages + 2
    num_blocks = batch * width + 16
    q = (
        torch.randn(batch, heads, head_size, generator=gen, dtype=torch.float16)
        .mul_(0.1)
        .to(DEVICE)
    )
    kv_cache = (
        torch.randn(
            num_blocks,
            heads,
            block_size,
            2 * head_size,
            generator=gen,
            dtype=torch.float16,
        )
        .mul_(0.1)
        .to(DEVICE)
    )
    block_table = torch.empty(batch, width, dtype=torch.int32)
    for row in range(batch):
        block_table[row] = torch.arange(row * width, (row + 1) * width)
    block_table = block_table.to(DEVICE)
    seq_lens = torch.full((batch,), kv_len, dtype=torch.int32, device=DEVICE)
    scale = head_size**-0.5

    actual = call_op(
        "paged_cross_attention",
        q,
        kv_cache,
        block_table,
        seq_lens,
        None,
        kv_len,
        softmax_scale=scale,
        decode_only=True,
    )
    expected = _reference_paged_cross(q, kv_cache, block_table, seq_lens, scale)
    _assert_close(actual, expected, atol=5e-3)
