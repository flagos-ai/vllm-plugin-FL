# SPDX-License-Identifier: Apache-2.0
"""Optional, offline C550 replay of the layer-3 projection on one TP16 slice."""

import hashlib
import json
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open


def layer(root):
    mapping = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    weight = torch.empty(256, 128, 2, 6144, dtype=torch.int8)
    scale = torch.empty(256, 128, 2, 1, dtype=torch.float32)
    with ExitStack() as stack:
        shards = {}

        def read(name):
            key = "model.layers.3.mlp." + name
            path = root / mapping[key]
            if path not in shards:
                shards[path] = stack.enter_context(
                    safe_open(path, framework="pt", device="cpu")
                )
            return shards[path].get_slice(key)

        for e in range(256):
            for col, proj in enumerate(("gate_proj", "up_proj")):
                prefix = f"experts.{e}.{proj}."
                weight[e, :, col].copy_(read(prefix + "weight")[:128, :])
                scale[e, :, col].copy_(read(prefix + "weight_scale")[:128, :])
        gate = read("gate.weight")[:, :].float()
        bias = read("gate.e_score_correction_bias")[:].float()
    return weight.flatten(1, 2).cuda(), scale.flatten(1, 2).cuda(), gate, bias


def routes(ids):
    # Pad each expert to 16 assignments. Indices at the sentinel are masked.
    count = ids.numel()
    order = torch.full((count + 256 * 15,), count, dtype=torch.int32)
    experts = torch.full(((order.numel() + 15) // 16,), -1, dtype=torch.int32)
    cursor = 0
    for e in range(256):
        indices = (ids.flatten() == e).nonzero().flatten()
        end = cursor + (indices.numel() + 15) // 16 * 16
        order[cursor : cursor + indices.numel()] = indices
        experts[cursor // 16 : end // 16] = e
        cursor = end
    return (
        order.cuda(),
        experts.cuda(),
        torch.tensor([cursor], device="cuda", dtype=torch.int32),
    )


def check(w, sw, gate, bias, batch, seed):
    import glm52_mctlass_swiglu_epilogue as ext

    rng = torch.Generator().manual_seed(seed)
    h = torch.randn((batch, 6144), generator=rng).bfloat16().float()
    ids = (torch.nn.functional.linear(h, gate).sigmoid() + bias).topk(8).indices
    sx = h.abs().amax(1, keepdim=True) / 127
    x = (h / sx).round().clamp(-127, 127).to(torch.int8).cuda()
    sx = sx.cuda()
    order, experts, padded = routes(ids)
    out = torch.full((batch, 8, 256), torch.nan, device="cuda", dtype=torch.bfloat16)

    def run():
        ext.run(x, w, out, sx, sw, order, experts, padded, order.numel(), 8)

    run()
    eager = out.clone()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    out.fill_(torch.nan)
    graph.replay()
    even = out[..., ::2]
    if not torch.isfinite(out).all() or not torch.equal(eager, out):
        raise RuntimeError("Nonfinite W13 output or replay mismatch")
    if not torch.equal(even, out[..., 1::2]):
        raise RuntimeError("Interleaved SwiGLU lanes disagree")

    # Independently evaluate one gate/up pair per routed token.
    r = torch.arange(batch, device="cuda")[:, None]
    k = torch.arange(8, device="cuda")[None, :]
    idx = (r + k) % 128
    pair = torch.stack([2 * idx, 2 * idx + 1], -1)
    e = ids.cuda()[:, :, None]
    dot = (w[e, pair].int() * x[:, None, None, :].int()).sum(-1, dtype=torch.int32)
    z = (dot.float() * sx[:, :, None] * sw[e, pair, 0]).bfloat16().float()
    ref = (torch.nn.functional.silu(z[..., 0]) * z[..., 1]).bfloat16()
    actual = even[r, k, idx]
    torch.testing.assert_close(actual, ref, rtol=0.009, atol=1e-7)
    digest = hashlib.sha256(even.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return {
        "rows": batch,
        "seed": seed,
        "values": even.numel(),
        "checked": ref.numel(),
        "different": (ref != actual).sum().item(),
        "sha256": digest.hexdigest(),
    }


if __name__ == "__main__":
    torch.set_num_threads(2)
    values = layer(Path(sys.argv[1]))
    for rows in (14, 32):
        for value in (52901, 52902):
            print(json.dumps(check(*values, rows, value)))
