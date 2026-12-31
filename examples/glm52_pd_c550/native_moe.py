# SPDX-License-Identifier: Apache-2.0
"""Bridge the vendor MoE ABI on the native control only. No device work on import."""

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

from native_check import OP_SHA256, PACKAGES, audit_loaded, require

ALIGNMENT = "mcoplib-0.4.15/align7"
UPSTREAM = "36428c27bad9bf5ffe5debf9e34bccbc888adb68ad3eb972f6c9ff080e7f683e"
H, I_TP, E, K = 6144, 128, 256, 8


def align(
    topk_ids,
    num_experts,
    block_size,
    sorted_token_ids,
    experts_ids,
    num_tokens_post_pad,
    expert_map=None,
    scatter_idx=None,
):
    # vLLM 0.32 forwards an eighth argument even in the absence of
    # a scatter output. The pinned MetaX operator accepts seven.
    if scatter_idx is not None:
        raise NotImplementedError(
            "The native GLM control cannot return scatter indices"
        )
    import torch

    return torch.ops._moe_C.moe_align_block_size(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        experts_ids,
        num_tokens_post_pad,
        expert_map,
    )


def install():
    import torch

    from vllm import _custom_ops as ops

    audit_loaded()
    require(
        version("mcoplib") == PACKAGES["mcoplib"], "Unexpected native operator package"
    )
    ext = Path(sys.modules["mcoplib._C"].__file__).resolve()
    digest = hashlib.sha256()
    with ext.open("rb") as fp:
        for block in iter(lambda: fp.read(1 << 20), b""):
            digest.update(block)
    require(
        ext == Path("/opt/native/site/mcoplib/_C.abi3.so")
        and digest.hexdigest() == OP_SHA256,
        "Wrong native extension",
    )
    require(
        hashlib.sha256(Path(ops.__file__).read_bytes()).hexdigest() == UPSTREAM,
        "Unexpected vLLM custom operator bindings",
    )
    schema = torch.ops._moe_C.moe_align_block_size.default._schema
    require(
        [a.name for a in schema.arguments]
        == [
            "topk_ids",
            "num_experts",
            "block_size",
            "sorted_token_ids",
            "experts_ids",
            "num_tokens_post_pad",
            "maybe_expert_map",
        ],
        "Unexpected native MoE alignment ABI",
    )
    require(
        ops.moe_align_block_size is align
        or ops.moe_align_block_size.__module__ == ops.__name__,
        "Another alignment wrapper was installed",
    )
    ops.moe_align_block_size = align
    return ALIGNMENT


def active():
    ops = sys.modules.get("vllm._custom_ops")
    require(
        ops is not None and ops.moe_align_block_size is align,
        "Native MoE adapter not active",
    )
    return ALIGNMENT


def device():
    import torch

    from vllm.plugins import load_general_plugins

    load_general_plugins()
    # isort: split
    from vllm_metax.model_executor.layers.fused_moe.oracle.int8 import (
        convert_to_int8_moe_kernel_format,
        make_int8_moe_kernel,
        make_int8_moe_quant_config,
        select_int8_moe_backend,
    )

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kInt8DynamicTokenSym,
        kInt8StaticChannelSym,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    require(torch.cuda.device_count() == 1, "Assign one device to this check")
    torch.cuda.set_device(0)
    d = torch.device("cuda", 0)
    init_workspace_manager(d)
    require(
        all(version(k) == v for k, v in PACKAGES.items()), "Unexpected native packages"
    )
    install()

    def weights():
        # Gating channel and value are constant across the 128 inner columns, with independent scales.
        idx = torch.arange(E, dtype=torch.int32)[:, None, None]
        gate = (2 + idx % 4).to(torch.int8)
        up = (2 + (idx // 4) % 3).to(torch.int8)
        gate_up = torch.cat([gate.expand(-1, I_TP, 1), up.expand(-1, I_TP, 1)], dim=1)
        w1 = gate_up.to(d).expand(E, 2 * I_TP, H).contiguous()
        w2base = (1 + ((torch.arange(H)[None, :] + idx[:, :, 0]) % 5)).to(torch.int8)
        w2 = w2base.to(d).unsqueeze(-1).expand(E, H, I_TP).contiguous()
        s1 = torch.full((E, I_TP * 2, 1), 0.25, dtype=torch.float32, device=d)
        s2 = torch.full((E, H, 1), 1 / I_TP, dtype=torch.float32, device=d)
        return w1, w2, s1, s2

    def inputs(n, seed):
        # One nonzero value per input and per-token amax -> the activation quantization is exact.
        x = torch.zeros((n, H), dtype=torch.bfloat16)
        ix = torch.arange(n)
        v = (1 + (ix + seed) % 4).float() / 2
        x[ix, (ix * 197 + seed * 71) % H] = v.bfloat16()
        ids = (ix[:, None] * 7 + torch.arange(8)[None, :] * 11 + seed * 39).int() % E
        probs = torch.full((n, K), 1 / K, dtype=torch.float32)
        f = v[:, None] * ((2 + ids % 4).float() * 0.25)
        y = v[:, None] * ((2 + (ids // 4) % 3).float() * 0.25)
        combined = (torch.nn.functional.silu(f) * y).bfloat16().float()
        refs = []
        for j in range(5):
            g2 = (1 + (j + ids) % 5).float()
            refs.append(((combined * g2).bfloat16().float() * probs).sum(1).bfloat16())
        expect = torch.stack(refs, dim=-1).repeat(1, (H + 4) // 5)[:, :H].contiguous()
        return x.to(d), probs.to(d), ids.to(d), expect

    def run():
        pc = replace(FusedMoEParallelConfig.make_no_parallel(), tp_size=16)
        cfg = FusedMoEConfig(
            num_experts=E,
            experts_per_token=K,
            hidden_dim=H,
            intermediate_size=I_TP * 16,
            num_local_experts=E,
            num_logical_experts=E,
            activation=MoEActivation.SILU,
            device=d,
            routing_method=RoutingMethodType.DeepSeekV3,
            moe_parallel_config=pc,
            in_dtype=torch.bfloat16,
            router_logits_dtype=torch.float32,
            max_num_tokens=8192,
            max_capture_size=32,
        )
        be, cls = select_int8_moe_backend(
            config=cfg,
            weight_key=kInt8StaticChannelSym,
            activation_key=kInt8DynamicTokenSym,
        )
        require(
            cls.__module__.startswith("vllm_metax."), "Expected native vendor experts"
        )
        w1, w2, s1, s2 = weights()
        w1, w2 = convert_to_int8_moe_kernel_format(be, w1, w2, w13_scale=s1)
        quant = make_int8_moe_quant_config(
            w1_scale=s1, w2_scale=s2, per_act_token_quant=True
        )
        kernel = make_int8_moe_kernel(
            moe_quant_config=quant, moe_config=cfg, experts_cls=cls
        )

        def compute(x, p, ids):
            return kernel.apply(
                hidden_states=x,
                w1=w1,
                w2=w2,
                topk_weights=p,
                topk_ids=ids,
                activation=MoEActivation.SILU,
                global_num_experts=E,
                expert_map=None,
                apply_router_weight_on_input=False,
            )

        results = []
        for n in (128, 32, 14, 1):
            x, p, ids, expected = inputs(n, 1)
            raw = compute(x, p, ids)
            torch.cuda.synchronize()
            require(isinstance(raw, torch.Tensor), "Missing expert result")
            out = raw.cpu()
            require(
                out.shape == expected.shape and torch.isfinite(out).all(),
                "Invalid expert result",
            )
            error = (out.float() - expected.float()).abs()
            exact = (out == expected).sum().item()
            item = dict(
                n=n,
                count=out.numel(),
                exact=exact,
                max_error=error.max().item(),
                max_rel=(error / expected.abs().float()).max().item(),
                reference=expected[0, :5].tolist(),
                actual=out[0, :5].tolist(),
                dtype=str(out.dtype),
            )
            results.append(item)

            torch.testing.assert_close(
                out, expected, rtol=0.01, atol=0, check_dtype=True
            )
            if n <= 32:
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    compute(x, p, ids)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    y = compute(x, p, ids)
                graph.replay()
                torch.cuda.synchronize()
                require(
                    torch.equal(y.cpu(), out), "Initial graph replay changed MoE output"
                )
                new_x, new_p, new_ids, ref = inputs(n, 2)
                x.copy_(new_x)
                p.copy_(new_p)
                ids.copy_(new_ids)
                graph.replay()
                device_result = y.cpu()
                require(not torch.equal(out, device_result), "Stale MoE graph result")
                torch.testing.assert_close(device_result, ref, rtol=0.01, atol=0)
                got = compute(x, p, ids).cpu()
                require(
                    torch.equal(got, device_result),
                    "MoE replay differs from eager on changed inputs",
                )
                item["replay_eager_equal"] = True

        audit_loaded()
        print(
            json.dumps(
                dict(
                    scope="synthetic_single_shard_operator_check_only",
                    status="moe_passed",
                    alignment=active(),
                    backend=be.name,
                    results=results,
                    w13=list(w1.shape),
                    w2=list(w2.shape),
                    per_token=K,
                    peak=torch.cuda.max_memory_allocated(),
                )
            ),
            flush=True,
        )

    with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
        run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", action="store_true", required=True)
    parser.parse_args()
    device()
