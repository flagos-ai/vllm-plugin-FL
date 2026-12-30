"""Offline TP2 acceptance for dense and MoE Qwen GPTQ models."""

import json
import os
from pathlib import Path

import pytest


def probe(worker, install=False):
    from collections import Counter

    from vllm_fl.compilation.graph import GraphWrapper
    from vllm_fl.quantization.wna16.moe_experts import (
        FLPackedWNA16ActOrderExperts,
        FLPackedWNA16Experts,
    )

    if install:
        counts = worker.wna16_test_replays = Counter()
        for wrapper in GraphWrapper._all_instances:
            for descriptor, entry in wrapper.concrete_graph_entries.items():
                if entry.graph is None:
                    continue
                key = f"{wrapper.runtime_mode.name}-{descriptor.num_tokens}"
                original = entry.graph.replay

                def counted(original=original, key=key):
                    original()
                    counts[key] += 1

                entry.graph.replay = counted

    experts = []
    linear = Counter()
    gated_norms = Counter()
    from vllm.model_executor.layers.layernorm import RMSNormGated

    for layer in worker.model_runner.get_model().modules():
        if isinstance(layer, RMSNormGated):
            gated_norms[type(layer).__module__ + "." + type(layer).__name__] += 1
        method = getattr(layer, "quant_method", None)
        kernel = getattr(method, "kernel", None)
        if kernel is not None:
            linear[type(kernel).__name__] += 1
        if isinstance(method, FLPackedWNA16ActOrderExperts):
            experts.append((type(method).__name__, method.bits, layer.packed2.shape[0]))
        elif isinstance(method, FLPackedWNA16Experts):
            experts.append(
                (type(method).__name__, method.bits, layer.w2_qweight.shape[0])
            )
    return dict(
        rank=worker.rank,
        experts=experts,
        linear=dict(linear),
        gated_norms=dict(gated_norms),
        replay=dict(worker.wna16_test_replays),
    )


def verify(model, tokenizer, mode):
    from vllm import LLM, SamplingParams

    piecewise = mode == "full-piecewise"
    compilation = dict(
        mode=3 if piecewise else 0,
        backend="eager",
        cudagraph_mode="FULL_AND_PIECEWISE" if piecewise else "FULL_DECODE_ONLY",
        cudagraph_capture_sizes=[1, 2, 32, 64, 128] if piecewise else [1, 2],
        cudagraph_num_of_warmups=2,
    )
    if piecewise:
        compilation["pass_config"] = dict(fuse_norm_quant=False, fuse_act_quant=False)
    llm = LLM(
        model=model,
        tokenizer=tokenizer,
        language_model_only=True,
        tensor_parallel_size=2,
        dtype="bfloat16",
        max_model_len=2048,
        max_num_seqs=2,
        max_num_batched_tokens=2048,
        kv_cache_memory_bytes=2 * 1024**3,
        enable_prefix_caching=False,
        enforce_eager=mode == "eager",
        compilation_config=compilation if mode != "eager" else {},
        logprobs_mode="raw_logits",
    )
    llm.collective_rpc(probe, kwargs={"install": True})
    answers, snapshots = [], []
    for questions in (
        ["What is 2+2? Reply with the number only."],
        [
            "What is 7+2? Reply with the number only.",
            "What is 6+2? Reply with the number only. Please give only the final answer.",
        ],
    ):
        chats = [[{"role": "user", "content": question}] for question in questions]
        for request in llm.chat(
            chats,
            SamplingParams(temperature=0, max_tokens=16, logprobs=1),
            chat_template_kwargs={"enable_thinking": False},
        ):
            answer = request.outputs[0]
            answers.append(
                dict(
                    ids=list(answer.token_ids),
                    text=answer.text,
                    first_logit=answer.logprobs[0][answer.token_ids[0]].logprob,
                )
            )
        snapshots.append(llm.collective_rpc(probe))
    return dict(model=model, mode=mode, answers=answers, snapshots=snapshots)


def check_result(result):
    config = json.loads((Path(result["model"]) / "config.json").read_text())
    ordered = config["quantization_config"]["desc_act"]
    bits = config["quantization_config"]["bits"]
    snapshots = result["snapshots"]
    mode = result["mode"]
    assert [answer["text"].strip() for answer in result["answers"]] == ["4", "9", "8"]
    text_config = config.get("text_config", config)
    expected_method = (
        "FLPackedWNA16ActOrderExperts" if ordered else "FLPackedWNA16Experts"
    )
    assert {worker["rank"] for worker in snapshots[-1]} == {0, 1}
    for first, last in zip(*snapshots):
        if "Qwen3_5MoeForCausalLM" in config["architectures"]:
            assert (
                list(map(tuple, last["experts"]))
                == [(expected_method, bits, text_config["num_experts"])]
                * text_config["num_hidden_layers"]
            )
        else:
            assert not last["experts"]
        assert last["linear"][
            "FLGPTQW8A16LinearKernel"
            if bits == 8
            else "FLGPTQW4A16ActOrderLinearKernel"
            if ordered
            else "FLWNA16LinearKernel"
        ]
        counts = last["replay"]
        if mode != "eager":
            assert counts["FULL-1"] and counts["FULL-2"]
        if mode == "full-piecewise":
            assert first["replay"]["PIECEWISE-32"] and counts["PIECEWISE-64"]


@pytest.mark.skipif(
    not all(os.environ.get(k) for k in ("FL_GPTQ_MODEL", "FL_GPTQ_TOKENIZER")),
    reason="requires local checkpoint and two devices",
)
def test_wna16_gptq():
    result = verify(
        os.environ["FL_GPTQ_MODEL"],
        os.environ["FL_GPTQ_TOKENIZER"],
        os.environ.get("FL_GPTQ_MODE", "full-piecewise"),
    )
    if output := os.environ.get("FL_GPTQ_RESULT"):
        Path(output).write_text(json.dumps(result, indent=2))
    check_result(result)
    if baseline := os.environ.get("FL_GPTQ_REFERENCE"):
        expected = json.loads(Path(baseline).read_text())["answers"]
        for actual, reference in zip(result["answers"], expected, strict=True):
            assert actual["ids"] == reference["ids"]
            assert abs(actual["first_logit"] - reference["first_logit"]) <= 0.125


if __name__ == "__main__":
    test_wna16_gptq()
