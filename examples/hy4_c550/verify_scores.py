# SPDX-License-Identifier: Apache-2.0
import json
import math
import os
import re
import sys
from pathlib import Path

MODEL = "hy4-preview"
TASKS = {
    "math_500": (500, 848, ("none",)),
    "gpqa_diamond_generative_cot": (198, 2891, ("strict-match", "flexible-extract")),
}


def validate(result_file, task, expected, endpoint, generation):
    data = json.loads(result_file.read_text())
    conf = data["config"]
    model_args = dict(arg.split("=", 1) for arg in conf["model_args"].split(","))
    if (
        conf["model"] != "openai-chat-completions"
        or model_args.get("model") != MODEL
        or model_args.get("base_url") != endpoint
        or conf["gen_kwargs"] != generation
    ):
        raise ValueError("model, endpoint or generation settings differ")
    size, _, filters = TASKS[task]
    counts = data["n-samples"][task]
    if (counts.get("original"), counts.get("effective"), counts.get("timeout")) != (
        size,
        expected,
        0,
    ):
        raise ValueError(f"invalid sample/timeout count: {counts}")
    stamp = result_file.name[len("results_") : -len(".json")]
    samples = result_file.with_name(f"samples_{task}_{stamp}.jsonl")
    rows = {name: {} for name in filters}
    unfinished_reasoning = set()
    with samples.open() as stream:
        for line in stream:
            row = json.loads(line)
            subset = rows[row["filter"]]
            doc = row["doc_id"]
            if type(doc) is not int or not 0 <= doc < size or doc in subset:
                raise ValueError(f"duplicate or unexpected doc_id {doc}")
            if row.get("timeout") is not False:
                raise ValueError(
                    f"missing timeout flag or failed request for doc_id {doc}"
                )
            (response,) = row["resps"]
            (content,) = response
            if (
                not isinstance(content, str)
                or not content.strip()
                or content.strip().upper() == "<TIMEOUT>"
            ):
                raise ValueError(f"missing or timed-out response for doc_id {doc}")
            # Some reasoning templates open the think block in the prompt.
            answer = re.split(r"</think>", content, flags=re.I)[-1].strip()
            if not answer or "<think>" in answer.lower():
                # A model that used its output budget without a final answer still took the test.
                unfinished_reasoning.add(doc)
            score = row["exact_match"]
            if score not in (0, 1):
                raise ValueError(f"invalid exact_match for doc_id {doc}")
            subset[doc] = score
    scores = {}
    doc_ids = set(rows[filters[0]])
    for name, subset in rows.items():
        value = data["results"][task][f"exact_match,{name}"]
        if (
            len(subset) != expected
            or subset.keys() != doc_ids
            or not math.isclose(value, sum(subset.values()) / expected)
        ):
            raise ValueError(f"{name}: sample count or official aggregate mismatch")
        scores[name] = {"correct": int(sum(subset.values())), "exact_match": value}
    return {
        "count": expected,
        "scores": scores,
        "unfinished_think_tags": len(unfinished_reasoning),
        "result_file": str(result_file),
        "samples_file": str(samples),
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    endpoint = (
        os.environ.get("BASE_URL", "http://127.0.0.1:8058").rstrip("/")
        + "/v1/chat/completions"
    )
    gen = dict(temperature=0.9, top_p=1.0, top_k=-1, max_gen_toks=64000)
    rows = {}
    for task, (size, _, filters) in TASKS.items():
        (report,) = (root / task).rglob("results_*.json")
        row = validate(report, task, size, endpoint, gen)
        row["passed"] = row["scores"][filters[0]]["correct"] >= (
            457 if task == "math_500" else 172
        )
        rows[task] = row
    text = json.dumps(rows, indent=2)
    print(text)
    (root / "summary.json").write_text(text)
