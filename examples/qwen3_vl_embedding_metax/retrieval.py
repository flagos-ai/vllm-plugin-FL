# SPDX-License-Identifier: Apache-2.0
"""Independent full-corpus cosine rescoring of the two E1 retrieval tasks."""

import gzip
import hashlib
import json
import math
from pathlib import Path

TASKS = {"SciFact": (300, 5183, 72.5895), "ArguAna": (1406, 8674, 53.599)}
DISCOUNTS = [1 / math.log2(i + 2) for i in range(10)]


def ndcg(qid, ranked, relevant, exclude_self):
    kept = [k for k in ranked if not exclude_self or qid != k]
    dcg = math.fsum(w for w, key in zip(DISCOUNTS, kept) if key in relevant)
    # Keep all judged queries, including targets absent from the corpus.
    return dcg / math.fsum(DISCOUNTS[: len(relevant)]) if relevant else 0.0


def load(task, root):
    def rows(filename):
        with (root / task.lower() / filename).open(encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)

    labels = {}
    for r in rows("qrels/test.jsonl"):
        key = str(r["query-id"])
        labels.setdefault(key, set())
        if int(r["score"]) == 1:
            labels[key].add(str(r["corpus-id"]))
    queries = {
        str(r["_id"]): r["text"]
        for r in rows("queries.jsonl")
        if str(r["_id"]) in labels
    }
    docs = {
        str(r["_id"]): r.get("title", "") + " " + r["text"]
        for r in rows("corpus.jsonl")
    }
    if labels.keys() != queries.keys() or (len(queries), len(docs)) != TASKS[task][:2]:
        raise ValueError(f"Unexpected query or corpus cardinality for {task}")
    return labels, queries, docs


def embed(texts, model, request, receipts):
    import numpy as np

    result = []
    for i in range(0, len(texts), 16):
        batch = texts[i : i + 16]
        payload = json.dumps(
            dict(model=model, input=batch, encoding_format="float")
        ).encode()
        reply = json.loads(request("v1/embeddings", payload))
        rows = sorted(reply["data"], key=lambda r: r["index"])
        if reply.get("model") != model or [r["index"] for r in rows] != list(
            range(len(batch))
        ):
            raise ValueError("Unexpected model or missing embedding rows")
        x = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
        if x.shape != (len(batch), 4096) or not np.isfinite(x).all():
            raise ValueError("Malformed retrieval vectors")
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        if np.any(abs(norms - 1) >= 0.015):
            raise ValueError("Vectors are not L2 normalized")
        receipts.append(
            dict(
                batch=len(batch),
                input=hashlib.sha256(payload).hexdigest(),
                vectors=hashlib.sha256(x.tobytes()).hexdigest(),
            )
        )
        result.append(x / norms)
    return np.concatenate(result)


def evaluate(model, request, out, hashes):
    import numpy as np

    root = Path("/mteb")
    for filename, expected in hashes.items():
        with (root / filename).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Wrong dataset revision: {filename}")
    reports = []
    for task, (qcount, dcount, minimum) in TASKS.items():
        labels, queries, docs = load(task, root)
        receipts = []
        ids = sorted(docs, reverse=True)
        q = embed(list(queries.values()), model, request, receipts)
        d = embed([docs[k] for k in ids], model, request, receipts)
        scores = q @ d.T
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite cosine scores")
        per_query = []
        with gzip.open(out / f"{task}.jsonl.gz", "wt", encoding="utf-8") as f:
            for qid, row in zip(queries, scores, strict=True):
                top = np.argsort(-row, kind="stable")[:1000]
                ranked = [ids[j] for j in top]
                value = ndcg(qid, ranked, labels[qid], task == "ArguAna")
                per_query.append(value)
                print(json.dumps(dict(id=qid, ndcg10=value, top20=ranked[:20])), file=f)
        (out / f"{task}-receipts.json").write_text(json.dumps(receipts) + "\n")
        score = 100 * math.fsum(per_query) / qcount
        summary = dict(
            task=task,
            queries=qcount,
            documents=dcount,
            batches=len(receipts),
            ndcg10_pct=score,
            minimum=minimum,
            passed=score >= minimum,
        )
        print(json.dumps(summary), flush=True)
        reports.append(summary)
    return reports
