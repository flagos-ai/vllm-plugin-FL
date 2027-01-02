# Copyright (c) 2026 BAAI. All rights reserved.
"""Rank four candidate passages using a local Qwen3-Reranker-8B server."""

import argparse
import json
import math
import sys
from urllib.request import Request, urlopen

QUERY = "What is the capital of China?"
DOCUMENTS = [
    "The capital of China is Beijing.",
    "Gravity is a force that attracts two bodies.",
    "Beijing has been the capital since 1949.",
    "Paris is the capital of France.",
]


def rerank(port: int, query: str, documents: list[str]) -> list[dict]:
    payload = {
        "model": "Qwen3-Reranker-8B",
        "query": query,
        "documents": documents,
        "truncate_prompt_tokens": -1,
    }
    request = Request(
        f"http://127.0.0.1:{port}/rerank",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=120) as response:
        results = json.load(response)["results"]

    indices = [row["index"] for row in results]
    if any(type(i) is not int for i in indices) or sorted(indices) != list(
        range(len(documents))
    ):
        raise ValueError("Expected one result per document with its original index")
    scores = [row["relevance_score"] for row in results]
    if not all(math.isfinite(s) and 0 <= s <= 1 for s in scores):
        raise ValueError("Expected finite relevance scores in [0, 1]")
    if scores != sorted(scores, reverse=True):
        raise ValueError("Expected descending relevance scores")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Expected a port between 1 and 65535")
    results = rerank(args.port, QUERY, DOCUMENTS)
    # Emit the server's order. The index refers to the original document list.
    json.dump(results, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
