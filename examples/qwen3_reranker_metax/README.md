# Qwen3-Reranker-8B on MetaX C550

Run the unquantized [Qwen3-Reranker-8B](https://www.modelscope.cn/models/Qwen/Qwen3-Reranker-8B)
checkpoint on one C550 in BF16. The pooling runner scores each query–document
pair with the `no` and `yes` classifier tokens, in that order. The `/rerank`
response contains document indices and relevance scores in descending order.

## Prerequisites

Use a MetaX environment with one visible device, Python 3.12, PyTorch
`2.8.0+metax3.7.0.7`, vLLM `0.24.0+empty`, Transformers `5.9.0`,
FlagTree `0.7.0.post2+metax3.6` and
[FlagGems 5.3.4](https://github.com/flagos-ai/FlagGems/tree/f7c55cb2fe1fb90fc713eafa6f63d7cbb73453a9).
The FL worker must pass asynchronous pooling outputs back to the engine
without synchronizing them. Check that the worker tests below pass before
serving. An assertion on `IntermediateTensors` for a completed pooling
request indicates a missing worker fix.

Follow the [non-NVIDIA setup](../../README.md#setup) for vLLM. From this
checkout, use the Python plugin build and the dependencies declared in
[pyproject.toml](../../pyproject.toml), including `modelscope==1.35.3`.
Run the tests in a development environment with the repository test dependencies.

```bash
env -u VLLM_VENDOR python -m pip install --no-build-isolation .
python -m pip check
python -m pytest -q tests/unit_tests/worker/test_pooling_output.py
```

## Serve and rank

Download the full checkpoint, including the tokenizer, config, weight index
and all five safetensors shards. Set `MODEL_DIR` to its local directory.
Start the server from the repository root in a clean shell without custom
FL dispatch overrides.

```bash
bash examples/qwen3_reranker_metax/serve.sh "$MODEL_DIR" 8000
```

The [launcher](serve.sh) binds to loopback. Wait for `Platform plugin fl is activated`
and server readiness. In a second shell in the same network namespace, run

```bash
curl --fail --silent --show-error http://127.0.0.1:8000/health
python examples/qwen3_reranker_metax/rerank.py --port 8000
```

The [client](rerank.py) asks for the capital of China. The first result should
have `index` 0 (Beijing). The client checks all four indices and scores without
sorting the response. Use `rerank(port, query, documents)` with your own strings
and look up the original document by `documents[result["index"]]`.

## Deployment details

- The [template](reranker.jinja) formats the instruction, query and one document
  per pair. The 32,768-token limit includes all template tokens. Keep prompts
  below the exact limit on vLLM 0.24.0. Full-length requests can stall at
  that boundary. For full-length evaluation, use a server capacity of 32,769
  and explicitly cap each request with `truncate_prompt_tokens=32768` and
  `truncation_side="right"`. The extra slot is for scheduling only.
- The launcher sets `VLLM_PLUGINS=fl` and `USE_FLAGGEMS=1` for the child process.
  Its explicit exclusion list replaces the platform defaults and clears any
  inherited whitelist and appended exclusions. It retains both `masked_fill`
  exclusions from [MetaX](../../vllm_fl/dispatch/config/metax.yaml) and keeps
  `mm_out` on the native path due to a BF16 linear throughput regression.
  Remove the extra exclusion only after rechecking scores, operator coverage
  and throughput at 1K, 4K and 16K on C550.
