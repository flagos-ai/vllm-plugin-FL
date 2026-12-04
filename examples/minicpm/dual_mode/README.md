# Optional MiniCPM5-2B batch service on BI-V150

Run the integrated K8V4 service and the heyewuyue #827 batch service on separate BI-V150 cards. Clients select a URL for each task. Each request stays on its selected backend through completion.

| URL path | Backend |
| --- | --- |
| `/v1/completions`, `/v1/chat/completions` | Integrated MiniCPM5-2B with dense K8V4 by default or optional sparse64 |
| `/batch/v1/completions`, `/batch/v1/chat/completions` | #827 balanced mode for explicit fixed-length batch jobs |

Both endpoints accept the model name `minicpm` and support streaming. The `X-MiniCPM-Mode` response header identifies the selected backend. The caller selects the batch URL for workloads with known prompt lengths. vLLM schedules the requests, and #827 checks its prefill conditions at each step.

## Start the services

Use the BI-V150 competition image with Python 3.12, vLLM 0.24.0, CoreX 4.5.0, FlagTree 0.7.1a2, aiohttp and GNU patch. Provide two available BI-V150 devices, the paired [FlagGems checkout](https://github.com/flagos-ai/FlagGems/pull/10675) at `c0262cb9`, and the original [heyewuyue submission](https://github.com/flagos-ai/vllm-plugin-FL/pull/827) extracted with its `FlagGems/` and `vllm-plugin-FL/` directories intact. The patches apply to those submission trees.

From the root of this plugin checkout, prepare a new copy of the batch sources. The script raises the per-prompt prefill limit to 32,768 and chunks the prefill MLP workspace.

```bash
bash examples/minicpm/dual_mode/prepare_batch.sh /path/to/heyewuyue /workspace/minicpm-batch
FL_ILUVATAR_SPARSE_K8V4=64 bash examples/minicpm/dual_mode/serve.sh \
  0 1 /path/to/integrated/FlagGems /workspace/minicpm-batch
```

Replace `0 1` with the available device IDs. Omit `FL_ILUVATAR_SPARSE_K8V4` for dense on the integrated service. The router and backends bind to loopback. The default router port is 9160, and the next two ports are used by the backends. Set `MINICPM_ROUTER_PORT` to override it.

The example expects the model at `/workspace/MiniCPM5-2B`. Use `MINICPM_MODEL_PATH` for another location. Both services start with prefix caching disabled and GPU memory utilization at 0.74. The options `MINICPM_GENERAL_MEMORY_UTILIZATION` and `MINICPM_BATCH_MEMORY_UTILIZATION` set independent memory budgets. A prior #827 long-context test at 0.85 encountered an allocation failure.

## Verify the routes

```bash
bash examples/minicpm/dual_mode/verify.sh
```

Use the same model path and router port as the launcher. The script checks JSON and SSE responses on both URLs, runs the mixed workload and the 16K batch workload in parallel, then runs the 32K batch workload and the two fixed-length comparisons on the general route.

## BI-V150 verification results

These runs used two cards, 0.74 memory utilization, prefix caching disabled, and sparse64 on the general route. Each row is one timed run through the router. The general fixed-length runs were collected separately with the same request parameters as the batch runs.

| Route and workload | Total tok/s | Mean / P99 TTFT (s) | Successful |
| --- | ---: | ---: | ---: |
| General, mixed 2K–32K, concurrency 32 | 10,778.47 | 11.86 / 44.64 | 64/64 |
| General, fixed 16K, concurrency 64 | 11,464.07 | 19.44 / 71.96 | 128/128 |
| #827, fixed 16K, concurrency 64 | 27,845.65 | 16.33 / 30.19 | 128/128 |
| General, fixed 32K, concurrency 32 | 9,241.61 | 53.05 / 104.46 | 32/32 |
| #827, fixed 32K, concurrency 32 | 26,137.19 | 18.04 / 32.90 | 32/32 |

All five runs had zero preemptions. The batch route passed 15/15 multi-hop retrieval checks across 4K, 16K and 32K. One MATH-500 Level 3 run scored 100/105 (95.24%), close to the 95% threshold. The prior direct run of the same #827 configuration scored 102/105.
