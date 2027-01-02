# Tests

Platform-agnostic test suite for the vllm-plugin-FL project. All tests are designed to run on both NVIDIA CUDA and Huawei Ascend NPU without modification.

## Architecture Overview

```
                          ┌──────────────┐
                          │  tests/run.py │  ← Unified entry point
                          └──────┬───────┘
                                 │
              ┌──────────────────┼──────────────────┐
              │                  │                   │
        ┌─────▼─────┐   ┌───────▼───────┐   ┌──────▼──────┐
        │ Unit Tests │   │  Functional   │   │  E2E Tests  │
        │ (no GPU)   │   │  (GPU, no     │   │ (GPU +      │
        │            │   │   models)     │   │  models)    │
        └────────────┘   └───────────────┘   └──────┬──────┘
                                                     │
                                              ┌──────┴──────┐
                                              │             │
                                        ┌─────▼────┐ ┌─────▼─────┐
                                        │Inference │ │ Serving   │
                                        │(LLM API) │ │(HTTP API) │
                                        └──────────┘ └───────────┘
```

**Key design principles:**

- **YAML-driven E2E tests**: Model configs in `tests/models/` drive both inference and serving smoke tests — no per-model test files needed.
- **Platform-aware orchestration**: Platform YAML configs (`tests/platforms/`) control which tests run on which hardware.
- **Process isolation**: Each E2E test case runs in its own subprocess via `run.py`, with device cleanup between cases.
- **Backend-agnostic fixtures**: The `device` fixture returns the correct device (`cuda:0` or `npu:0`) based on detected hardware.

## CI coverage uploads

Unit and functional tests keep their existing commands and output paths.
pytest-cov measures `vllm_fl`; `--cov-append` adds functional coverage to the
unit-test data and writes the combined `coverage-<platform>.json` in the checkout.
No JSON concatenation, ZIP packaging, or additional coverage-combine step is used.

After both suites pass, the functional job produces a second coverage.py JSON
for FlagCICD. To reproduce it, use the **same checkout** as the raw report:

```bash
python tools/coverage/platform_scope_report.py nvidia \
    coverage-nvidia.json coverage-applicable-nvidia.json
```

- `coverage-<platform>.json` retains full-package coverage for comparison.
- `coverage-applicable-<platform>.json` measures covered statements divided by
  executable statements in shared and platform-owned code. Both counts exclude
  other backend directories, explicit vendor-only paths and identifiable
  foreign-only bodies in selected shared files. The script lists these paths
  in `EXPLICIT` and `KNOWN_HYBRID_FILES`. Keep the vendor aliases and device
  types up to date when adding a backend. Ambiguous guards stay in scope.

GitHub artifacts retain both reports when available, including on fork PRs.
Failed tests can leave a partial raw report in the artifact. Only the applicable
report is sent to FlagCICD, once via `flagos-ai/FlagOps/actions/post-pytest-report@v2`
with the endpoint, token and report path. Failed tests, failed filtering or a
missing `FLAGCICD_API_TOKEN` skip publication. Reporting errors do not change
test results. Verify dashboard ingestion against the same device and run on
a trusted Nightly after merging. Historical full-package values use a different
denominator.

## Directory Structure

```
tests/
├── run.py                          # Unified test runner (wraps pytest)
├── conftest.py                     # Root fixtures: device, tolerance, markers
├── __init__.py
│
├── models/                         # Model YAML configs (drive E2E tests)
│   ├── qwen3/
│   │   ├── 4b_tp2.yaml
│   │   ├── 06b_tp2.yaml
│   │   └── next_tp8.yaml
│   ├── qwen3_5/
│   │   └── 35b_tp4.yaml
│   └── minicpm/
│       └── o45_tp4.yaml
│
├── platforms/                      # Platform-specific test configs
│   ├── nvidia.yaml                  # NVIDIA GPU: device types, tolerance, test matrix
│   ├── ascend.yaml                 # Huawei NPU: device types, tolerance, test matrix
│   └── template.yaml               # Template for adding new platforms
│
├── e2e_tests/                      # End-to-end tests (require GPU + model files)
│   ├── inference/
│   │   └── test_inference_smoke.py # Unified inference test (YAML-driven)
│   └── serving/
│       ├── test_serving_smoke.py   # Unified serving test (YAML-driven)
│       └── server_helper.py        # VllmServer lifecycle manager
│
├── functional_tests/               # Component-level GPU tests (no model files)
│   ├── conftest.py
│   ├── ops/
│   │   └── test_ops_correctness.py # Operator correctness vs reference impls
│   ├── compilation/
│   │   └── test_graph_capture.py   # Graph capture & replay (CUDA + NPU)
│   └── distributed/
│       └── test_collective_ops.py  # Collective ops (all_reduce, etc.)
│
├── unit_tests/                     # Fast isolated tests (no GPU required)
│   ├── conftest.py
│   ├── dispatch/                   # Op dispatch system
│   │   ├── test_call_op.py
│   │   ├── test_discovery.py
│   │   ├── test_manager.py
│   │   ├── test_policy.py
│   │   ├── test_registry.py
│   │   ├── test_types.py
│   │   ├── test_io_dumper.py
│   │   └── test_io_inspector.py
│   ├── distributed/                # Distributed communication
│   │   ├── test_communicator.py
│   │   └── test_flagcx.py
│   ├── compilation/                # Graph compilation
│   │   └── test_graph.py
│   ├── ops/                        # Operator unit tests
│   │   ├── test_activation.py
│   │   ├── test_layernorm.py
│   │   ├── test_numerical.py
│   │   └── test_rotary_embedding.py
│   ├── worker/                     # Worker & model runner
│   │   ├── test_worker.py
│   │   ├── test_model_runner.py
│   │   └── test_model_imports.py
│   └── flaggems/                   # FlagGems integration
│       ├── test_gems_whitelist.py
│       └── test_flaggems_get_ops.py
│
└── utils/                          # Shared test utilities
    ├── device_utils.py             # Backend detection & device abstraction
    ├── model_config.py             # YAML model config loader
    ├── platform_config.py          # Platform YAML config loader
    ├── cleanup.py                  # Device cleanup between E2E cases
    ├── gold.py                     # Gold-value comparison
    └── report.py                   # Test result reporting (JUnit XML + JSON)
```

## Running Tests

### Via `run.py` (recommended for CI and full runs)

`run.py` is the unified entry point that handles platform config, tolerance injection, test discovery, and structured reporting.

```bash
# Run all tests for a platform/device
python tests/run.py --platform cuda --device a100

# Run only unit tests
python tests/run.py --platform cuda --device a100 --scope unit

# Run only functional tests (ops, compilation, distributed)
python tests/run.py --platform cuda --device a100 --scope functional

# Run only E2E tests (inference + serving)
python tests/run.py --platform cuda --device a100 --scope e2e

# Run a specific E2E test case
python tests/run.py --platform cuda --device a100 \
    --scope e2e --task inference --model qwen3 --case 06b_tp2

# Dry-run — show what would be executed
python tests/run.py --platform cuda --device a100 --dry-run

# Ascend NPU
python tests/run.py --platform ascend --device 910b --scope unit
```

### Via `pytest` directly (for development)

```bash
# Unit tests (no GPU required)
pytest tests/unit_tests/ -v

# Functional tests (requires GPU)
pytest tests/functional_tests/ -v -s

# Single E2E inference test (requires env vars)
FL_TEST_MODEL=qwen3 FL_TEST_CASE=06b_tp2 \
    pytest tests/e2e_tests/inference/test_inference_smoke.py -v -s

# Single E2E serving test
FL_TEST_MODEL=qwen3 FL_TEST_CASE=next_tp8 \
    pytest tests/e2e_tests/serving/test_serving_smoke.py -v -s
```

### Filter by markers

```bash
pytest -m gpu               # Only GPU tests
pytest -m "not slow"        # Skip slow tests
pytest -m e2e               # Only E2E tests
pytest -m multi_gpu         # Only multi-GPU tests
pytest -m serial            # Tests that must run without xdist
```

## Model YAML Config Format

E2E tests are driven by YAML configs under `tests/models/<model>/<case>.yaml`. Each config defines the base LLM engine parameters and test behavior. For shared model families, keep these files as CUDA baseline configs and put platform/device differences in `tests/platforms/<platform>.yaml`.

### Model storage

CI hosts and job containers use the same persistent model hierarchy. Store all
models under `/data/models/`, mount `/data:/data` into the job container, and
reference the absolute host path from every model case. Qwen models must use
`/data/models/Qwen/<model-name>`. Hosts in mainland China may set
`HF_ENDPOINT=https://hf-mirror.com` when downloading with the Hugging Face CLI.
Set `HF_HUB_DISABLE_XET=1` as well so large files continue through the mirror
instead of contacting the Hugging Face Xet CAS service directly.

### Text model example

```yaml
# tests/models/qwen3/06b_tp2.yaml
llm:
  model: "/data/models/Qwen/Qwen3-0.6B"
  tensor_parallel_size: 2
  max_model_len: 8192
  gpu_memory_utilization: 0.7
  enforce_eager: true
  trust_remote_code: true

generate:
  prompts:
    - "Hello, my name is"
    - text: "The capital of France is"
      expected: "Paris"                    # Optional: substring validation
  sampling:
    max_tokens: 10
    temperature: 0.0
  parametrize:                             # Optional: Cartesian product of engine overrides
    enforce_eager: [true, false]

serve:                                     # Optional: serving test config
  endpoints: [completion]
  completion_prompt: "please introduce yourself"
  max_tokens: 20

# Quality-gate chat cases: explicit requests graded with the ten quality
# checks, executed by the serving (task: serving) and concurrent
# (task: concurrent) runners with JSON artifacts under test-results/gate/.
serve:
  chat_cases:
    - name: text-single-llm-details
      task: serving                        # serving (single requests) | concurrent (groups of 8)
      scenario: text_single                # contract scenario name
      messages:
        - role: "user"
          content: "..."
      expected:                            # required terms, in order
        - "large language model"
      min_length: 256
      max_tokens: 512
    - name: image-single-05
      task: serving
      scenario: image_single
      image_path: "tests/fixtures/images/sample.png"   # becomes a file:// URI
      prompt: "..."
      expected: ["hello"]
      min_length: 1
      max_tokens: 128
```

### Multimodal model example

```yaml
# tests/models/minicpm/o45_tp4.yaml
llm:
  model: "/data/models/MiniCPM"
  tensor_parallel_size: 4
  max_model_len: 2048
  enforce_eager: true
  trust_remote_code: true

generate:
  modality: audio                          # text (default) | audio | image | video
  prompts:
    - question: "What is 1+1?"
      asset_count: 0
    - question: "What is recited in the audio?"
      asset_count: 1
  assets:                                  # vllm built-in asset names
    - mary_had_lamb
    - winning_call
  sampling:
    max_tokens: 128
    temperature: 0.2
```

### Config fields reference

| Field | Type | Required | Description |
|---|---|---|---|
| `llm.model` | str | Yes | Model path (auto-skips if not found) |
| `llm.*` | dict | Yes | Arguments passed to `LLM()` constructor |
| `generate.modality` | str | No | `text` (default), `audio`, `image`, `video` |
| `generate.prompts` | list | Yes | Strings or dicts with `text`/`expected` (text) or `question`/`asset_count` (multimodal) |
| `generate.assets` | list | No | vllm built-in asset names (required for multimodal) |
| `generate.sampling` | dict | Yes | Arguments passed to `SamplingParams()` |
| `generate.parametrize` | dict | No | Key=engine param, value=list of values (Cartesian product) |
| `serve.endpoints` | list | No | Endpoints to test: `completion`, `chat` |
| `serve.completion_prompt` | str | No | Prompt for `/v1/completions` |
| `serve.chat_messages` | list | No | Messages for `/v1/chat/completions` |
| `serve.chat_cases` | list | No | Named chat requests run against one server; `expected` validates required response substrings and `generated_image: true` creates the local image fixture |
| `serve.max_tokens` | int | No | Max tokens for serving requests (default: 50) |
| `serve.api_key` | str | No | API key for authenticated endpoints |
| `serve.extra_engine` | dict | No | Engine param overrides for serving only |
| `chat_cases[].task` | str | Gate cases only | `serving` or `concurrent`; absent means a classic endpoint chat case |
| `chat_cases[].scenario` | str | Gate cases only | Contract scenario (`text_single`, `image_single`, `text_concurrent_8`, `image_concurrent_8`, `mixed_concurrent_8`) |
| `chat_cases[].image_path` | str | Gate image cases | Repo-relative image file, sent as a `file://` URI |
| `chat_cases[].prompt` | str | Gate image cases | Text part of the multimodal request |
| `chat_cases[].expected` | list | Gate cases only | Required response terms, checked in order |
| `chat_cases[].min_length` | int | Gate cases only | Minimum response length |
| `chat_cases[].max_tokens` | int | Gate cases only | Per-request max tokens (overrides `serve.max_tokens`) |

Platform `device_overrides.<device>.<case>` can override any `llm`, `generate`,
`serve`, or `concurrent` field for that device. A `null` value removes the
inherited key from the base model YAML. Never override `serve.chat_cases`
with a list: the deep merge replaces lists wholesale and would discard the
model YAML's explicit gate inventory.

When only a subset of a device's cases needs extra options (for example
graph-mode engine settings that must not leak onto eager cases), add an
`override_groups` list under the same device. Each group carries its own
`cases` list plus `llm`/`serve` keys, and groups matching the model/case are
deep-merged on top of the flat block:

```yaml
device_overrides:
  910c:
    cases:
      - qwen3_6/27b_tp2_eager
      - qwen3_6/27b_tp2_graph
    llm:
      max_model_len: 4096
    override_groups:
      - cases:
          - qwen3_6/27b_tp2_graph
        llm:
          compilation_config:
            backend: eager
```

## Platform Config Format

Platform configs (`tests/platforms/<platform>.yaml`) define which tests to run per device type, tolerance settings, and environment defaults.

```yaml
# tests/platforms/cuda.yaml
platform: cuda
vendor: nvidia

device_types:
  a100:
    compute_capability: "8.0"
    memory_gb: 80
    tags: [ampere, fp64, bf16]

tolerance:
  inference:
    default: {exact: true}

device_overrides:
  my_device:
    tolerance:
      inference:
        default: {rtol: 1e-4, atol: 1e-7}
    27b_tp2_eager:
      llm:
        gpu_memory_utilization: 0.9
      serve:
        startup_retries: 120

unsupported_features: []        # Strings to match against model names for skipping

env_defaults:
  CUDA_DEVICE_MAX_CONNECTIONS: "1"

a100:
  name: "a100"
  tests:
    e2e:
      inference:
        qwen3: ["4b_tp2", "06b_tp2", "next_tp8"]
        qwen3_5: ["35b_tp4"]
        minicpm: ["o45_tp4"]
      serving:
        qwen3: ["next_tp8"]
        minicpm: ["o45_tp4"]
    functional:
      include: "*"
      exclude: []
    unit:
      include: "*"
      exclude: []
```

## Writing New Tests

### Adding a new E2E model test

1. Create or reuse a baseline YAML config: `tests/models/<model>/<case>.yaml`
2. Put device-specific differences in `tests/platforms/<platform>.yaml` under `device_overrides.<device>.<case>`
3. Register the shared case name in the target device's E2E test list
4. Done — no Python code needed. The unified smoke tests handle the rest.

### Adding a unit test

Unit tests should be fast, isolated, and not require GPU or model weights. Use the `device` fixture for any tensor operations.

```python
# tests/unit_tests/ops/test_my_op.py
import pytest
import torch


class TestMyOp:
    def test_basic(self, device):
        """The `device` fixture returns cuda:0 or npu:0 automatically."""
        x = torch.randn(4, 8, device=device)
        # ... test logic ...
        assert result.shape == expected_shape
```

### Adding a functional test

Functional tests validate component correctness on real hardware. They require GPU but not model files.

```python
# tests/functional_tests/ops/test_my_kernel.py
import pytest
import torch

pytestmark = pytest.mark.gpu


def test_my_kernel(device):
    x = torch.randn(16, 256, device=device)
    result = my_kernel(x)
    reference = reference_impl(x)
    assert torch.allclose(result, reference, rtol=1e-3, atol=1e-3)
```

### Adding a new platform

1. Copy `tests/platforms/template.yaml` to `tests/platforms/<platform>.yaml`
2. Fill in device types, tolerance, env defaults, and test matrix
3. Add a cleanup function in `tests/utils/cleanup.py` if needed
4. Add backend detection in `tests/utils/device_utils.py`

## Test Scopes

| Scope | Directory | GPU | Models | Runs via |
|---|---|---|---|---|
| `unit` | `tests/unit_tests/` | No | No | `pytest` directly |
| `functional` | `tests/functional_tests/` | Yes | No | `pytest` directly |
| `e2e` | `tests/e2e_tests/` | Yes | Yes | Subprocess per case (via `run.py`) |

## Available Markers

| Marker | Description |
|---|---|
| `@pytest.mark.gpu` | Requires a single GPU/accelerator |
| `@pytest.mark.multi_gpu` | Requires multiple GPUs/accelerators |
| `@pytest.mark.serial` | Must run without pytest-xdist |
| `@pytest.mark.slow` | Long-running test |
| `@pytest.mark.e2e` | End-to-end test |
| `@pytest.mark.functional` | Functional test |
| `@pytest.mark.flaggems` | Requires FlagGems library |
| `@pytest.mark.flagcx` | Requires FlagCX library |

## Shared Fixtures (from `tests/conftest.py`)

| Fixture | Scope | Description |
|---|---|---|
| `device` | session | `torch.device` for current backend (`cuda:0` / `npu:0`) |
| `backend` | session | Backend string (`"nvidia"` / `"ascend"` / `"cpu"`) |
| `has_accelerator` | session | Whether any GPU/NPU is available |
| `device_count` | session | Number of available accelerators |
| `cpu_device` | function | Always `torch.device("cpu")` |
| `mock_tensor` | function | `torch.randn(2, 4, 8)` on test device |
| `platform_config` | session | Loaded `PlatformConfig` (when `--platform` is set) |
| `tolerance` | session | Tolerance lookup helper from platform config |
| `model_config` | session | Platform-aware `ModelConfig.load` callable |
| `save_gold_mode` | session | Whether `--save-gold` was passed |
