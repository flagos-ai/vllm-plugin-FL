# vLLM 0.32 compatibility tests

The vendor runner still imports the legacy GPU model runner, block table and
Qwen2 MoE APIs. vLLM 0.36 removed these APIs. The NVIDIA workflow runs these
tests against the PR checkout and a pinned 0.32 image in a separate required
job. A skipped case fails that job. Run it in the compatibility image with
`bash .github/scripts/nvidia/test-legacy-runner.sh`.

Tests for the native NVIDIA runner, the v2 factory and all shared code belong
in the normal 0.36 unit suite. Keep a test here only if it needs a removed API.

For the 0.36 image, use `python3 tests/run.py --platform nvidia --device h20 --scope unit`
on H20 and the corresponding `--device a100` command on A100. A bare `pytest`
from the repository root would collect incompatible API generations together.
The 0.32 job verifies the contracts above only. It does not certify all
other vendor images against the full 0.36 suite.
