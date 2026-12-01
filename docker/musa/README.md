# MUSA runtime image

The MUSA Docker recipe builds on the FlagOS Runtime 2.3.0 image below, which
provides Python 3.12, Torch/TorchMUSA 2.13, MUSA SDK 5.3.0, FlagGems 5.4.0,
and FlagTree 0.7.0, with `vllm==0.32.0+flagos` and `flaggems-vllm` installed
on top under `/opt/fl-ci/constraints.txt`:

```text
harbor.baai.ac.cn/flagos-runtime/flagos-runtime-mthreads-musa5.3.0:2.3.0
```

Stages are `base -> dev / test` (legacy `--target ci` maps to `dev`). Build
example:

```bash
./docker/build.sh --platform musa --target dev
```

The default output image is `harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl:v0.32.0-musa-dev`.

CI installs the checked-out plugin into `/flagos/bin/python` via
`.github/scripts/musa/setup.sh` without modifying the constrained runtime
dependencies. See [`.github/configs/musa.yml`](../../.github/configs/musa.yml)
for the active CI image and container runtime options.
