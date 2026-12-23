# MUSA CI image for vLLM 0.24

Use the image pinned in [`.github/configs/musa.yml`](../../.github/configs/musa.yml)
on a Linux x86-64 host with the Moore Threads driver and Docker runtime.
The image was validated with the 5.2.0-server driver and MTT S5000 80 GB
accelerators. The TP4 examples require at least four visible cards and the
model files under `/data/models/`.

| Component | Version |
| --- | --- |
| Base stack | FlagOS 2.3, Ubuntu 22.04.5 LTS, MUSA 5.2.0 |
| Python | 3.10.20 in `/flagos` |
| vLLM | Empty-device build `0.24.0+flagos` |
| PyTorch / TorchMUSA | `2.9.1+musa5.2.0` / `2.9.1` |
| TorchAda | `0.1.117` |
| FlagTree / Triton | `0.7.0+mthreads3.6` / `3.6.0` |
| FlagGems / FlagGems-vLLM | `5.5.0rc1.post20261216` / `0.3.0.dev1` |
| Transformers | `5.19.0` |

The published image uses the FlagOS 2.3 MUSA development image
`harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl:v0.32.0-musa-dev` as its base and
replaces the base's vLLM 0.32.0 with the empty-device 0.24.0 build.
The bundled vLLM-FL plugin registers the MUSA platform. FlagTree supplies the
MUSA build of Triton, which is importable from the `/flagos` environment
without `PYTHONPATH`.

## Pull and run

Log in to Harbor if required, then pull and run the pinned CI image.

```bash
IMAGE='harbor.baai.ac.cn/plugin/vllm-plugin-fl:v0.24.0-musa-ci-20261222-1f7c12f-flagtree070@sha256:97dcffda02c6c923d52077756d4d94731b68a46fc5704c7ff0330e069dd816ae'
docker pull "$IMAGE"
docker run --rm -it --runtime=mthreads --privileged --ipc=host --shm-size=64g \
  -e MTHREADS_VISIBLE_DEVICES=all \
  --mount type=bind,src=/data,dst=/data,readonly \
  "$IMAGE" bash
```

Inside the container, check the device and Python imports. This uses the
plugin bundled in the image.

```bash
bash .github/scripts/musa/check.sh
env -u PYTHONPATH python -c 'import triton, flag_gems, vllm, vllm_fl; print(triton.__file__, vllm.__version__)'
python -m pip check
```

## Run the CI suites

To verify changes in a checkout, run from the repository root and add
`--mount "type=bind,src=$PWD,dst=/workspace/vllm-plugin-FL"`
before `"$IMAGE" bash` in the container command above. The setup script
installs the checkout in editable mode and checks the compiler and MUSA
runtime, as it does in GitHub CI.

```bash
cd /workspace/vllm-plugin-FL
bash .github/scripts/musa/setup.sh
python tests/run.py --platform musa --scope unit
python tests/run.py --platform musa --scope functional
python tests/run.py --platform musa --scope e2e --stage pr
```

The [S5000 test configuration](../../tests/platforms/musa.yaml) runs Qwen3.6-27B
and Qwen3.6-35B-A3B with TP4 in eager and graph modes for both inference and
serving.

## Build and publish

The checked-in [Dockerfile](Dockerfile) and `docker/build.sh --platform musa`
use a FlagOS base that already provides an empty-device vLLM 0.24.x. The
published MUSA 5.2 image was assembled separately from the vLLM 0.32.0 base,
the empty vLLM 0.24.0 wheel, and the adapted plugin checkout. Its build recipe
is currently outside the repository.

After publishing a rebuilt CI image, use its Harbor manifest digest in
[`.github/configs/musa.yml`](../../.github/configs/musa.yml). If you reuse the
tag, update the digest to the value returned by `docker push`.
