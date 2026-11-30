#!/bin/bash


# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -euo pipefail

# ==============================================================================
# Docker Image Build Script
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---- Version defaults (override via environment variables) ----
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
UV_VERSION="${UV_VERSION:-0.7.12}"
CUDA_VERSION="${CUDA_VERSION:-12.8.1}"
UBUNTU_VERSION="${UBUNTU_VERSION:-22.04}"
VLLM_VERSION="${VLLM_VERSION:-0.19.0}"
CANN_VERSION="${CANN_VERSION:-8.5.1}"
CANN_CHIP="${CANN_CHIP:-910b}"
METAX_BASE_IMAGE="${METAX_BASE_IMAGE:-harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl:vllm-metax-0.20.0-maca.ai3.7.0.107-torch2.8-py312-ubuntu22.04-amd64}"
METAX_PYTHON_VERSION="${METAX_PYTHON_VERSION:-3.12}"
METAX_PYTHON_TAG="${METAX_PYTHON_TAG:-py312}"
METAX_MACA_VERSION="${METAX_MACA_VERSION:-3.7.0.107}"
METAX_VLLM_VERSION="${METAX_VLLM_VERSION:-0.20.2}"
AMD_BASE_IMAGE="${AMD_BASE_IMAGE:-docker.io/vllm/vllm-openai-rocm:latest}"
AMD_FLAGOS_RUNTIME_IMAGE="${AMD_FLAGOS_RUNTIME_IMAGE:-harbor.baai.ac.cn/flagos-runtime/flagos-runtime-amd-rocm7.2.4:2.3.0}"
AMD_VLLM_VERSION="${AMD_VLLM_VERSION:-0.32.0}"
AMD_PYTHON_VERSION="${AMD_PYTHON_VERSION:-3.12}"
AMD_FLAGTREE_VERSION="${AMD_FLAGTREE_VERSION:-0.7.0+amd3.6}"
AMD_FLAGGEMS_COMMIT="${AMD_FLAGGEMS_COMMIT:-292cec32414fbfea3745df5e5d640dd0fad210d7}"
AMD_FLAGCX_COMMIT="${AMD_FLAGCX_COMMIT:-591cfbf}"
MUSA_BASE_IMAGE="${MUSA_BASE_IMAGE:-harbor.baai.ac.cn/plugin/vllm-plugin-fl:v0.28.0-musa-ci@sha256:8f865d2e2ee21e62b1c0c56f06079c072f9c2023d82fe7e240af4919fc75ce06}"
MUSA_VERSION="${MUSA_VERSION:-4.3.5}"
MUSA_VLLM_VERSION="${MUSA_VLLM_VERSION:-0.28.0}"
MUSA_PYTHON_VERSION="${MUSA_PYTHON_VERSION:-3.10}"
MUSA_TORCH_VERSION="${MUSA_TORCH_VERSION:-2.9.0}"
MUSA_FLAGGEMS_VERSION="${MUSA_FLAGGEMS_VERSION:-5.4.0+archive.gbfc6c49d2c4d.pr6894.musafix2}"
ASCEND_VLLM_VERSION="${ASCEND_VLLM_VERSION:-0.32.0}"
ASCEND_BASE_IMAGE="${ASCEND_BASE_IMAGE:-harbor.baai.ac.cn/flagos-app/vllm0.24.0-ascend-cann9.0.0-910c:2.2.0-0.3.0@sha256:fc83d07a4fbecd090dc471e9caa5d978dc34715fcfcca537b7bbf720a298dd51}"
ENFLAME_BASE_IMAGE="${ENFLAME_BASE_IMAGE:-harbor.baai.ac.cn/flagos-inner-models-release/flagrelease-qwen3.6-enflame-gems_5.4.0.dev0-sglang_0.5.11-sglang_plugin_0.1.0-cx_0.13.0-python_3.12.8-torch_gcu_2.11.0_3.8.20260713-pcp_tops3.8.20260714-gpu_s60-arc_amd64-driver_1.9.10:202608141853}"
ENFLAME_DRIVER_VERSION="${ENFLAME_DRIVER_VERSION:-1.10.6}"
ENFLAME_PYTHON_VERSION="${ENFLAME_PYTHON_VERSION:-3.12}"
ENFLAME_VLLM_VERSION="${ENFLAME_VLLM_VERSION:-0.32.0}"
KUNLUNXIN_BASE_IMAGE="${KUNLUNXIN_BASE_IMAGE:-harbor.baai.ac.cn/flagos-runtime/flagos-runtime-kunlunxin-xre5.37.1:2.3.0@sha256:185c1f3d548585f6c643ee125ec2f9e414d070def9e568df829cf52612be884d}"
KUNLUNXIN_DRIVER_VERSION="${KUNLUNXIN_DRIVER_VERSION:-5.37.1}"
KUNLUNXIN_PYTHON_VERSION="${KUNLUNXIN_PYTHON_VERSION:-3.12}"
KUNLUNXIN_TORCH_VERSION="${KUNLUNXIN_TORCH_VERSION:-2.9.0}"
KUNLUNXIN_VLLM_VERSION="0.32.0"
HYGON_BASE_IMAGE="${HYGON_BASE_IMAGE:-harbor.baai.ac.cn/flagos-app/vllm0.24.0-hygon-dtk26.04:2.2.0-0.3.0@sha256:40fcd205387f48339d6b6e143ccc9e9c1566e37ba26e73f07f0d9b13465c70f5}"
HYGON_VLLM_VERSION="${HYGON_VLLM_VERSION:-0.32.0}"
HYGON_DTK_VERSION="${HYGON_DTK_VERSION:-26.04}"
HYGON_PYTHON_VERSION="${HYGON_PYTHON_VERSION:-3.10}"
FLAGGEMS_VERSION="${FLAGGEMS_VERSION:-62d70b9e858ec407572153ee8cdf65cc24a637d5}"
VLLM_PLUGIN_FL_VERSION="${VLLM_PLUGIN_FL_VERSION:-ffa2ee3eb3831f3873dd0966d12fc8e0b4e6e3d4}"
ILUVATAR_BASE_IMAGE="${ILUVATAR_BASE_IMAGE:-harbor.baai.ac.cn/flagos-runtime/flagos-runtime-iluvatar-corex5.0.1:2.3.0@sha256:fb0280be3f2b1c7feba3b1b933dce9e6ae85690c0b7edb615d7577c1c632777c}"
ILUVATAR_VLLM_VERSION="${ILUVATAR_VLLM_VERSION:-0.32.0}"
ILUVATAR_PYTHON_VERSION="${ILUVATAR_PYTHON_VERSION:-3.12}"
ILUVATAR_DRIVER_VERSION="${ILUVATAR_DRIVER_VERSION:-5.0.1}"
ILUVATAR_VLLM_WHEEL_URL="${ILUVATAR_VLLM_WHEEL_URL:-https://resource.flagos.net/repository/flagos-pypi-iluvatar/packages/vllm/0.32.0+flagos/vllm-0.32.0+flagos-py3-none-any.whl}"
ILUVATAR_VLLM_WHEEL_SHA256="${ILUVATAR_VLLM_WHEEL_SHA256:-ab55d53def642e67070b3645ca8f5928e9230f0ff013d35eba9fabc5d7628d12}"
ILUVATAR_FLAGGEMS_VERSION="${ILUVATAR_FLAGGEMS_VERSION:-5.5.0.dev20261129}"
ILUVATAR_FLAGGEMS_WHEEL_URL="${ILUVATAR_FLAGGEMS_WHEEL_URL:-https://resource.flagos.net/repository/flagos-pypi-daily/packages/flag-gems/5.5.0.dev20261129/flag_gems-5.5.0.dev20261129-py3-none-any.whl}"
ILUVATAR_FLAGGEMS_WHEEL_SHA256="${ILUVATAR_FLAGGEMS_WHEEL_SHA256:-3a536c9688b1484ad18dbb3272baa3bb8165594b5ec29d2cb99a02c99a55bdb7}"
ILUVATAR_FLAGGEMS_VLLM_VERSION="${ILUVATAR_FLAGGEMS_VLLM_VERSION:-0.3.0.dev20261129}"
ILUVATAR_FLAGGEMS_VLLM_WHEEL_URL="${ILUVATAR_FLAGGEMS_VLLM_WHEEL_URL:-https://resource.flagos.net/repository/flagos-pypi-daily/packages/flaggems-vllm/0.3.0.dev20261129/flaggems_vllm-0.3.0.dev20261129-py3-none-any.whl}"
ILUVATAR_FLAGGEMS_VLLM_WHEEL_SHA256="${ILUVATAR_FLAGGEMS_VLLM_WHEEL_SHA256:-cb2193e5574d0c1a8273d49c2e18af6e010348d65ab29d42669cba06f3b83c10}"
ILUVATAR_OPENCV_WHEEL_URL="${ILUVATAR_OPENCV_WHEEL_URL:-https://resource.flagos.net/repository/flagos-pypi-iluvatar/packages/opencv-python-headless/5.1.0.95+flagos/opencv_python_headless-5.1.0.95+flagos-cp37-abi3-manylinux_2_17_x86_64.whl}"
ILUVATAR_OPENCV_WHEEL_SHA256="${ILUVATAR_OPENCV_WHEEL_SHA256:-5a4424b67ccf9482198c6f881c10038029844df5ec16cf2066a4422089b4944d}"

# ---- Build options ----
PLATFORM="${PLATFORM:-cuda}"
TARGET="dev"
IMAGE_NAME="harbor.baai.ac.cn/flagscale/vllm-plugin-fl"
IMAGE_TAG=""
INDEX_URL="${INDEX_URL:-}"
EXTRA_INDEX_URL="${EXTRA_INDEX_URL:-}"
NO_CACHE=""
EXTRA_BUILD_ARGS=()
BUILD_SECRET_ARGS=()

# ==============================================================================
# Helper functions
# ==============================================================================

err() {
    printf "ERROR: %s\n" "$1" >&2
    exit 1
}

msg() {
    printf ">>> %s\n" "$1"
}

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Build the vllm-plugin-FL Docker image.

OPTIONS:
    --platform PLATFORM    Platform to build: cuda, ascend, hygon, thead, metax, musa, enflame, kunlunxin, iluvatar, amd (default: ${PLATFORM})
    --target TARGET        Build target: dev, ci, release (default: ${TARGET})
    --image-name NAME      Image repository (default: ${IMAGE_NAME}; Ascend: harbor.baai.ac.cn/plugin/vllm-plugin-fl-ascend)
    --image-tag TAG        Image tag (default: auto-generated)
    --index-url URL        PyPI index URL (for custom mirrors)
    --extra-index-url URL  Extra PyPI index URL
    --build-arg K=V        Pass build-arg to docker (can be repeated)
    --no-cache             Build without cache
    --help                 Show this help message

VERSIONS (override via environment variables):
    PYTHON_VERSION       Python version (default: ${PYTHON_VERSION})
    UV_VERSION           uv version (default: ${UV_VERSION})
    VLLM_VERSION         vLLM version (default: ${VLLM_VERSION})
    UBUNTU_VERSION       Ubuntu version (default: ${UBUNTU_VERSION})
  CUDA:
    CUDA_VERSION         CUDA version (default: ${CUDA_VERSION})
  Ascend:
    CANN_VERSION         CANN version (default: ${CANN_VERSION})
    CANN_CHIP            CANN chip: 910b, a3 (default: ${CANN_CHIP})
    ASCEND_VLLM_VERSION  vLLM version to install in empty mode (default: ${ASCEND_VLLM_VERSION})
    ASCEND_BASE_IMAGE    Ascend CANN / torch_npu base image (default: ${ASCEND_BASE_IMAGE})
    FlagGems / FlagTree  Retained from ASCEND_BASE_IMAGE; not installed from separate refs
  MetaX:
    METAX_BASE_IMAGE     Base image (default: ${METAX_BASE_IMAGE})
    METAX_MACA_VERSION   MACA version used in generated image tag (default: ${METAX_MACA_VERSION})
    METAX_PYTHON_VERSION Python version used in generated image tag (default: ${METAX_PYTHON_VERSION})
    METAX_PYTHON_TAG     Python tag fragment used in generated image tag (default: ${METAX_PYTHON_TAG})
    METAX_VLLM_VERSION   vLLM version installed in empty mode (default: ${METAX_VLLM_VERSION})
  AMD:
    AMD_BASE_IMAGE       AMD ROCm base image, Torch must target gfx1100 (default: ${AMD_BASE_IMAGE})
    AMD_FLAGOS_RUNTIME_IMAGE
                         Image supplying FlagTree ${AMD_FLAGTREE_VERSION}; it is not on PyPI
                         (default: ${AMD_FLAGOS_RUNTIME_IMAGE})
    AMD_VLLM_VERSION     vLLM empty-mode version (default: ${AMD_VLLM_VERSION})
    AMD_FLAGGEMS_COMMIT  FlagGems commit (needs triton_extra_name="hip"; default: ${AMD_FLAGGEMS_COMMIT})
    AMD_FLAGCX_COMMIT    FlagCX commit (default: ${AMD_FLAGCX_COMMIT})
  MUSA:
    MUSA_BASE_IMAGE      Moore Threads base image (default: ${MUSA_BASE_IMAGE})
    MUSA_VERSION         MUSA version used in image tag (default: ${MUSA_VERSION})
    MUSA_VLLM_VERSION    vLLM empty-mode version (default: ${MUSA_VLLM_VERSION})
    MUSA_PYTHON_VERSION  Python version in base image (default: ${MUSA_PYTHON_VERSION})
    MUSA_TORCH_VERSION   PyTorch version in base image (default: ${MUSA_TORCH_VERSION})
    MUSA_FLAGGEMS_VERSION FlagGems version in base image (default: ${MUSA_FLAGGEMS_VERSION})
  Enflame:
    ENFLAME_BASE_IMAGE     Base image (default: ${ENFLAME_BASE_IMAGE})
    ENFLAME_DRIVER_VERSION Driver version recorded in image metadata (default: ${ENFLAME_DRIVER_VERSION})
    ENFLAME_PYTHON_VERSION Python version in the base image (default: ${ENFLAME_PYTHON_VERSION})
    ENFLAME_VLLM_VERSION   vLLM version installed in empty mode (default: ${ENFLAME_VLLM_VERSION})
  Kunlunxin:
    KUNLUNXIN_BASE_IMAGE     Base image (default: ${KUNLUNXIN_BASE_IMAGE})
    KUNLUNXIN_DRIVER_VERSION Driver version used in generated image tag (default: ${KUNLUNXIN_DRIVER_VERSION})
    KUNLUNXIN_PYTHON_VERSION Python version in the base image (default: ${KUNLUNXIN_PYTHON_VERSION})
    KUNLUNXIN_TORCH_VERSION  PyTorch version in the base image (default: ${KUNLUNXIN_TORCH_VERSION})
  Hygon:
    HYGON_BASE_IMAGE     Base image (default: ${HYGON_BASE_IMAGE})
    HYGON_VLLM_VERSION   vLLM version installed in empty mode (default: ${HYGON_VLLM_VERSION})
    HYGON_DTK_VERSION    DTK version used in generated image tag (default: ${HYGON_DTK_VERSION})
    HYGON_PYTHON_VERSION Python version in Hygon base image tag (default: ${HYGON_PYTHON_VERSION})
    PLUGIN_SOURCE_SHA   Git commit to archive for Hygon (default: repository HEAD)
    HYGON_GIT_CONFIG    Optional Git-only proxy config mounted as a BuildKit secret
    HYGON_VLLM_WHEEL_DIR Optional directory containing one validated empty vLLM wheel
    HYGON_VLLM_WHEEL_SHA256 SHA256 required with HYGON_VLLM_WHEEL_DIR
  T-Head PPU:
    THEAD_WHEEL_DIR      Verified wheel directory for an offline build

EXAMPLES:
    # Build CUDA dev image
    ./build.sh --target dev

    # Build the NVIDIA vLLM 0.32 native CUDA CI image
    ./build.sh --platform cuda --target ci

    # Build the validated Ascend CI image
    ./build.sh --platform ascend --target ci

    # Override the Ascend base image when validating a new stack
    ASCEND_BASE_IMAGE="registry.example/flagos/ascend:tag" \
        ./build.sh --platform ascend --target ci

    # Build Hygon CI image
    ./build.sh --platform hygon --target ci

    # Build the Iluvatar CoreX 5.0.1 CI image on FlagOS Runtime 2.3.0
    # (the plugin is built from PLUGIN_SOURCE_SHA, default: HEAD)
    ./build.sh --platform iluvatar --target ci
    # Build the T-Head PPU CI image on FlagOS Runtime 2.3.0
    ./build.sh --platform thead --target ci

    # Build MetaX CI image
    ./build.sh --platform metax --target ci --image-name harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl

    # Build Moore Threads MUSA dev image
    ./build.sh --platform musa --target dev

    # Build Enflame CI image
    ./build.sh --platform enflame --target ci --image-name harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl

    # Build Kunlunxin CI image
    ./build.sh --platform kunlunxin --target ci --image-name harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl

    # Build with custom PyPI mirror
    ./build.sh --target dev --index-url https://pypi.tuna.tsinghua.edu.cn/simple

    # Build with extra docker build args
    ./build.sh --target dev --build-arg HTTP_PROXY=http://proxy:8080
EOF
    exit 0
}

# ==============================================================================
# Parse arguments
# ==============================================================================

while [[ $# -gt 0 ]]; do
    case "$1" in
        --platform)
            PLATFORM="$2"; shift 2 ;;
        --target)
            TARGET="$2"; shift 2 ;;
        --image-name)
            IMAGE_NAME="$2"; shift 2 ;;
        --image-tag)
            IMAGE_TAG="$2"; shift 2 ;;
        --index-url)
            INDEX_URL="$2"; shift 2 ;;
        --extra-index-url)
            EXTRA_INDEX_URL="$2"; shift 2 ;;
        --build-arg)
            EXTRA_BUILD_ARGS+=("--build-arg" "$2"); shift 2 ;;
        --no-cache)
            NO_CACHE="--no-cache"; shift ;;
        --help|-h)
            usage ;;
        *)
            err "Unknown argument: $1. Use --help for usage." ;;
    esac
done

# ==============================================================================
# Validate
# ==============================================================================

if [[ "${TARGET}" != "dev" && "${TARGET}" != "ci" && "${TARGET}" != "test" && "${TARGET}" != "release" ]]; then
    err "Invalid target '${TARGET}'. Must be 'dev', 'ci', 'test' or 'release'."
fi

# The vendor Runtime images use the same base -> dev -> test layout as
# docker/cuda/Dockerfile, so their CI image is the dev stage.
if [[ "${PLATFORM}" == "iluvatar" || "${PLATFORM}" == "kunlunxin" || "${PLATFORM}" == "thead" ]]; then
    case "${TARGET}" in
        ci) TARGET="dev" ;;
        release) err "The ${PLATFORM} Dockerfile has no release stage; use --target dev or --target test." ;;
    esac
fi

if ! command -v docker &>/dev/null; then
    err "docker is not installed or not in PATH."
fi

BUILD_CONTEXT="${SCRIPT_DIR}/${PLATFORM}"
DOCKERFILE="${BUILD_CONTEXT}/Dockerfile"
if [[ "${PLATFORM}" == "cuda" && "${TARGET}" == "ci" ]]; then
    DOCKERFILE="${SCRIPT_DIR}/cuda/Dockerfile.ci"
fi
if [[ ! -f "${DOCKERFILE}" ]]; then
    err "Dockerfile not found: ${DOCKERFILE}"
fi

# ==============================================================================
# Build
# ==============================================================================

# Other backends keep the platform-specific context (e.g. docker/ascend/).

# Platform-specific build args and auto-tag
BUILD_ARGS=()

if [[ "${PLATFORM}" == "cuda" && "${TARGET}" == "ci" ]]; then
    # The CI recipe preserves the official 0.32 CUDA stack. Other CUDA targets
    # retain their existing toolkit-based Dockerfile and version defaults.
    VLLM_VERSION="0.32.0"
    BUILD_CONTEXT="${SCRIPT_DIR}/.."
    if [[ "${IMAGE_NAME}" == "harbor.baai.ac.cn/flagscale/vllm-plugin-fl" ]]; then
        IMAGE_NAME="harbor.baai.ac.cn/plugin/vllm-plugin-fl"
    fi
    BUILD_ARGS+=(
        --build-arg "INDEX_URL=${INDEX_URL}"
        --build-arg "EXTRA_INDEX_URL=${EXTRA_INDEX_URL}"
    )
    if [[ -z "${IMAGE_TAG}" ]]; then
        IMAGE_TAG="v${VLLM_VERSION}-cuda-ci"
    fi
elif [[ "${PLATFORM}" == "cuda" ]]; then
    BUILD_ARGS+=(
        --build-arg "UBUNTU_VERSION=${UBUNTU_VERSION}"
        --build-arg "CUDA_VERSION=${CUDA_VERSION}"
        --build-arg "PYTHON_VERSION=${PYTHON_VERSION}"
        --build-arg "VLLM_VERSION=${VLLM_VERSION}"
        --build-arg "UV_VERSION=${UV_VERSION}"
        --build-arg "INDEX_URL=${INDEX_URL}"
        --build-arg "EXTRA_INDEX_URL=${EXTRA_INDEX_URL}"
    )
    if [[ -z "${IMAGE_TAG}" ]]; then
        IMAGE_TAG="cuda${CUDA_VERSION}-ubuntu${UBUNTU_VERSION}-py${PYTHON_VERSION}-${TARGET}"
    fi
elif [[ "${PLATFORM}" == "ascend" ]]; then
    VLLM_VERSION="${ASCEND_VLLM_VERSION}"
    if [[ "${IMAGE_NAME}" == "harbor.baai.ac.cn/flagscale/vllm-plugin-fl" ]]; then
        IMAGE_NAME="harbor.baai.ac.cn/plugin/vllm-plugin-fl-ascend"
    fi
    BUILD_ARGS+=(
        --build-arg "ASCEND_BASE_IMAGE=${ASCEND_BASE_IMAGE}"
        --build-arg "VLLM_VERSION=${ASCEND_VLLM_VERSION}"
    )
    [[ -z "${INDEX_URL}" ]] || BUILD_ARGS+=(--build-arg "INDEX_URL=${INDEX_URL}")
    [[ -z "${EXTRA_INDEX_URL}" ]] || BUILD_ARGS+=(--build-arg "EXTRA_INDEX_URL=${EXTRA_INDEX_URL}")
    if [[ -z "${IMAGE_TAG}" ]]; then
        IMAGE_TAG="vllm${VLLM_VERSION}-a3-${TARGET}"
    fi
elif [[ "${PLATFORM}" == "hygon" ]]; then
    PYTHON_VERSION="${HYGON_PYTHON_VERSION}"
    VLLM_VERSION="${HYGON_VLLM_VERSION}"
    BUILD_CONTEXT="$(cd "${SCRIPT_DIR}/.." && pwd)"
    PLUGIN_SOURCE_SHA="${PLUGIN_SOURCE_SHA:-$(git -C "${BUILD_CONTEXT}" rev-parse HEAD)}"
    [[ "${PLUGIN_SOURCE_SHA}" =~ ^[0-9a-f]{40}$ ]] || err "PLUGIN_SOURCE_SHA must be a full Git revision."
    resolved_source_sha="$(git -C "${BUILD_CONTEXT}" rev-parse --verify "${PLUGIN_SOURCE_SHA}^{commit}")" \
        || err "PLUGIN_SOURCE_SHA must identify an existing Git commit."
    [[ "${resolved_source_sha}" == "${PLUGIN_SOURCE_SHA}" ]] || err "PLUGIN_SOURCE_SHA must identify a commit, not a tag object."
    # Use the selected commit's Dockerfile and COPY inputs, never working-tree files.
    DOCKERFILE="docker/hygon/Dockerfile"
    for build_arg in "${EXTRA_BUILD_ARGS[@]+"${EXTRA_BUILD_ARGS[@]}"}"; do
        case "${build_arg}" in
            PLUGIN_SOURCE_SHA|PLUGIN_SOURCE_SHA=*)
                err "Set PLUGIN_SOURCE_SHA in the environment; do not override it with --build-arg." ;;
        esac
    done
    if [[ "${IMAGE_NAME}" == "harbor.baai.ac.cn/flagscale/vllm-plugin-fl" ]]; then
        IMAGE_NAME="harbor.baai.ac.cn/plugin/vllm-plugin-fl"
    fi
    BUILD_ARGS+=(
        --build-arg "HYGON_BASE_IMAGE=${HYGON_BASE_IMAGE}"
        --build-arg "VLLM_VERSION=${HYGON_VLLM_VERSION}"
        --build-arg "PLUGIN_SOURCE_SHA=${PLUGIN_SOURCE_SHA}"
    )
    [[ -z "${INDEX_URL}" ]] || BUILD_ARGS+=(--build-arg "INDEX_URL=${INDEX_URL}")
    [[ -z "${EXTRA_INDEX_URL}" ]] || BUILD_ARGS+=(--build-arg "EXTRA_INDEX_URL=${EXTRA_INDEX_URL}")
    if [[ -n "${HYGON_GIT_CONFIG:-}" ]]; then
        [[ -f "${HYGON_GIT_CONFIG}" ]] || err "HYGON_GIT_CONFIG file does not exist."
        BUILD_SECRET_ARGS+=(--secret "id=git_config,src=${HYGON_GIT_CONFIG}")
    fi
    if [[ -n "${HYGON_VLLM_WHEEL_DIR:-}" ]]; then
        [[ -d "${HYGON_VLLM_WHEEL_DIR}" ]] || err "HYGON_VLLM_WHEEL_DIR directory does not exist."
        [[ "${HYGON_VLLM_WHEEL_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] || err "A validated HYGON_VLLM_WHEEL_SHA256 is required."
        BUILD_SECRET_ARGS+=(--build-context "vllm_wheels=${HYGON_VLLM_WHEEL_DIR}")
        BUILD_ARGS+=(--build-arg "VLLM_WHEEL_SHA256=${HYGON_VLLM_WHEEL_SHA256}")
    fi
    if [[ -z "${IMAGE_TAG}" ]]; then
        IMAGE_TAG="v${HYGON_VLLM_VERSION}-hygon-${TARGET}"
    fi
elif [[ "${PLATFORM}" == "thead" ]]; then
    [[ "${TARGET}" == "dev" || "${TARGET}" == "test" ]] || err "The T-Head Dockerfile supports --target dev (CI image) or --target test."
    PYTHON_VERSION=3.12
    VLLM_VERSION=0.32.0
    if [[ "${IMAGE_NAME}" == "harbor.baai.ac.cn/flagscale/vllm-plugin-fl" ]]; then
        IMAGE_NAME="harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl"
    fi
    BUILD_CONTEXT="$(cd "${SCRIPT_DIR}/.." && pwd)"
    source_sha=77f141a961d75e54c0cf209de80c99a7c7eec04b
    [[ "${source_sha}" =~ ^[0-9a-f]{40}$ ]] || err "The T-Head plugin source must be a full commit SHA."
    source_epoch="$(git -C "${BUILD_CONTEXT}" show -s --format=%ct "${source_sha}")"
    thead_source="$(mktemp -d)"
    trap 'rm -rf -- "$thead_source"' EXIT
    git -C "${BUILD_CONTEXT}" archive "${source_sha}" | tar -xf - -C "${thead_source}"
    BUILD_ARGS+=(
        --platform linux/amd64
        --build-context "plugin_source=${thead_source}"
        --build-arg "PLUGIN_SOURCE_SHA=${source_sha}"
        --build-arg "SOURCE_DATE_EPOCH=${source_epoch}"
    )
    if [[ -n "${THEAD_WHEEL_DIR:-}" ]]; then
        [[ -d "${THEAD_WHEEL_DIR}" ]] || err "THEAD_WHEEL_DIR directory does not exist."
        BUILD_ARGS+=(--build-context "wheelhouse=${THEAD_WHEEL_DIR}" --build-arg "PIP_NO_INDEX=1")
    fi
    [[ -z "${INDEX_URL}" ]] || BUILD_ARGS+=(--build-arg "INDEX_URL=${INDEX_URL}")
    [[ -z "${EXTRA_INDEX_URL}" ]] || BUILD_ARGS+=(--build-arg "EXTRA_INDEX_URL=${EXTRA_INDEX_URL}")
    for arg in "${EXTRA_BUILD_ARGS[@]}"; do
        case "${arg}" in
            PLUGIN_SOURCE_SHA|PLUGIN_SOURCE_SHA=*|SOURCE_DATE_EPOCH|SOURCE_DATE_EPOCH=*)
                err "T-Head plugin build arguments come from the pinned commit." ;;
        esac
    done
    if [[ -z "${IMAGE_TAG}" ]]; then
        IMAGE_TAG="v${VLLM_VERSION}-thead-${TARGET}"
    fi
elif [[ "${PLATFORM}" == "metax" ]]; then
    PYTHON_VERSION="${METAX_PYTHON_VERSION}"
    VLLM_VERSION="${METAX_VLLM_VERSION}"
    if [[ "${IMAGE_NAME}" == "harbor.baai.ac.cn/flagscale/vllm-plugin-fl" ]]; then
        IMAGE_NAME="harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl"
    fi
    BUILD_ARGS+=(
        --build-arg "METAX_BASE_IMAGE=${METAX_BASE_IMAGE}"
        --build-arg "VLLM_VERSION=${METAX_VLLM_VERSION}"
    )
    if [[ -z "${IMAGE_TAG}" ]]; then
        IMAGE_TAG="vllm-metax-${METAX_VLLM_VERSION}-maca.ai${METAX_MACA_VERSION}-torch2.8-${METAX_PYTHON_TAG}-ubuntu22.04-amd64-ci-git"
    fi
elif [[ "${PLATFORM}" == "musa" ]]; then
    PYTHON_VERSION="${MUSA_PYTHON_VERSION}"
    VLLM_VERSION="${MUSA_VLLM_VERSION}"
    if [[ "${IMAGE_NAME}" == "harbor.baai.ac.cn/flagscale/vllm-plugin-fl" ]]; then
        IMAGE_NAME="harbor.baai.ac.cn/plugin/vllm-plugin-fl"
    fi
    BUILD_ARGS+=(--build-arg "MUSA_BASE_IMAGE=${MUSA_BASE_IMAGE}")
    if [[ -z "${IMAGE_TAG}" ]]; then
        IMAGE_TAG="v${VLLM_VERSION}-musa-${TARGET}"
    fi
elif [[ "${PLATFORM}" == "enflame" ]]; then
    PYTHON_VERSION="${ENFLAME_PYTHON_VERSION}"
    VLLM_VERSION="${ENFLAME_VLLM_VERSION}"
    if [[ "${IMAGE_NAME}" == "harbor.baai.ac.cn/flagscale/vllm-plugin-fl" ]]; then
        IMAGE_NAME="harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl"
    fi
    BUILD_ARGS+=(
        --build-arg "ENFLAME_BASE_IMAGE=${ENFLAME_BASE_IMAGE}"
        --build-arg "VLLM_VERSION=${ENFLAME_VLLM_VERSION}"
        --build-arg "DRIVER_VERSION=${ENFLAME_DRIVER_VERSION}"
    )
    if [[ -z "${IMAGE_TAG}" ]]; then
        IMAGE_TAG="v${ENFLAME_VLLM_VERSION}-enflame-${TARGET}"
    fi
elif [[ "${PLATFORM}" == "kunlunxin" ]]; then
    BUILD_CONTEXT="${SCRIPT_DIR}/.."
    PYTHON_VERSION="${KUNLUNXIN_PYTHON_VERSION}"
    VLLM_VERSION="${KUNLUNXIN_VLLM_VERSION}"
    DOCKERFILE="docker/kunlunxin/Dockerfile"
    PLUGIN_SOURCE_SHA="$(git -C "${BUILD_CONTEXT}" rev-parse HEAD)"
    for arg in "${EXTRA_BUILD_ARGS[@]}"; do
        case "${arg}" in
            PLUGIN_SOURCE_SHA|PLUGIN_SOURCE_SHA=*)
                err "Kunlunxin PLUGIN_SOURCE_SHA is set to the archived repository HEAD." ;;
        esac
    done
    if [[ "${IMAGE_NAME}" == "harbor.baai.ac.cn/flagscale/vllm-plugin-fl" ]]; then
        IMAGE_NAME="harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl"
    fi
    BUILD_ARGS+=(
        --build-arg "KUNLUNXIN_BASE_IMAGE=${KUNLUNXIN_BASE_IMAGE}"
        --build-arg "PLUGIN_SOURCE_SHA=${PLUGIN_SOURCE_SHA}"
        --build-arg "INDEX_URL=${INDEX_URL}"
        --build-arg "EXTRA_INDEX_URL=${EXTRA_INDEX_URL}"
    )
    if [[ -z "${IMAGE_TAG}" ]]; then
        IMAGE_TAG="v${KUNLUNXIN_VLLM_VERSION}-kunlunxin-${TARGET}"
    fi
elif [[ "${PLATFORM}" == "iluvatar" ]]; then
    PYTHON_VERSION="${ILUVATAR_PYTHON_VERSION}"
    VLLM_VERSION="${ILUVATAR_VLLM_VERSION}"
    # The plugin and the stack checker are COPY inputs, so the build context is
    # the repository root and only the committed revision is built.
    BUILD_CONTEXT="$(cd "${SCRIPT_DIR}/.." && pwd)"
    PLUGIN_SOURCE_SHA="${PLUGIN_SOURCE_SHA:-$(git -C "${BUILD_CONTEXT}" rev-parse HEAD)}"
    [[ "${PLUGIN_SOURCE_SHA}" =~ ^[0-9a-f]{40}$ ]] || err "PLUGIN_SOURCE_SHA must be a full Git revision."
    resolved_source_sha="$(git -C "${BUILD_CONTEXT}" rev-parse --verify "${PLUGIN_SOURCE_SHA}^{commit}")" \
        || err "PLUGIN_SOURCE_SHA must identify an existing Git commit."
    [[ "${resolved_source_sha}" == "${PLUGIN_SOURCE_SHA}" ]] || err "PLUGIN_SOURCE_SHA must identify a commit, not a tag object."
    DOCKERFILE="docker/iluvatar/Dockerfile"
    for build_arg in "${EXTRA_BUILD_ARGS[@]+"${EXTRA_BUILD_ARGS[@]}"}"; do
        case "${build_arg}" in
            PLUGIN_SOURCE_SHA|PLUGIN_SOURCE_SHA=*)
                err "Set PLUGIN_SOURCE_SHA in the environment; do not override it with --build-arg." ;;
        esac
    done
    if [[ "${IMAGE_NAME}" == "harbor.baai.ac.cn/flagscale/vllm-plugin-fl" ]]; then
        IMAGE_NAME="harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl"
    fi
    PLUGIN_VERSION="0.5.0.dev0+g${PLUGIN_SOURCE_SHA:0:7}"
    ILUVATAR_BUILD_DATE="$(git -C "${BUILD_CONTEXT}" show -s --format=%cI "${PLUGIN_SOURCE_SHA}")"
    BUILD_ARGS+=(
        --build-arg "ILUVATAR_BASE_IMAGE=${ILUVATAR_BASE_IMAGE}"
        --build-arg "VLLM_VERSION=${ILUVATAR_VLLM_VERSION}"
        --build-arg "VLLM_WHEEL_URL=${ILUVATAR_VLLM_WHEEL_URL}"
        --build-arg "VLLM_WHEEL_SHA256=${ILUVATAR_VLLM_WHEEL_SHA256}"
        --build-arg "FLAGGEMS_PIN=${ILUVATAR_FLAGGEMS_VERSION}"
        --build-arg "FLAGGEMS_WHEEL_URL=${ILUVATAR_FLAGGEMS_WHEEL_URL}"
        --build-arg "FLAGGEMS_WHEEL_SHA256=${ILUVATAR_FLAGGEMS_WHEEL_SHA256}"
        --build-arg "FLAGGEMS_VLLM_VERSION=${ILUVATAR_FLAGGEMS_VLLM_VERSION}"
        --build-arg "FLAGGEMS_VLLM_WHEEL_URL=${ILUVATAR_FLAGGEMS_VLLM_WHEEL_URL}"
        --build-arg "FLAGGEMS_VLLM_WHEEL_SHA256=${ILUVATAR_FLAGGEMS_VLLM_WHEEL_SHA256}"
        --build-arg "OPENCV_WHEEL_URL=${ILUVATAR_OPENCV_WHEEL_URL}"
        --build-arg "OPENCV_WHEEL_SHA256=${ILUVATAR_OPENCV_WHEEL_SHA256}"
        --build-arg "PLUGIN_SOURCE_SHA=${PLUGIN_SOURCE_SHA}"
        --build-arg "PLUGIN_VERSION=${PLUGIN_VERSION}"
        --build-arg "BUILD_DATE=${ILUVATAR_BUILD_DATE}"
        --build-arg "IMAGE_VERSION=${PLUGIN_VERSION}"
    )
    [[ -z "${INDEX_URL}" ]] || BUILD_ARGS+=(--build-arg "INDEX_URL=${INDEX_URL}")
    [[ -z "${EXTRA_INDEX_URL}" ]] || BUILD_ARGS+=(--build-arg "EXTRA_INDEX_URL=${EXTRA_INDEX_URL}")
    if [[ -z "${IMAGE_TAG}" ]]; then
        IMAGE_TAG="v${ILUVATAR_VLLM_VERSION}-iluvatar-${TARGET}"
    fi
elif [[ "${PLATFORM}" == "amd" ]]; then
    PYTHON_VERSION="${AMD_PYTHON_VERSION}"
    VLLM_VERSION="${AMD_VLLM_VERSION}"
    # The plugin and the shared FlagGems-vllm installer are COPY inputs, so the
    # context is the repository root rather than docker/amd/.
    BUILD_CONTEXT="$(cd "${SCRIPT_DIR}/.." && pwd)"
    BUILD_ARGS+=(
        --build-arg "AMD_BASE_IMAGE=${AMD_BASE_IMAGE}"
        --build-arg "FLAGOS_RUNTIME_IMAGE=${AMD_FLAGOS_RUNTIME_IMAGE}"
        --build-arg "VLLM_VERSION=${AMD_VLLM_VERSION}"
        --build-arg "FLAGTREE_VERSION=${AMD_FLAGTREE_VERSION}"
        --build-arg "FLAGGEMS_COMMIT=${AMD_FLAGGEMS_COMMIT}"
        --build-arg "FLAGCX_COMMIT=${AMD_FLAGCX_COMMIT}"
        --build-arg "INDEX_URL=${INDEX_URL}"
        --build-arg "EXTRA_INDEX_URL=${EXTRA_INDEX_URL}"
    )
    if [[ -z "${IMAGE_TAG}" ]]; then
        IMAGE_TAG="amd-vllm${VLLM_VERSION}-rocm-gfx1100-py${AMD_PYTHON_VERSION}-${TARGET}"
    fi
else
    err "Unknown platform '${PLATFORM}'. Must be 'cuda', 'ascend', 'hygon', 'metax', 'musa', 'enflame', 'kunlunxin', 'iluvatar', or 'amd'."
fi

FULL_IMAGE="${IMAGE_NAME}:${IMAGE_TAG}"

msg "Building image: ${FULL_IMAGE}"
msg "  Platform:       ${PLATFORM}"
msg "  Target:         ${TARGET}"
if [[ "${PLATFORM}" == "cuda" && "${TARGET}" == "ci" ]]; then
    msg "  Stack:          official vLLM 0.32.0 CUDA 12.9 / native extensions / FlagTree 317a0249 / FlagGems 6fe7709e7717"
elif [[ "${PLATFORM}" == "cuda" ]]; then
    msg "  CUDA:           ${CUDA_VERSION}"
elif [[ "${PLATFORM}" == "ascend" ]]; then
    msg "  Base image:     ${ASCEND_BASE_IMAGE}"
    msg "  Vendor stack:   preserved from the pinned FlagOS application image"
elif [[ "${PLATFORM}" == "hygon" ]]; then
    msg "  DTK:            ${HYGON_DTK_VERSION}"
    msg "  Hygon Python:   ${HYGON_PYTHON_VERSION}"
    msg "  Base image:     ${HYGON_BASE_IMAGE}"
    msg "  Vendor stack:   preserved from the pinned base image"
    msg "  Plugin source:  ${PLUGIN_SOURCE_SHA}"
elif [[ "${PLATFORM}" == "metax" ]]; then
    msg "  MACA:           ${METAX_MACA_VERSION}"
    msg "  MetaX Python:   ${METAX_PYTHON_VERSION}"
    msg "  Base image:     ${METAX_BASE_IMAGE}"
elif [[ "${PLATFORM}" == "musa" ]]; then
    msg "  MUSA:           ${MUSA_VERSION}"
    msg "  MUSA base:      ${MUSA_BASE_IMAGE}"
    msg "  MUSA PyTorch:   ${MUSA_TORCH_VERSION}"
    msg "  FlagGems:       ${MUSA_FLAGGEMS_VERSION}"
elif [[ "${PLATFORM}" == "enflame" ]]; then
    msg "  Driver:         ${ENFLAME_DRIVER_VERSION}"
    msg "  Enflame Python: ${ENFLAME_PYTHON_VERSION}"
    msg "  Base image:     ${ENFLAME_BASE_IMAGE}"
elif [[ "${PLATFORM}" == "kunlunxin" ]]; then
    msg "  Driver:         ${KUNLUNXIN_DRIVER_VERSION}"
    msg "  Kunlunxin base: ${KUNLUNXIN_BASE_IMAGE}"
    msg "  Kunlunxin PyTorch: ${KUNLUNXIN_TORCH_VERSION}"
elif [[ "${PLATFORM}" == "iluvatar" ]]; then
    msg "  CoreX:          5.0.1 (host driver ${ILUVATAR_DRIVER_VERSION})"
    msg "  Runtime base:   ${ILUVATAR_BASE_IMAGE}"
    msg "  FlagGems:       ${ILUVATAR_FLAGGEMS_VERSION}"
    msg "  FlagGems-vllm:  ${ILUVATAR_FLAGGEMS_VLLM_VERSION}"
    msg "  Plugin source:  ${PLUGIN_SOURCE_SHA}"
fi
if [[ "${PLATFORM}" != "ascend" && "${PLATFORM}" != "iluvatar" && ! ( "${PLATFORM}" == "cuda" && "${TARGET}" == "ci" ) ]]; then
    msg "  Ubuntu:         ${UBUNTU_VERSION}"
    msg "  Python:         ${PYTHON_VERSION}"
fi
msg "  vLLM:           ${VLLM_VERSION}"
msg ""

docker_build() {
    docker build \
        -f "${DOCKERFILE}" \
        --target "${TARGET}" \
        "${BUILD_ARGS[@]}" \
        "${BUILD_SECRET_ARGS[@]+"${BUILD_SECRET_ARGS[@]}"}" \
        ${NO_CACHE} \
        "${EXTRA_BUILD_ARGS[@]+"${EXTRA_BUILD_ARGS[@]}"}" \
        -t "${FULL_IMAGE}" \
        "$1"
}

if [[ "${PLATFORM}" == "hygon" || "${PLATFORM}" == "iluvatar" || "${PLATFORM}" == "kunlunxin" ]]; then
    git -C "${BUILD_CONTEXT}" archive --format=tar "${PLUGIN_SOURCE_SHA}" | docker_build -
else
    docker_build "${BUILD_CONTEXT}"
fi

msg "Build complete: ${FULL_IMAGE}"
