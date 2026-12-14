#!/usr/bin/env bash
# Build the x86_64 / CUDA 13.2 MURAL image, mirroring build_jetson_jp72.sh.
#
# Flow:
#   1. Download the TensorRT x86_64 .debs from the CUDA apt repository.
#   2. Build the temporary "mural-build" image. It copies the local repo,
#      compiles pcdet and the TensorRT plugin, and stages the .so files.
#   3. Stream those .so files into the host repo (no root-owned files).
#   4. Build the clean "runtime" image (deps only; no MURAL source inside).
#   5. Remove the temporary build image.
#
# The runtime container bind-mounts the host "anytime" folder at /root/anytime,
# so it uses the compiled artifacts extracted into MURAL/pcdet.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

IMAGE="${IMAGE:-mural:x86-cu132}"
BUILD_IMAGE="${BUILD_IMAGE:-mural:x86-cu132-build}"
# RTX 3050 / Ampere consumer. Override for other cards, e.g. CUDA_ARCH=8.9.
CUDA_ARCH="${CUDA_ARCH:-8.6}"
MAX_JOBS="${MAX_JOBS:-8}"

# TensorRT 10.16 for CUDA 13.2 / x86_64. The CUDA apt repository publishes
# 10.16.1.11; the Jetson repository publishes 10.16.2.10.
TRT_VERSION="10.16.1.11-1+cuda13.2"
TRT_DEB_PACKAGES=(
    libnvinfer10
    libnvinfer-plugin10
    libnvonnxparsers10
    libnvinfer-bin
    libnvinfer-dev
    libnvinfer-plugin-dev
    libnvonnxparsers-dev
    libnvinfer-headers-dev
    libnvinfer-headers-plugin-dev
    libnvinfer-safe-headers-dev
    libnvinfer-lean10
    libnvinfer-vc-plugin10
    libnvinfer-dispatch10
    python3-libnvinfer
)
TRT_DEB_DIR="${TRT_DEB_DIR:-/tmp/mural-trt-debs-x86}"
TRT_SAMPLES_DIR="${TRT_SAMPLES_DIR:-/tmp/mural-trt-samples-10.16}"
TRT_REPO_BASE="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64"
TRT_SAMPLES_BRANCH="release/10.16"

mkdir -p "${TRT_DEB_DIR}"

echo "==> Preparing TensorRT ${TRT_VERSION} packages"
for pkg in "${TRT_DEB_PACKAGES[@]}"; do
    deb_name="${pkg}_${TRT_VERSION}_amd64.deb"
    deb_path="${TRT_DEB_DIR}/${deb_name}"
    expected_size="$(
        curl -sI "${TRT_REPO_BASE}/${deb_name}" |
        awk 'tolower($1) == "content-length:" { print $2 }' |
        tr -d '\r' | tail -1
    )"
    if [ -z "${expected_size}" ]; then
        echo "ERROR: could not determine size of ${deb_name}" >&2
        exit 1
    fi

    if [ ! -f "${deb_path}" ] || \
       [ "$(stat -c%s "${deb_path}")" -ne "${expected_size}" ]; then
        echo "    downloading/resuming ${deb_name}"
        curl -sSL --retry 10 --retry-delay 2 -C - -o "${deb_path}" \
            "${TRT_REPO_BASE}/${deb_name}"
    fi

    actual_size="$(stat -c%s "${deb_path}")"
    if [ "${actual_size}" -ne "${expected_size}" ]; then
        echo "ERROR: ${deb_name} is ${actual_size} bytes, expected ${expected_size}" >&2
        exit 1
    fi
    if ! dpkg-deb -I "${deb_path}" >/dev/null 2>&1; then
        echo "ERROR: ${deb_name} is not a valid .deb" >&2
        exit 1
    fi
done

if [ ! -f "${TRT_SAMPLES_DIR}/samples/common/logger.cpp" ]; then
    echo "==> Fetching TensorRT ${TRT_SAMPLES_BRANCH} sample helpers"
    rm -rf "${TRT_SAMPLES_DIR}"
    git clone --depth 1 --branch "${TRT_SAMPLES_BRANCH}" \
        --filter=blob:none --sparse \
        https://github.com/NVIDIA/TensorRT.git "${TRT_SAMPLES_DIR}"
    git -C "${TRT_SAMPLES_DIR}" sparse-checkout set \
        samples/common samples/sampleOptions shared/utils
fi

export DOCKER_BUILDKIT=1
COMMON_ARGS=(
    -f "${SCRIPT_DIR}/Dockerfile.x86"
    --build-arg "CUDA_ARCH=${CUDA_ARCH}"
    --build-arg "MAX_JOBS=${MAX_JOBS}"
    --build-context "tensorrt-debs=${TRT_DEB_DIR}"
    --build-context "tensorrt-samples=${TRT_SAMPLES_DIR}"
    --network=host
    --progress=plain
)

cd "${REPO_ROOT}"

echo "==> Building temporary MURAL build image: ${BUILD_IMAGE}"
docker build "${COMMON_ARGS[@]}" --target mural-build -t "${BUILD_IMAGE}" .

echo "==> Extracting compiled pcdet/plugin artifacts into ${REPO_ROOT}"

# Artifacts compiled inside earlier containers may be root-owned. `rm -rf` as
# the invoking user then fails, so fall back to sudo for those trees only.
remove_tree() {
    target="$1"
    [ -e "${target}" ] || return 0
    if [ -n "$(find "${target}" ! -user "$(id -u)" -print -quit 2>/dev/null)" ]; then
        echo "    ${target} contains files not owned by $(id -un); removing with sudo"
        sudo rm -rf "${target}"
    else
        rm -rf "${target}"
    fi
}
remove_tree "${REPO_ROOT}/pcdet/trt_plugins/slice_and_batch_nhwc/build"

# pcdet/ops/utils.py loads the first *.so it finds in each op directory, so a
# leftover module built for a different Python/CUDA version breaks imports
# after an upgrade. Drop all native modules and let the extraction restore the
# freshly compiled set.
echo "==> Removing stale native modules from previous toolchains"
stale_nonowned="$(find "${REPO_ROOT}/pcdet" -type f -name '*.so' \
    ! -user "$(id -u)" -print 2>/dev/null || true)"
if [ -n "${stale_nonowned}" ]; then
    printf '%s\n' "${stale_nonowned}" | xargs -d '\n' sudo rm -f
fi
find "${REPO_ROOT}/pcdet" -type f -name '*.so' -user "$(id -u)" -delete || true

docker run --rm --network host --entrypoint bash "${BUILD_IMAGE}" -lc '
    set -e
    cd /build/MURAL
    rm -rf /tmp/prebuilt
    mkdir -p /tmp/prebuilt
    find pcdet -type f -name "*.so" -exec cp --parents {} /tmp/prebuilt/ \;
    cp pcdet/version.py /tmp/prebuilt/pcdet/version.py
    mkdir -p /tmp/prebuilt/pcdet/trt_plugins/slice_and_batch_nhwc/build
    cp /tmp/trt-plugin-build/libslice_and_batch_lib.so \
       /tmp/prebuilt/pcdet/trt_plugins/slice_and_batch_nhwc/build/
    tar -C /tmp/prebuilt -cf - .
' | tar -C "${REPO_ROOT}" -xf -

echo "==> Building clean runtime image: ${IMAGE}"
docker build "${COMMON_ARGS[@]}" --target runtime -t "${IMAGE}" .

echo "==> Removing temporary build image: ${BUILD_IMAGE}"
docker rmi "${BUILD_IMAGE}" >/dev/null 2>&1 || true

echo "==> Done: ${IMAGE}"
