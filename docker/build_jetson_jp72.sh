#!/usr/bin/env bash
# Build the JetPack 7.2 / Jetson AGX Orin MURAL image.
#
# Flow:
#   1. Build the temporary "mural-build" image. It copies the local repo,
#      compiles pcdet and the TensorRT plugin, and stages the .so files.
#   2. Stream those .so files into the host repo (no root-owned files).
#   3. Build the clean "runtime" image (deps only; no MURAL source inside).
#   4. Remove the temporary build image.
#
# The runtime container bind-mounts the host "anytime" folder at /root/anytime,
# so it uses the compiled artifacts extracted into MURAL/pcdet.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

IMAGE="${IMAGE:-mural:jp72-orin}"
BUILD_IMAGE="${BUILD_IMAGE:-mural:jp72-build}"
CUDA_ARCH="${CUDA_ARCH:-8.7}"
MAX_JOBS="${MAX_JOBS:-8}"

# TensorRT 10.16.2 (CUDA 13.2) is installed from the individual Jetson .debs.
# The large SBSA tarball is not used because the CDN connection to it is
# unreliable from this network.
TRT_VERSION="10.16.2.10-1+cuda13.2"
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
TRT_DEB_DIR="${TRT_DEB_DIR:-/tmp/opencode/trt-debs}"
TRT_SAMPLES_DIR="${TRT_SAMPLES_DIR:-/tmp/opencode/TensorRT-samples}"
TRT_REPO_BASE="https://repo.download.nvidia.com/jetson/common/pool/main/t/tensorrt"
TRT_SAMPLES_BRANCH="release/10.16"

mkdir -p "${TRT_DEB_DIR}"

echo "==> Preparing TensorRT ${TRT_VERSION} packages"
for pkg in "${TRT_DEB_PACKAGES[@]}"; do
    deb_name="${pkg}_${TRT_VERSION}_arm64.deb"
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
        curl -L --retry 10 --retry-delay 2 -C - -o "${deb_path}" \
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
    -f "${SCRIPT_DIR}/Dockerfile.jp72"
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
rm -rf "${REPO_ROOT}/pcdet/trt_plugins/slice_and_batch_nhwc/build"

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
