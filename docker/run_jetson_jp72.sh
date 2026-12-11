#!/usr/bin/env bash
# Run the MURAL JP7.2 container with the host "anytime" folder mounted.
set -euo pipefail

ANYTIME_DIR="${ANYTIME_DIR:-/home/dho/ASOYYIGIT/anytime}"
IMAGE="${IMAGE:-mural:jp72-orin}"
CONTAINER_NAME="${CONTAINER_NAME:-mural}"

exec docker run \
    --runtime nvidia \
    --net host \
    -it \
    --ipc=host \
    --privileged \
    --cap-add=ALL \
    --ulimit rtprio=99 \
    --tmpfs /tmpfs \
    -e CUDA_CACHE_PATH=/root/anytime/.cuda-cache \
    -e CUDA_CACHE_MAXSIZE=4294967296 \
    -v "${ANYTIME_DIR}:/root/anytime" \
    -v /var/lib/nvpmodel/status:/var/lib/nvpmodel/status \
    --name "${CONTAINER_NAME}" \
    "${IMAGE}" "$@"
