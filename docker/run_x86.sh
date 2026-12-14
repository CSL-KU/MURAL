#!/usr/bin/env bash
# Run the MURAL x86 CUDA 13.2 container with the host "anytime" folder mounted.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# The runtime image expects the directory that contains MURAL/ at /root/anytime.
ANYTIME_DIR="${ANYTIME_DIR:-$(cd "${REPO_ROOT}/.." && pwd)}"
IMAGE="${IMAGE:-mural:x86-cu132}"
CONTAINER_NAME="${CONTAINER_NAME:-mural}"

# Default to an interactive shell. Without this, the container falls back to the
# image CMD, which a previous `docker commit` may have replaced.
if [ "$#" -eq 0 ]; then
    set -- /bin/bash
fi

# -it only works when both stdin and stdout are terminals; otherwise use -i so
# the script still works from non-interactive shells.
TTY_FLAGS=()
if [ -t 0 ] && [ -t 1 ]; then
    TTY_FLAGS+=(-it)
else
    TTY_FLAGS+=(-i)
fi

# Remove a leftover stopped container with the same name, otherwise
# `docker run --name` fails on the second invocation.
if docker ps -a -q --filter "name=^/${CONTAINER_NAME}$" | grep -q .; then
    docker rm -f "${CONTAINER_NAME}" >/dev/null
fi

exec docker run \
    --gpus all \
    --net host \
    "${TTY_FLAGS[@]}" \
    --ipc=host \
    --privileged \
    --cap-add=ALL \
    --ulimit rtprio=99 \
    --tmpfs /tmpfs \
    -e CUDA_CACHE_PATH=/root/anytime/.cuda-cache \
    -e CUDA_CACHE_MAXSIZE=4294967296 \
    -e PMODE="${PMODE:-pmode_0000}" \
    -v "${ANYTIME_DIR}:/root/anytime" \
    --name "${CONTAINER_NAME}" \
    "${IMAGE}" "$@"
