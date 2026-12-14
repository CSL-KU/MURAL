#!/usr/bin/env bash
# Give names to inherited supplementary GIDs that are absent from /etc/group.
#
# Ubuntu's /etc/bash.bashrc runs `groups` for interactive shells and prints
# "groups: cannot find name for group ID <gid>" for every unnamed GID. On Jetson
# the host groups `debug` (982) and `render` (993) have no entry in the CUDA
# image, so an interactive shell always shows that warning.
#
# The GIDs are inherited from the runtime that starts the container, so name
# them dynamically instead of hardcoding host-specific values in the image.
set -u

if [ -w /etc/group ]; then
    for gid in $(awk '/^Groups:/ { for (i = 2; i <= NF; i++) print $i }' /proc/self/status); do
        if ! getent group "${gid}" >/dev/null 2>&1; then
            printf 'host-gid-%s:x:%s:\n' "${gid}" "${gid}" >> /etc/group
        fi
    done
fi

# The NVIDIA entrypoint is present in the nvidia/cuda base images. Fall back
# to a plain exec so the image also works with a stripped-down base.
if [ -x /opt/nvidia/nvidia_entrypoint.sh ]; then
    exec /opt/nvidia/nvidia_entrypoint.sh "$@"
fi
exec "$@"
