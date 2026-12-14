#!/bin/sh
# Return GPU clocks, power limit and persistence to driver defaults.
#
# Inverse of gpu-determinism.sh. Safe to run repeatedly. Does NOT touch kernel
# cmdline flags (numa/preempt/cstates) - those need a grub revert + reboot.
#
# Usage:
#   gpu-reset.sh                 reset SM clock, memory clock, power limit,
#                                persistence mode
#   gpu-reset.sh --dry-run       print what would be done, change nothing
#   gpu-reset.sh --keep-persist  leave persistence mode as it is
#   gpu-reset.sh --disable-service
#                                also disable gpu-determinism.service, so the
#                                settings are not re-applied at next boot
set -u

DEFAULTS=/etc/default/gpu-determinism
DRY=0
DISABLE_SERVICE=0
KEEP_PERSIST=0

for arg in "$@"; do
    case "$arg" in
        --dry-run)          DRY=1 ;;
        --keep-persist*)    KEEP_PERSIST=1 ;;
        --disable-service)  DISABLE_SERVICE=1 ;;
        -h|--help)          sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "gpu-reset: unknown argument: $arg" >&2; exit 2 ;;
    esac
done

say() { printf 'gpu-reset: %s\n' "$*"; }

command -v nvidia-smi >/dev/null 2>&1 || {
    echo "gpu-reset: nvidia-smi not found" >&2
    exit 1
}

# Run a mutating command, or just describe it under --dry-run.
apply() {
    desc=$1
    shift
    if [ "$DRY" = 1 ]; then
        say "would $desc"
        return 0
    fi
    if "$@" >/dev/null 2>&1; then
        say "$desc: ok"
    else
        say "$desc: FAILED" >&2
        return 1
    fi
}

# Show what the boot-time config would have applied, so it is obvious what is
# being undone. Read-only.
if [ -r "$DEFAULTS" ]; then
    # shellcheck disable=SC1090
    . "$DEFAULTS"
    say "configured: power=${GPU_POWER_LIMIT:-default} W  sm=${GPU_CLK:-unlocked} MHz  mem=${GPU_MEM_CLK:-unlocked} MHz"
fi

# 1. clock locks
apply "clear the SM clock lock (nvidia-smi -rgc)" nvidia-smi -rgc
apply "clear the memory clock lock (nvidia-smi -rmc)" nvidia-smi -rmc

# 2. power limit -> hardware default (queried, not hardcoded)
default_pl=$(nvidia-smi --query-gpu=power.default_limit \
    --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ')
if [ -n "$default_pl" ]; then
    apply "restore the power limit to ${default_pl} W (nvidia-smi -pl ${default_pl})" \
        nvidia-smi -pl "$default_pl"
else
    say "could not query the default power limit; leaving it unchanged" >&2
fi

# 3. persistence mode (driver default is disabled)
if [ "$KEEP_PERSIST" = 1 ]; then
    say "persistence mode left unchanged (--keep-persist)"
else
    apply "disable persistence mode (nvidia-smi -pm 0)" nvidia-smi -pm 0
fi

# 4. stop the boot-time unit re-applying the config
if [ "$DISABLE_SERVICE" = 1 ]; then
    apply "disable gpu-determinism.service (systemctl disable --now)" \
        systemctl disable --now gpu-determinism
else
    say "note: gpu-determinism.service still applies its config at boot; pass --disable-service to stop that"
fi

# 5. report the resulting state
if [ "$DRY" = 1 ]; then
    say "dry run finished; nothing was changed"
else
    say "clocks are under driver DVFS control again (the values below are"
    say "instantaneous and may still show the last locked frequency briefly)"
    nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.limit,power.default_limit,persistence_mode \
        --format=csv,noheader
fi
