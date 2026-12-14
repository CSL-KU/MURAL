#!/bin/sh
# Pin every CPU to a fixed maximum-performance state.
#
# Counterpart to gpu-determinism.sh. The GPU is pinned with -lgc/-lmc; this
# script removes CPU frequency scaling (DVFS) by selecting the performance
# governor and pinning scaling_min_freq = scaling_max_freq for every cpufreq
# policy.
#
# Note: on intel_pstate passive mode the performance governor only raises the
# requested P-state; it does not change scaling_min_freq. Pinning the floor is
# what actually removes DVFS. Turbo can still vary the delivered frequency on
# all-core load; set CPU_DISABLE_TURBO=1 for a hard ceiling at the base
# frequency.
#
# Values come from /etc/default/cpu-determinism (all optional):
#   CPU_GOVERNOR=performance       governor to select
#   CPU_MIN_FREQ=                  kHz; empty = pin to the allowed maximum
#   CPU_MAX_FREQ=                  kHz; empty = cpuinfo_max_freq
#   CPU_DISABLE_TURBO=0            1 = write intel_pstate/no_turbo=1;
#                                  0 = leave turbo as it is
#   CPU_EPP=performance            energy_performance_preference if present
#   CPU_RESET_GOVERNOR=schedutil   --reset governor (falls back to powersave
#                                  or ondemand if unavailable)
#
# Usage:
#   cpu-determinism.sh                 pin to max performance
#   cpu-determinism.sh --dry-run       print actions, change nothing
#   cpu-determinism.sh --reset         release the pin: min=cpuinfo_min,
#                                      max=cpuinfo_max, turbo enabled
set -u

DEFAULTS=/etc/default/cpu-determinism
[ -r "$DEFAULTS" ] && . "$DEFAULTS"

CPU_GOVERNOR=${CPU_GOVERNOR:-performance}
CPU_MIN_FREQ=${CPU_MIN_FREQ:-}
CPU_MAX_FREQ=${CPU_MAX_FREQ:-}
CPU_DISABLE_TURBO=${CPU_DISABLE_TURBO:-0}
CPU_EPP=${CPU_EPP:-performance}
CPU_RESET_GOVERNOR=${CPU_RESET_GOVERNOR:-schedutil}

DRY=0
RESET=0
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY=1 ;;
        --reset)   RESET=1 ;;
        -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
        *) echo "cpu-determinism: unknown argument: $arg" >&2; exit 2 ;;
    esac
done

say() { printf 'cpu-determinism: %s\n' "$*"; }

write_sysfs() { # path value description
    path=$1
    value=$2
    desc=$3
    if [ "$DRY" = 1 ]; then
        say "would set ${desc} = ${value}"
        return 0
    fi
    if printf '%s\n' "$value" > "$path" 2>/dev/null; then
        say "set ${desc} = ${value}"
        return 0
    fi
    say "failed to set ${desc} = ${value}" >&2
    return 1
}

policies=$(ls -d /sys/devices/system/cpu/cpufreq/policy* 2>/dev/null || true)
if [ -z "$policies" ]; then
    echo "cpu-determinism: no cpufreq policies found (is cpufreq enabled?)" >&2
    exit 1
fi

if [ "$DRY" = 1 ]; then
    say "dry run: no changes will be made"
fi

# --- turbo ----------------------------------------------------------------
turbo=/sys/devices/system/cpu/intel_pstate/no_turbo
if [ -w "$turbo" ]; then
    if [ "$RESET" = 1 ]; then
        write_sysfs "$turbo" 0 "turbo (no_turbo)"
    elif [ "$CPU_DISABLE_TURBO" = 1 ]; then
        write_sysfs "$turbo" 1 "turbo (no_turbo)"
    else
        say "turbo left unchanged (CPU_DISABLE_TURBO=0)"
    fi
fi

# --- governor -------------------------------------------------------------
for p in $policies; do
    if [ "$RESET" = 1 ]; then
        governor=$CPU_RESET_GOVERNOR
    else
        governor=$CPU_GOVERNOR
    fi

    if ! grep -qw "$governor" "$p/scaling_available_governors" 2>/dev/null; then
        if [ "$RESET" = 1 ]; then
            # Fall back to the first available non-performance governor.
            for candidate in schedutil powersave ondemand; do
                if grep -qw "$candidate" "$p/scaling_available_governors" 2>/dev/null; then
                    governor=$candidate
                    break
                fi
            done
        fi
    fi

    if grep -qw "$governor" "$p/scaling_available_governors" 2>/dev/null; then
        write_sysfs "$p/scaling_governor" "$governor" "${p##*/} governor"
    else
        say "$governor is not available for ${p##*/}" >&2
    fi
done

# --- frequency limits -----------------------------------------------------
for p in $policies; do
    cpuinfo_min=$(cat "$p/cpuinfo_min_freq")
    cpuinfo_max=$(cat "$p/cpuinfo_max_freq")

    if [ "$RESET" = 1 ]; then
        # Lower the floor before restoring the ceiling so the two writes never
        # cross while the old maximum is still in force.
        write_sysfs "$p/scaling_min_freq" "$cpuinfo_min" "${p##*/} scaling_min_freq"
        write_sysfs "$p/scaling_max_freq" "$cpuinfo_max" "${p##*/} scaling_max_freq"
        continue
    fi

    if [ -n "$CPU_MAX_FREQ" ]; then
        target_max=$CPU_MAX_FREQ
    else
        target_max=$cpuinfo_max
    fi
    write_sysfs "$p/scaling_max_freq" "$target_max" "${p##*/} scaling_max_freq"

    # Read back what the driver actually accepted (turbo limits, driver caps).
    allowed_max=$(cat "$p/scaling_max_freq" 2>/dev/null || echo "$cpuinfo_max")
    if [ -n "$CPU_MIN_FREQ" ]; then
        target_min=$CPU_MIN_FREQ
    else
        target_min=$allowed_max
    fi
    if [ "$target_min" -gt "$allowed_max" ] 2>/dev/null; then
        target_min=$allowed_max
    fi
    write_sysfs "$p/scaling_min_freq" "$target_min" "${p##*/} scaling_min_freq"
done

# --- energy performance preference (amd-pstate / intel_pstate EPP) -------
for p in $policies; do
    epp="$p/energy_performance_preference"
    [ -w "$epp" ] || continue
    available=$(cat "$p/energy_performance_available_preferences" 2>/dev/null || true)
    if [ "$RESET" = 1 ]; then
        target_epp=balance_performance
        if ! printf '%s\n' "$available" | grep -qw "$target_epp"; then
            target_epp=default
        fi
    else
        target_epp=$CPU_EPP
    fi
    if printf '%s\n' "$available" | grep -qw "$target_epp"; then
        write_sysfs "$epp" "$target_epp" "${p##*/} energy_performance_preference"
    fi
done

# --- summary --------------------------------------------------------------
if [ "$DRY" = 0 ]; then
    for p in $policies; do
        printf 'cpu-determinism: %s governor=%s min=%s max=%s cur=%s\n' \
            "${p##*/}" \
            "$(cat "$p/scaling_governor" 2>/dev/null || echo '?')" \
            "$(cat "$p/scaling_min_freq" 2>/dev/null || echo '?')" \
            "$(cat "$p/scaling_max_freq" 2>/dev/null || echo '?')" \
            "$(cat "$p/scaling_cur_freq" 2>/dev/null || echo '?')"
    done
fi
