#!/bin/sh
# Apply deterministic GPU settings at boot.
#
# Values come from /etc/default/gpu-determinism:
#   GPU_CLK            locked SM clock in MHz (empty = leave unlocked)
#   GPU_POWER_LIMIT    power cap in W (empty = leave as-is)
#   IRQ_CPU            CPU to pin the NVIDIA interrupt to (empty = leave as-is)
#
# Clock/power settings are device-wide; the IRQ number changes every boot so
# it is looked up here rather than hardcoded.
set -u

[ -r /etc/default/gpu-determinism ] && . /etc/default/gpu-determinism

GPU_CLK=${GPU_CLK:-}
GPU_MEM_CLK=${GPU_MEM_CLK:-}
GPU_POWER_LIMIT=${GPU_POWER_LIMIT:-}
IRQ_CPU=${IRQ_CPU:-}
GPU_PERSISTENCE=${GPU_PERSISTENCE:-1}

if [ "$GPU_PERSISTENCE" = "1" ]; then
    if nvidia-smi -pm 1 >/dev/null 2>&1; then
        echo "gpu-determinism: persistence mode enabled"
    else
        echo "gpu-determinism: failed to enable persistence" >&2
    fi
fi

if [ -n "$GPU_POWER_LIMIT" ]; then
    if nvidia-smi -pl "$GPU_POWER_LIMIT" >/dev/null 2>&1; then
        echo "gpu-determinism: power limit ${GPU_POWER_LIMIT} W"
    else
        echo "gpu-determinism: failed to set power limit" >&2
    fi
fi

if [ -n "$GPU_CLK" ]; then
    if nvidia-smi -lgc "$GPU_CLK" >/dev/null 2>&1; then
        echo "gpu-determinism: locked SM clock ${GPU_CLK} MHz"
    else
        echo "gpu-determinism: failed to lock clock" >&2
    fi
fi

if [ -n "$GPU_MEM_CLK" ]; then
    if nvidia-smi -lmc "$GPU_MEM_CLK" >/dev/null 2>&1; then
        echo "gpu-determinism: locked memory clock ${GPU_MEM_CLK} MHz"
    else
        echo "gpu-determinism: failed to lock memory clock" >&2
    fi
fi

if [ -n "$IRQ_CPU" ]; then
    irq=$(grep -E 'nvidia$' /proc/interrupts 2>/dev/null |
          awk -F: '{print $1}' | head -n 1 | tr -d ' ')
    if [ -n "$irq" ]; then
        mask=$(printf '%x' $((1 << IRQ_CPU)))
        if echo "$mask" > "/proc/irq/$irq/smp_affinity" 2>/dev/null; then
            echo "gpu-determinism: irq $irq pinned to cpu ${IRQ_CPU}"
        else
            echo "gpu-determinism: failed to pin irq $irq" >&2
        fi
    else
        echo "gpu-determinism: nvidia irq not found" >&2
    fi
fi
