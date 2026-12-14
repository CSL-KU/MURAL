---
name: nvidia-gpu-determinism
description: Make an x86 NVIDIA GPU deterministic for latency-sensitive inference. Use when run-to-run frame times vary, when picking fixed GPU/memory clocks or power limits, when evaluating PREEMPT_RT on x86, or when you need to measure jitter correctly (cyclictest, driver-API probes, repeated same-input runs).
---

# NVIDIA GPU determinism on x86

Everything below was established on a 2x Xeon E5-2620 v3 box with an RTX 3050
6 GB (70 W TGP, driver 615 open modules) running fp32 TensorRT inference, but
the method applies to any x86 dGPU.

The single most important finding: **an artificial power limit is the dominant
source of timing variance**. The driver enforces it by moving the GPU clock, so
the same kernel runs at different speeds depending on load history and
temperature. Fixed clocks plus the hardware-default power limit are both faster
and far more repeatable than a throttling cap.

## TL;DR checklist

1. Measure first: repeated same input, report p50/CV/p99, at the real frame rate.
2. Kernel: `preempt=full rcu_nocbs=all numa=off intel_idle.max_cstate=1
   processor.max_cstate=1 systemd.unit=multi-user.target`.
3. GPU: **remove the power cap** (restore the default), lock SM clock (`-lgc`),
   lock memory clock (`-lmc`), enable persistence (`-pm 1`).
4. CPU: `performance` governor **and** pin `scaling_min_freq =
   scaling_max_freq`; the governor alone does not stop DVFS.
5. Pin the NVIDIA IRQ to a CPU on the GPU's NUMA node.
6. Verify the clock actually holds and `clocks_throttle_reasons.active` shows no
   power-cap bit during the workload.
7. Persist through systemd units; recheck after a reboot.

## 1. Measure before tuning

Time the same frame repeatedly through the real entry point (not a synthetic
kernel alone):

- report `p50`, `std`, `CV = std/p50`, `p99`, `max/p50`, and counts above
  `1.05x/1.10x/1.25x` the median;
- also verify the **outputs** are bit-identical across repeats (score/box sums),
  so "deterministic timing" and "deterministic results" are not confused;
- run at the **real frame rate** (e.g. a 250 ms period) *and* back-to-back.
  A power cap only reveals itself at high duty cycle.

Pitfalls that invalidate measurements:

- **NVML polling perturbs the GPU.** `nvidia-smi -l 1` during a timing run
  produced ~3-5 ms spikes that looked like model outliers. Sample power/clocks
  in a separate run.
- **Do not trust torch CUDA events through the CUDA compat shim.** With a new
  driver and an older container (`CUDA 12.2` libs on a 615 driver),
  `Event.elapsed_time` returned negative values. Use host `perf_counter_ns()`
  around the call plus `torch.cuda.synchronize()`.
- Check the model's own timers against wall time; if the model uses a separate
  CUDA stream for inference, event-based stage timers can be meaningless.
- One long run per configuration is not enough: compare two separate processes
  and check the medians agree (we saw 0.9 % between processes).

## 2. Kernel / OS

### PREEMPT_RT on x86: don't

NVIDIA hard-gates it. The build fails with:

```
The kernel you are installing for is a PREEMPT_RT kernel!
*** Failed PREEMPT_RT sanity check. Bailing out!
```

The gate is `preempt_rt_sanity_check` in `conftest.sh`, and it has an escape
hatch (`IGNORE_PREEMPT_RT_PRESENCE=1`). With that, the open kernel modules
build cleanly and DKMS installs them, but:

- the driver has **no** `PREEMPT_RT` conditionals in its source;
- the Resource Manager is a **prebuilt blob** (`nvidia/nv-kernel.o_binary`,
  ~20 MB), so the RT-sensitive locking cannot be inspected or fixed;
- NVIDIA's only RT story is Jetson/L4T (ARM).

Conclusion: buildable, unsupported, unverified at runtime. Do not plan on it.

### Use full preemption instead

Ubuntu's generic kernel is `PREEMPT_DYNAMIC`. Check the active mode:

```
cat /sys/kernel/debug/sched/preempt        # parenthesised token = ACTIVE mode
```

`full (lazy)` means **lazy** preemption is active; `(full) lazy` means real full
preemption. Boot with `preempt=full` to disable lazy preemption.

On Ubuntu 26.04 there is no separate lowlatency kernel: the `linux-lowlatency`
package is just a grub snippet adding `preempt=full rcu_nocbs=all` to the
generic kernel.

### Cmdline

```
preempt=full
rcu_nocbs=all
numa=off
intel_idle.max_cstate=1 processor.max_cstate=1
systemd.unit=multi-user.target
```

- `numa=off` collapses to one node and sets `numa_balancing=0` (removes
  page-migration jitter). Verify in `/proc/cmdline`, not just in
  `/etc/default/grub`.
- The C-state cap leaves only `POLL C1` in
  `/sys/devices/system/cpu/cpu*/cpuidle/`.
- Keep the CPU governor at `performance` (often already the case with
  `intel_cpufreq`).

### Gotchas

- A custom `menuentry` that hardcodes `vmlinuz-<version>` will silently ignore
  new kernels and may drop cmdline flags. Generate entries per kernel family
  and give them stable `--id`s so `GRUB_DEFAULT` can target them.
- `update-grub` executes **every executable file** in `/etc/grub.d/`. A `.bak`
  copy left with mode 755 is still run and can duplicate/stale your entries.
  `chmod 600` or move it out.
- After editing `/etc/default/grub`, confirm the running kernel actually has the
  flags (`cat /proc/cmdline`), not just `grub.cfg`.

## 3. GPU configuration

```
nvidia-smi -pl <default>       # remove any artificial cap (query default_limit)
nvidia-smi -lgc <MHz>          # lock SM clock
nvidia-smi -lmc <MHz>          # lock memory clock
nvidia-smi -pm 1               # persistence mode (resets on reboot)
```

Find the GPU's NUMA node and pin its IRQ there:

```
cat /sys/bus/pci/devices/0000:03:00.0/numa_node
irq=$(grep -E 'nvidia$' /proc/interrupts | awk -F: '{print $1}' | tr -d ' ')
echo $(printf '%x' $((1 << CPU))) > /proc/irq/$irq/smp_affinity
```

Pinning to a CPU on the *far* socket is a common mistake: it inflates the tail
of host-visible GPU operations even when the median looks fine.

## 3b. CPU frequency

The CPU side has the same failure mode as the GPU power cap: the governor looks
pinned but the delivered frequency still moves. On this box (`intel_cpufreq`,
24 policies, min P-state 1.2 GHz, base 2.4 GHz, max turbo 3.2 GHz) the governor
was already `performance`, yet `scaling_min_freq` was still 1.2 GHz, so DVFS
was still active.

Pin it explicitly:

```
scripts/cpu-determinism.sh
```

For every `/sys/devices/system/cpu/cpufreq/policy*` the script:

- selects `performance` (configurable with `CPU_GOVERNOR`);
- raises `scaling_max_freq` to `cpuinfo_max_freq` (or `CPU_MAX_FREQ`);
- sets `scaling_min_freq` equal to the accepted maximum, which is what actually
  removes DVFS — the governor alone does not;
- optionally disables Intel turbo (`CPU_DISABLE_TURBO=1`);
- sets `energy_performance_preference=performance` when the platform exposes
  EPP (amd-pstate / intel_pstate).

Turbo trade-off: with turbo enabled the *request* is the maximum turbo P-state,
but the frequency the cores actually receive still depends on how many cores
are busy and on package power/thermal headroom. For a hard, GPU-style fixed
frequency, set `CPU_DISABLE_TURBO=1`; the ceiling then becomes the base
frequency (2.4 GHz on the E5-2620 v3). Verify with:

```
grep MHz /proc/cpuinfo | sort -u
cat /sys/devices/system/cpu/cpufreq/policy0/scaling_{min,max,cur}_freq
```

`cpu-determinism.sh --reset` releases the pin (min=`cpuinfo_min`,
max=`cpuinfo_max`, turbo on). C-state control stays in the kernel cmdline
(`intel_idle.max_cstate=1 processor.max_cstate=1`), which is what keeps the
cores out of deep idle.

## 4. Choosing clocks

Sweep the SM clock under a load with the shape of the real workload and record,
per clock: observed clock, average/max power, temperature, and throttle bits.
Throttle bits (`clocks_throttle_reasons.active`): `0x1` idle, `0x4` SW power cap.

Reference curve (RTX 3050, 70 W default, full-duty conv load):

| SM MHz | power avg | power max | clock held |
|---:|---:|---:|---|
| 600 | 27 W | 33 W | yes |
| 900 | 29 W | 38 W | yes |
| 1200 | 30 W | 43 W | yes |
| 1500 | 37 W | 54 W | yes |
| 1650 | 39 W | 63 W | yes |
| 1800 | 44 W | 70 W | no (power cap) |
| 2100 | 48 W | 69 W | no |

Rules of thumb:

- Pick the highest clock whose power stays under the limit **for the duty cycle
  you actually run**. At ~4 fps the same card held 1800 MHz at 25 W average;
  back-to-back it throttled at 1800. A 100 %-duty sweep is the conservative
  bound.
- Memory clock matters less than expected: at low SM clocks, dropping memory
  from 7001 to 1000 MHz changed latency by <1 %. Avoid very low memory clocks
  though (810 MHz cost +43 % on this card — a low-power memory state).
- Prefer exact clock holds; a clock that dips under load reintroduces
  dependence on frame content.

### Hitting a target latency

Latency is sub-linear in SM clock: `t ≈ host + k / clk`. Measure two clocks,
fit, then interpolate. On the 3050 with PillarNet 0.100:

| SM MHz | p50 |
|---:|---:|
| 1800 | 88 ms |
| 700 | 147 ms |
| 400 | 221 ms |
| 280 | 297 ms |

Below ~260 MHz the latency floors (~314 ms), so 280 MHz is the slowest useful
setting. A fixed low clock is a legitimate way to emulate a slower device
(e.g. an embedded target) while keeping determinism — the CV stayed 0.1 %.

Note that underclocking SM while leaving memory at max is *not* a faithful
hardware emulation: the compute:bandwidth ratio shifts. Match total latency if
that is what you need, and say so; match stage proportions only by also
tuning the host side.

## 5. Persist

A systemd oneshot unit is enough; the settings do not survive a reboot
otherwise. Keep the values in `/etc/default/gpu-determinism`:

```
GPU_POWER_LIMIT=70
GPU_CLK=1800
GPU_MEM_CLK=7001
IRQ_CPU=5
```

`scripts/gpu-determinism.sh` implements it (looks up the IRQ number, applies
power limit, clocks, persistence, affinity). Enable with:

```
install -m 755 scripts/gpu-determinism.sh /usr/local/sbin/
install -m 644 scripts/gpu-determinism.service /etc/systemd/system/
systemctl enable --now gpu-determinism
```

CPU frequency settings live in `/etc/default/cpu-determinism`:

```
CPU_GOVERNOR=performance
CPU_DISABLE_TURBO=0
```

`scripts/cpu-determinism.sh` applies them. Install it alongside the GPU unit:

```
install -m 755 scripts/cpu-determinism.sh /usr/local/sbin/
install -m 644 scripts/cpu-determinism.service /etc/systemd/system/
systemctl enable --now cpu-determinism
```

## 6. Verify (do this after every reboot)

```
cat /proc/cmdline                          # kernel flags applied
cat /sys/kernel/debug/sched/preempt        # (full)
cat /sys/devices/system/cpu/cpu0/cpuidle/state*/name   # POLL C1
ls -d /sys/devices/system/node/node* | wc -l          # 1
nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.limit,persistence_mode --format=csv,noheader
cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor      # performance
cat /sys/devices/system/cpu/cpufreq/policy0/scaling_min_freq      # == scaling_max_freq
cat /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq
systemctl is-active gpu-determinism cpu-determinism
```

Then re-measure: p50/CV should reproduce, and
`clocks_throttle_reasons.active` must show no `0x4` during the workload.

## 7. Reference results

Same frame, repeated, RTX 3050:

| config | p50 | CV | power |
|---|---:|---:|---|
| 30 W cap, 1500 MHz, lazy preempt | 90.8 ms | 1.8 % | 25 W |
| 70 W, 1500 MHz | 84.5 ms | 0.2 % | 25 W |
| 70 W, 1800 MHz | 84.5 ms | 0.2 % | 25 W |
| 70 W, 1800 + mem 7001 | 81.9 ms | 0.2 % | 26 W |
| 70 W, 280 MHz (slow profile) | 297 ms | 0.1 % | 23 W |

Host wakeup latency (cyclictest, 30 s): max 55 us -> 43 us idle, 25 us -> 11 us
with the GPU saturated. GPU host-visible launch round trip: max 31.7 -> 18.8 us.

CPU (`intel_cpufreq`, E5-2620 v3): governor `performance` alone left
`scaling_min_freq` at 1.2 GHz; pinning min=max=3.2 GHz removed the frequency
sweep. With `CPU_DISABLE_TURBO=1` the ceiling is the 2.4 GHz base frequency.

## 8. Lessons / gotchas

- Cap removal alone took CV from 1.8 % to 0.2 %; the clock *value* mattered much
  less than the clock *stability*.
- When the cap binds, a higher lock can be **slower** than a lower one
  (throttled 900 MHz matched locked 600 MHz, with worse spread).
- Persistence mode (`-pm 1`) resets on reboot; set it in the unit.
- IRQ affinity must match the GPU's NUMA node.
- `--freeze_input` style experiments (removing CPU preprocessing) can *increase*
  relative spread: don't assume the host is the culprit without measuring.
- Detections can stay bit-identical while timing varies by 5 %; report both.
- A `performance` CPU governor is **not** a frequency pin. Check
  `scaling_min_freq`; if it is below `scaling_max_freq`, DVFS is still active.
- With turbo enabled the requested P-state can be the maximum while the
  delivered core clock still varies with core count and package power.

## 9. Revert

```
sudo scripts/gpu-reset.sh --disable-service   # clocks + power limit + persistence + unit
sudo scripts/cpu-determinism.sh --reset       # governor + min/max frequency
# kernel: drop the cmdline flags, update-grub, reboot
```

`gpu-reset.sh --dry-run` prints what it would do without changing anything;
`--keep-persist` leaves persistence mode alone. `cpu-determinism.sh --reset`
restores `min=cpuinfo_min`, `max=cpuinfo_max` and re-enables turbo; use
`--dry-run` to preview the CPU changes too.

## Files

- `scripts/gpu-determinism.sh` - boot-time power-limit/clock/persistence/IRQ
- `scripts/gpu-determinism.service` - systemd unit that runs it
- `scripts/gpu-reset.sh` - undo it: release clock locks, restore the hardware
  default power limit, disable persistence (`--dry-run`, `--keep-persist`,
  `--disable-service`)
- `scripts/cpu-determinism.sh` - performance governor + `scaling_min_freq =
  scaling_max_freq` for every cpufreq policy, optional turbo disable
  (`--dry-run`, `--reset`)
- `scripts/cpu-determinism.service` - systemd unit that runs it at boot
- `scripts/gpu_probe.py` - dependency-free (ctypes + CUDA driver API) launch
  latency probe: `--mode roundtrip|batch|busy`
- `MURAL/tools/study/bench_repeat.py` - repeated same-input harness for the
  real model (`--period_ms`, `--freeze_input`, `--force_torch`, `--time_stats`)
- `MURAL/tools/study/summarize_repeat.py` - p50/CV/p99 table across runs
