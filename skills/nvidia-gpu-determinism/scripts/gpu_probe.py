#!/usr/bin/env python3
"""GPU launch / round-trip latency jitter probe (CUDA driver API, no toolkit).

Measures the host-visible cost of one asynchronous GPU op followed by a
synchronisation -- i.e. the same launch latency a TRT pipeline pays between
kernels.  Also reports GPU-timeline duration via events.

Modes:
  roundtrip   single small op + sync, timed on the host per iteration
  batch       B small ops + one sync (pipeline-like), timed on the host
  busy        keep the GPU saturated for --seconds (used as background load)

Output: JSON on stdout.
"""

import argparse
import ctypes
import json
import sys
import time

CUDA_SUCCESS = 0

cu = ctypes.CDLL("libcuda.so.1")

P = ctypes.c_void_p
I = ctypes.c_int
U = ctypes.c_uint
Z = ctypes.c_size_t

cu.cuInit.argtypes = [U]
cu.cuInit.restype = I
cu.cuDeviceGet.argtypes = [ctypes.POINTER(I), I]
cu.cuDeviceGet.restype = I
cu.cuCtxCreate_v2.argtypes = [ctypes.POINTER(P), U, I]
cu.cuCtxCreate_v2.restype = I
cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(P), Z]
cu.cuMemAlloc_v2.restype = I
cu.cuMemFree_v2.argtypes = [P]
cu.cuMemFree_v2.restype = I
cu.cuStreamCreate.argtypes = [ctypes.POINTER(P), U]
cu.cuStreamCreate.restype = I
cu.cuMemsetD32Async.argtypes = [P, U, Z, P]
cu.cuMemsetD32Async.restype = I
cu.cuStreamSynchronize.argtypes = [P]
cu.cuStreamSynchronize.restype = I
cu.cuEventCreate.argtypes = [ctypes.POINTER(P), U]
cu.cuEventCreate.restype = I
cu.cuEventRecord.argtypes = [P, P]
cu.cuEventRecord.restype = I
cu.cuEventSynchronize.argtypes = [P]
cu.cuEventSynchronize.restype = I
cu.cuEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), P, P]
cu.cuEventElapsedTime.restype = I


def chk(rc, what):
    if rc != CUDA_SUCCESS:
        raise RuntimeError(f"{what} failed: cuda error {rc}")


def stats(samples_ns):
    s = sorted(samples_ns)
    n = len(s)

    def pct(p):
        return s[min(n - 1, int(round(p / 100.0 * (n - 1))))]

    mean = sum(s) / n
    var = sum((x - mean) ** 2 for x in s) / n
    return {
        "n": n,
        "min_us": s[0] / 1e3,
        "p50_us": pct(50) / 1e3,
        "p90_us": pct(90) / 1e3,
        "p99_us": pct(99) / 1e3,
        "p999_us": pct(99.9) / 1e3,
        "max_us": s[-1] / 1e3,
        "mean_us": mean / 1e3,
        "std_us": var ** 0.5 / 1e3,
        "over_1ms": sum(1 for x in s if x > 1_000_000),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="roundtrip",
                    choices=["roundtrip", "batch", "busy"])
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--warmup", type=int, default=2000)
    args = ap.parse_args()

    chk(cu.cuInit(0), "cuInit")
    dev = I()
    chk(cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
    ctx = P()
    chk(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate")
    size = 1 << 20
    buf = P()
    chk(cu.cuMemAlloc_v2(ctypes.byref(buf), size), "cuMemAlloc")
    stream = P()
    chk(cu.cuStreamCreate(ctypes.byref(stream), 0), "cuStreamCreate")

    memset = cu.cuMemsetD32Async
    sync = cu.cuStreamSynchronize
    now = time.perf_counter_ns

    if args.mode == "busy":
        # Saturate: many 1 MiB async memsets, sync every 64 launches.
        end = time.monotonic() + args.seconds
        launches = 0
        while time.monotonic() < end:
            for _ in range(64):
                memset(buf, 1, size // 4, stream)
                launches += 1
            sync(stream)
        json.dump({"mode": "busy", "launches": launches,
                   "seconds": args.seconds}, sys.stdout)
        print()
        return

    for _ in range(args.warmup):
        memset(buf, 0, 64, stream)
        sync(stream)

    samples = []
    if args.mode == "roundtrip":
        for i in range(args.iters):
            t0 = now()
            memset(buf, i, 64, stream)
            sync(stream)
            samples.append(now() - t0)
    else:
        # Pipeline-like: B launches, one sync, plus GPU-timeline duration.
        ev0, ev1 = P(), P()
        chk(cu.cuEventCreate(ctypes.byref(ev0), 0), "cuEventCreate")
        chk(cu.cuEventCreate(ctypes.byref(ev1), 0), "cuEventCreate")
        gpu_ms = []
        ms = ctypes.c_float()
        for i in range(args.iters):
            t0 = now()
            cu.cuEventRecord(ev0, stream)
            for _ in range(args.batch):
                memset(buf, i, 64, stream)
            cu.cuEventRecord(ev1, stream)
            sync(stream)
            samples.append(now() - t0)
            chk(cu.cuEventElapsedTime(ctypes.byref(ms), ev0, ev1), "elapsed")
            gpu_ms.append(ms.value)
        out = {"mode": "batch", "batch": args.batch,
               "host": stats(samples),
               "gpu_timeline_us": stats([x * 1e3 for x in gpu_ms])}
        json.dump(out, sys.stdout)
        print()
        return

    json.dump({"mode": args.mode, "iters": args.iters,
               "host": stats(samples)}, sys.stdout)
    print()


if __name__ == "__main__":
    main()
