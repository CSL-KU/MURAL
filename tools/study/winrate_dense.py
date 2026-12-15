#!/usr/bin/env python3
"""Per-frame analysis: when does dense beat sparse at a given resolution?

Dense cost is ~constant (it tracks the bbox area), while sparse cost tracks the
number of active pillars, so the winner depends on the input. This reports, for
one resolution: per-stage win rates, the win rate by pillar quintile, the
crossover, and the distribution of chain savings.

Usage:
    python3 study/winrate_dense.py study/results_trt75_v4/dense_vs_sparse.jsonl --res 4
"""

from __future__ import annotations

import argparse
import collections
import json

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("jsonl")
    p.add_argument("--res", type=int, default=4)
    args = p.parse_args()

    per = collections.defaultdict(dict)
    for line in open(args.jsonl):
        r = json.loads(line)
        if r["res_idx"] == args.res:
            per[r["frame"]][r["stage"]] = r
    frames = sorted(per)
    if not frames:
        raise SystemExit("no records for this resolution")

    print(f"res_idx={args.res}  frames={len(frames)}  "
          f"pillar={per[frames[0]][1]['pillar_m']:.3f} m")
    print(f"\n{'stage':>6} {'pillars':>8} {'sparse p50':>11} {'dense p50':>10} "
          f"{'dense<p50%':>11} {'dense<p100%':>12}")
    for stage in (1, 2, 3, 4):
        s = np.array([per[f][stage]["sparse_ms"] for f in frames])
        d = np.array([per[f][stage]["dense_trt_ms"] for f in frames])
        n = np.array([per[f][stage]["n_in"] for f in frames])
        print(f"{stage:>6} {int(np.median(n)):>8} {np.median(s):>11.2f} "
              f"{np.median(d):>10.2f} {100 * np.mean(d < s):>10.0f}% "
              f"{100 * np.mean(d < s):>11.0f}%")

    # conv3 crossover (the only input-dependent stage at most resolutions)
    print("\nconv3 win rate by pillar quintile:")
    n3 = np.array([per[f][3]["n_in"] for f in frames])
    s3 = np.array([per[f][3]["sparse_ms"] for f in frames])
    d3 = np.array([per[f][3]["dense_trt_ms"] for f in frames])
    q = np.quantile(n3, [0, .2, .4, .6, .8, 1.0])
    print(f"{'pillars':>18} {'n':>4} {'sparse':>8} {'dense':>8} {'win%':>6}")
    for i in range(5):
        m = (n3 >= q[i]) & (n3 <= q[i + 1] if i == 4 else n3 < q[i + 1])
        print(f"{int(q[i]):>8}-{int(q[i + 1]):<9} {int(m.sum()):>4} "
              f"{np.median(s3[m]):>8.2f} {np.median(d3[m]):>8.2f} "
              f"{100 * np.mean(d3[m] < s3[m]):>5.0f}%")
    order = np.argsort(n3)
    w = (d3[order] < s3[order]).astype(float)
    k = min(31, len(w))
    roll = np.convolve(w, np.ones(k) / k, mode="valid")
    if np.any(roll > 0.5):
        idx = int(np.argmax(roll > 0.5))
        print(f"50% crossover: n_in~{int(n3[order][idx])} pillars, "
              f"sparse~{np.median(s3[order][max(0, idx - k // 2):idx + k // 2]):.2f} ms")

    sc = np.array([sum(per[f][k]["sparse_ms"] for k in (1, 2, 3, 4)) for f in frames])
    d4 = np.array([sum(per[f][k]["sparse_ms"] for k in (1, 2, 3))
                   + per[f][4]["dense_trt_ms"] for f in frames])
    d34 = np.array([sum(per[f][k]["sparse_ms"] for k in (1, 2))
                    + per[f][3]["dense_trt_ms"] + per[f][4]["dense_trt_ms"]
                    for f in frames])
    print("\nchain (engine-only sums, per frame):")
    for name, d in (("mix4", d4), ("mix34", d34)):
        sav = 100 * (sc - d) / sc
        print(f"{name:>6}: dense faster {100 * np.mean(d < sc):.0f}% of frames | "
              f"saving min {sav.min():.1f}% med {np.median(sav):.1f}% max {sav.max():.1f}% | "
              f"frames <5% saving: {100 * np.mean(sav < 5):.0f}%")


if __name__ == "__main__":
    main()
