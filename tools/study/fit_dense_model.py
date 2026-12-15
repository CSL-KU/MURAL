#!/usr/bin/env python3
"""Fit the per-sample dense-stage cost model used by the ds scheduler.

For every (resolution, stage) the dense emulation cost is almost linear in the
crop area (active-area fraction x stage grid^2). This fits

    t_dense(res, stage, a) = c0 + c1 * a          # a in grid cells

from the per-frame sweep in results_trt75_v4, and writes a JSON consumed by
mural_plus' dynamic predictor.
"""

from __future__ import annotations

import argparse
import collections
import json

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("jsonl", nargs="?",
                   default="study/results_trt75_v4/dense_vs_sparse.jsonl")
    p.add_argument("--out", default="study/mural_plus_dense_model.json")
    args = p.parse_args()

    by = collections.defaultdict(list)
    for line in open(args.jsonl):
        r = json.loads(line)
        stage = r["stage"] - 1                      # 0-based
        grid_in = r["grid"] >> max(0, stage - 1)
        area = r["bbox_frac"] * grid_in * grid_in    # cells
        by[(r["res_idx"], stage + 1)].append((area, r["dense_trt_ms"]))

    model = {"coeffs": {}, "n": {}}
    print(f"{'res':>3} {'stage':>5} {'n':>4} {'c0':>8} {'c1 (ms/kcell)':>14} "
          f"{'rmse':>7}")
    for (res, stage), vals in sorted(by.items()):
        a = np.array([v[0] for v in vals]) / 1000.0   # thousand cells
        t = np.array([v[1] for v in vals])
        A = np.stack([np.ones_like(a), a], axis=1)
        (c0, c1), *_ = np.linalg.lstsq(A, t, rcond=None)
        rmse = float(np.sqrt(np.mean((A @ np.array([c0, c1]) - t) ** 2)))
        model["coeffs"][f"{res}|{stage}"] = [float(c0), float(c1)]
        model["n"][f"{res}|{stage}"] = int(len(vals))
        print(f"{res:>3} {stage:>5} {len(vals):>4} {c0:>8.2f} {c1:>14.2f} "
              f"{rmse:>7.2f}")
    with open(args.out, "w") as f:
        json.dump(model, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
