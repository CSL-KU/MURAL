#!/usr/bin/env python3
"""Summarize dense-vs-sparse stage timings.

Usage:
    python3 study/summarize_dense.py study/results_dense/dense_vs_sparse.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json

import numpy as np

STAGES = (1, 2, 3, 4)


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def stage_dense_ms(e):
    return e["dense_ms"] if e.get("dense_ms") is not None else e["dense_trt_ms"]


def stage_check(e):
    return e.get("check") or e.get("check_trt") or {}


def stage_wall_ms(e):
    return e.get("dense_trt_wall_ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl")
    parser.add_argument("--spread", action="store_true", help="show p10/p50/p90 spread")
    args = parser.parse_args()
    records = load(args.jsonl)
    print(f"records: {len(records)}")

    grouped = collections.defaultdict(list)
    for rec in records:
        grouped[(rec["res_idx"], rec["stage"])].append(rec)

    print("\n== Per resolution / stage ==")
    has_wall = any(stage_wall_ms(e) for e in records)
    print(
        f"{'res':>3} {'pillar':>7} {'grid':>5} {'stage':>5} {'n':>4} "
        f"{'sparse':>8} {'dense':>8} {'wall':>8} {'sparse/d':>9} "
        f"{'bbox':>6} {'bn':>6} {'eq%':>5} {'mean|d|':>9}"
    )
    rows = []
    for (res_idx, stage), entries in sorted(grouped.items()):
        sparse = np.median([e["sparse_ms"] for e in entries])
        dense = np.median([stage_dense_ms(e) for e in entries])
        frac = np.median([e["bbox_frac"] for e in entries])
        walls = [stage_wall_ms(e) for e in entries if stage_wall_ms(e)]
        wall = np.median(walls) if walls else float("nan")
        eq = np.mean([bool(stage_check(e).get("coords_equal")) for e in entries])
        mean_diff = np.median(
            [stage_check(e).get("mean_abs_diff", float("nan")) for e in entries]
        )
        print(
            f"{res_idx:>3} {entries[0]['pillar_m']:>7.3f} {entries[0]['grid']:>5} "
            f"{stage:>5} {len(entries):>4} {sparse:>8.2f} {dense:>8.2f} "
            f"{wall:>8.2f} {sparse / dense:>9.2f} "
            f"{frac:>6.2f} {'interp' if entries[0].get('synthetic') else 'real':>6} "
            f"{100 * eq:>5.0f} {mean_diff:>9.1e}"
        )
        rows.append((res_idx, stage, sparse, dense, wall, frac))

    if args.spread:
        print("\n== Spread (p10 / p50 / p90) ==")
        print(
            f"{'res':>3} {'stage':>5} "
            f"{'sparse10':>9} {'sparse50':>9} {'sparse90':>9} "
            f"{'dense10':>9} {'dense50':>9} {'dense90':>9}"
        )
        for (res_idx, stage), entries in sorted(grouped.items()):
            sp = np.percentile([e["sparse_ms"] for e in entries], [10, 50, 90])
            dn = np.percentile([stage_dense_ms(e) for e in entries], [10, 50, 90])
            print(
                f"{res_idx:>3} {stage:>5} "
                f"{sp[0]:>9.2f} {sp[1]:>9.2f} {sp[2]:>9.2f} "
                f"{dn[0]:>9.2f} {dn[1]:>9.2f} {dn[2]:>9.2f}"
            )

    print("\n== Whole-stage-chain sums per resolution ==")
    by_res = collections.defaultdict(dict)
    for (res_idx, stage), entries in grouped.items():
        by_res[res_idx][stage] = (
            np.median([e["sparse_ms"] for e in entries]),
            np.median([stage_dense_ms(e) for e in entries]),
        )
    print(
        f"{'res':>3} {'sparse':>8} {'all-dense':>10} {'sparse/dense':>13} "
        f"{'mix(123s,4d)':>13} {'save':>7} {'mix(12s,34d)':>13} {'save':>7}"
    )
    for res_idx in sorted(by_res):
        st = by_res[res_idx]
        if len(st) < max(STAGES):
            continue
        s = [st[k][0] for k in STAGES]
        d = [st[k][1] for k in STAGES]
        sparse = sum(s)
        all_dense = sum(d)
        mix4 = s[0] + s[1] + s[2] + d[3]
        mix34 = s[0] + s[1] + d[2] + d[3]
        print(
            f"{res_idx:>3} {sparse:>8.2f} {all_dense:>10.2f} {sparse / all_dense:>13.2f} "
            f"{mix4:>13.2f} {100 * (sparse - mix4) / sparse:>6.1f}% "
            f"{mix34:>13.2f} {100 * (sparse - mix34) / sparse:>6.1f}%"
        )

    print("\n== Wins (dense faster than sparse per stage) ==")
    wins = sum(1 for r in rows if r[3] < r[2])
    total = len(rows)
    print(f"{wins}/{total} resolution-stage combos")


if __name__ == "__main__":
    main()
