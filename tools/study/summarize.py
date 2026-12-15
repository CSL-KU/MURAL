#!/usr/bin/env python3
"""Render the sparse-layer study tables from a results JSONL file.

Usage:
    python3 study/summarize.py study/results_n/sparse_layer_study.jsonl

Works without torch; only reads the JSONL written by ``bench_sparse_layers.py``.
"""

from __future__ import annotations

import argparse
import collections
import json

import numpy as np

STAGES = ("stage1", "stage2", "stage3", "stage4")
N_BINS = (0, 300, 600, 1200, 2400, 4800, 9600, 20000, 40000, 10**9)


def n_bin(n: int) -> int:
    for i, (lo, hi) in enumerate(zip(N_BINS[:-1], N_BINS[1:])):
        if lo <= n < hi:
            return i
    return len(N_BINS) - 2


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def table_by_n(records, threads):
    grouped = collections.defaultdict(list)
    for rec in records:
        idx = n_bin(rec["n_outer"])
        grouped[("gpu", idx)].append(rec)
        for t in threads:
            grouped[(f"cpu{t}", idx)].append(rec)

    print("\n== Median per-stage ms by outer pillar count ==")
    print(
        f"{'case':>6} {'N_outer':>12} {'n':>5} "
        + " ".join(f"{s:>8}" for s in STAGES + ("total",))
        + f" {'delta(ms)':>10} {'ratio':>6} {'cores':>6}"
    )
    for (case, idx), entries in sorted(
        grouped.items(), key=lambda kv: (kv[0][1], kv[0][0] != "gpu")
    ):
        cpu_thread = case[3:]
        if case == "gpu":
            med = [np.median([e["gpu"]["stage_ms"][s] for e in entries]) for s in STAGES]
            total = np.median([e["gpu"]["total_ms"] for e in entries])
            delta, ratio = 0.0, 1.0
        else:
            med = [
                np.median([e["cpu"][cpu_thread]["stage_ms"][s] for e in entries])
                for s in STAGES
            ]
            total = np.median([e["cpu"][cpu_thread]["total_ms"] for e in entries])
            delta = np.median(
                [
                    e["cpu"][cpu_thread]["total_ms"] - e["gpu"]["total_ms"]
                    for e in entries
                ]
            )
            ratio = np.median(
                [
                    e["cpu"][cpu_thread]["total_ms"] / e["gpu"]["total_ms"]
                    for e in entries
                ]
            )
        label = (
            f"{N_BINS[idx]}-{N_BINS[idx + 1]}"
            if N_BINS[idx + 1] < 10**9
            else f">={N_BINS[idx]}"
        )
        n_outer = np.median([e["n_outer"] for e in entries])
        if case == "gpu":
            cores = float("nan")
        else:
            cores = np.median([e["cpu"][cpu_thread].get("cores_used", np.nan) for e in entries])
        print(
            f"{case:>6} {label:>12} {len(entries):>5} "
            + " ".join(f"{v:>8.2f}" for v in med)
            + f" {total:>8.2f} {delta:>10.2f} {ratio:>6.2f} {cores:>6.2f}"
        )


def table_by_target(records, threads):
    by_target = collections.defaultdict(list)
    for rec in records:
        by_target[rec.get("target")].append(rec)

    print("\n== Per target ==")
    header = f"{'target':>8} {'N_outer':>9} {'n':>5} {'GPU':>8}"
    for t in threads:
        header += f" {'CPU'+t:>9} {'delta'+t:>9}"
    print(header)
    for target in sorted(by_target, key=lambda x: (x is None, x if x is not None else 0)):
        entries = by_target[target]
        n_outer = np.median([e["n_outer"] for e in entries])
        gpu = np.median([e["gpu"]["total_ms"] for e in entries])
        row = f"{str(target):>8} {n_outer:>9.0f} {len(entries):>5} {gpu:>8.2f}"
        for t in threads:
            cpu = np.median([e["cpu"][t]["total_ms"] for e in entries])
            delta = np.median(
                [e["cpu"][t]["total_ms"] - e["gpu"]["total_ms"] for e in entries]
            )
            row += f" {cpu:>9.2f} {delta:>9.2f}"
        print(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl")
    parser.add_argument("--threads", default="auto")
    args = parser.parse_args()

    records = load(args.jsonl)
    if args.threads == "auto":
        threads = sorted({t for rec in records for t in rec["cpu"]}, key=int)
    else:
        threads = [t for t in args.threads.split(",") if t.strip()]
    print(f"records: {len(records)}")
    table_by_n(records, threads)
    if any(rec.get("target") is not None for rec in records):
        table_by_target(records, threads)

    checks = [rec["check"] for rec in records if "check" in rec]
    if checks:
        print("\n== CPU/GPU correctness (undropped) ==")
        for stage in STAGES:
            ok = all(c[stage]["coords_equal"] for c in checks)
            max_abs = max(c[stage].get("max_abs_diff", float("nan")) for c in checks)
            mean_abs = max(c[stage].get("mean_abs_diff", float("nan")) for c in checks)
            print(f"  {stage}: coords_equal={ok} max_abs={max_abs:.3e} mean_abs={mean_abs:.3e}")


if __name__ == "__main__":
    main()
