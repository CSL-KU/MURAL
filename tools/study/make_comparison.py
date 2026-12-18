#!/usr/bin/env python3
"""Collect completed sweep rows into results_comparison.csv and two plots."""
from __future__ import annotations

import collections
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

LABELS = {
    "pillarnet0100": "PillarNet-0.100",
    "pillarnet0128": "PillarNet-0.128",
    "pillarnet0200": "PillarNet-0.200",
    "pillarnetvalo": "PillarNetVALO",
    "pillarnetmulti": "PillarNetMulti",
    # MURAL m18 is intentionally excluded from the comparison table/plots.
}

GROUP1 = ["MURAL++", "MURAL", "PillarNetVALO", "PillarNetMulti"]
GROUP2 = [
    "MURAL++", "PillarNetMulti",
    "PillarNet-0.100", "PillarNet-0.128", "PillarNet-0.200",
]
COLORS = {
    "MURAL++": "#1f77b4",
    "MURAL": "#ff7f0e",
    "PillarNetVALO": "#2ca02c",
    "PillarNetMulti": "#9467bd",
    "PillarNet-0.100": "#d62728",
    "PillarNet-0.128": "#8c564b",
    "PillarNet-0.200": "#e377c2",
}
MARKERS = {
    "MURAL++": "o",
    "MURAL": "s",
    "PillarNetVALO": "^",
    "PillarNetMulti": "P",
    "PillarNet-0.100": "v",
    "PillarNet-0.128": "<",
    "PillarNet-0.200": ">",
}


def add(rows, method, deadline, r):
    rows.append({
        "method": method,
        "deadline_ms": int(deadline),
        "mAP": round(float(r["mAP"]), 6),
        "NDS": round(float(r["NDS"]), 6),
        "miss_pct": round(100.0 * float(r.get("miss_rate") or 0.0), 4),
        "misses": int(r.get("misses", 0)),
        "frames": int(r.get("frames", 0)),
        "late_p99_ms": round(float(r.get("late_ms_p99", 0.0)), 3),
    })


def _plot_group(by, methods, fname):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    xs = [75, 100, 125, 175, 225, 275]
    for ax, metric, ylabel in (
        (axes[0], "mAP", "mAP"),
        (axes[1], "NDS", "NDS"),
    ):
        # Draw MURAL++ last with higher zorder so it is never hidden.
        draw_order = [m for m in methods if m != "MURAL++"]
        if "MURAL++" in methods:
            draw_order.append("MURAL++")
        handles = {}
        for m in draw_order:
            pts = sorted(by[m], key=lambda t: t[0])
            x = [p[0] for p in pts]
            y = [p[1] if metric == "mAP" else p[2] for p in pts]
            if m == "MURAL++":
                line, = ax.plot(
                    x, y, marker=MARKERS[m], markersize=8,
                    linewidth=3.2, label=m, color=COLORS[m],
                    alpha=1.0, zorder=10,
                )
            else:
                line, = ax.plot(
                    x, y, marker=MARKERS[m], markersize=6,
                    linewidth=1.8, label=m, color=COLORS[m],
                    alpha=0.9, zorder=3,
                )
            handles[m] = line
        ax.set_xlabel("Deadline (ms)", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(f"{ylabel} vs deadline", fontsize=12)
        ax.set_xticks(xs)
        ax.set_xlim(65, 285)
        ax.grid(True, linestyle="--", alpha=0.4)
        ordered = [m for m in methods if m in handles]
        ax.legend(
            [handles[m] for m in ordered], ordered,
            fontsize=9, loc="best", framealpha=0.95,
        )
    fig.suptitle("Full nuScenes val (5823 frames)", fontsize=12)
    fig.tight_layout()
    fig.savefig(fname, dpi=180)
    plt.close(fig)


def main():
    rows = []
    p = "sweep_m6/rows.json"
    if os.path.exists(p):
        for _, r in json.load(open(p)).items():
            label = "MURAL++" if r["arm"] == "mural_plus" else "MURAL"
            add(rows, label, r["deadline_ms"], r)
    p = "sweep_methods/rows.json"
    if os.path.exists(p):
        for _, r in json.load(open(p)).items():
            if r["method"] == "mural_m18":
                continue
            add(rows, LABELS.get(r["method"], r["method"]),
                r["deadline_ms"], r)
    rows.sort(key=lambda x: (x["deadline_ms"], x["method"]))
    fields = ["method", "deadline_ms", "mAP", "NDS", "miss_pct",
              "misses", "frames", "late_p99_ms"]
    with open("results_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    by = collections.defaultdict(dict)
    for r in rows:
        by[r["method"]][r["deadline_ms"]] = r
    # Convert to list form expected by _plot_group.
    by = {
        m: [(d, v["mAP"], v["NDS"]) for d, v in sorted(vals.items())]
        for m, vals in by.items()
    }
    _plot_group(by, [m for m in GROUP1 if m in by], "results_plot1.png")
    _plot_group(by, [m for m in GROUP2 if m in by], "results_plot2.png")
    print(f"wrote results_comparison.csv ({len(rows)} rows) and results_plot1.png/results_plot2.png")


if __name__ == "__main__":
    main()
