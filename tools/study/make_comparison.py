#!/usr/bin/env python3
"""Collect completed sweep rows into results_comparison.csv and deadline plots."""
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
    "pillarnet0100": "PillarNet 0.100",
    "pillarnet0128": "PillarNet 0.128",
    "pillarnet0200": "PillarNet 0.200",
    "pillarnetvalo": "PillarNetVALO",
    "mural_m18": "MURAL (m18, WS+DCO)",
    "pillarnetmulti": "PillarNetMultiBaseline",
}
ORDER = [
    "mural_plus (m6)", "MURAL (m6)", "PillarNetVALO", "MURAL (m18, WS+DCO)",
    "PillarNet 0.100", "PillarNet 0.128", "PillarNet 0.200",
    "PillarNetMultiBaseline",
]
COLORS = {
    "mural_plus (m6)": "#1f77b4", "MURAL (m6)": "#ff7f0e",
    "PillarNetVALO": "#2ca02c", "MURAL (m18, WS+DCO)": "#d62728",
    "PillarNet 0.100": "#9467bd", "PillarNet 0.128": "#8c564b",
    "PillarNet 0.200": "#e377c2", "PillarNetMultiBaseline": "#17becf",
}
MARKERS = {
    "mural_plus (m6)": "o", "MURAL (m6)": "s", "PillarNetVALO": "^",
    "MURAL (m18, WS+DCO)": "D", "PillarNet 0.100": "v", "PillarNet 0.128": "<",
    "PillarNet 0.200": ">", "PillarNetMultiBaseline": "P",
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


def main():
    rows = []
    p = "sweep_m6/rows.json"
    if os.path.exists(p):
        for _, r in json.load(open(p)).items():
            label = "MURAL (m6)" if r["arm"] == "mural" else "mural_plus (m6)"
            add(rows, label, r["deadline_ms"], r)
    p = "sweep_methods/rows.json"
    if os.path.exists(p):
        for _, r in json.load(open(p)).items():
            add(rows, LABELS.get(r["method"], r["method"]),
                r["deadline_ms"], r)
    rows.sort(key=lambda x: (x["deadline_ms"], x["method"]))
    fields = ["method", "deadline_ms", "mAP", "NDS", "miss_pct",
              "misses", "frames", "late_p99_ms"]
    with open("results_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    by = collections.defaultdict(list)
    for r in rows:
        by[r["method"]].append((r["deadline_ms"], r["mAP"], r["NDS"]))
    methods = [m for m in ORDER if m in by] + sorted(set(by) - set(ORDER))
    xs = [75, 100, 125, 175, 225, 275]

    def make(metric, ylabel, fname):
        fig, ax = plt.subplots(figsize=(9.5, 5.5))
        for m in methods:
            pts = sorted(by[m], key=lambda t: t[0])
            ax.plot([p[0] for p in pts],
                    [p[1] if metric == "mAP" else p[2] for p in pts],
                    marker=MARKERS.get(m, "o"), markersize=6, linewidth=1.8,
                    label=m, color=COLORS.get(m), alpha=0.95)
        ax.set_xlabel("Deadline (ms)", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(f"{ylabel} vs deadline (full nuScenes val, 5823 frames)",
                     fontsize=12)
        ax.set_xticks(xs)
        ax.set_xlim(65, 285)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=9, loc="best", framealpha=0.9)
        fig.tight_layout()
        fig.savefig(fname, dpi=180)
        plt.close(fig)

    make("mAP", "mAP", "results_map_vs_deadline.png")
    make("NDS", "NDS", "results_nds_vs_deadline.png")
    print(f"wrote results_comparison.csv ({len(rows)} rows) and plots")


if __name__ == "__main__":
    main()
