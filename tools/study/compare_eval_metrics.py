#!/usr/bin/env python3
"""Compare two nuScenes evaluation outputs (mAP / NDS / per-class AP).

Accepts both the flat ``metrics_summary.json`` written by this repo and the
devkit's ``{"results": {...}}`` wrapper.

Usage:
    python3 study/compare_eval_metrics.py A/metrics_summary.json B/metrics_summary.json
"""

from __future__ import annotations

import argparse
import json


def load(path):
    with open(path) as f:
        d = json.load(f)
    return d.get("results", d)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--labels", default="sparse,mixed")
    args = p.parse_args()
    a, b = load(args.a), load(args.b)
    la, lb = args.labels.split(",")

    keys = ["mean_ap", "nd_score"]
    for k in sorted(a):
        if k.endswith("_ap") and k != "mean_ap":
            keys.append(k)
    print(f"{'metric':>24} {la:>12} {lb:>12} {'B-A':>12}")
    for k in keys:
        if k not in a or k not in b:
            continue
        print(f"{k:>24} {a[k]:>12.6f} {b[k]:>12.6f} {b[k] - a[k]:>12.2e}")

    ea, eb = a.get("tp_errors", {}), b.get("tp_errors", {})
    if ea:
        print("\ntp errors (m):")
        for k in ea:
            print(
                f"{k:>24} {ea[k]:>12.4f} {eb.get(k, float('nan')):>12.4f} "
                f"{eb.get(k, float('nan')) - ea[k]:>12.2e}"
            )

    if "label_aps" in a and "label_aps" in b:
        print("\nper-class AP:")
        for cls in sorted(a["label_aps"]):
            va = a["label_aps"][cls]
            vb = b["label_aps"].get(cls, {})
            for th in sorted(va):
                if th in vb:
                    print(
                        f"{cls:>22} @{th}m {va[th]:>10.6f} {vb[th]:>10.6f} "
                        f"{vb[th] - va[th]:>12.2e}"
                    )


if __name__ == "__main__":
    main()
