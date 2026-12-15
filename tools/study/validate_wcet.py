#!/usr/bin/env python3
"""Validate the mural_plus WCET table against measured end-to-end times.

Each evaluation run dumps `exec_times['End-to-end']`, which is measured from
`batch_dict['start_time_sec']` - the same instant the deadline comparison uses.
For every run we take the dominant (resolution, suffix) the scheduler picked and
compare the table's WCET against the measured p99 / max.

Usage:
    python3 study/validate_wcet.py --calib study/mural_plus_calib.json
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
from pathlib import Path

import numpy as np


def dominant_config(d):
    if "mural_plus" in d:
        c = collections.Counter(
            (x["res_idx"], tuple(x["suffix"])) for x in d["mural_plus"]
        )
        (res, suffix), n = c.most_common(1)[0]
        return res, suffix, n / len(d["mural_plus"])
    sel = d.get("resolution_selections", [])
    if isinstance(sel, list) and sel:
        res = int(np.argmax(sel))
        return res, (), float(sel[res]) / max(1, sum(sel))
    if isinstance(sel, dict) and sel:
        k = max(sel, key=lambda kk: sel[kk])
        return int(str(k).replace("res", "")), (), float(sel[k]) / max(1, sum(sel.values()))
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--calib", default="study/mural_plus_calib.json")
    p.add_argument("--dicts", default="eval_dict_*.json")
    p.add_argument("--min-frames", type=int, default=1000)
    args = p.parse_args()

    with open(args.calib) as f:
        calib = json.load(f)
    wcet = {}
    for k, v in calib["wcet_ms"].items():
        r, s = k.split("|")
        wcet[(int(r), tuple(int(x) for x in s.split(",") if x))] = float(v)

    print(f"{'dict':>34} {'config':>14} {'pred':>7} {'p50':>7} {'p99':>7} "
          f"{'max':>7} {'p99/pred':>8} {'share':>6}")
    for path in sorted(glob.glob(args.dicts), key=os.path.getmtime):
        with open(path) as f:
            d = json.load(f)
        et = d.get("exec_times", {}).get("End-to-end", [])
        if len(et) < args.min_frames:
            continue
        cfg = dominant_config(d)
        if cfg is None:
            continue
        res, suffix, share = cfg
        pred = wcet.get((res, suffix))
        v = np.asarray(et)
        if pred is None:
            continue
        print(
            f"{os.path.basename(path):>34} {str((res, suffix)):>14} "
            f"{pred:>7.1f} {np.percentile(v, 50):>7.1f} "
            f"{np.percentile(v, 99):>7.1f} {v.max():>7.1f} "
            f"{np.percentile(v, 99) / pred:>8.2f} {100 * share:>5.0f}%"
        )


if __name__ == "__main__":
    main()
