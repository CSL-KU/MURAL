#!/usr/bin/env python3
"""Validate mural_plus' per-sample latency prediction before running sweeps.

Runs the real detector with the dynamic scheduler over a range of deadlines,
then compares the predicted latency of the chosen (resolution, suffix) against
the measured end-to-end time (`last_elapsed_time_musec`, the quantity the
deadline check uses).

Acceptance: small bias, and |error| p95 well below the deadline; also reports the
fraction of frames whose measured time exceeds the prediction (those are the
candidates for deadline misses).

Run from MURAL/tools:
    export CALIBRATION=0 NUSC_SPLIT=trainval PMODE=pmode_0002
    python3 study/validate_ds.py --frames 60
"""

from __future__ import annotations

import argparse
import collections
import os
import sys
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent.parent
os.chdir(TOOLS_DIR)
sys.path.insert(0, str(TOOLS_DIR))

import _init_path  # noqa: E402,F401

import torch  # noqa: E402

from pcdet.config import cfg, cfg_from_yaml_file  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.models import build_network  # noqa: E402
from pcdet.models.detectors.mural_plus import MuralPlusCalib, MuralPlusDS  # noqa: E402
from pcdet.utils import common_utils  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", default="./cfgs/nuscenes_models/mural_pillarnet_0100_0128_0200.yaml")
    p.add_argument("--ckpt", default="../models/mural_pillarnet_0100_0128_0200_e20.pth")
    pmode = os.environ.get("PMODE", "pmode_0002")
    p.add_argument("--calib", default=f"./calib_files/mural_plus_mural_p0100_0128_0200_m6_{pmode}.json")
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--deadlines", default="260,220,180,140,100,80")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--arm", choices=["mural", "plus"], default="plus")
    return p.parse_args()


def main_impl(args):
    cfg_from_yaml_file(args.cfg, cfg)
    logger = common_utils.create_logger()
    dataset, _, _ = build_dataloader(
        cfg.DATA_CONFIG, cfg.CLASS_NAMES, 1, False, None, 0, None, logger, False
    )
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
    model.load_params_from_file(args.ckpt, logger)
    model.cuda(); model.eval()
    model.calibrate()
    # Both arms load the same file: MURAL uses the all-sparse config only.
    model.mural_plus = MuralPlusCalib.load(args.calib)
    model.mural_plus_ds = MuralPlusDS.load(args.calib)
    model.use_plus = args.arm == "plus"
    if not model.mural_plus_ds.has_tables():
        raise SystemExit("calibration has no shape tables")

    n = len(dataset)
    idxs = np.linspace(args.start, n - 1, args.frames).astype(int)
    by = collections.defaultdict(list)
    sched = []
    misses = 0
    total = 0
    miss_by_dl = collections.Counter()
    for dl in [float(v) for v in args.deadlines.split(",")]:
        model._default_deadline_sec = dl / 1000.0
        for i in idxs:
            with torch.no_grad():
                model([int(i)])
            pred = model._mp_last_pred_ms
            if pred is None:
                continue
            # The prediction covers the time from the scheduling point onward,
            # so compare it with (end-to-end - time spent until scheduling).
            sched_end = model._mp_sched_end_ms
            act = model.last_elapsed_time_musec / 1000.0 - sched_end
            cfg_key = (model.res_idx, tuple(model._mp_suffix))
            by[cfg_key].append((pred, act))
            sched.append(model._mp_sched_ms)
            # Absolute over-deadline: the protocol compares the deadline with
            # the full per-frame time (preprocess + execution), not with the
            # execution-only prediction scope.
            full_ms = model.last_elapsed_time_musec / 1000.0
            misses += int(full_ms > dl)
            miss_by_dl[dl] += int(full_ms > dl)
            total += 1

    print(f"\nframes={total} over-deadline={misses} ({100 * misses / max(1,total):.2f}%)")
    counts = collections.Counter()
    for k, vals in by.items():
        counts[f"r{k[0]}:{'+'.join(map(str, k[1])) or 'sparse'}"] += len(vals)
    print("chosen configs:", dict(sorted(counts.items())))
    per_dl = total / max(1, len(miss_by_dl))
    print("over-deadline by deadline:",
          {f"{k:.0f}": f"{v}/{per_dl:.0f}" for k, v in sorted(miss_by_dl.items())})
    if sched:
        print(f"scheduler overhead: p50={np.median(sched):.2f} ms "
              f"p95={np.percentile(sched, 95):.2f} ms")
    print(f"tile drops: {getattr(model, '_mp_drop_total', 0)} bins over "
          f"{getattr(model, '_mp_drop_events', 0)} frames")
    print(f"{'config':>16} {'n':>4} {'pred':>7} {'act50':>7} {'act95':>7} "
          f"{'err50':>7} {'err95':>7} {'act>pred':>9}")
    for key, vals in sorted(by.items()):
        pr = np.array([v[0] for v in vals])
        ac = np.array([v[1] for v in vals])
        err = ac - pr
        print(f"{str(key):>16} {len(vals):>4} {np.median(pr):>7.1f} "
              f"{np.median(ac):>7.1f} {np.percentile(ac, 95):>7.1f} "
              f"{np.median(err):>7.1f} {np.percentile(err, 95):>7.1f} "
              f"{100 * np.mean(ac > pr):>8.0f}%")


if __name__ == "__main__":
    main_impl(main())
