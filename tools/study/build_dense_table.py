#!/usr/bin/env python3
"""Measure the dense-stage engines over a grid of crop sizes (h, w).

One engine per stage serves every resolution and every bbox crop, so its cost is
a function of (h, w) only. This mirrors `dense_ops_times_ms[num_slices]` for the
dense 2D backbone: a lookup table, measured on-device, interpolated at runtime.

Run from MURAL/tools:
    DENSE_TRT_DIR=../trt_engines python3 study/build_dense_table.py
"""

from __future__ import annotations

import argparse
import json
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
from pcdet.models.backbones_3d.dense_trt import (  # noqa: E402
    collect_bn_params,
    make_dense_trt_stages,
)
from pcdet.utils import common_utils  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", default="./cfgs/nuscenes_models/mural_pillarnet_0100_0128_0200.yaml")
    p.add_argument("--ckpt", default="../models/mural_pillarnet_0100_0128_0200_e20.pth")
    p.add_argument("--out", default="./study/mural_plus_dense_table.json")
    p.add_argument("--calib", default="./study/mural_plus_calib.json",
                   help="action space decides which stages need a table")
    p.add_argument("--reps", type=int, default=3)
    return p.parse_args()


def main():
    args = parse_args()
    cfg_from_yaml_file(args.cfg, cfg)
    logger = common_utils.create_logger()
    dataset, _, _ = build_dataloader(
        cfg.DATA_CONFIG, cfg.CLASS_NAMES, 1, False, None, 0, None, logger, False
    )
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
    model.load_params_from_file(args.ckpt, logger)
    model.cuda(); model.eval()
    bb = model.backbone_3d
    gmax = int(bb.sparse_shape[0])
    # Only stages that appear in some resolution's action space can ever be
    # densified; the rest are always executed sparse and need no table.
    calib = json.load(open(args.calib))
    needed = sorted({s for suffixes in calib["action_space"].values()
                     for suf in suffixes for s in suf})
    print("stages needing a table:", needed)
    stages = make_dense_trt_stages(
        bb, bb.dense_trt_dir, {s - 1: gmax >> max(0, s - 2) for s in needed}
    )
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    # Raise/stabilise clocks first: the engine timings are sensitive to them.
    xw = torch.randn(1, 128, 256, 256, device="cuda")
    ww = torch.randn(128, 128, 3, 3, device="cuda")
    for _ in range(400):
        torch.nn.functional.conv2d(xw, ww, padding=1)
    torch.cuda.synchronize()

    base_sizes = [16, 24, 32, 40, 48, 64, 80, 96, 112, 128,
                  160, 192, 224, 256, 320, 384, 448, 512]
    out = {"sizes": {}, "stage_ms": {}, "eligible": calib["action_space"],
           "meta": {"reps": args.reps, "pmode": os.environ.get("PMODE", "unknown")}}

    for stage in needed:
        si = stage - 1
        max_hw = gmax >> max(0, si - 1)
        sizes = [v for v in base_sizes if v <= max_hw]
        params = collect_bn_params(bb, si, 0)
        table = []
        for h in sizes:
            row = []
            for w in sizes:
                x = torch.zeros(1, stages[si].cin, h, w, device="cuda")
                m = torch.zeros(1, 1, h, w, device="cuda")
                with torch.no_grad():
                    for _ in range(4):
                        stages[si](x, m, params)
                    ts = []
                    for _ in range(args.reps):
                        ev[0].record()
                        stages[si](x, m, params)
                        ev[1].record()
                        torch.cuda.synchronize()
                        ts.append(ev[0].elapsed_time(ev[1]))
                ts = sorted(ts)[max(0, len(ts) // 2 - 1):]
                row.append(float(np.median(ts)))
            table.append(row)
        out["sizes"][str(si + 1)] = sizes
        out["stage_ms"][str(si + 1)] = table
        print(f"stage{si + 1}: {len(sizes)}x{len(sizes)} table, "
              f"h/w {sizes[0]}..{sizes[-1]}, "
              f"t 16x16={table[0][0]:.1f} ms, "
              f"{sizes[-1]}x{sizes[-1]}={table[-1][-1]:.1f} ms")

    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
