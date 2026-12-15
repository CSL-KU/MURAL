#!/usr/bin/env python3
"""Time the real backbone path: sparse conv1-4 vs mixed (dense conv3/conv4).

Unlike ``bench_dense_vs_sparse.py`` (engine-only, per stage), this measures
``PillarRes18BackBone8x.forward_up_to_dense`` end to end, so it includes the
densify at the merge point and the paste into the full-grid ``x_conv4`` -- i.e.
what the detector actually pays.

Run from ``MURAL/tools``:

    export CALIBRATION=1 NUSC_SPLIT=trainval
    DENSE_TRT_DIR=../trt_engines python3 study/bench_mixed_pipeline.py --frames 8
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
from pcdet.models import build_network, load_data_to_gpu  # noqa: E402
from pcdet.models.detectors.mural_utils import (  # noqa: E402
    interpolate_batch_norms,
    set_bn_resolution,
)
from pcdet.utils import common_utils  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", default="./cfgs/nuscenes_models/mural_pillarnet_0100_0128_0200.yaml")
    p.add_argument("--ckpt", default="../models/mural_pillarnet_0100_0128_0200_e20.pth")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--res", default="0,3,4,5")
    return p.parse_args()


def timed(fn, iters, ev):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(iters):
        ev[0].record()
        fn()
        ev[1].record()
        torch.cuda.synchronize()
        out.append(ev[0].elapsed_time(ev[1]))
    return out


def main():
    args = parse_args()
    cfg_from_yaml_file(args.cfg, cfg)
    logger = common_utils.create_logger()
    dataset, _, _ = build_dataloader(
        cfg.DATA_CONFIG, cfg.CLASS_NAMES, 1, False, None, 0, None, logger, False
    )
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
    model.load_params_from_file(args.ckpt, logger)
    model.cuda().eval()
    if model.interpolate_batch_norms and not model.batch_norm_iepolated:
        interpolate_batch_norms(model.res_aware_1d_batch_norms, model.max_grid_l)
        interpolate_batch_norms(model.res_aware_2d_batch_norms, model.max_grid_l)
        model.batch_norm_iepolated = True
        model.eval()
    bb = model.backbone_3d
    bb.prepare_dense_stages()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    n = len(dataset)
    idxs = np.linspace(0, n - 1, args.frames).astype(int)
    # warm clocks
    x = torch.randn(1, 128, 256, 256, device="cuda")
    w = torch.randn(128, 128, 3, 3, device="cuda")
    for _ in range(300):
        torch.nn.functional.conv2d(x, w, padding=1)
    torch.cuda.synchronize()

    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    print(f"{'res':>3} {'grid':>5} {'pillars':>8} {'sparse':>8} {'mix4':>8} "
          f"{'save':>6} {'mix34':>8} {'save':>6}")

    for res_idx in [int(v) for v in args.res.split(",")]:
        model.vfe.set_params(res_idx)
        set_bn_resolution(model.res_aware_1d_batch_norms, res_idx)
        grid = int(model.vfe.grid_size[0].item())
        res_div = float(model.resolution_dividers[res_idx])
        sp, m4, m34, npil = [], [], [], []
        for idx in idxs:
            data = dataset[int(idx)]
            batch = dataset.collate_batch([data])
            load_data_to_gpu(batch)
            points = common_utils.pc_range_filter(batch["points"], model.filter_pc_range)
            with torch.no_grad():
                coords, feats = model.vfe(points)
            npil.append(int(coords.shape[0]))
            bd = {
                "pillar_features": feats,
                "pillar_coords": coords,
                "batch_size": 1,
                "resolution_divider": res_div,
                "resolution_idx": res_idx,
                "record_int_vcounts": False,
            }

            def run():
                bb.forward_up_to_dense(dict(bd))

            with torch.no_grad():
                bb.dense_from_stage = 0
                sp += timed(run, args.iters, ev)
                bb.dense_from_stage = 4
                m4 += timed(run, args.iters, ev)
                bb.dense_from_stage = 3
                m34 += timed(run, args.iters, ev)
                bb.dense_from_stage = 0
        spm, m4m, m34m = np.median(sp), np.median(m4), np.median(m34)
        print(
            f"{res_idx:>3} {grid:>5} {int(np.median(npil)):>8} {spm:>8.2f} {m4m:>8.2f} "
            f"{100 * (spm - m4m) / spm:>5.1f}% {m34m:>8.2f} "
            f"{100 * (spm - m34m) / spm:>5.1f}%"
        )


if __name__ == "__main__":
    main()
