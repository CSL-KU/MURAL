#!/usr/bin/env python3
"""Check the mixed backbone (sparse conv1-2 + dense conv3-4) against sparse.

Runs ``forward_up_to_dense`` twice per frame - once with the original sparse
conv3/conv4 and once with the dense TRT tail - and compares the resulting
``x_conv4_out`` full-grid tensors.

Run from ``MURAL/tools``:

    export CALIBRATION=1 NUSC_SPLIT=trainval
    DENSE_TRT_DIR=../trt_engines python3 study/check_mixed_equivalence.py
"""

from __future__ import annotations

import argparse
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
    p.add_argument("--index", default="", help="comma separated dataset indices")
    p.add_argument("--res-idx", type=int, default=0)
    p.add_argument("--mixed-stage", type=int, default=3)
    return p.parse_args()


def main():
    args = parse_args()
    cfg_from_yaml_file(args.cfg, cfg)
    logger = common_utils.create_logger()
    dataset, _, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=1,
        dist=False,
        workers=0,
        logger=logger,
        training=False,
    )
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
    model.load_params_from_file(args.ckpt, logger)
    model.cuda().eval()
    if model.interpolate_batch_norms and not model.batch_norm_iepolated:
        interpolate_batch_norms(model.res_aware_1d_batch_norms, model.max_grid_l)
        interpolate_batch_norms(model.res_aware_2d_batch_norms, model.max_grid_l)
        model.batch_norm_iepolated = True
        model.eval()

    backbone = model.backbone_3d
    model.vfe.set_params(args.res_idx)
    set_bn_resolution(model.res_aware_1d_batch_norms, args.res_idx)
    grid = int(model.vfe.grid_size[0].item())
    res_div = float(model.resolution_dividers[args.res_idx])

    # make sure the engines exist before timing anything
    backbone.dense_from_stage = args.mixed_stage
    backbone.prepare_dense_stages()

    n = len(dataset)
    idxs = (
        [int(v) for v in args.index.split(",")]
        if args.index
        else np.linspace(0, n - 1, args.frames).astype(int)
    )
    print(f"grid={grid} resdiv={res_div} frames={len(idxs)}")
    print(f"{'idx':>6} {'shape':>14} {'act_cells':>9} {'max|d|':>9} {'mean|d|':>9}")
    worst = 0.0
    for idx in idxs:
        data = dataset[int(idx)]
        batch = dataset.collate_batch([data])
        load_data_to_gpu(batch)
        points = common_utils.pc_range_filter(batch["points"], model.filter_pc_range)
        with torch.no_grad():
            coords, feats = model.vfe(points)

        batch_dict = {
            "pillar_features": feats,
            "pillar_coords": coords,
            "batch_size": 1,
            "resolution_divider": res_div,
            "resolution_idx": args.res_idx,
            "record_int_vcounts": False,
        }
        backbone.dense_from_stage = 0
        with torch.no_grad():
            ref = backbone.forward_up_to_dense(dict(batch_dict))["x_conv4_out"].clone()
        backbone.dense_from_stage = args.mixed_stage
        with torch.no_grad():
            out = backbone.forward_up_to_dense(dict(batch_dict))["x_conv4_out"]

        act = ref[0].abs().sum(0) > 0
        got = out[0].abs().sum(0) > 0
        inter = (act & got).sum().item()
        diff = (ref - out).abs()
        maxd = float(diff.max())
        meand = float(diff.mean())
        worst = max(worst, maxd)
        print(
            f"{int(idx):>6} {str(tuple(out.shape[2:])):>14} {int(act.sum()):>9} "
            f"{maxd:>9.3e} {meand:>9.3e}"
        )
        print(
            f"       nonzero ref={int(act.sum())} out={int(got.sum())} "
            f"overlap={int(inter)} | ref|.|mean={float(ref.abs().mean()):.4f} "
            f"diff@ref-active={float(diff[0][:, act].mean()):.3e}"
        )
        if True:
            bad = (diff[0].amax(0) > 5e-2).nonzero()
            if bad.shape[0]:
                ys, xs = bad[:, 0], bad[:, 1]
                h, w = ref.shape[2], ref.shape[3]
                border = min(
                    int(ys.min()), int(xs.min()),
                    h - 1 - int(ys.max()), w - 1 - int(xs.max()),
                )
                print(
                    f"       bad cells={bad.shape[0]} at y[{int(ys.min())},{int(ys.max())}] "
                    f"x[{int(xs.min())},{int(xs.max())}] border_dist={border}"
                )
                for k in range(min(3, bad.shape[0])):
                    y, x = int(ys[k]), int(xs[k])
                    print(
                        f"         ({y},{x}) ref_max={float(ref[0, :, y, x].abs().max()):.3f} "
                        f"out_max={float(out[0, :, y, x].abs().max()):.3f} "
                        f"both_nonzero={bool(ref[0, :, y, x].abs().max() > 0 and out[0, :, y, x].abs().max() > 0)}"
                    )
            else:
                print("       no cell above 5e-2")
    print(f"worst max|d| over frames: {worst:.3e}")


if __name__ == "__main__":
    main()
