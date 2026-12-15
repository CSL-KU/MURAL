#!/usr/bin/env python3
"""Check that the scheduler-fixed crop reproduces the sparse x_conv4 output.

For several frames/resolutions: run the sparse backbone, then the dense suffix
with ``batch_dict['dense_crop']`` computed from the pre-VFE points (the exact
box the scheduler predicts), and compare the full-grid tensors.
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
from pcdet.models.detectors.mural_plus import build_box, points_extent  # noqa: E402
from pcdet.models.detectors.mural_utils import (  # noqa: E402
    get_xminmax_from_pc0,
    interpolate_batch_norms,
    set_bn_resolution,
)
from pcdet.utils import common_utils  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", default="./cfgs/nuscenes_models/mural_pillarnet_0100_0128_0200.yaml")
    p.add_argument("--ckpt", default="../models/mural_pillarnet_0100_0128_0200_e20.pth")
    p.add_argument("--frames", default="0,1000,3000")
    p.add_argument("--firsts", default="3,4")
    args = p.parse_args()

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
    gmax = int(bb.sparse_shape[0])
    firsts = [int(v) for v in args.firsts.split(",")]

    for idx in [int(v) for v in args.frames.split(",")]:
        batch = dataset.collate_batch([dataset[idx]])
        load_data_to_gpu(batch)
        points = common_utils.pc_range_filter(batch["points"], model.filter_pc_range)
        with torch.no_grad():
            pc0, _ = model.mpc_script(points[:, 1:3], 0)
        xm = get_xminmax_from_pc0(pc0.cpu().numpy())
        xy = points[:, 1:3].detach().cpu().numpy()

        for res in (0, 2, 4, 5):
            div = float(model.resolution_dividers[res])
            grid = int(gmax / div)
            model.vfe.set_params(res)
            set_bn_resolution(model.res_aware_1d_batch_norms, res)
            set_bn_resolution(model.res_aware_2d_batch_norms, res)
            with torch.no_grad():
                coords, feats = model.vfe(points)
            bd = {
                "pillar_features": feats, "pillar_coords": coords,
                "batch_size": 1, "resolution_divider": div,
                "resolution_idx": res, "record_int_vcounts": False,
            }
            bb.dense_from_stage = 0
            with torch.no_grad():
                ref = bb.forward_up_to_dense(dict(bd))["x_conv4_out"].clone()

            box = build_box(points_extent(xy), model.all_pc_ranges[res], grid,
                            int(xm[res, 0]), int(xm[res, 1]))
            for first in firsts:
                y0, x0, h, w = box.crop(first)
                bd2 = dict(bd)
                bd2["dense_crop"] = (y0, x0, h, w)
                bb.dense_from_stage = first
                with torch.no_grad():
                    out = bb.forward_up_to_dense(bd2)["x_conv4_out"]
                d = float((ref - out).abs().max())
                act = float(ref.abs().sum())
                print(f"idx={idx} res={res} first={first} crop={h}x{w}@{y0},{x0} "
                      f"max|d|={d:.2e} |ref|={act:.0f}")
            bb.dense_from_stage = 0


if __name__ == "__main__":
    main()
