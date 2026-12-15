#!/usr/bin/env python3
"""Minimal engine smoke test with unbuffered progress prints."""

from __future__ import annotations

import os
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent.parent
os.chdir(TOOLS_DIR)
sys.path.insert(0, str(TOOLS_DIR))

import _init_path  # noqa: E402,F401

import torch  # noqa: E402

from pcdet.config import cfg, cfg_from_yaml_file  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.models import build_network  # noqa: E402
from pcdet.models.detectors.mural_utils import (  # noqa: E402
    interpolate_batch_norms,
    set_bn_resolution,
)
from pcdet.utils import common_utils  # noqa: E402


def main():
    cfg_from_yaml_file(
        "./cfgs/nuscenes_models/mural_pillarnet_0100_0128_0200.yaml", cfg
    )
    logger = common_utils.create_logger()
    dataset, _, _ = build_dataloader(
        cfg.DATA_CONFIG, cfg.CLASS_NAMES, 1, False, None, 0, None, logger, False
    )
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
    model.load_params_from_file(
        "../models/mural_pillarnet_0100_0128_0200_e20.pth", logger
    )
    model.cuda().eval()
    if model.interpolate_batch_norms and not model.batch_norm_iepolated:
        interpolate_batch_norms(model.res_aware_1d_batch_norms, model.max_grid_l)
        interpolate_batch_norms(model.res_aware_2d_batch_norms, model.max_grid_l)
        model.batch_norm_iepolated = True
        model.eval()

    model.res_idx = 0
    set_bn_resolution(model.res_aware_1d_batch_norms, 0)
    set_bn_resolution(model.res_aware_2d_batch_norms, 0)
    model.dense_head.adjust_voxel_size_wrt_resolution(0)
    print("building tail engine ...", flush=True)
    model.optimize(torch.zeros(1, 256, 128, 128, device="cuda"))
    print(model.tail_trt.describe(), flush=True)

    for w in (8, 32, 128):
        x = torch.zeros(1, 256, 128, w, device="cuda")
        print(f"engine W={w} ...", flush=True)
        with torch.no_grad():
            y = model.tail_trt(x, 0)
        torch.cuda.synchronize()
        print("  engine ok", {k: tuple(v.shape) for k, v in
                              list(y.items())[:2]}, flush=True)
        print(f"scripted W={w} ...", flush=True)
        set_bn_resolution(model.res_aware_2d_batch_norms, 0)
        with torch.no_grad():
            z = model.opt_dense_convs(x)
        torch.cuda.synchronize()
        print("  scripted ok", len(z), flush=True)


if __name__ == "__main__":
    main()
