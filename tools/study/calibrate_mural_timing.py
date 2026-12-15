#!/usr/bin/env python3
"""Collect MURAL's own per-resolution timing calibration (calib_files/*.json).

This is exactly what `test.py` does at startup, without the evaluation loop.
Run on the train split; the JSONs are later loaded in test mode by
`MURALCalibrator.read_calib_data`.

Run from MURAL/tools:
    export CALIBRATION=1 NUSC_SPLIT=trainval PMODE=<pmode>
    python3 study/calibrate_mural_timing.py
"""

from __future__ import annotations

import os
import sys

import torch
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent.parent
os.chdir(TOOLS_DIR)
sys.path.insert(0, str(TOOLS_DIR))

import _init_path  # noqa: E402,F401

from pcdet.config import cfg, cfg_from_yaml_file  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.models import build_network  # noqa: E402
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
    model.cuda()
    model.eval()
    # Build/load the single tail engine and interpolate the BN layers before the
    # first timed sample, so engine construction does not land inside it.
    from pcdet.models.detectors.mural_utils import (
        interpolate_batch_norms,
        set_bn_resolution,
    )

    if model.interpolate_batch_norms and not model.batch_norm_iepolated:
        interpolate_batch_norms(model.res_aware_1d_batch_norms, model.max_grid_l)
        interpolate_batch_norms(model.res_aware_2d_batch_norms, model.max_grid_l)
        model.batch_norm_iepolated = True
        model.eval()
    model.res_idx = 0
    set_bn_resolution(model.res_aware_1d_batch_norms, 0)
    set_bn_resolution(model.res_aware_2d_batch_norms, 0)
    model.dense_head.adjust_voxel_size_wrt_resolution(0)
    gmax = int(model.backbone_3d.sparse_shape[0])
    model.optimize(torch.zeros(1, 256, gmax // 8, gmax // 8, device="cuda"))

    print(f"calibrating {cfg.MODEL.NAME} for PMODE={os.getenv('PMODE')}")
    model.calibrate()
    print("calibration files written to tools/calib_files/")


if __name__ == "__main__":
    main()
