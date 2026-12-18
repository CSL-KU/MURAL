#!/usr/bin/env python3
"""Run a detector's built-in timing calibration for one config/checkpoint.

Used for the added comparison methods:
  PillarNet 0.100/0.128/0.200 (PillarNetOpt, MURALCalibrator, DCO on)
  PillarNetVALO (AnytimeTemplateV2/AnytimeCalibrator, METHOD 5)
  MURAL METHOD 18 (WS + DCO, MURALCalibrator, WCET scheduling)

Run from MURAL/tools with CALIBRATION=1 NUSC_SPLIT=trainval PMODE=pmode_0002.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

TOOLS_DIR = Path(__file__).resolve().parent.parent
os.chdir(TOOLS_DIR)
sys.path.insert(0, str(TOOLS_DIR))

import _init_path  # noqa: E402,F401
from pcdet.config import cfg, cfg_from_yaml_file  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.models import build_network  # noqa: E402
from pcdet.utils import common_utils  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--method", type=int, default=None,
                   help="override MODEL.METHOD")
    args = p.parse_args()

    cfg_from_yaml_file(args.cfg, cfg)
    if args.method is not None:
        cfg.MODEL.METHOD = int(args.method)
    logger = common_utils.create_logger()
    dataset, _, _ = build_dataloader(
        cfg.DATA_CONFIG, cfg.CLASS_NAMES, 1, False, None, 0, None, logger, False
    )
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
    model.load_params_from_file(args.ckpt, logger)
    model.cuda()
    model.eval()

    # MURAL's calibration driver builds/loads the first dense engine and
    # interpolates BN stats before the timed collection, matching runme.sh.
    if cfg.MODEL.NAME == "MURAL":
        from pcdet.models.detectors.mural_utils import (
            interpolate_batch_norms,
            set_bn_resolution,
        )
        if getattr(model, "interpolate_batch_norms", False) and \
                not getattr(model, "batch_norm_iepolated", False):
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

    print(f"calibrating {cfg.MODEL.NAME} method={cfg.MODEL.METHOD} "
          f"PMODE={os.getenv('PMODE')}", flush=True)
    model.calibrate()
    print("calibration finished", flush=True)


if __name__ == "__main__":
    main()
