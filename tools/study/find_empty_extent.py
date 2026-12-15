#!/usr/bin/env python3
"""Find frames whose coarsened x-extent is empty (x_minmax == -1)."""

from __future__ import annotations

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
from pcdet.models.detectors.mural_utils import get_xminmax_from_pc0  # noqa: E402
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
    model.cuda().eval()
    n = len(dataset)
    idxs = np.linspace(0, n - 1, 60).astype(int)
    print("dataset", n, "frames", len(idxs))
    bad = []
    for i in idxs:
        batch = dataset.collate_batch([dataset[int(i)]])
        load_data_to_gpu(batch)
        pts = common_utils.pc_range_filter(batch["points"], model.filter_pc_range)
        with torch.no_grad():
            pc0, counts = model.mpc_script(pts[:, 1:3], 0)
        xm = get_xminmax_from_pc0(pc0.cpu().numpy())
        flag = (xm[:, 0] < 0).any() or (xm[:, 1] < xm[:, 0]).any()
        if flag:
            bad.append(int(i))
            print(f"BAD idx={i} npts={pts.shape[0]} xm={xm.tolist()} "
                  f"pc0max={pc0.max().item():.0f}")
    print("bad frames:", bad)


if __name__ == "__main__":
    main()
