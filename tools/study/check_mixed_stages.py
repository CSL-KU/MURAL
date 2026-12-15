#!/usr/bin/env python3
"""Stage-by-stage check of the mixed backbone inside the real model modules."""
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
from pcdet.models.backbones_3d.dense_emulate import densify  # noqa: E402
from pcdet.models.backbones_3d.dense_trt import collect_bn_params  # noqa: E402
from pcdet.utils import common_utils  # noqa: E402
from pcdet.utils.spconv_utils import spconv  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="../models/mural_pillarnet_0100_0128_0200_e20.pth")
    p.add_argument("--res-idx", type=int, default=0)
    p.add_argument("--index", type=int, default=0)
    args = p.parse_args()

    cfg_from_yaml_file("./cfgs/nuscenes_models/mural_pillarnet_0100_0128_0200.yaml", cfg)
    logger = common_utils.create_logger()
    dataset, _, _ = build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES, 1, False, None, 0, None, logger, False)
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
    model.load_params_from_file(args.ckpt, logger)
    model.cuda().eval()
    if model.interpolate_batch_norms and not model.batch_norm_iepolated:
        interpolate_batch_norms(model.res_aware_1d_batch_norms, model.max_grid_l)
        interpolate_batch_norms(model.res_aware_2d_batch_norms, model.max_grid_l)
        model.batch_norm_iepolated = True
        model.eval()
    bb = model.backbone_3d
    model.vfe.set_params(args.res_idx)
    set_bn_resolution(model.res_aware_1d_batch_norms, args.res_idx)
    bb.dense_from_stage = args.res_idx if False else 3
    bb.prepare_dense_stages()

    data = dataset[args.index]
    batch = dataset.collate_batch([data])
    load_data_to_gpu(batch)
    points = common_utils.pc_range_filter(batch["points"], model.filter_pc_range)
    with torch.no_grad():
        coords, feats = model.vfe(points)
    grid = int(model.vfe.grid_size[0].item())
    with torch.no_grad():
        x1 = bb.conv1(spconv.SparseConvTensor(feats, coords.int(), [grid, grid], 1))
        x2 = bb.conv2(x1)

        # --- reference: real model modules
        ref3 = bb.conv3(x2)
        ref4 = bb.conv4(ref3)

        # --- dense stage 3 on the same input
        d, m, org = densify(x2.features, x2.indices, grid >> 1, pad=1, align=2, round_to=8)
        d3, m3 = bb._dense_trt[2](d, m, collect_bn_params(bb, 2, args.res_idx))
        # --- full mixed tail (conv3+conv4) as the model runs it
        out4 = bb.dense_tail(
            x2, float(model.resolution_dividers[args.res_idx]), args.res_idx
        )
        ref4d = ref4.dense()

    # stage 3: single dense stage, align=2 is the correct alignment
    rf3, rc3 = ref3.features, ref3.indices[:, 1:]
    org3 = (org[0] // 2, org[1] // 2)
    a3 = m3[0, 0] > 0
    oy3, ox3 = a3.nonzero(as_tuple=True)
    idx3 = {(int(rc3[i, 0]), int(rc3[i, 1])): i for i in range(rc3.shape[0])}
    common3, diffs3 = 0, []
    for j in range(oy3.numel()):
        key = (int(oy3[j]) + org3[0], int(ox3[j]) + org3[1])
        if key in idx3:
            common3 += 1
            diffs3.append((d3[0, :, oy3[j], ox3[j]] - rf3[idx3[key]]).abs())
    d3s = torch.stack(diffs3)
    print(
        f"stage3: ref={rc3.shape[0]} dense={oy3.numel()} common={common3} "
        f"max|d|={float(d3s.max()):.3e} mean|d|={float(d3s.mean()):.3e}"
    )

    # stage 4: full-grid comparison of the mixed tail against the sparse path
    rf4, rc4 = ref4.features, ref4.indices[:, 1:]
    a4 = ref4d[0].abs().sum(0) > 0
    b4 = out4[0].abs().sum(0) > 0
    common4 = int((a4 & b4).sum())
    d4v = (ref4d[0] - out4[0]).abs()
    print(
        f"stage4: ref_cells={int(a4.sum())} dense_cells={int(b4.sum())} "
        f"common={common4} max|d|={float(d4v.max()):.3e} "
        f"mean|d|@ref={float(d4v[:, a4].mean()):.3e}"
    )
    ys, xs = x2.indices[:, 1].long(), x2.indices[:, 2].long()
    y0 = max(0, int(ys.min()) - 1); y0 -= y0 % 4
    x0 = max(0, int(xs.min()) - 1); x0 -= x0 % 4
    y1 = min(grid >> 1, int(ys.max()) + 2); y1 = min(grid >> 1, y0 + -(-(y1 - y0) // 8) * 8)
    x1 = min(grid >> 1, int(xs.max()) + 2); x1 = min(grid >> 1, x0 + -(-(x1 - x0) // 8) * 8)
    print(
        f"crop(grid/2) y[{y0},{y1}) x[{x0},{x1}) h3={y1-y0} w3={x1-x0} "
        f"-> out(grid/8) origin=({y0//4},{x0//4}) h5={(y1-y0)//4}"
    )
    miss = (a4 & ~b4).nonzero()
    if miss.shape[0]:
        print(f"missing cells ({miss.shape[0]}): {miss[:8].tolist()}")


main()
