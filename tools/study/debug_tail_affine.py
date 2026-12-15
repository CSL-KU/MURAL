#!/usr/bin/env python3
"""Isolate the tail-engine BN-affine patch from the ONNX/TRT graph.

Runs the scripted tail and the same tail with every res-aware BN replaced by
``x*scale + shift`` in pure PyTorch. A mismatch here means the discovered BN
order or the affine mapping is wrong; a match means the graph/runtime is at
fault.
"""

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
from pcdet.models.backbones_3d.dense_trt import bn_affine  # noqa: E402
from pcdet.models.backbones_3d.tail_trt import _TailNet, discover_bn2d  # noqa: E402
from pcdet.models.detectors.mural_utils import (  # noqa: E402
    DenseConvsPipeline,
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
    model.cuda()
    model.eval()

    interpolate_batch_norms(model.res_aware_1d_batch_norms, model.max_grid_l)
    interpolate_batch_norms(model.res_aware_2d_batch_norms, model.max_grid_l)
    model.batch_norm_iepolated = True

    pipeline = DenseConvsPipeline(
        model.backbone_3d, model.backbone_2d, model.dense_head, model.dettype
    ).eval()

    res = 0
    set_bn_resolution(model.res_aware_2d_batch_norms, res)
    model.dense_head.adjust_voxel_size_wrt_resolution(res)
    x = torch.randn(1, 256, 64, 16, device="cuda")

    with torch.no_grad():
        ref = pipeline(x)

    bns = discover_bn2d(pipeline, x)
    print("discovered BNs:", len(bns))
    lens = sorted({len(m.layers) for m in bns})
    print("BN layer counts:", lens, "num_res:", model.num_res)
    bad = [i for i, m in enumerate(bns) if len(m.layers) < model.num_res]
    print("BNs with too few layers:", bad[:10])

    params = [bn_affine(m, res) for m in bns]
    params = [t for pair in params for t in pair]
    net = _TailNet(pipeline, bns).eval()
    with torch.no_grad():
        got = net(x, *params)

    names = [n for n in getattr(model.dense_head, "ordered_outp_names", lambda *a: [])(False)]
    print("num outputs:", len(ref), len(got))
    worst = 0.0
    for i, (a, b) in enumerate(zip(ref, got)):
        if a.dtype.is_floating_point:
            d = float((a - b).abs().max())
            worst = max(worst, d)
            print(f"out{i:02d} float shape={tuple(a.shape)} max|d|={d:.3e}")
        else:
            print(f"out{i:02d} int   shape={tuple(a.shape)} diff={int((a != b).sum())}")
    print("worst:", worst)

    # also compare per-BN against the module's own eval BN
    for i, m in enumerate(bns[:5]):
        y = torch.randn(1, m.layers[0].num_features, 4, 4, device="cuda")
        with torch.no_grad():
            a = m(y)
            s, sh = bn_affine(m, res)
            b = y * s + sh
        print(f"bn{i}: max|d|={float((a-b).abs().max()):.3e}")


if __name__ == "__main__":
    main()
