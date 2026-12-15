#!/usr/bin/env python3
"""Check the single dynamic tail engine against the scripted tail.

Uses **real frames**: the heatmaps of random input are nearly uniform, so the
fixed-K topk is decided by numerical noise and the comparison is meaningless.
For every pillar resolution this script runs VFE + sparse backbone once, takes
the real ``x_conv4`` slice, and compares the scripted tail with the engine on
that slice (float max-abs error and topk index differences), then reports both
latencies.

Run from MURAL/tools (inside the GPU container):
    TAIL_TRT_DIR=../trt_engines PMODE=pmode_0002 python3 study/check_tail_engine.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent.parent
os.chdir(TOOLS_DIR)
sys.path.insert(0, str(TOOLS_DIR))

import _init_path  # noqa: E402,F401

import numpy as np  # noqa: E402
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
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--index", type=int, default=0)
    return p.parse_args()


def timeit(fn, reps: int) -> float:
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        ev[0].record()
        fn()
        ev[1].record()
        torch.cuda.synchronize()
        ts.append(ev[0].elapsed_time(ev[1]))
    ts.sort()
    return float(np.median(ts))


def main():
    args = parse_args()
    cfg_from_yaml_file(args.cfg, cfg)
    logger = common_utils.create_logger()
    dataset, _, _ = build_dataloader(
        cfg.DATA_CONFIG, cfg.CLASS_NAMES, 1, False, None, 0, None, logger, False
    )
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
    model.load_params_from_file(args.ckpt, logger)
    model.cuda()
    model.eval()
    if model.interpolate_batch_norms and not model.batch_norm_iepolated:
        interpolate_batch_norms(model.res_aware_1d_batch_norms, model.max_grid_l)
        interpolate_batch_norms(model.res_aware_2d_batch_norms, model.max_grid_l)
        model.batch_norm_iepolated = True
        model.eval()

    batch = dataset.collate_batch([dataset[args.index]])
    load_data_to_gpu(batch)
    points = common_utils.pc_range_filter(batch["points"], model.filter_pc_range)

    gmax = int(model.backbone_3d.sparse_shape[0])
    cin = int(model.backbone_3d.backbone_channels["x_conv4"])
    backbone = model.backbone_3d

    # clock warm-up
    xw = torch.randn(1, 128, 256, 256, device="cuda")
    ww = torch.randn(128, 128, 3, 3, device="cuda")
    for _ in range(400):
        torch.nn.functional.conv2d(xw, ww, padding=1)
    torch.cuda.synchronize()

    rows = []
    for res in range(model.num_res):
        div = float(model.resolution_dividers[res])
        grid = int(gmax / div)
        model.vfe.set_params(res)
        set_bn_resolution(model.res_aware_1d_batch_norms, res)
        set_bn_resolution(model.res_aware_2d_batch_norms, res)
        model.dense_head.adjust_voxel_size_wrt_resolution(res)
        with torch.no_grad():
            coords, feats = model.vfe(points)
            bd = {
                "pillar_features": feats,
                "pillar_coords": coords,
                "batch_size": 1,
                "resolution_divider": div,
                "resolution_idx": res,
                "record_int_vcounts": False,
            }
            backbone.dense_from_stage = 0
            x_conv4 = backbone.forward_up_to_dense(dict(bd))["x_conv4_out"]
        h = x_conv4.shape[2]
        model.res_idx = res
        x = torch.randn(1, cin, h, h, device="cuda")
        model.optimize(x)
        if model.tail_trt is None:
            raise RuntimeError("tail_trt not built; set TAIL_TRT_SINGLE=1")

        widths = sorted({w for w in (8, 16, 32, h // 2, h) if 4 <= w <= h})
        for w in widths:
            xt = x_conv4[..., :w].contiguous()
            set_bn_resolution(model.res_aware_2d_batch_norms, res)
            with torch.no_grad():
                ref_list = model.opt_dense_convs(xt)
            ref = {n: t for n, t in zip(model.opt_outp_names, ref_list)}
            with torch.no_grad():
                got = model.tail_trt(xt, res)

            fmax, idiff = 0.0, 0
            for name in model.opt_outp_names:
                a, b = ref[name], got[name]
                if a.shape != b.shape:
                    raise RuntimeError(f"{name}: shape {tuple(a.shape)} vs {tuple(b.shape)}")
                if a.dtype.is_floating_point:
                    fmax = max(fmax, float((a - b).abs().max()))
                else:
                    idiff = max(idiff, int((a != b).sum()))

            # detection-level comparison: what actually survives NMS
            model.dense_head_scrpt.adjust_voxel_size_wrt_resolution(res)
            rp, rt = model.convert_trt_outputs(ref)
            gp, gt = model.convert_trt_outputs(got)
            rb = model.dense_head_scrpt.forward_genbox(1, rp, rt, None)[0]
            gb = model.dense_head_scrpt.forward_genbox(1, gp, gt, None)[0]
            nb_r = int(rb["pred_boxes"].shape[0])
            nb_g = int(gb["pred_boxes"].shape[0])
            box_d = float("nan")
            if nb_r == nb_g and nb_r > 0:
                box_d = float((rb["pred_boxes"] - gb["pred_boxes"]).abs().max())
                box_d = max(box_d, float(
                    (rb["pred_scores"] - gb["pred_scores"]).abs().max()))
            elif nb_r == 0 and nb_g == 0:
                box_d = 0.0
            t_ref = timeit(lambda: model.opt_dense_convs(xt), args.reps)
            t_eng = timeit(lambda: model.tail_trt(xt, res), args.reps)
            rows.append((res, h, w, fmax, idiff, t_ref, t_eng, nb_r, nb_g, box_d))
            print(f"res={res} H={h} W={w:3d} max|d|={fmax:.3e} intdiff={idiff:3d} "
                  f"boxes {nb_r}/{nb_g} box|d|={box_d:.2e} "
                  f"scripted={t_ref:6.2f}ms engine={t_eng:6.2f}ms")

    print("\nsummary")
    print(f"{'res':>3} {'H':>4} {'W':>4} {'max|d|':>9} {'intdiff':>7} "
          f"{'scripted':>9} {'engine':>7} {'speedup':>7}")
    for r in rows:
        print(f"{r[0]:>3} {r[1]:>4} {r[2]:>4} {r[3]:>9.2e} {r[4]:>7} "
              f"{r[5]:>9.2f} {r[6]:>7.2f} {r[5]/r[6]:>6.2f}x")


if __name__ == "__main__":
    main()
