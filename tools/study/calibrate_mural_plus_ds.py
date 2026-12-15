#!/usr/bin/env python3
"""Calibrate the densification term for mural_plus' dynamic scheduler.

MURAL's `pred_exec_time_ms` already predicts, per sample: VFE from the point
count, the sparse 3D backbone from the per-resolution per-stage pillar counts,
and the dense ops / postprocess from their WCET tables. mural_plus keeps that
prediction untouched and only swaps the backbone stages that are densified:

    pred(res, suffix) = base
                      - sum_{s in suffix} sparse_stage_s(res)      # dynamic
                      + sum_{s in suffix} dense_stage_s(res, area) # fitted
                      + merge(res, suffix)                         # densify+paste

`base` is bit-for-bit MURAL's prediction for the sparse config, so the only
difference between the two methods is densification. This script measures the
`merge` term per (resolution, suffix) as the median residual of
    actual - (base - sparse_suffix + dense_suffix)
on the train split.

Run from MURAL/tools:
    export CALIBRATION=1 NUSC_SPLIT=trainval PMODE=pmode_0002
    python3 study/calibrate_mural_plus_ds.py --per-scene 2 --iters 2 \
        --calib study/mural_plus_calib.json \
        --dense-model study/mural_plus_dense_model.json \
        --out study/mural_plus_ds.json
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
    get_xminmax_from_pc0,
    interpolate_batch_norms,
)
from pcdet.models.detectors.mural_plus import (  # noqa: E402
    MuralPlusCalib,
    suffix_to_dense_from_stage,
)
from pcdet.utils import common_utils  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", default="./cfgs/nuscenes_models/mural_pillarnet_0100_0128_0200.yaml")
    p.add_argument("--ckpt", default="../models/mural_pillarnet_0100_0128_0200_e20.pth")
    p.add_argument("--calib", default="./study/mural_plus_calib.json")
    p.add_argument("--table", default="./study/mural_plus_dense_table.json")
    p.add_argument("--per-scene", type=int, default=2)
    p.add_argument("--iters", type=int, default=2)
    p.add_argument("--out", default="./study/mural_plus_ds.json")
    return p.parse_args()


def scene_frames(dataset, per_scene):
    from collections import defaultdict

    from nuscenes.nuscenes import NuScenes

    dataroot = os.path.join(cfg.DATA_CONFIG.DATA_PATH, cfg.DATA_CONFIG.VERSION)
    nusc = NuScenes(version=cfg.DATA_CONFIG.VERSION, dataroot=dataroot, verbose=False)
    name = {s["token"]: s["name"] for s in nusc.scene}
    s2n = {s["token"]: name[s["scene_token"]] for s in nusc.sample}
    groups = defaultdict(list)
    for i, info in enumerate(dataset.infos):
        groups[s2n[info["token"]]].append(i)
    out = []
    for sc in sorted(groups, key=lambda s: min(dataset.infos[i]["timestamp"] for i in groups[s])):
        g = sorted(groups[sc], key=lambda i: dataset.infos[i]["timestamp"])
        k = per_scene
        picks = ([g[round(j * (len(g) - 1) / (k - 1))] for j in range(k)] if k > 1
                 else [g[len(g) // 2]])
        out.extend(sorted(set(picks)))
    return np.array(out)


def dense_suffix_ms(dense_model, res, suffix, area_frac, grid):
    """sum of fitted dense stage costs for the stages in the suffix."""
    total = 0.0
    for s in suffix:
        c0, c1 = dense_model["coeffs"][f"{res}|{s}"]
        grid_in = grid >> max(0, s - 2)
        cells = area_frac * grid_in * grid_in
        total += c0 + c1 * cells / 1000.0
    return total


def main():
    args = parse_args()
    cfg_from_yaml_file(args.cfg, cfg)
    logger = common_utils.create_logger()
    dataset, _, _ = build_dataloader(
        cfg.DATA_CONFIG, cfg.CLASS_NAMES, 1, False, None, 0, None, logger, False
    )
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
    model.load_params_from_file(args.ckpt, logger)
    model.cuda(); model.eval()
    if model.interpolate_batch_norms and not model.batch_norm_iepolated:
        interpolate_batch_norms(model.res_aware_1d_batch_norms, model.max_grid_l)
        interpolate_batch_norms(model.res_aware_2d_batch_norms, model.max_grid_l)
        model.batch_norm_iepolated = True
        model.eval()
    model.calibrate()          # loads MURAL's per-resolution timing calibrators

    calib = MuralPlusCalib.load(args.calib)
    from pcdet.models.detectors.mural_plus import MuralPlusDS

    dense_table = json.load(open(args.table))
    ds_model = MuralPlusDS(
        merge_ms={},
        sizes={int(k): v for k, v in dense_table["sizes"].items()},
        stage_table={int(k): v for k, v in dense_table["stage_ms"].items()},
    )
    bb = model.backbone_3d
    bb.dense_from_stage = 4
    bb.prepare_dense_stages()

    idxs = scene_frames(dataset, args.per_scene)
    print(f"densification calibration on {len(idxs)} frames")

    rows = []
    for fi, idx in enumerate(idxs):
        batch = dataset.collate_batch([dataset[int(idx)]])
        load_data_to_gpu(batch)
        points = common_utils.pc_range_filter(batch["points"], model.filter_pc_range)
        with torch.no_grad():
            pc0, counts = model.mpc_script(points[:, 1:3], 0)
        counts = counts.cpu().numpy()
        xm = torch.from_numpy(get_xminmax_from_pc0(pc0.cpu().numpy()))
        if xm.dim() == 1:
            xm = xm.unsqueeze(0)
        pts = points.detach()
        ext = pts[:, 1:3].amax(0) - pts[:, 1:3].amin(0)
        pc = model.vfe.point_cloud_range
        dxm, dym = float(ext[0]), float(ext[1])
        bev_x, bev_y = float(pc[3] - pc[0]), float(pc[4] - pc[1])
        npts = int(points.shape[0])

        for res in range(6):
            model.vfe.set_params(res)
            grid = int(model.vfe.grid_size[0].item())
            xlen = int((xm[res, 1] - xm[res, 0] + 1).item())
            cal = model.calibrators[res]
            sp_stage = cal.quadratic_time_pred(
                counts[res], cal.bb3d_time_reg_coeffs,
                cal.bb3d_time_reg_intercepts, cal.num_voxels_normalizer,
            )
            os.environ["FIXED_RES_IDX"] = str(res)

            def measure(dfs):
                bb.dense_from_stage = dfs
                with torch.no_grad():
                    for _ in range(2):
                        model([int(idx)])
                    ts = []
                    for _ in range(args.iters):
                        model([int(idx)])
                        ts.append(model.last_elapsed_time_musec / 1000.0)
                return float(np.median(ts))

            # Sparse reference on the same frame: using the measured difference
            # cancels MURAL's base-prediction bias (VFE / dense ops / post /
            # preprocess), which is common to both configs.
            actual_sparse = measure(0)
            for suffix in calib.spaces.get(res, [()]):
                if not suffix:
                    continue
                actual = measure(suffix_to_dense_from_stage(suffix))
                sp = float(np.sum(sp_stage[[s - 1 for s in suffix]]))
                crops = ds_model.suffix_crops(grid, suffix, dym, dxm, bev_y, bev_x)
                dense_ms = sum(ds_model.stage_ms(s, *crops[s]) for s in suffix)
                rows.append({
                    "res": res,
                    "suffix": list(suffix),
                    "merge": (actual - actual_sparse) + sp - dense_ms,
                    "actual_sparse": actual_sparse,
                    "actual_dense": actual,
                    "grid": grid,
                })
        bb.dense_from_stage = 0
        print(f"  [{fi + 1}/{len(idxs)}] idx={idx}")
    os.environ.pop("FIXED_RES_IDX", None)

    by = {}
    for r in rows:
        by.setdefault((r["res"], tuple(r["suffix"])), []).append(r)
    merge_ms, stats = {}, {}
    min_ms = {}
    # minimum observed e2e per resolution: for the sparse reference and for
    # each dense suffix. These replace MURAL's sparse-only minima in the
    # scheduler, so densification can legitimately enable a finer resolution.
    for res in range(6):
        sp = [r["actual_sparse"] for r in rows if r["res"] == res]
        if sp:
            min_ms[f"{res}|"] = float(np.min(sp))
    for (res, suffix), rs in by.items():
        min_ms[f"{res}|{','.join(map(str, suffix))}"] = float(
            np.min([r["actual_dense"] for r in rs])
        )
    print(f"\n{'res':>3} {'suffix':>10} {'n':>4} {'merge p50':>10} {'p90':>7} {'std':>6}")
    for (res, suffix), rs in sorted(by.items()):
        m = np.array([r["merge"] for r in rs])
        merge_ms[f"{res}|{','.join(map(str, suffix))}"] = float(np.median(m))
        stats[f"{res}|{','.join(map(str, suffix))}"] = {
            "n": len(rs), "p50": float(np.median(m)),
            "p90": float(np.percentile(m, 90)), "std": float(m.std()),
        }
        print(f"{res:>3} {str(suffix):>10} {len(rs):>4} {np.median(m):>10.2f} "
              f"{np.percentile(m, 90):>7.2f} {m.std():>6.2f}")

    with open(args.out, "w") as f:
        json.dump({
            "eligibility": {f"{r},{s}": v for (r, s), v in calib.eligibility.items()},
            "action_space": {str(r): [list(c) for c in cs]
                             for r, cs in calib.spaces.items()},
            "merge_ms": merge_ms,
            "min_ms": min_ms,
            "stats": stats,
            "table": dense_table,
            "meta": {"frames": int(len(idxs)), "iters": args.iters},
        }, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
