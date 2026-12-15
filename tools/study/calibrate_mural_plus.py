#!/usr/bin/env python3
"""Calibrate mural_plus: per-stage eligibility, action space, per-config WCET.

For every calibrated frame and pillar resolution this measures
  * each sparse stage and the dense emulation of the same stage (paired),
  * the whole 3D backbone for the sparse config and for every eligible suffix,
then writes a JSON table used by the runtime scheduler.

Run from ``MURAL/tools``:

    export CALIBRATION=1 NUSC_SPLIT=trainval PMODE=pmode_0000
    DENSE_TRT_DIR=../trt_engines python3 study/calibrate_mural_plus.py \
        --frames 20 --out ./study/mural_plus_calib.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent.parent
os.chdir(TOOLS_DIR)
sys.path.insert(0, str(TOOLS_DIR))

import _init_path  # noqa: E402,F401

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from pcdet.config import cfg, cfg_from_yaml_file  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.models import build_network, load_data_to_gpu  # noqa: E402
from pcdet.models.detectors.mural_utils import (  # noqa: E402
    interpolate_batch_norms,
    set_bn_resolution,
)
from pcdet.models.detectors.mural_plus import (  # noqa: E402
    MuralPlusCalib,
    action_space,
    compute_eligibility,
    suffix_to_dense_from_stage,
    wcet,
)
from pcdet.models.backbones_3d.dense_emulate import densify  # noqa: E402
from pcdet.models.backbones_3d.dense_trt import (  # noqa: E402
    MIN_HW,
    collect_bn_params,
    make_dense_trt_stages,
)
from pcdet.utils import common_utils  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", default="./cfgs/nuscenes_models/mural_pillarnet_0100_0128_0200.yaml")
    p.add_argument("--ckpt", default="../models/mural_pillarnet_0100_0128_0200_e20.pth")
    p.add_argument("--frames", type=int, default=20)
    p.add_argument("--per-scene", type=int, default=0,
                   help="frames per scene (overrides --frames)")
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--pc", type=float, default=99.0, help="WCET percentile")
    p.add_argument("--guard", type=float, default=0.02, help="WCET relative guard")
    p.add_argument("--out", default="./study/mural_plus_calib.json")
    p.add_argument("--calib-in", default="",
                   help="re-measure pass 2 for --only-res using an existing table")
    p.add_argument("--only-res", default="",
                   help="comma separated resolutions to re-measure")
    p.add_argument("--raw-out", default="",
                   help="optional json with per-frame timings")
    p.add_argument("--eligibility-only", action="store_true",
                   help="stop after pass 1 (stage eligibility / action space)")
    return p.parse_args()


def timeit(fn, iters, ev):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(iters):
        ev[0].record()
        fn()
        ev[1].record()
        torch.cuda.synchronize()
        out.append(ev[0].elapsed_time(ev[1]))
    return out


def main():
    args = parse_args()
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
    trt_stages = make_dense_trt_stages(
        bb, bb.dense_trt_dir, {s: gmax >> max(0, s - 1) for s in range(4)}
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    n = len(dataset)
    if args.per_scene > 0:
        from collections import defaultdict

        from nuscenes.nuscenes import NuScenes

        dataroot = os.path.join(cfg.DATA_CONFIG.DATA_PATH, cfg.DATA_CONFIG.VERSION)
        nusc = NuScenes(
            version=cfg.DATA_CONFIG.VERSION, dataroot=dataroot, verbose=False
        )
        scene_name = {s["token"]: s["name"] for s in nusc.scene}
        sample_scene = {
            s["token"]: scene_name[s["scene_token"]] for s in nusc.sample
        }
        groups = defaultdict(list)
        for idx, info in enumerate(dataset.infos):
            groups[sample_scene[info["token"]]].append(idx)
        picked = []
        for scene in sorted(
            groups, key=lambda sc: min(dataset.infos[i]["timestamp"] for i in groups[sc])
        ):
            g = sorted(groups[scene], key=lambda i: dataset.infos[i]["timestamp"])
            k = args.per_scene
            picks = (
                [g[round(j * (len(g) - 1) / (k - 1))] for j in range(k)]
                if k > 1 else [g[len(g) // 2]]
            )
            picked.extend(sorted(set(picks)))
        idxs = np.array(picked)
        print(f"per-scene sampling: {len(groups)} scenes x {args.per_scene} = {len(idxs)} frames")
    else:
        idxs = np.linspace(0, n - 1, args.frames).astype(int)
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    # warm clocks
    x = torch.randn(1, 128, 256, 256, device="cuda")
    w = torch.randn(128, 128, 3, 3, device="cuda")
    for _ in range(300):
        F.conv2d(x, w, padding=1)
    torch.cuda.synchronize()

    from study.bench_dense_vs_sparse import load_points, run_sparse_capture

    # Warm every resolution/config once: spconv pays a large one-time cost per
    # grid and shape, which would otherwise dominate the p99 on short runs.
    points0, _ = load_points(model, dataset, int(idxs[0]))
    for res_idx in range(6):
        model.vfe.set_params(res_idx)
        set_bn_resolution(model.res_aware_1d_batch_norms, res_idx)
        with torch.no_grad():
            coords0, feats0 = model.vfe(points0)
        grid0 = int(model.vfe.grid_size[0].item())
        resdiv0 = float(model.resolution_dividers[res_idx])
        with torch.no_grad():
            inputs0, _, _ = run_sparse_capture(bb, feats0, coords0, grid0)
            for s in range(4):
                dx, dm, _ = densify(
                    inputs0[s][0], inputs0[s][1], grid0 >> max(0, s - 1),
                    pad=1, align=2, round_to=8,
                )
                hh, ww = dx.shape[2], dx.shape[3]
                if hh < MIN_HW or ww < MIN_HW:
                    pad = (0, max(0, MIN_HW - ww), 0, max(0, MIN_HW - hh))
                    dx, dm = F.pad(dx, pad), F.pad(dm, pad)
                trt_stages[s](dx, dm, collect_bn_params(bb, s, res_idx))
            bd0 = {
                "pillar_features": feats0,
                "pillar_coords": coords0,
                "batch_size": 1,
                "resolution_divider": resdiv0,
                "resolution_idx": res_idx,
                "record_int_vcounts": False,
            }
            for dfs in (3, 4):
                bb.dense_from_stage = dfs
                bb.forward_up_to_dense(dict(bd0))
            bb.dense_from_stage = 0
    torch.cuda.synchronize()
    print("warm-up done")

    existing = MuralPlusCalib.load(args.calib_in) if args.calib_in else None
    only = {int(v) for v in args.only_res.split(",")} if args.only_res else set(range(6))
    raw = {}
    stage_records = {}
    cache = {}

    if existing is None:
        print(f"calibrating {len(idxs)} frames x 6 resolutions")
        for fi, idx in enumerate(idxs):
            points, _ = load_points(model, dataset, int(idx))
            for res_idx in range(6):
                model.vfe.set_params(res_idx)
                set_bn_resolution(model.res_aware_1d_batch_norms, res_idx)
                with torch.no_grad():
                    coords, feats = model.vfe(points)
                grid = int(model.vfe.grid_size[0].item())
                res_div = float(model.resolution_dividers[res_idx])
                with torch.no_grad():
                    inputs, _, sparse_ms = run_sparse_capture(bb, feats, coords, grid)
                if not args.eligibility_only:
                    # The WCET phase needs the per-frame features; eligibility
                    # only needs the timings, so do not retain them on a small
                    # GPU (6 GB cards OOM after a few hundred frames).
                    cache[(fi, res_idx)] = (feats, coords, grid, res_div)

                for st in range(4):
                    x_in, c_in = inputs[st]
                    dx, dm, _ = densify(
                        x_in, c_in, grid >> max(0, st - 1), pad=1, align=2, round_to=8
                    )
                    hh, ww = dx.shape[2], dx.shape[3]
                    if hh < MIN_HW or ww < MIN_HW:
                        pad = (0, max(0, MIN_HW - ww), 0, max(0, MIN_HW - hh))
                        dx, dm = F.pad(dx, pad), F.pad(dm, pad)
                    params = collect_bn_params(bb, st, res_idx)
                    with torch.no_grad():
                        dense_ms = timeit(
                            lambda st=st, dx=dx, dm=dm, params=params: trt_stages[st](
                                dx, dm, params
                            ),
                            args.iters, ev,
                        )
                    rec = stage_records.setdefault(
                        (res_idx, st + 1), {"sparse": [], "dense": []}
                    )
                    rec["sparse"].append(float(sparse_ms[st]))
                    rec["dense"].append(float(np.median(dense_ms)))
            print(f"  [{fi + 1}/{len(idxs)}] idx={idx}")
            if args.eligibility_only:
                torch.cuda.empty_cache()

        elig = compute_eligibility(stage_records, args.pc, args.guard)
        spaces = {r: action_space(elig, r) for r in range(6)}
        print("\nstage eligibility (win% / sparse p99 / dense p99 -> eligible):")
        for r in range(6):
            row = []
            for st in (1, 2, 3, 4):
                e = elig.get((r, st))
                if e is None:
                    row.append(f"c{st}: n/a")
                else:
                    row.append(
                        f"c{st}: {100 * e['win_frac']:3.0f}% "
                        f"{e['sparse_wcet']:5.1f}/{e['dense_wcet']:5.1f} "
                        f"{'Y' if e['eligible'] else 'n'}"
                    )
            print(f" res{r}: " + " | ".join(row))
        print("\naction space per resolution:")
        for r in range(6):
            print(f" res{r}: {spaces[r]}")
        if args.eligibility_only:
            MuralPlusCalib(
                wcet_ms={}, spaces=spaces, eligibility=elig,
                meta={"frames": int(len(idxs)), "stage": "eligibility"},
            ).save(args.out)
            print(f"wrote {args.out} (eligibility only)")
            return
    else:
        elig, spaces = existing.eligibility, existing.spaces
        print(f"re-measuring pass 2 for resolutions {sorted(only)}")

    # make sure every suffix we are about to time has its engines
    firsts = {c[0] for r in only for c in spaces.get(r, []) if c}
    bb.dense_from_stage = suffix_to_dense_from_stage((min(firsts) if firsts else 4,))
    bb.prepare_dense_stages()

    # pass 2: end-to-end (whole detector) timing per (resolution, config).
    # The scheduler compares WCET against the frame deadline, which covers VFE,
    # the 3D backbone, the dense ops and post-processing, so the table must be
    # measured on the full forward, with the resolution forced and the suffix set.
    wcet_times = {}
    print("\nend-to-end timing per (resolution, config)")
    for fi, idx in enumerate(idxs):
        for res_idx in sorted(only):
            os.environ["FIXED_RES_IDX"] = str(res_idx)
            for suffix in spaces[res_idx]:
                bb.dense_from_stage = suffix_to_dense_from_stage(suffix)
                # Measure exactly what the deadline compares against:
                # post_hook computes exec_time_ms = finish - batch_dict[
                # 'start_time_sec'], i.e. excluding the dataset load that happens
                # before the frame's deadline starts. CUDA events around the call
                # would include that load and overstate the WCET by ~35-40 ms.
                with torch.no_grad():
                    for _ in range(2):
                        model([int(idx)])
                    ts = []
                    for _ in range(args.iters):
                        model([int(idx)])
                        ts.append(model.last_elapsed_time_musec / 1000.0)
                wcet_times.setdefault((res_idx, suffix), []).append(
                    float(np.median(ts))
                )
        bb.dense_from_stage = 0
        print(f"  [{fi + 1}/{len(idxs)}] idx={idx}")
    os.environ.pop("FIXED_RES_IDX", None)

    if existing is None:
        calib = MuralPlusCalib(
            wcet_ms={k: wcet(v, args.pc, args.guard) for k, v in wcet_times.items()},
            spaces=spaces,
            eligibility=elig,
            meta={
                "ckpt": os.path.abspath(args.ckpt),
                "pmode": os.environ.get("PMODE", "unknown"),
                "frames": int(len(idxs)),
                "iters": args.iters,
                "wcet_percentile": args.pc,
                "guard": args.guard,
                "created": datetime.datetime.now().isoformat(timespec="seconds"),
                "torch": torch.__version__,
                "git": subprocess.run(
                    ["git", "rev-parse", "--short", "HEAD"],
                    capture_output=True, text=True,
                ).stdout.strip(),
            },
        )
    else:
        calib = existing
        for key, vals in wcet_times.items():
            calib.wcet_ms[key] = wcet(vals, args.pc, args.guard)
        calib.meta.update({
            "remeasured": sorted(only),
            "remeasured_frames": int(len(idxs)),
            "remeasured_at": datetime.datetime.now().isoformat(timespec="seconds"),
        })

    if args.raw_out:
        with open(args.raw_out, "w") as f:
            json.dump(
                {f"{r}|{','.join(map(str, c)) or 'sparse'}": v
                 for (r, c), v in wcet_times.items()},
                f, indent=1,
            )

    calib.save(args.out)
    print("\nWCET table (ms):")
    print(calib.describe())
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
