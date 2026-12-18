#!/usr/bin/env python3
"""One calibration JSON per model/PMODE for mural_plus (all resolutions).

Three passes:

1. **Eligibility** (real frames): each sparse stage vs its dense emulation,
   paired on the same frame. Produces the action space; the stage list is an
   output of calibration, never hard-coded.
2. **Shape tables** (synthetic, fully occupied): for every suffix case, the
   measured p99 of ``merge + dense stages + paste`` for every admissible crop;
   and for the tail, the measured p99 of ``conv5 + B2D + head + topk`` for every
   admissible tail shape. Fully occupied is the provable worst case for the
   merge (one pillar per cell).
3. **Canonical pass** (real frames, full range, no repetition): per-(resolution,
   case) execution time from the scheduling point, giving ``e2e_min_ms`` and
   ``e2e_p99_ms``; and the content-dependent ``decode + NMS + post`` p99 per
   resolution (``tail_wcet_ms``).

Run from MURAL/tools inside the GPU container:
    CALIBRATION=1 NUSC_SPLIT=trainval PMODE=pmode_0002 \
    DENSE_TRT_DIR=../trt_engines TAIL_TRT_DIR=../trt_engines \
    python3 study/calibrate_plus.py --per-scene 5 --out calib_files/plus.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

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
from pcdet.models.backbones_3d.dense_emulate import densify  # noqa: E402
from pcdet.models.backbones_3d.dense_trt import (  # noqa: E402
    MIN_HW,
    collect_bn_params,
    make_dense_trt_stages,
)
from pcdet.models.detectors.mural_plus import (  # noqa: E402
    NUM_STAGES,
    MuralPlusCalib,
    MuralPlusDS,
    _AxisTable,
    action_space,
    compute_eligibility,
)
from pcdet.models.detectors.mural_utils import (  # noqa: E402
    interpolate_batch_norms,
    set_bn_resolution,
)
from pcdet.utils import common_utils  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", default="./cfgs/nuscenes_models/mural_pillarnet_0100_0128_0200.yaml")
    p.add_argument("--ckpt", default="../models/mural_pillarnet_0100_0128_0200_e20.pth")
    p.add_argument("--per-scene", type=int, default=5)
    p.add_argument("--elig-iters", type=int, default=3)
    p.add_argument("--table-reps", type=int, default=7)
    p.add_argument("--table-warm", type=int, default=2)
    p.add_argument("--canon-warm", type=int, default=1)
    p.add_argument("--canon-iters", type=int, default=2)
    p.add_argument("--pc", type=float, default=99.0)
    pmode = os.environ.get("PMODE", "pmode_0002")
    p.add_argument("--out", default=f"./calib_files/mural_plus_mural_p0100_0128_0200_m6_{pmode}.json")
    p.add_argument("--table-step", type=int, default=8)
    p.add_argument("--quick", action="store_true",
                   help="tiny shapes/frames; code-path smoke test only")
    p.add_argument("--canonical-only", action="store_true",
                   help="reuse action space and tables from --out, redo bounds")
    p.add_argument("--skip-eligibility", action="store_true",
                   help="reuse an existing action space from --out")
    return p.parse_args()


def load_regressions(model) -> bool:
    """Load MURAL's per-resolution VFE/sparse regressions (written by `calib`)."""
    pmode = os.environ.get("PMODE", "unknown")
    ok = True
    for r in range(model.num_res):
        f = (f"calib_files/{model.dettype}{model.model_name}_m{model.method}"
             f"_{pmode}_res{r}.json")
        if os.path.isfile(f):
            model.calibrators[r].read_calib_data(f)
        else:
            print(f"WARNING: missing {f}; glue term set to 0", flush=True)
            ok = False
    return ok


def build_ds(suffix_dict, tail_dict, tail_wcet):
    st = {}
    for k, v in suffix_dict.items():
        sizes = [int(x) for x in v["sizes"]]
        st[int(k)] = _AxisTable(hs=sizes, ws=sizes, values=v["ms"])
    tt = _AxisTable(
        hs=[int(x) for x in tail_dict["h"]],
        ws=[int(x) for x in tail_dict["w"]],
        values=[[float(v) for v in row] for row in tail_dict["ms"]],
    )
    return MuralPlusDS(suffix_ms=st, tail_ms=tt, tail_wcet_ms=tail_wcet, glue_ms={})


def per_scene_indices(dataset, cfg, per_scene: int):
    """Shared calibration manifest (75 scenes x per-scene frames)."""
    from pcdet.utils.calib_manifest import per_scene_indices as _impl
    return _impl(dataset, per_scene)


def timed(fn, warm: int, reps: int, ev):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        ev[0].record()
        fn()
        ev[1].record()
        torch.cuda.synchronize()
        ts.append(ev[0].elapsed_time(ev[1]))
    return ts


def main():
    args = parse_args()
    if args.quick:
        args.per_scene = max(args.per_scene, 1)
        args.table_step = 64
        args.canon_warm, args.canon_iters = 0, 1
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

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    bb = model.backbone_3d
    gmax = int(bb.sparse_shape[0])
    num_res = model.num_res
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    # tail engine + scripted pipeline (also sets opt_outp_names)
    model.res_idx = 0
    set_bn_resolution(model.res_aware_1d_batch_norms, 0)
    set_bn_resolution(model.res_aware_2d_batch_norms, 0)
    model.dense_head.adjust_voxel_size_wrt_resolution(0)
    model.optimize(torch.zeros(1, 256, gmax // 8, gmax // 8, device="cuda"))

    # 0-based stage s consumes grid >> max(0, s-1) (conv1 is stride 1).
    regressions_ok = load_regressions(model)

    # MURAL stage index s (0-based) consumes grid >> s.
    trt_stages = make_dense_trt_stages(
        bb, bb.dense_trt_dir,
        {s: gmax >> s for s in range(NUM_STAGES)},
    )

    idxs, n_scenes = per_scene_indices(dataset, cfg, args.per_scene)
    if args.quick:
        idxs = idxs[:2]
    print(f"canonical frames: {n_scenes} scenes x {args.per_scene} = {len(idxs)}")

    from study.bench_dense_vs_sparse import load_points, run_sparse_capture

    # warm clocks and spconv per-shape costs
    pts0, _ = load_points(model, dataset, int(idxs[0]))
    for res in range(num_res):
        model.vfe.set_params(res)
        set_bn_resolution(model.res_aware_1d_batch_norms, res)
        with torch.no_grad():
            c0, f0 = model.vfe(pts0)
        grid0 = int(model.vfe.grid_size[0].item())
        div0 = float(model.resolution_dividers[res])
        with torch.no_grad():
            run_sparse_capture(bb, f0, c0, grid0)
        bd0 = {
            "pillar_features": f0, "pillar_coords": c0, "batch_size": 1,
            "resolution_divider": div0, "resolution_idx": res,
            "record_int_vcounts": False,
        }
        for first in range(1, NUM_STAGES + 1):
            bb.dense_from_stage = first
            with torch.no_grad():
                bb.forward_up_to_dense(dict(bd0))
        bb.dense_from_stage = 0
    torch.cuda.synchronize()
    print("warm-up done")

    prev = None
    if args.canonical_only:
        with open(args.out) as f:
            prev = json.load(f)
        spaces = {int(k): [tuple(c) for c in v]
                  for k, v in prev["action_space"].items()}
        elig = {tuple(int(x) for x in k.split(",")): v
                for k, v in prev.get("eligibility", {}).items()}
        suffix_ms = prev["suffix_ms"]
        tail_out = prev["tail_ms"]
        tail_wcet_prev = {int(k): float(v) for k, v in prev.get("tail_wcet_ms", {}).items()}
        model.mural_plus = MuralPlusCalib(spaces=spaces, eligibility=elig)
        model.mural_plus_ds = build_ds(suffix_ms, tail_out, tail_wcet_prev)
        print(f"canonical-only: reusing action space and tables from {args.out}")

    # ------------------------------------------------------------------ pass 1
    if args.canonical_only:
        pass
    elif args.skip_eligibility:
        existing = MuralPlusCalib.load(args.out)
        elig, spaces = existing.eligibility, existing.spaces
        print("reusing action space from", args.out)
    else:
        stage_records = {}
        for fi, idx in enumerate(idxs):
            points, _ = load_points(model, dataset, int(idx))
            for res in range(num_res):
                model.vfe.set_params(res)
                set_bn_resolution(model.res_aware_1d_batch_norms, res)
                with torch.no_grad():
                    coords, feats = model.vfe(points)
                grid = int(model.vfe.grid_size[0].item())
                with torch.no_grad():
                    inputs, _, sparse_ms = run_sparse_capture(bb, feats, coords, grid)
                for st in range(NUM_STAGES):
                    x_in, c_in = inputs[st]
                    align = 2 if st < 3 else 1
                    dx, dm, origin = densify(
                        x_in, c_in, grid >> st,
                        pad=1, align=align, round_to=8,
                    )
                    hh, ww = dx.shape[2], dx.shape[3]
                    if hh < MIN_HW or ww < MIN_HW:
                        pad = (0, max(0, MIN_HW - ww), 0, max(0, MIN_HW - hh))
                        dx, dm = F.pad(dx, pad), F.pad(dm, pad)
                    params = collect_bn_params(bb, st, res)
                    oy, ox = origin
                    full_grid = grid >> 3

                    def _dense_call(st=st, dx=dx, dm=dm, params=params,
                                    oy=oy, ox=ox, full_grid=full_grid):
                        out = trt_stages[st](dx, dm, params)
                        if st != 3:
                            return out
                        feat, _mask = out
                        full = torch.zeros(
                            (1, feat.shape[1], full_grid, full_grid),
                            device=feat.device, dtype=feat.dtype,
                        )
                        h2, w2 = feat.shape[2], feat.shape[3]
                        y0 = min(max(0, oy), max(0, full_grid - h2))
                        x0 = min(max(0, ox), max(0, full_grid - w2))
                        full[:, :, y0:y0 + h2, x0:x0 + w2] = feat
                        return full

                    with torch.no_grad():
                        dense_ms = timed(_dense_call, 2, args.elig_iters, ev)
                    rec = stage_records.setdefault(
                        (res, st + 1), {"sparse": [], "dense": []}
                    )
                    rec["sparse"].append(float(sparse_ms[st]))
                    rec["dense"].append(float(np.median(dense_ms)))
            print(f"  eligibility [{fi + 1}/{len(idxs)}] idx={idx}")
        elig = compute_eligibility(stage_records, args.pc)
        spaces = {r: action_space(elig, r) for r in range(num_res)}
        print("\nstage eligibility (win% sparse/dense p99):")
        for r in range(num_res):
            row = []
            for st in range(1, NUM_STAGES + 1):
                e = elig.get((r, st))
                if e is not None:
                    row.append(
                        f"c{st}:{100 * e['win_frac']:3.0f}% "
                        f"{e['sparse_p99']:5.1f}/{e['dense_p99']:5.1f} "
                        f"{'Y' if e['eligible'] else 'n'}"
                    )
            print(f" res{r}: " + " | ".join(row))
        print("\naction space:", spaces)

    # ------------------------------------------------------------------ pass 2
    if args.canonical_only:
        pass
    else:
        firsts = sorted({c[0] for cs in spaces.values() for c in cs if c})
        print("\nshape tables for merge points:", firsts)
        suffix_ms = {}
        for first in firsts:
            # Stage s input lattice is gmax >> (s-1); input channels are
            # x_conv<s> (stage 1 pillars=32, stage 2 x_conv2=64,
            # stage 3 x_conv3=128, stage 4 x_conv4=256).
            max_entry = gmax >> max(0, first - 1)
            sizes = list(range(16, max_entry + 1, args.table_step))
            cin = int(bb.backbone_channels[f"x_conv{max(1, first)}"])
            bb.dense_from_stage = first
            bb.prepare_dense_stages()
            table = []
            for hi, h in enumerate(sizes):
                if hi % 8 == 0:
                    print(f"  merge {first}: row {hi + 1}/{len(sizes)}", flush=True)
                row = []
                for w in sizes:
                    n = h * w
                    ys, xs = torch.meshgrid(
                        torch.arange(h, device="cuda"), torch.arange(w, device="cuda"),
                        indexing="ij",
                    )
                    coords = torch.stack(
                        [torch.zeros(n, dtype=torch.int32, device="cuda"),
                         ys.reshape(-1), xs.reshape(-1)], dim=1,
                    )
                    feats = torch.randn(n, cin, device="cuda")
                    fake = SimpleNamespace(features=feats, indices=coords)
                    with torch.no_grad():
                        ts = timed(
                            lambda: bb.dense_tail(fake, 1.0, 0, crop=(0, 0, h, w)),
                            args.table_warm, args.table_reps, ev,
                        )
                    row.append(float(np.percentile(ts, args.pc, method='lower')))
                table.append(row)
            suffix_ms[first] = {"sizes": sizes, "ms": table}
            print(f"  merge {first}: {len(sizes)}x{len(sizes)} cells, "
                  f"{sizes[0]}..{sizes[-1]}, last={table[-1][-1]:.1f}ms")
            bb.dense_from_stage = 0

        # tail table: tail input is (grid/8, 4*(xmax-xmin+1))
        hs = sorted({int(gmax / float(d)) >> 3 for d in model.resolution_dividers})
        if args.quick:
            hs = [hs[-1]]
        ws = list(range(4, max(hs) + 1, 64 if args.quick else 4))
        cin_tail = int(bb.backbone_channels["x_conv4"])
        tail_rows = []
        print("\ntail table", hs, ws)
        for H in hs:
            row = []
            for W in ws:
                if W > H:
                    row.append(0.0)
                    continue
                x = torch.zeros(1, cin_tail, H, W, device="cuda")
                with torch.no_grad():
                    ts = timed(lambda: model.tail_trt(x, 0),
                               args.table_warm, args.table_reps, ev)
                row.append(float(np.percentile(ts, args.pc, method='lower')))
            tail_rows.append(row)
            print(f"  H={H:3d}: W=4..{H} done")


    if not args.canonical_only:
        model.mural_plus = MuralPlusCalib(spaces=spaces, eligibility=elig)
        model.mural_plus_ds = build_ds(
            suffix_ms, {"h": hs, "w": ws, "ms": tail_rows}, {},
        )
        tail_out = {"h": hs, "w": ws, "ms": tail_rows}

    # ------------------------------------------------------------------ pass 3
    print("\ncanonical pass")
    e2e = defaultdict(list)
    tail_wcet = defaultdict(list)
    resid = defaultdict(list)
    frame_recs = []  # (res, measured_ts, prediction_without_tail_wcet)
    collect_glue = regressions_ok and model.mural_plus_ds is not None
    for fi, idx in enumerate(idxs):
        for res in range(num_res):
            os.environ["FIXED_RES_IDX"] = str(res)
            for suffix in spaces[res]:
                os.environ["FIXED_SUFFIX"] = ",".join(str(s) for s in suffix)
                with torch.no_grad():
                    for _ in range(args.canon_warm):
                        model([int(idx)])
                    ts, tail = [], []
                    for _ in range(args.canon_iters):
                        model([int(idx)])
                        ts.append(
                            model.last_elapsed_time_musec / 1000.0
                            - model._mp_sched_end_ms
                        )
                        tail.append(
                            model._time_dict["Forecast"][-1]
                            + model._time_dict["CenterHead-GenBox"][-1]
                            + model._time_dict["PostProcess"][-1]
                        )
                e2e[(res, suffix)].append(float(np.median(ts)))
                if collect_glue and model._mp_last_pred_ms is not None:
                    # Remove whatever tail_wcet the loaded model used so the
                    # residual can be evaluated against the new tail_wcet
                    # measured in this pass.
                    old_tail = float(
                        model.mural_plus_ds.tail_wcet_ms.get(res, 0.0)
                    )
                    frame_recs.append((
                        res,
                        float(np.median(ts)),
                        float(model._mp_last_pred_ms) - old_tail,
                    ))
                if not suffix:
                    tail_wcet[res].extend(tail)
        print(f"  canonical [{fi + 1}/{len(idxs)}] idx={idx}")
    os.environ.pop("FIXED_RES_IDX", None)
    os.environ.pop("FIXED_SUFFIX", None)

    tail_wcet_p99 = {
        r: float(np.percentile(v, args.pc, method='lower')) for r, v in tail_wcet.items()
    }
    for res, ts_med, pred_base in frame_recs:
        resid[res].append(ts_med - (pred_base + tail_wcet_p99.get(res, 0.0)))

    calib = MuralPlusCalib(
        spaces=spaces,
        eligibility=elig,
        e2e_min_ms={k: float(np.min(v)) for k, v in e2e.items()},
        e2e_p99_ms={k: float(np.percentile(v, args.pc, method='lower')) for k, v in e2e.items()},
        meta={
            "ckpt": os.path.abspath(args.ckpt),
            "pmode": os.environ.get("PMODE", "unknown"),
            "scenes": int(n_scenes),
            "frames": int(len(idxs)),
            "percentile": args.pc,
            "percentile_method": "lower",
            "stage_definition": "mural_grid_groups: stage ends at strided conv",
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "torch": torch.__version__,
            "protocol": "canonical full-range frames; tables synthetic fully occupied",
        },
    )
    out = calib.to_dict()
    if args.canonical_only:
        out["suffix_ms"] = suffix_ms
        out["tail_ms"] = tail_out
    else:
        out["suffix_ms"] = {str(k): v for k, v in suffix_ms.items()}
        out["tail_ms"] = {"h": hs, "w": ws, "ms": tail_rows}
    out["tail_wcet_ms"] = {str(r): v for r, v in tail_wcet_p99.items()}
    glue = {r: max(0.0, float(np.percentile(v, args.pc, method='lower')))
            for r, v in resid.items() if v}
    out["glue_ms"] = {str(r): v for r, v in glue.items()}
    print("glue (p99 act-pred):", {r: round(v, 1) for r, v in glue.items()})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {args.out}")
    print("min e2e:", {k: round(v, 1) for k, v in calib.e2e_min_ms.items()})
    print("tail wcet:", {r: round(v, 1) for r, v in tail_wcet_p99.items()})


if __name__ == "__main__":
    main()
