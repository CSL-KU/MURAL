#!/usr/bin/env python3
"""Compare sparse (spconv) vs dense emulation for each sparse backbone stage.

For every selected frame and every pillar resolution of the MURAL model, the
four MURAL stages of ``PillarRes18BackBone8x`` (each ending at a stride-2
transition, matching ``bb3d_layer_times``) are executed twice on the same input:

  * sparse: the original spconv modules (timed with CUDA events)
  * dense: 3x3 dense convolutions over the active bounding box with the active
    mask carried through the stage (see ``pcdet.models.backbones_3d.dense_emulate``)

The dense emulation is numerically equivalent to the sparse one at the active
sites (verified per stage), so differences are timing only.

Run from ``MURAL/tools``:

    export CALIBRATION=1 NUSC_SPLIT=trainval
    python3 study/bench_dense_vs_sparse.py --frames 16
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent.parent
os.chdir(TOOLS_DIR)
sys.path.insert(0, str(TOOLS_DIR))

import _init_path  # noqa: E402,F401

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from pcdet.config import cfg, cfg_from_yaml_file  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.models import build_network, load_data_to_gpu  # noqa: E402
from pcdet.models.backbones_3d.dense_emulate import (  # noqa: E402
    dense_stage,
    reset_dense_caches,
)
from pcdet.models.backbones_3d.sparse_backbone_cpu import (  # noqa: E402
    _gpu_blocks,
    _gpu_post_act,
)
from pcdet.models.detectors.mural_utils import (  # noqa: E402
    interpolate_batch_norms,
    set_bn_resolution,
)
from pcdet.utils import common_utils  # noqa: E402
from pcdet.utils.spconv_utils import replace_feature, spconv  # noqa: E402

STAGES = 4


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cfg",
        default="./cfgs/nuscenes_models/mural_pillarnet_0100_0128_0200.yaml",
    )
    parser.add_argument(
        "--ckpt", default="../models/mural_pillarnet_0100_0128_0200_e20.pth"
    )
    parser.add_argument(
        "--manifest",
        default="./study/results_n2/frame_manifest.json",
        help="frame manifest from the earlier study; built if missing",
    )
    parser.add_argument(
        "--frames", type=int, default=0, help="frames to sample; 0 = all"
    )
    parser.add_argument(
        "--per-scene",
        type=int,
        default=0,
        help="frames per scene when rebuilding the manifest; 0 = 24",
    )
    parser.add_argument("--rebuild-manifest", action="store_true")
    parser.add_argument("--max-res", type=int, default=6)
    parser.add_argument("--out-dir", default="./study/results_dense")
    parser.add_argument(
        "--full-grid",
        action="store_true",
        help="dense over the full stage grid instead of the bounding box",
    )
    parser.add_argument("--trt", action="store_true", help="also run a TRT dense stage")
    parser.add_argument("--skip-pytorch-dense", action="store_true")
    parser.add_argument("--trt-dir", default="./study/trt_engines")
    return parser.parse_args()


def load_points(model, dataset, index):
    data_dict = dataset[index]
    batch = dataset.collate_batch([data_dict])
    load_data_to_gpu(batch)
    points = common_utils.pc_range_filter(batch["points"], model.filter_pc_range)
    return points, batch["metadata"][0]["token"]


def _post_bn_relu(block, x):
    x = replace_feature(x, block[1](x.features))
    x = replace_feature(x, block[2](x.features))
    return x


def run_sparse_capture(backbone, features, coords, grid):
    """Run the MURAL grid-homogeneous sparse stages.

    Stage boundaries match ``MuralCalibrator`` / ``bb3d_layer_times``:
      1: conv1 + conv2 stride conv (raw output)
      2: conv2 BN/ReLU + conv2 residual blocks + conv3 stride conv
      3: conv3 BN/ReLU + conv3 residual blocks + conv4 stride conv
      4: conv4 BN/ReLU + conv4 residual blocks + dense()
    """
    x = spconv.SparseConvTensor(
        features=features, indices=coords.int(), spatial_shape=[grid, grid], batch_size=1
    )
    events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    events[0].record()

    x1 = _gpu_blocks(backbone.conv1, x)
    x2_raw = backbone.conv2[0][0](x1)
    events[1].record()

    x2 = _post_bn_relu(backbone.conv2[0], x2_raw)
    x2 = _gpu_blocks([backbone.conv2[1], backbone.conv2[2]], x2)
    x3_raw = backbone.conv3[0][0](x2)
    events[2].record()

    x3 = _post_bn_relu(backbone.conv3[0], x3_raw)
    x3 = _gpu_blocks([backbone.conv3[1], backbone.conv3[2]], x3)
    x4_raw = backbone.conv4[0][0](x3)
    events[3].record()

    x4 = _post_bn_relu(backbone.conv4[0], x4_raw)
    x4 = _gpu_blocks([backbone.conv4[1], backbone.conv4[2]], x4)
    x4_dense = x4.dense()
    events[4].record()
    torch.cuda.synchronize()

    raw = (x2_raw, x3_raw, x4_raw, x4)
    times = [events[i].elapsed_time(events[i + 1]) for i in range(STAGES)]
    inputs = [(features, coords)]
    outputs = []
    for i, xx in enumerate(raw):
        outputs.append((xx.features.detach(), xx.indices.detach()))
        if i < STAGES - 1:
            inputs.append((xx.features.detach(), xx.indices.detach()))
    return inputs, outputs, times


def warm_gpu(seconds: float = 3.0):
    """Raise GPU clocks before timing (Orin idles at low clocks)."""
    x = torch.randn(1, 64, 512, 512, device="cuda")
    w = torch.randn(64, 64, 3, 3, device="cuda")
    start = time.time()
    while time.time() - start < seconds:
        torch.nn.functional.conv2d(x, w, padding=1)
    torch.cuda.synchronize()


def compare(sparse_out, dense_out, width):
    sf, sc = sparse_out[0].float().cpu(), sparse_out[1][:, 1:].long().cpu()
    df, dc = dense_out[0].float().cpu(), dense_out[1][:, 1:].long().cpu()
    sk = sc[:, 0] * width + sc[:, 1]
    dk = dc[:, 0] * width + dc[:, 1]
    res = {"n_sparse": int(sk.numel()), "n_dense": int(dk.numel())}
    res["coords_equal"] = bool(
        sk.numel() == dk.numel()
        and torch.equal(torch.sort(sk).values, torch.sort(dk).values)
    )
    if not res["coords_equal"]:
        return res
    os_, od = torch.argsort(sk), torch.argsort(dk)
    diff = (sf[os_] - df[od]).abs()
    res["max_abs_diff"] = float(diff.max())
    res["mean_abs_diff"] = float(diff.mean())
    res["mean_abs_ref"] = float(sf[os_].abs().mean())
    return res


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    cfg_from_yaml_file(args.cfg, cfg)

    logger = common_utils.create_logger()
    dataset, _, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=1,
        dist=False,
        workers=0,
        logger=logger,
        training=False,
    )
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
    model.load_params_from_file(args.ckpt, logger)
    model.cuda()
    model.eval()
    # Method 6 (RI/RE) builds the interpolated BN layers on the first forward;
    # do the same before walking all resolutions.
    if (
        model.interpolate_batch_norms or model.extrapolate_batch_norms
    ) and not model.batch_norm_iepolated:
        interpolate_batch_norms(model.res_aware_1d_batch_norms, model.max_grid_l)
        interpolate_batch_norms(model.res_aware_2d_batch_norms, model.max_grid_l)
        model.batch_norm_iepolated = True
        # Newly created BN layers default to training mode; make the sparse and
        # dense paths use the same running statistics.
        model.eval()

    backbone = model.backbone_3d
    reset_dense_caches()
    # Fair comparison: both paths in fp32, no TF32, same GPU.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    import spconv.constants as _spconv_constants

    _spconv_constants.SPCONV_ALLOW_TF32 = False
    print(
        "fp32 mode: cudnn/matmul TF32 disabled, "
        f"SPCONV_ALLOW_TF32={_spconv_constants.SPCONV_ALLOW_TF32}"
    )
    warm_gpu(3.0)
    print("GPU warm-up done")

    trt_stages = None
    if args.trt:
        from pcdet.models.backbones_3d.dense_trt import make_dense_trt_stages

        grid_max = int(model.max_grid_l)
        trt_stages = make_dense_trt_stages(
            backbone,
            args.trt_dir,
            {0: grid_max, 1: grid_max, 2: grid_max // 2, 3: grid_max // 4},
        )
        print("TRT dense stages ready")

    if os.path.isfile(args.manifest) and not args.rebuild_manifest:
        with open(args.manifest) as f:
            manifest = json.load(f)["frames"]
    else:
        from collections import defaultdict
        from nuscenes.nuscenes import NuScenes

        per_scene = args.per_scene or 4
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
        manifest = []
        for scene in sorted(
            groups, key=lambda sc: min(dataset.infos[i]["timestamp"] for i in groups[sc])
        ):
            idxs = sorted(groups[scene], key=lambda i: dataset.infos[i]["timestamp"])
            n = len(idxs)
            chosen = (
                [n // 2]
                if per_scene <= 1
                else sorted({round(j * (n - 1) / (per_scene - 1)) for j in range(per_scene)})
            )
            for c in chosen:
                idx = idxs[c]
                manifest.append(
                    {
                        "index": idx,
                        "token": dataset.infos[idx]["token"],
                        "scene": scene,
                        "timestamp": int(dataset.infos[idx]["timestamp"]),
                    }
                )
        print(f"scenes: {len(groups)} x {per_scene} frames = {len(manifest)}")
        os.makedirs(args.out_dir, exist_ok=True)
        with open(os.path.join(args.out_dir, "frame_manifest.json"), "w") as f:
            json.dump({"per_scene": per_scene, "frames": manifest}, f, indent=2)
        print(f"Built manifest: {len(manifest)} frames, {per_scene}/scene")
    if args.frames == 0:
        frames = manifest
    elif args.frames == 1:
        frames = [manifest[len(manifest) // 2]]
    elif args.frames < len(manifest):
        picks = [
            round(i * (len(manifest) - 1) / (args.frames - 1))
            for i in range(args.frames)
        ]
        frames = [manifest[i] for i in picks]
    else:
        frames = manifest
    print(f"{len(frames)} frames, {args.max_res} resolutions")

    pmode = "unknown"
    try:
        with open("/var/lib/nvpmodel/status") as f:
            pmode = f.read().strip()
    except OSError:
        pass
    print(f"Power mode: {pmode}")

    out_path = os.path.join(args.out_dir, "dense_vs_sparse.jsonl")
    records = []
    start = time.time()
    warmed = set()
    warmed_sparse = set()

    with open(out_path, "w") as fh:
        for fi, frame in enumerate(frames):
            points, token = load_points(model, dataset, frame["index"])
            for res_idx in range(args.max_res):
                model.vfe.set_params(res_idx)
                set_bn_resolution(model.res_aware_1d_batch_norms, res_idx)
                with torch.no_grad():
                    coords, features = model.vfe(points)
                grid = int(model.vfe.grid_size[0].item())

                if res_idx not in warmed_sparse:
                    # First spconv call for a grid also pays engine init.
                    with torch.no_grad():
                        run_sparse_capture(backbone, features, coords, grid)
                    torch.cuda.synchronize()
                    warmed_sparse.add(res_idx)

                with torch.no_grad():
                    inputs, outputs, sparse_ms = run_sparse_capture(
                        backbone, features, coords, grid
                    )

                for s in range(STAGES):
                    if args.skip_pytorch_dense:
                        dense = None
                    if not args.skip_pytorch_dense and (res_idx, s) not in warmed:
                        # First call per configuration pays one-time cudnn
                        # engine load; warm it once, untimed.
                        with torch.no_grad():
                            dense_stage(
                                backbone, s, inputs[s][0], inputs[s][1], grid, res_idx,
                                full_grid=args.full_grid,
                            )
                        torch.cuda.synchronize()
                        warmed.add((res_idx, s))
                    if not args.skip_pytorch_dense:
                        with torch.no_grad():
                            dense = dense_stage(
                                backbone,
                                s,
                                inputs[s][0],
                                inputs[s][1],
                                grid,
                                res_idx,
                                full_grid=args.full_grid,
                            )
                    trt_ms = None
                    trt_wall_ms = None
                    trt_shape = None
                    chk_trt = None
                    if trt_stages is not None:
                        from pcdet.models.backbones_3d.dense_emulate import densify
                        from pcdet.models.backbones_3d.dense_trt import (
                            MIN_HW,
                            collect_bn_params,
                        )

                        align = 2 if s > 0 else 1
                        dense_x, dense_m, dense_org = densify(
                            inputs[s][0], inputs[s][1], grid >> max(0, s - 1),
                            pad=1, align=align, full_grid=False, round_to=8,
                        )
                        # Engines are built down to MIN_HW; anything smaller (a
                        # nearly empty bbox) is padded at the bottom/right. The
                        # mask stays 0 there, so the result is unchanged.
                        hh, ww = dense_x.shape[2], dense_x.shape[3]
                        if hh < MIN_HW or ww < MIN_HW:
                            pad = (0, max(0, MIN_HW - ww), 0, max(0, MIN_HW - hh))
                            dense_x = F.pad(dense_x, pad)
                            dense_m = F.pad(dense_m, pad)
                        params = collect_bn_params(backbone, s, res_idx)
                        ev0 = torch.cuda.Event(enable_timing=True)
                        ev1 = torch.cuda.Event(enable_timing=True)
                        wall0 = time.perf_counter()
                        ev0.record()
                        with torch.no_grad():
                            y_trt, m_trt = trt_stages[s](dense_x, dense_m, params)
                        ev1.record()
                        torch.cuda.synchronize()
                        wall1 = time.perf_counter()
                        trt_ms = ev0.elapsed_time(ev1)
                        trt_wall_ms = (wall1 - wall0) * 1000.0
                        trt_shape = (int(dense_x.shape[2]), int(dense_x.shape[3]))
                        act = m_trt[0, 0] > 0
                        oy, ox = act.nonzero(as_tuple=True)
                        div = 2 if s > 0 else 1
                        org_y, org_x = dense_org[0] // div, dense_org[1] // div
                        tf = y_trt[0, :, oy, ox].t().contiguous()
                        tc = torch.stack(
                            [
                                torch.zeros(oy.numel(), dtype=torch.long, device=oy.device),
                                oy + org_y,
                                ox + org_x,
                            ],
                            dim=1,
                        )
                        chk_trt = compare(outputs[s], (tf, tc), grid >> s)

                    chk = (
                        None
                        if dense is None
                        else compare(outputs[s], (dense["features"], dense["coords"]), grid >> s)
                    )
                    grid_in = grid >> max(0, s - 1)
                    ys = inputs[s][1][:, 1]
                    xs = inputs[s][1][:, 2]
                    bbox_frac = float(
                        (int(ys.max()) - int(ys.min()) + 1)
                        * (int(xs.max()) - int(xs.min()) + 1)
                        / (grid_in * grid_in)
                    )
                    record = {
                        "frame": fi,
                        "token": token,
                        "res_idx": res_idx,
                        "pillar_m": 0.1 * float(model.resolution_dividers[res_idx]),
                        "synthetic": bool(
                            not model.res_aware_1d_batch_norms[0].resdiv_mask[res_idx]
                        ),
                        "grid": grid,
                        "stage": s + 1,
                        "n_in": int(inputs[s][0].shape[0]),
                        "n_out": int(outputs[s][0].shape[0]),
                        "sparse_ms": float(sparse_ms[s]),
                        "dense_ms": float(dense["total_ms"]) if dense else None,
                        "dense_conv_ms": float(dense["conv_ms"]) if dense else None,
                        "densify_ms": float(dense["densify_ms"]) if dense else None,
                        "bbox_frac": bbox_frac,
                        "flops": int(dense["flops"]) if dense else 0,
                        "check": chk,
                        "dense_trt_ms": trt_ms,
                        "dense_trt_wall_ms": trt_wall_ms,
                        "dense_trt_shape": trt_shape,
                        "check_trt": chk_trt,
                    }
                    records.append(record)
                    fh.write(json.dumps(record) + "\n")
                fh.flush()

            elapsed = time.time() - start
            print(
                f"[{fi + 1}/{len(frames)}] {token[:12]} grid={grid} "
                f"pillars={coords.shape[0]} elapsed={elapsed:.0f}s"
            )

    with open(os.path.join(args.out_dir, "run_meta.json"), "w") as f:
        json.dump(
            {
                "cfg": args.cfg,
                "ckpt": args.ckpt,
                "frames": len(frames),
                "max_res": args.max_res,
                "power_mode": pmode,
            },
            f,
            indent=2,
        )

    print(f"\nWrote {out_path} ({len(records)} records)")


if __name__ == "__main__":
    main()
