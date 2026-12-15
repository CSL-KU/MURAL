#!/usr/bin/env python3
"""Study the PillarNet 0.1 m sparse backbone on CPU vs GPU.

For a fixed set of train frames (``CALIBRATION=1`` forces the train split) the
script drops a centered square of pillars of a chosen area in [0, 1600] m^2 and
measures the four sparse backbone stages:

  * GPU: spconv on the remaining (outer) pillars
  * CPU: the CPU kernels in ``pcdet.ops.cpu_sparse_conv`` on the same pillars,
    at several thread counts

Each frame is measured undropped (0 m^2), with one random area and with one
rotating anchor (100 / 400 / 900 / 1600 m^2), so the timing curve is sampled
densely and the anchors are well covered. One JSONL line is written per
(frame, area).

Run from ``MURAL/tools`` (or anywhere; the script chdirs there):

    export NUSC_SPLIT=trainval CALIBRATION=1
    . ./env.sh
    python3 study/bench_sparse_layers.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent.parent
os.chdir(TOOLS_DIR)
sys.path.insert(0, str(TOOLS_DIR))

import _init_path  # noqa: E402,F401  (adds the repo root to sys.path)

import torch  # noqa: E402

# The study is sequential; the interop pool would only add idle threads.
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from pcdet.config import cfg, cfg_from_yaml_file  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.models import build_network, load_data_to_gpu  # noqa: E402
from pcdet.models.backbones_3d.sparse_backbone_cpu import (  # noqa: E402
    reset_cpu_caches,
    run_cpu_stages,
    run_gpu_stages,
)
from pcdet.models.detectors.mural_utils import set_bn_resolution  # noqa: E402
from pcdet.utils import common_utils  # noqa: E402

ANCHORS_M2 = (100.0, 400.0, 900.0, 1600.0)
PILLAR_SIZE = 0.1
GRID = 1024
CENTER = GRID // 2
STAGES = ("stage1", "stage2", "stage3", "stage4")
AREA_BINS = (0, 50, 200, 400, 800, 1200, 1600)


def _proc_cpu_seconds() -> float:
    """CPU time consumed by this process (all threads), in seconds."""
    with open("/proc/self/stat") as f:
        parts = f.read().split()
    return (int(parts[13]) + int(parts[14])) / os.sysconf("SC_CLK_TCK")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cfg",
        default="./cfgs/nuscenes_models/mural_pillarnet_0100_0128_0200.yaml",
    )
    parser.add_argument(
        "--ckpt", default="../models/mural_pillarnet_0100_0128_0200_e20.pth"
    )
    parser.add_argument("--out-dir", default="./study/results")
    parser.add_argument("--scenes", type=int, default=75)
    parser.add_argument(
        "--per-scene",
        type=int,
        default=0,
        help="frames per scene; 0 = auto from --target-frames",
    )
    parser.add_argument("--target-frames", type=int, default=300)
    parser.add_argument("--threads", default="4,8")
    parser.add_argument("--gpu-reps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="limit the number of manifest frames (sanity runs)",
    )
    parser.add_argument(
        "--check-frames",
        type=int,
        default=8,
        help="frames used for the CPU/GPU correctness comparison",
    )
    parser.add_argument("--manifest", default="", help="reuse an existing manifest")
    parser.add_argument(
        "--n-targets",
        default="250,500,1000,2000,4000,8000",
        help="outer pillar counts to target; empty string enables area mode",
    )
    return parser.parse_args()


def scene_name(info: dict) -> str:
    """Scene name encoded in the lidar path (infos carry no scene token)."""
    return Path(info["lidar_path"]).name.split("__")[0]


def build_manifest(dataset, num_scenes: int, per_scene: int) -> list:
    """Pick evenly spaced scenes and evenly spaced frames inside each scene."""
    infos = dataset.infos
    groups: dict = {}
    for idx, info in enumerate(infos):
        groups.setdefault(scene_name(info), []).append(idx)

    scene_tokens = sorted(
        groups.keys(), key=lambda token: min(infos[i]["timestamp"] for i in groups[token])
    )
    if num_scenes >= len(scene_tokens):
        selected = scene_tokens
    else:
        picks = [
            round(i * (len(scene_tokens) - 1) / (num_scenes - 1))
            for i in range(num_scenes)
        ]
        selected = [scene_tokens[p] for p in picks]

    frames = []
    for scene_token in selected:
        indices = sorted(groups[scene_token], key=lambda i: infos[i]["timestamp"])
        n = len(indices)
        if n == 1:
            chosen = [0]
        elif per_scene <= 1:
            chosen = [n // 2]
        else:
            chosen = sorted(
                {round(j * (n - 1) / (per_scene - 1)) for j in range(per_scene)}
            )
        for k in chosen:
            idx = indices[k]
            frames.append(
                {
                    "index": idx,
                    "token": infos[idx]["token"],
                    "scene": scene_token,
                    "timestamp": int(infos[idx]["timestamp"]),
                }
            )
    return frames


def _count_scenes(dataset):
    groups = {}
    for idx, info in enumerate(dataset.infos):
        groups.setdefault(scene_name(info), []).append(idx)
    return groups, len(groups)


def area_to_side(area_m2: float) -> int:
    """Side length in pillars, multiple of 8, for a centered square of `area`."""
    if area_m2 <= 0:
        return 0
    side = int(round(math.sqrt(area_m2) / PILLAR_SIZE / 8.0)) * 8
    return max(8, min(side, GRID))


def crop_outer(coords: torch.Tensor, side: int) -> torch.Tensor:
    """Boolean mask of the pillars outside the centered `side` x `side` square."""
    if side <= 0:
        return torch.ones(coords.shape[0], dtype=torch.bool, device=coords.device)
    lo = CENTER - side // 2
    hi = CENTER + side // 2
    y = coords[:, 1]
    x = coords[:, 2]
    inside = (y >= lo) & (y < hi) & (x >= lo) & (x < hi)
    return ~inside


def load_pillars(model, dataset, index):
    data_dict = dataset[index]
    batch = dataset.collate_batch([data_dict])
    load_data_to_gpu(batch)
    points = common_utils.pc_range_filter(batch["points"], model.filter_pc_range)
    with torch.no_grad():
        coords, features = model.vfe(points)
    token = batch["metadata"][0]["token"]
    return coords, features, token, int(points.shape[0])


def compare_stage(gpu_out, cpu_out, width: int) -> dict:
    gpu_f = gpu_out[0].float().cpu()
    gpu_c = gpu_out[1].cpu()
    cpu_f = cpu_out[0].float().cpu()
    cpu_c = cpu_out[1].cpu()
    gk = gpu_c[:, 1].long() * width + gpu_c[:, 2].long()
    ck = cpu_c[:, 1].long() * width + cpu_c[:, 2].long()
    result = {
        "n_gpu": int(gk.numel()),
        "n_cpu": int(ck.numel()),
        "coords_equal": bool(
            gk.numel() == ck.numel()
            and torch.equal(torch.sort(gk).values, torch.sort(ck).values)
        ),
    }
    if not result["coords_equal"]:
        return result
    order_g = torch.argsort(gk)
    order_c = torch.argsort(ck)
    diff = (gpu_f[order_g] - cpu_f[order_c]).abs()
    result["max_abs_diff"] = float(diff.max()) if diff.numel() else 0.0
    result["mean_abs_diff"] = float(diff.mean()) if diff.numel() else 0.0
    denom = float(gpu_f[order_g].abs().mean()) if gpu_f.numel() else 1.0
    result["max_rel_diff"] = result["max_abs_diff"] / max(denom, 1e-6)
    return result


N_BINS = (0, 300, 600, 1200, 2400, 4800, 9600, 20000, 40000, 10**9)


def n_bin_index(n: int) -> int:
    for i, (lo, hi) in enumerate(zip(N_BINS[:-1], N_BINS[1:])):
        if lo <= n < hi:
            return i
    return len(N_BINS) - 2


def side_for_target(coords: torch.Tensor, target: int):
    """Smallest centered square (multiple of 8 pillars) whose outer count is
    closest to ``target``."""
    lo, hi = 0, GRID
    best = (0, int(coords.shape[0]))
    while hi - lo > 8:
        mid = ((lo + hi) // 2) // 8 * 8
        if mid <= lo:
            mid = lo + 8
        if mid >= hi:
            mid = hi
        n = int(crop_outer(coords, mid).sum())
        if abs(n - target) < abs(best[1] - target):
            best = (mid, n)
        if n > target:
            lo = mid
        else:
            hi = mid
    for side in {lo, hi}:
        n = int(crop_outer(coords, side).sum())
        if abs(n - target) < abs(best[1] - target):
            best = (side, n)
    return best


def print_target_summary(records, thread_strs):
    import collections

    grouped = collections.defaultdict(list)
    for rec in records:
        idx = n_bin_index(rec["n_outer"])
        grouped[("gpu", idx)].append(rec)
        for t in thread_strs:
            grouped[(f"cpu{t}", idx)].append(rec)

    print("\nMedian per-stage ms by outer pillar count")
    print(
        f"{'case':>8} {'N_outer':>13} {'n':>5} "
        + " ".join(f"{s:>9}" for s in STAGES + ("total",))
        + f" {'delta(ms)':>10} {'ratio':>7}"
    )
    ordered = sorted(grouped.items(), key=lambda kv: (kv[0][1], kv[0][0] != "gpu"))
    for (case, idx), entries in ordered:
        stage_key = "gpu" if case == "gpu" else case[3:]
        med = []
        for stage in STAGES:
            if case == "gpu":
                med.append(float(np.median([e["gpu"]["stage_ms"][stage] for e in entries])))
            else:
                med.append(
                    float(np.median([e["cpu"][stage_key]["stage_ms"][stage] for e in entries]))
                )
        if case == "gpu":
            total = float(np.median([e["gpu"]["total_ms"] for e in entries]))
            delta, ratio = 0.0, 1.0
        else:
            totals = [e["cpu"][stage_key]["total_ms"] for e in entries]
            gtot = [e["gpu"]["total_ms"] for e in entries]
            total = float(np.median(totals))
            delta = float(np.median([a - b for a, b in zip(totals, gtot)]))
            ratio = float(np.median([a / b for a, b in zip(totals, gtot)]))
        n_outer = float(np.median([e["n_outer"] for e in entries]))
        label = f"{N_BINS[idx]}-{N_BINS[idx + 1]}" if N_BINS[idx + 1] < 10**9 else f">={N_BINS[idx]}"
        print(
            f"{case:>8} {label:>13} {len(entries):>5} "
            + " ".join(f"{v:>9.2f}" for v in med)
            + f" {total:>9.2f} {delta:>10.2f} {ratio:>7.2f}"
        )


def area_bin(area: float) -> str:
    for lo, hi in zip(AREA_BINS[:-1], AREA_BINS[1:]):
        if lo <= area < hi:
            return f"{lo}-{hi}"
    return f">={AREA_BINS[-1]}"


def print_summary(records, thread_strs):
    import collections

    grouped = collections.defaultdict(list)
    for rec in records:
        key = area_bin(rec["area"])
        grouped[("gpu", key)].append(rec["gpu"])
        for t in thread_strs:
            grouped[(f"cpu{t}", key)].append(rec["cpu"][t])

    print("\nMedian per-stage ms by dropped area (stage1/2/3/4/total), N_outer")
    print(
        f"{'case':>8} {'area(m2)':>9} {'n':>5} "
        + " ".join(f"{s:>9}" for s in STAGES + ("total",))
        + f" {'N_outer':>9}"
    )
    for key in sorted(grouped, key=lambda k: (k[1], k[0])):
        case, area = key
        entries = grouped[key]
        med = [
            float(np.median([e["stage_ms"][s] for e in entries])) for s in STAGES
        ]
        med.append(float(np.median([e["total_ms"] for e in entries])))
        n_outer = float(np.median([e["n"][0] for e in entries]))
        print(
            f"{case:>8} {area:>9} {len(entries):>5} "
            + " ".join(f"{v:>9.2f}" for v in med)
            + f" {n_outer:>9.0f}"
        )


def main():
    args = parse_args()
    threads = [int(t) for t in args.threads.split(",") if t.strip()]
    thread_strs = [str(t) for t in threads]
    n_targets = (
        [int(x) for x in args.n_targets.split(",") if x.strip()]
        if args.n_targets
        else []
    )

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
    print(f"Dataset version: {cfg.DATA_CONFIG.VERSION}, frames: {len(dataset)}")

    model = build_network(
        model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset
    )
    model.load_params_from_file(args.ckpt, logger)
    model.cuda()
    model.eval()

    model.res_idx = 0
    set_bn_resolution(model.res_aware_1d_batch_norms, 0)
    model.vfe.adjust_voxel_size_wrt_resolution(0)
    backbone = model.backbone_3d

    if args.manifest and os.path.isfile(args.manifest):
        with open(args.manifest) as f:
            manifest = json.load(f)["frames"]
        print(f"Loaded manifest {args.manifest}: {len(manifest)} frames")
    else:
        per_scene = args.per_scene
        if per_scene <= 0:
            _, n_avail = _count_scenes(dataset)
            per_scene = max(1, round(args.target_frames / max(1, min(args.scenes, n_avail))))
        manifest = build_manifest(dataset, args.scenes, per_scene)
        with open(os.path.join(args.out_dir, "frame_manifest.json"), "w") as f:
            json.dump(
                {
                    "scenes": args.scenes,
                    "per_scene": args.per_scene,
                    "frames": manifest,
                },
                f,
                indent=2,
            )
        print(f"Built manifest with {len(manifest)} frames")

    if args.max_frames > 0:
        manifest = manifest[: args.max_frames]
        print(f"Limiting to {len(manifest)} frames")

    pmode = "unknown"
    try:
        with open("/var/lib/nvpmodel/status") as f:
            pmode = f.read().strip()
    except OSError:
        pass
    print(f"Power mode: {pmode}")

    rng = np.random.default_rng(args.seed)

    # Warm up VFE and both backends on the first frame.
    coords0, feats0, _, _ = load_pillars(model, dataset, manifest[0]["index"])
    run_gpu_stages(backbone, feats0, coords0, (GRID, GRID), repeats=1)
    for t in threads:
        torch.set_num_threads(t)
        reset_cpu_caches()
        run_cpu_stages(backbone, feats0.cpu(), coords0.cpu(), (GRID, GRID))
        reset_cpu_caches()
    print("Warm-up done")

    out_path = os.path.join(args.out_dir, "sparse_layer_study.jsonl")
    records = []
    start = time.time()

    with open(out_path, "w") as fh:
        for frame_i, frame in enumerate(manifest):
            coords, features, token, num_points = load_pillars(
                model, dataset, frame["index"]
            )
            n_full = int(coords.shape[0])
            if n_targets:
                plan = [(None, 0)]
                for tgt in n_targets:
                    if tgt >= n_full:
                        continue
                    s_side, _ = side_for_target(coords, tgt)
                    plan.append((tgt, s_side))
                seen = set()
                plan = [p for p in plan if not (p[1] in seen or seen.add(p[1]))]
            else:
                areas = [
                    0.0,
                    float(rng.uniform(0.0, 1600.0)),
                    ANCHORS_M2[frame_i % len(ANCHORS_M2)],
                ]
                plan = [(None, area_to_side(a)) for a in areas]

            for k, (target, side) in enumerate(plan):
                keep = crop_outer(coords, side)
                coords_keep = coords[keep].contiguous()
                feats_keep = features[keep].contiguous()
                n_outer = int(coords_keep.shape[0])

                gpu_res = run_gpu_stages(
                    backbone,
                    feats_keep,
                    coords_keep,
                    (GRID, GRID),
                    repeats=args.gpu_reps,
                )
                gpu_entry = {
                    "stage_ms": {s: float(v) for s, v in gpu_res["stage_ms"].items()},
                    "total_ms": float(gpu_res["total_ms"]),
                    "dense_ms": float(gpu_res["dense_ms"]),
                    "n": [int(v) for v in gpu_res["n"]],
                }

                coords_cpu = coords_keep.cpu()
                feats_cpu = feats_keep.cpu()
                cpu_entries = {}
                for t in threads:
                    torch.set_num_threads(t)
                    cpu0, wall0 = _proc_cpu_seconds(), time.perf_counter()
                    cpu_res = run_cpu_stages(
                        backbone, feats_cpu, coords_cpu, (GRID, GRID)
                    )
                    wall_s = time.perf_counter() - wall0
                    cores = (_proc_cpu_seconds() - cpu0) / max(wall_s, 1e-9)
                    cpu_entries[str(t)] = {
                        "stage_ms": {
                            s: float(v) for s, v in cpu_res["stage_ms"].items()
                        },
                        "total_ms": float(cpu_res["total_ms"]),
                        "wall_ms": wall_s * 1e3,
                        "cores_used": cores,
                        "n": [int(v) for v in cpu_res["n"]],
                    }
                reset_cpu_caches()

                record = {
                    "frame": frame_i,
                    "index": frame["index"],
                    "token": token,
                    "scene": frame["scene"],
                    "num_points": num_points,
                    "area": float((side * PILLAR_SIZE) ** 2),
                    "target": target,
                    "side": int(side),
                    "n_full": n_full,
                    "n_outer": n_outer,
                    "gpu": gpu_entry,
                    "cpu": cpu_entries,
                }

                # Correctness check on the undropped case for the first frames.
                if frame_i < args.check_frames and k == 0:
                    gpu_chk = run_gpu_stages(
                        backbone,
                        features,
                        coords,
                        (GRID, GRID),
                        repeats=1,
                        collect=True,
                    )
                    torch.set_num_threads(threads[-1])
                    reset_cpu_caches()
                    cpu_chk = run_cpu_stages(
                        backbone,
                        features.cpu(),
                        coords.cpu(),
                        (GRID, GRID),
                        collect=True,
                    )
                    reset_cpu_caches()
                    widths = [GRID, GRID // 2, GRID // 4, GRID // 8]
                    record["check"] = {
                        f"stage{i + 1}": compare_stage(
                            gpu_chk["stage_outputs"][i],
                            cpu_chk["stage_outputs"][i],
                            widths[i],
                        )
                        for i in range(4)
                    }

                records.append(record)
                fh.write(json.dumps(record) + "\n")
                fh.flush()

            elapsed = time.time() - start
            done = frame_i + 1
            eta = elapsed / done * (len(manifest) - done)
            print(
                f"[{done}/{len(manifest)}] {token[:12]} n_full={n_full} "
                f"gpu={records[-1]['gpu']['total_ms']:.1f}ms "
                f"cpu{threads[-1]}={records[-1]['cpu'][str(threads[-1])]['total_ms']:.0f}ms "
                f"elapsed={elapsed:.0f}s eta={eta:.0f}s"
            )

    with open(os.path.join(args.out_dir, "run_meta.json"), "w") as f:
        json.dump(
            {
                "cfg": args.cfg,
                "ckpt": args.ckpt,
                "threads": threads,
                "gpu_reps": args.gpu_reps,
                "seed": args.seed,
                "frames": len(manifest),
                "anchors_m2": list(ANCHORS_M2),
                "pillar_size": PILLAR_SIZE,
                "grid": GRID,
                "power_mode": pmode,
            },
            f,
            indent=2,
        )

    if n_targets:
        print_target_summary(records, thread_strs)
    else:
        print_summary(records, thread_strs)

    checks = [rec["check"] for rec in records if "check" in rec]
    if checks:
        print("\nCPU/GPU correctness (undropped, last thread count)")
        for stage in STAGES:
            coords_ok = all(c[stage]["coords_equal"] for c in checks)
            max_rel = max(c[stage].get("max_rel_diff", float("nan")) for c in checks)
            max_abs = max(c[stage].get("max_abs_diff", float("nan")) for c in checks)
            print(
                f"  {stage}: coords_equal={coords_ok} "
                f"max_abs={max_abs:.3e} max_rel={max_rel:.3e}"
            )

    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
