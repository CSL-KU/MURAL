#!/usr/bin/env python3
"""Deadline sweep for the comparison methods (PillarNet baselines, VALO,
MURAL method 10) using the same test.py protocol as sweep_deadlines.py."""
from __future__ import annotations

import argparse
import glob
import json
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parents[3])
TOOLS = f"{REPO_ROOT}/MURAL/tools"
IDLE_CONTAINER = "d18ddeb91f6e"

METHODS = {
    "pillarnet0100": {
        "cfg": "cfgs/nuscenes_models/pillarnet0100.yaml",
        "ckpt": "../models/pillarnet0100_e20.pth",
        "cfg_tag": "pillarnet0100",
        "method": None,
        "tile_drop": None,
    },
    "pillarnet0128": {
        "cfg": "cfgs/nuscenes_models/pillarnet0128.yaml",
        "ckpt": "../models/pillarnet0128_e20.pth",
        "cfg_tag": "pillarnet0128",
        "method": None,
        "tile_drop": None,
    },
    "pillarnet0200": {
        "cfg": "cfgs/nuscenes_models/pillarnet0200.yaml",
        "ckpt": "../models/pillarnet0200_e20.pth",
        "cfg_tag": "pillarnet0200",
        "method": None,
        "tile_drop": None,
    },
    "pillarnetvalo": {
        "cfg": "cfgs/nuscenes_models/valo_pillarnet_0100.yaml",
        "ckpt": "../models/pillarnet0100_e20.pth",
        "cfg_tag": "valo_pillarnet_0100",
        "method": 5,
        "tile_drop": None,
    },
    "mural_m18": {
        "cfg": "cfgs/nuscenes_models/mural_pillarnet_0100_0128_0200.yaml",
        "ckpt": "../models/mural_pillarnet_0100_0128_0200_e20.pth",
        "cfg_tag": "mural_pillarnet_0100_0128_0200",
        "method": 18,
        "tile_drop": "0",
    },
    "pillarnetmulti": {
        "cfg": "cfgs/nuscenes_models/pillarnet_multi.yaml",
        "ckpt": "../models/pillarnet0100_e20.pth",
        "cfg_tag": "pillarnet_multi",
        "method": None,
        "tile_drop": None,
    },
}

BASE_ENV = {
    "NUSC_SPLIT": "trainval",
    "CALIBRATION": "0",
    "DO_EVAL": "1",
    "OMP_NUM_THREADS": "2",
    "SINGLE_STREAM": "1",
    "SERIAL_GENBOX": "1",
    "SERIAL_FORECAST": "1",
    "PYTHONUNBUFFERED": "1",
    "DENSE_TRT_DIR": f"{REPO_ROOT}/MURAL/trt_engines",
    "TAIL_TRT_DIR": f"{REPO_ROOT}/MURAL/trt_engines",
}


def output_tpl(method: str, tag: str) -> str:
    cfg_tag = METHODS[method]["cfg_tag"]
    return (
        f"{REPO_ROOT}/MURAL/output/nuscenes_models/{cfg_tag}/"
        f"default/eval/epoch_20/val/{tag}/final_result/data/metrics_summary.json"
    )


def clean_stale_containers():
    out = subprocess.run(
        ["bash", "-lc", "sg docker -c 'docker ps -q --filter ancestor=mural:jp72-orin'"],
        capture_output=True, text=True).stdout.split()
    for cid in out:
        if cid != IDLE_CONTAINER:
            print(f"[preflight] killing stale container {cid}", flush=True)
            subprocess.run(["bash", "-lc", f"sg docker -c 'docker kill {cid}'"],
                           capture_output=True)


def run(deadline_ms: int, method: str, out_dir: str, runner: str, image: str):
    spec = METHODS[method]
    tag = f"{method}_dl{deadline_ms}"
    log = os.path.join(out_dir, f"run_{tag}.log")
    env = dict(BASE_ENV)
    env["PMODE"] = os.environ.get("PMODE", "pmode_0002")
    if spec["tile_drop"] is not None:
        env["TILE_DROP"] = spec["tile_drop"]
    if runner == "docker":
        env["DENSE_TRT_DIR"] = "/root/anytime/MURAL/trt_engines"
        env["TAIL_TRT_DIR"] = "/root/anytime/MURAL/trt_engines"
    set_args = ["MODEL.DEADLINE_SEC", f"{deadline_ms / 1000.0}"]
    if spec["method"] is not None:
        set_args += ["MODEL.METHOD", str(spec["method"])]
    args = [
        "test.py", "--cfg_file", spec["cfg"], "--batch_size", "1",
        "--workers", "0", "--ckpt", spec["ckpt"], "--eval_tag", tag,
        "--set", *set_args,
    ]
    before = set(glob.glob(f"{TOOLS}/eval_dict_*.json"))
    start = time.time()
    with open(log, "w") as f:
        if runner == "direct":
            e = os.environ.copy()
            e.update(env)
            subprocess.run(["python3", *args], cwd=TOOLS, env=e,
                           stdout=f, stderr=subprocess.STDOUT, check=False)
        else:
            cmd = [
                "docker", "run", "--rm", "--network", "host", "--runtime", "nvidia",
                "-v", f"{REPO_ROOT}:/root/anytime",
                "-v", "/var/lib/nvpmodel/status:/var/lib/nvpmodel/status",
                "--ipc=host", "-w", "/root/anytime/MURAL/tools", image,
                "python3", "-u", *args,
            ]
            for k, v in env.items():
                cmd[cmd.index("-w"):cmd.index("-w")] = ["-e", f"{k}={v}"]
            subprocess.run(["sg", "docker", "-c", shlex.join(cmd)],
                           stdout=f, stderr=subprocess.STDOUT, check=False)
    dicts = [p for p in glob.glob(f"{TOOLS}/eval_dict_*.json")
             if os.path.getmtime(p) >= start - 2 and p not in before]
    if not dicts:
        dicts = sorted(glob.glob(f"{TOOLS}/eval_dict_*.json"),
                       key=os.path.getmtime)
    if dicts:
        shutil.copy(sorted(dicts, key=os.path.getmtime)[-1],
                    os.path.join(out_dir, f"eval_dict_{tag}.json"))


def collect(deadline_ms: int, method: str, out_dir: str) -> dict:
    tag = f"{method}_dl{deadline_ms}"
    path = output_tpl(method, tag)
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        m = json.load(f)
    m = m.get("results", m)
    row = {"method": method, "deadline_ms": deadline_ms,
           "mAP": m.get("mean_ap"), "NDS": m.get("nd_score")}
    dict_path = os.path.join(out_dir, f"eval_dict_{tag}.json")
    if os.path.isfile(dict_path):
        with open(dict_path) as f:
            d = json.load(f)
        diffs = d.get("deadline_diffs", [])
        row["frames"] = len(diffs)
        row["misses"] = int(d.get("deadlines_missed", 0))
        row["miss_rate"] = (row["misses"] / row["frames"]) if row["frames"] else None
        late = sorted(x for x in diffs if x > 0)
        row["late_ms_p99"] = (late[int(0.99 * (len(late) - 1))] * 1000.0
                              if late else 0.0)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--deadlines", default="275,225,175,125,100,75")
    p.add_argument("--methods", default="pillarnet0100,pillarnet0128,pillarnet0200,pillarnetvalo,mural_m18,pillarnetmulti")
    p.add_argument("--out", default=f"{REPO_ROOT}/MURAL/tools/study/sweep_methods")
    p.add_argument("--runner", choices=["direct", "docker"], default="docker")
    p.add_argument("--image", default="mural:jp72-orin")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows_path = os.path.join(args.out, "rows.json")
    rows = json.load(open(rows_path)) if os.path.isfile(rows_path) else {}
    for method in args.methods.split(","):
        if method not in METHODS:
            raise SystemExit(f"unknown method {method}")
        for dl in [int(v) for v in args.deadlines.split(",")]:
            tag = f"{method}_dl{dl}"
            if os.path.isfile(output_tpl(method, tag)):
                print(f"[skip] {tag}", flush=True)
                continue
            if args.runner == "docker":
                clean_stale_containers()
            t0 = time.time()
            print(f"[run ] {tag} ...", flush=True)
            run(dl, method, args.out, args.runner, args.image)
            print(f"[done] {tag} in {(time.time() - t0) / 60:.1f} min", flush=True)
            row = collect(dl, method, args.out)
            if row:
                rows[tag] = row
                with open(rows_path, "w") as f:
                    json.dump(rows, f, indent=2)
    print("\n== methods sweep ==")
    print(f"{'deadline':>9} {'method':>14} {'mAP':>8} {'NDS':>8} {'miss%':>7} {'late99':>7}")
    for _, r in sorted(rows.items(), key=lambda kv: (kv[1]["deadline_ms"], kv[1]["method"])):
        mr = 100.0 * (r.get("miss_rate") or 0.0)
        print(f"{r['deadline_ms']:>9} {r['method']:>14} {r['mAP']:>8.4f} "
              f"{r['NDS']:>8.4f} {mr:>6.2f}% {r.get('late_ms_p99', 0.0):>7.0f}")


if __name__ == "__main__":
    main()
