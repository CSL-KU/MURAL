#!/usr/bin/env python3
"""Deadline sweep: MURAL (dynamic scheduler, sparse) vs mural_plus (dynamic +
densification), evaluated with abort-on-miss / buffered detections.

Runs the full val split for each deadline and arm, then collects mAP / NDS, the
chosen-resolution distribution, miss rate and late-time p99. Resumable: a run
whose metrics_summary.json exists is skipped.

Two execution modes:
  --runner direct   python3 test.py (this environment; default)
  --runner docker   docker run <image> (needs `sg docker`)

Usage (from anywhere):
    python3 tools/study/sweep_deadlines.py --deadlines 275,225,175,125,75 \
        --calib tools/calib_files/mural_plus_<model>_<pmode>.json
"""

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
OUTPUT_TPL = (
    "{repo}/MURAL/output/nuscenes_models/mural_pillarnet_0100_0128_0200/"
    "default/eval/epoch_20/val/{tag}/final_result/data/metrics_summary.json"
)
CFG = "cfgs/nuscenes_models/mural_pillarnet_0100_0128_0200.yaml"
CKPT = "../models/mural_pillarnet_0100_0128_0200_e20.pth"
IDLE_CONTAINER = "d18ddeb91f6e"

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


def clean_stale_containers():
    out = subprocess.run(
        ["bash", "-lc", "sg docker -c 'docker ps -q --filter ancestor=mural:jp72-orin'"],
        capture_output=True, text=True).stdout.split()
    for cid in out:
        if cid != IDLE_CONTAINER:
            print(f"[preflight] killing stale container {cid}", flush=True)
            subprocess.run(["bash", "-lc", f"sg docker -c 'docker kill {cid}'"],
                           capture_output=True)


def run(deadline_ms: int, arm: str, calib: str, out_dir: str,
        runner: str, image: str):
    tag = f"{arm}_dl{deadline_ms}"
    log = os.path.join(out_dir, f"run_{tag}.log")
    env = dict(BASE_ENV)
    env["PMODE"] = os.environ.get("PMODE", "pmode_0002")
    if runner == "docker":
        # engine dirs live in the mounted repo, not at the host path
        env["DENSE_TRT_DIR"] = "/root/anytime/MURAL/trt_engines"
        env["TAIL_TRT_DIR"] = "/root/anytime/MURAL/trt_engines"
    # Both arms use the same tail cost model; MURAL only disables the suffix
    # search, so densification is the only difference.
    calib_seen = (calib.replace(REPO_ROOT, "/root/anytime")
                  if runner == "docker" else calib)
    env["MURAL_TAIL_CALIB"] = calib_seen
    env["MURAL_PLUS_CALIB"] = calib_seen
    if arm == "mural_plus":
        env["MURAL_PLUS"] = "1"
    args = [
        "test.py", "--cfg_file", CFG, "--batch_size", "1", "--workers", "0",
        "--ckpt", CKPT, "--eval_tag", tag,
        "--set", "MODEL.DEADLINE_SEC", f"{deadline_ms / 1000.0}",
    ]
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

    # The eval dict is written with a timestamp, not the tag; keep a copy so a
    # later run can never be paired with the wrong arms' metrics.
    dicts = sorted(glob.glob(f"{REPO_ROOT}/MURAL/tools/eval_dict_*.json"),
                   key=os.path.getmtime)
    if dicts:
        shutil.copy(dicts[-1], os.path.join(out_dir, f"eval_dict_{tag}.json"))


def collect(tag: str, out_dir: str) -> dict:
    path = OUTPUT_TPL.format(repo=REPO_ROOT, tag=tag)
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        m = json.load(f)
    m = m.get("results", m)
    row = {"mAP": m.get("mean_ap"), "NDS": m.get("nd_score")}

    tagged = os.path.join(out_dir, f"eval_dict_{tag}.json")
    dicts = [tagged] if os.path.isfile(tagged) else sorted(
        glob.glob(f"{REPO_ROOT}/MURAL/tools/eval_dict_*.json"),
        key=os.path.getmtime)
    if dicts:
        with open(dicts[-1]) as f:
            d = json.load(f)
        diffs = d.get("deadline_diffs", [])
        row["frames"] = len(diffs)
        row["misses"] = int(d.get("deadlines_missed", 0))
        row["miss_rate"] = (row["misses"] / row["frames"]) if row["frames"] else None
        late = sorted(x for x in diffs if x > 0)
        row["late_ms_p99"] = (late[int(0.99 * (len(late) - 1))] * 1000.0
                              if late else 0.0)
        if "mural_plus" in d:
            from collections import Counter
            c = Counter(
                "res{}:{}".format(x["res_idx"],
                                  "+".join(map(str, x["suffix"])) or "sparse")
                for x in d["mural_plus"]
            )
            row["choices"] = dict(sorted(c.items()))
        else:
            sel = d.get("resolution_selections")
            if isinstance(sel, list):
                row["choices"] = {f"res{i}": int(v) for i, v in enumerate(sel) if v}
            elif isinstance(sel, dict):
                row["choices"] = sel
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--deadlines", default="275,225,175,125,75")
    p.add_argument("--arms", default="mural,mural_plus")
    pmode = os.environ.get("PMODE", "pmode_0002")
    p.add_argument(
        "--calib",
        default=f"{REPO_ROOT}/MURAL/tools/calib_files/"
                f"mural_plus_mural_p0100_0128_0200_m6_{pmode}.json")
    p.add_argument("--out", default=f"{REPO_ROOT}/MURAL/tools/study/sweep_m6")
    p.add_argument("--runner", choices=["direct", "docker"], default="direct")
    p.add_argument("--image", default="mural:jp72-orin")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows_path = os.path.join(args.out, "rows.json")
    rows = json.load(open(rows_path)) if os.path.isfile(rows_path) else {}

    for dl in [int(v) for v in args.deadlines.split(",")]:
        for arm in args.arms.split(","):
            tag = f"{arm}_dl{dl}"
            if os.path.isfile(OUTPUT_TPL.format(repo=REPO_ROOT, tag=tag)):
                print(f"[skip] {tag}", flush=True)
                continue
            if args.runner == "docker":
                clean_stale_containers()
            t0 = time.time()
            print(f"[run ] {tag} ...", flush=True)
            run(dl, arm, args.calib, args.out, args.runner, args.image)
            print(f"[done] {tag} in {(time.time() - t0) / 60:.1f} min", flush=True)
            row = collect(tag, args.out)
            if row:
                rows[tag] = {"deadline_ms": dl, "arm": arm, **row}
                with open(rows_path, "w") as f:
                    json.dump(rows, f, indent=2)

    print("\n== sweep ==")
    print(f"{'deadline':>9} {'arm':>11} {'mAP':>8} {'NDS':>8} {'miss%':>7} {'late99':>7}  choices")
    for _, r in sorted(rows.items(),
                       key=lambda kv: (kv[1]["deadline_ms"], kv[1]["arm"])):
        mr = 100.0 * (r.get("miss_rate") or 0.0)
        print(f"{r['deadline_ms']:>9} {r['arm']:>11} {r['mAP']:>8.4f} "
              f"{r['NDS']:>8.4f} {mr:>6.1f}% {r.get('late_ms_p99', 0.0):>6.0f}  "
              f"{r.get('choices', '')}")


if __name__ == "__main__":
    main()
