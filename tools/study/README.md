# Sparse backbone CPU/GPU study

Measures the PillarNet 0.1 m sparse backbone stages on GPU (spconv) and CPU
(the kernels in `pcdet/ops/cpu_sparse_conv.py`), after dropping a centered
square of pillars of a given area. This is the basis for the dense-central /
sparse-outer design study.

## What it measures

- Frames: a deterministic manifest of train frames (`CALIBRATION=1` forces the
  train split), evenly spaced scenes and frames per scene.
- Per frame, three areas: `0 m^2` (baseline), one random `U(0, 1600) m^2`, and
  one rotating anchor (`100/400/900/1600 m^2`). The region is a centered square
  whose side is rounded to a multiple of 8 pillars.
- Stages: `conv1`, `conv2`, `conv3`, `conv4` of `PillarRes18BackBone8x`
  (stride 2 transitions included), plus the `x_conv4.dense()` time on GPU.
- CPU thread counts are set with `torch.set_num_threads`.

## Correctness

The CPU kernels implement the dense convolution formula at the active output
sites, which matches spconv (verified against the CUDA kernels). The harness
prints a per-stage comparison (coordinate sets + max/mean absolute difference)
for the undropped case on the first `--check-frames` frames. With TF32 enabled
on the GPU the expected mean difference is ~1e-3; differences are model
numerics, not coordinate mismatches.

## Run

```bash
cd MURAL/tools
export NUSC_SPLIT=trainval CALIBRATION=1
. ./env.sh
link_data 250
python3 study/bench_sparse_layers.py --threads 4,8,12 --gpu-reps 3
```

Outputs in `study/results/`:

- `frame_manifest.json` – the exact frames used (reused via `--manifest`)
- `sparse_layer_study.jsonl` – one line per (frame, area)
- `run_meta.json` – config, checkpoint, thread counts, power mode

## Notes

- `CALIBRATION=1` uses whatever train infos exist in the dataset. In the
  current extract the train infos only cover 18 scenes (5819 frames), so the
  manifest samples all available scenes to reach `--target-frames`. When more
  scenes are extracted, re-run and the manifest will pick 75 evenly spaced
  scenes automatically.
- The GPU timings include spconv rulebook construction, i.e. they reflect real
  per-frame latency rather than cached-input inference.
- Power mode is recorded in `run_meta.json`; absolute times are only
  comparable within the same `nvpmodel` mode.
- The container is restricted to 8 CPUs (`sched_getaffinity`), so thread
  counts above 8 oversubscribe and are slower. `torch.set_num_threads` is
  authoritative: it sets the OpenMP pool size even if `OMP_NUM_THREADS` is
  set externally. Measured utilization is ~2.2–3.7 cores at 4 threads and
  ~3.5–6.9 cores at 8 threads (higher with more pillars), i.e. the kernel is
  partly serial/memory-bound. Use 4 and 8 threads; 12 was dropped.

## Dense vs sparse study

`FINDINGS_dense_vs_sparse.md` summarises the sparse-vs-dense stage comparison
(all resolutions, 75 scenes, fp32, dynamic-shape TensorRT engines), with the
speedup matrix, mixed-pipeline savings, spread, caveats, and reproduction
commands.

## MURAL++ (adaptive densification) and comparison methods

`MURAL_PLUS.md` is the method reference: per-stage eligibility and a
per-resolution action space derived from calibration, an end-to-end cost table
per config, and the scheduler that picks the finest feasible resolution +
densification suffix. MURAL++ and MURAL share the same checkpoint, DCO, FRC
forecasting, tile-drop rule, calibration JSON and tail engine; densification of
a sparse-backbone suffix is the only difference.

Current scripts:
- `calibrate_method.py` — built-in timing calibration for PillarNetOpt
  baselines (DCO on) and PillarNetVALO.
- `calibrate_plus.py` — MURAL++ eligibility, shape tables, canonical bounds,
  `tail_wcet`, and `glue_ms`; uses the shared MURAL stage partition.
- `validate_ds.py` — prediction check for both MURAL and MURAL++ arms.
- `sweep_deadlines.py` — MURAL vs MURAL++ deadline sweep (`study/sweep_m6`).
- `sweep_methods.py` — deadline sweep for PillarNet 0.100/0.128/0.200,
  PillarNetVALO, and PillarNetMultiBaseline.

Current result artifacts:
- `sweep_m6/` — MURAL / MURAL++ full-val sweep (`rows.json`, logs,
  `eval_dict_*.json`).
- `sweep_methods/` — comparison methods full-val sweep.
- `results_comparison.csv` — long-form results table (MURAL++, MURAL,
  PillarNetVALO, PillarNetMulti, PillarNet-0.100/0.128/0.200).
- `results_plot1.png` — mAP/NDS vs deadline for MURAL++, MURAL,
  PillarNetVALO, PillarNetMulti.
- `results_plot2.png` — mAP/NDS vs deadline for MURAL++, PillarNetMulti,
  PillarNet-0.100, PillarNet-0.128, PillarNet-0.200.

Entry point: `tools/runme.sh` (`link`, `calib`, `plus`, `validate`, `sweep`).

## Reproducing the results from scratch

Run from `MURAL/tools`. All runs use the `mural:jp72-orin` container on the selected power mode
(`PMODE`, shown as `pmode_0002` in examples; replace it with your mode), fp32
with TF32/FP16 disabled, train split for calibration (`CALIBRATION=1`) and val
split for evaluation (`CALIBRATION=0`).
The shared stage partition is MURAL's grid-homogeneous split: stage 1 =
`conv1` + `conv2` stride conv; stage 2 = `conv2` BN/ReLU + residual blocks +
`conv3` stride conv; stage 3 = `conv3` BN/ReLU + residual blocks + `conv4`
stride conv; stage 4 = `conv4` BN/ReLU + residual blocks + dense conversion.
All methods use DCO (`OPTIMIZE_ATTR_CONVS`), the same shared GenBox/NMS path,
serial forecasting, and lower-p99 bounds. Calibration bounds use 75 scenes x 5
= 375 frames for every method except VALO, which uses 75 scenes x 10 = 750
samples with one cycling tile configuration per sample. TRT engines are built
automatically on first use; engines are fp32 dynamic-shape pmode-specific.

### Prerequisites (verify once before starting)

Run the following from `MURAL/tools`. `ROOT` is the mounted repository root
(`/root/anytime` inside the container).

```bash
cd MURAL/tools
ROOT=$(cd ../.. && pwd)
```

1. **Docker image and GPU access.** Verify the image exists and that the
   container can see the Orin GPU:

```bash
sg docker -c 'docker image inspect mural:jp72-orin >/dev/null && echo "image OK"'
sg docker -c "docker run --rm --runtime nvidia --network host \
  -v $ROOT:/root/anytime -w /root/anytime/MURAL/tools mural:jp72-orin \
  python3 -c 'import torch; print("cuda:", torch.cuda.is_available())'"
```

Expected: `image OK` and `cuda: True`. If `sg docker` fails, fix Docker group
permissions (or prefix commands with `sudo`) before continuing.

2. **No other GPU jobs running.** The timings are only meaningful when the Orin
   is idle and in the requested power mode. Kill stale study containers:

```bash
./study/preflight.sh
```

Expected: `GPU preflight: 0 active mural containers (0 = clean)`.

3. **Dataset is present.** The study expects nuScenes `trainval` infos and the
   prepared 250 ms tables. Check them from inside the container:

```bash
sg docker -c "docker run --rm -v $ROOT:/root/anytime -w /root/anytime/MURAL/tools \
  mural:jp72-orin bash -lc 'ls -ld ../data/nuscenes/v1.0-trainval/nuscenes_infos_10sweeps_{train,val}.pkl ./nusc_tables_and_dicts/250'"
```

If those paths are missing, the dataset has not been linked. With the raw
nuScenes dataset mounted at `/root/anytime/datasets/nuscenes`, run the linking
step once inside the container:

```bash
sg docker -c "docker run --rm --network host --runtime nvidia -v $ROOT:/root/anytime \
  -v /var/lib/nvpmodel/status:/var/lib/nvpmodel/status -w /root/anytime/MURAL/tools \
  mural:jp72-orin bash -lc 'NUSC_SPLIT=trainval ./runme.sh link'"
```

In the current workspace this step is already done; the check should pass
immediately.

4. **Checkpoints are present.** All commands below read checkpoints from
   `../models/`:

```bash
ls -l ../models/pillarnet0100_e20.pth \
      ../models/pillarnet0128_e20.pth \
      ../models/pillarnet0200_e20.pth \
      ../models/mural_pillarnet_0100_0128_0200_e20.pth
```

All four files must exist. They are required by the calibration and sweep
commands below; the container image/plugin build is already handled by the
provided scripts.

5. **Power mode.** `PMODE` must be set for every run, but it does **not** have
   to be `pmode_0002`. The reported results were produced with
   `PMODE=pmode_0002` (8-SM Orin); the commands below use that value as an
   example. To run under another mode, export it once before starting, e.g.
   `export PMODE=<your-nvpmodel-mode>`, then use the same value consistently
   for calibration, validation, and sweeps; do not override it per command.
   Calibration JSONs and pmode-specific TRT engines are named by `PMODE`, and
   TRT engines are built automatically under the new mode. If you switch PMODE
   in the same workspace, use fresh calibration/sweep output dirs (or remove
   old eval outputs) so existing result files from the previous mode are not
   skipped or overwritten.

### Clean slate (optional, for a completely fresh run)

If old calibration JSONs/engines/sweeps exist, remove them first. Files written
inside the container may be root-owned; run the cleanup as root (e.g. through a
container) or `sudo` if `rm` reports permission denied.

```bash
cd MURAL/tools
./study/preflight.sh
rm -f calib_files/*.json
rm -rf ../trt_engines deploy_files/trt_engines deploy_files/onnx_files
rm -rf study/sweep_m6 study/sweep_methods
rm -f study/results_comparison.csv study/results_plot1.png study/results_plot2.png
rm -rf ../output/nuscenes_models/mural_pillarnet_0100_0128_0200/default/eval \
       ../output/nuscenes_models/pillarnet0100/default/eval \
       ../output/nuscenes_models/pillarnet0128/default/eval \
       ../output/nuscenes_models/pillarnet0200/default/eval \
       ../output/nuscenes_models/pillarnet_multi/default/eval \
       ../output/nuscenes_models/valo_pillarnet_0100/default/eval
find . -maxdepth 1 -name 'eval_dict_*.json' -delete
```

### 1. MURAL (m6) and MURAL++

```bash
USE_DOCKER=1 PMODE=pmode_0002 ./runme.sh calib   # MURAL m6 per-resolution JSONs (375 frames, 6 res, builds tail engine)
USE_DOCKER=1 PMODE=pmode_0002 ./runme.sh plus    # MURAL++ eligibility/tables/bounds/tail_wcet/glue (375 frames; builds dense stage engines)
```

`runme.sh plus` runs `study/calibrate_plus.py --per-scene 5` and writes
`calib_files/mural_plus_mural_p0100_0128_0200_m6_pmode_0002.json`. Validate both
arms:

```bash
USE_DOCKER=1 PMODE=pmode_0002 ./runme.sh validate
```

`validate` checks MURAL++ by default. For the MURAL arm run:

```bash
ROOT=$(cd ../.. && pwd)
sg docker -c "docker run --rm --network host --runtime nvidia \
  -e NUSC_SPLIT=trainval -e PMODE=pmode_0002 -e CALIBRATION=0 -e TILE_DROP=1 \
  -e SINGLE_STREAM=1 -e SERIAL_GENBOX=1 -e SERIAL_FORECAST=1 -e OMP_NUM_THREADS=2 \
  -e TAIL_TRT_DIR=/root/anytime/MURAL/trt_engines -e DENSE_TRT_DIR=/root/anytime/MURAL/trt_engines \
  -e CUDA_CACHE_PATH=$HOME/.cuda-cache -e PYTHONUNBUFFERED=1 \
  -v $ROOT:/root/anytime \
  -v /var/lib/nvpmodel/status:/var/lib/nvpmodel/status --ipc=host \
  -w /root/anytime/MURAL/tools mural:jp72-orin \
  python3 -u study/validate_ds.py --calib calib_files/mural_plus_mural_p0100_0128_0200_m6_pmode_0002.json --arm mural --frames 60 --deadlines 275,225,175,125,100,75"
```

### 2. Comparison methods: PillarNet baselines and PillarNetVALO

A matching container helper:

```bash
run_docker() {
  cal=$1; shift
  ROOT=$(cd ../.. && pwd)
  sg docker -c "$(printf '%q ' docker run --rm --network host --runtime nvidia \
    -e NUSC_SPLIT=trainval -e PMODE=pmode_0002 -e CALIBRATION=$cal \
    -e TILE_DROP=${TILE_DROP:-1} -e SINGLE_STREAM=1 -e SERIAL_GENBOX=1 -e SERIAL_FORECAST=1 \
    -e OMP_NUM_THREADS=2 -e CUDA_CACHE_PATH=$HOME/.cuda-cache -e PYTHONUNBUFFERED=1 \
    -e TAIL_TRT_DIR=/root/anytime/MURAL/trt_engines -e DENSE_TRT_DIR=/root/anytime/MURAL/trt_engines \
    -v $ROOT:/root/anytime -v /var/lib/nvpmodel/status:/var/lib/nvpmodel/status \
    --ipc=host -w /root/anytime/MURAL/tools mural:jp72-orin python3 -u "$@")"
}

run_docker 1 study/calibrate_method.py --cfg cfgs/nuscenes_models/pillarnet0100.yaml --ckpt ../models/pillarnet0100_e20.pth
run_docker 1 study/calibrate_method.py --cfg cfgs/nuscenes_models/pillarnet0128.yaml --ckpt ../models/pillarnet0128_e20.pth
run_docker 1 study/calibrate_method.py --cfg cfgs/nuscenes_models/pillarnet0200.yaml --ckpt ../models/pillarnet0200_e20.pth
run_docker 1 study/calibrate_method.py --cfg cfgs/nuscenes_models/valo_pillarnet_0100.yaml --ckpt ../models/pillarnet0100_e20.pth --method 5
```

This produces the three `PillarNetOpt_p0*_pmode_0002.json` JSONs (375 canonical
frames, lower p99) and the VALO JSON (750 samples with cycling tile counts),
plus the DCO/fused TRT engines under `deploy_files/trt_engines/pmode_0002/`
and `trt_engines/`. `PillarNetMultiBaseline` reuses the three baseline JSONs and
all three checkpoints; it needs no extra calibration file. `mural_m18` is not
part of the current comparison.

### 3. Full-val sweeps

MURAL vs MURAL++ (resumable; writes `study/sweep_m6/rows.json`):

```bash
USE_DOCKER=1 PMODE=pmode_0002 DEADLINES=275,225,175,125,100,75 ./runme.sh sweep
```

Comparison methods (resumable; writes `study/sweep_methods/rows.json`):

```bash
cd MURAL/tools
PMODE=pmode_0002 python3 -u study/sweep_methods.py --runner docker \
  --deadlines 275,225,175,125,100,75 \
  --methods pillarnet0100,pillarnet0128,pillarnet0200,pillarnetvalo,pillarnetmulti
```

Each run evaluates the full 5823-frame val split; runs with an existing
`metrics_summary.json` are skipped. Expect several hours in total.

### 4. Regenerate CSV and plots

From `MURAL/tools/study` (needs `matplotlib`):

```bash
python3 make_comparison.py
```

This reads `sweep_m6/rows.json` and `sweep_methods/rows.json`, ignores
`mural_m18`, writes `results_comparison.csv`, and writes the two grouped plots:

- `results_plot1.png`: MURAL++, MURAL, PillarNetVALO, PillarNetMulti
- `results_plot2.png`: MURAL++, PillarNetMulti, PillarNet-0.100,
  PillarNet-0.128, PillarNet-0.200

Each figure has mAP-vs-deadline and NDS-vs-deadline panels; MURAL++ is drawn on
top with a thicker line and higher z-order.
