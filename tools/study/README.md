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

## mural_plus (adaptive densification) and comparison methods

`MURAL_PLUS.md` describes the runtime method: per-stage eligibility and a
per-resolution action space derived from calibration, an end-to-end WCET table
per config, and the scheduler that picks the finest feasible resolution +
densification suffix.

Current scripts:
- `calibrate_method.py` — built-in timing calibration for PillarNetOpt
  baselines (DCO on), PillarNetVALO and MURAL method 18 (WS + DCO).
- `calibrate_plus.py` — mural_plus eligibility, shape tables, canonical bounds,
  `tail_wcet`, and `glue_ms`.
- `validate_ds.py` — prediction check for both arms.
- `sweep_deadlines.py` — MURAL vs mural_plus deadline sweep.
- `sweep_methods.py` — deadline sweep for PillarNet 0.100/0.128/0.200,
  PillarNetVALO, MURAL method 18 (WS + DCO), and the three-baseline switching method.

Current result artifacts:
- `sweep_m6/` — optimized MURAL / mural_plus full-val sweep (`rows.json`,
  logs, `eval_dict_*.json`).
- `sweep_methods/` — comparison methods full-val sweep.
- `results_comparison.csv` — long-form results table for all methods.
- `results_map_vs_deadline.png`, `results_nds_vs_deadline.png` — deadline plots.

Entry point: `tools/runme.sh` (`calib`, `plus`, `validate`, `sweep`).

## Reproducing the results

Run from `MURAL/tools`. All runs use the `mural:jp72-orin` container on
`pmode_0002`, fp32 (no TF32), train split for calibration (`CALIBRATION=1`) and
val split for evaluation (`CALIBRATION=0`). TRT engines are built automatically
on first use if absent. Calibration skips data collection when the target JSON
already exists; remove that JSON first if a forced re-collection is wanted.

### MURAL (m6) and mural_plus

```bash
USE_DOCKER=1 PMODE=pmode_0002 ./runme.sh calib     # MURAL _m6_ timing JSONs
USE_DOCKER=1 PMODE=pmode_0002 ./runme.sh plus      # action space/tables + bounds + tail_wcet + glue
USE_DOCKER=1 PMODE=pmode_0002 ./runme.sh validate  # plus arm prediction check
USE_DOCKER=1 PMODE=pmode_0002 DEADLINES=275,225,175,125,100,75 ./runme.sh sweep
```

`./runme.sh validate` checks the plus arm by default; for the MURAL arm run
`study/validate_ds.py --calib calib_files/mural_plus_mural_p0100_0128_0200_m6_pmode_0002.json --arm mural --frames 60`
inside the same container image.

### Comparison methods (PillarNet baselines, VALO, MURAL m18, multi-baseline)

A shell helper matching `runme.sh`’s container flags:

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
```

Calibrate the five methods (outputs in `calib_files/` and TRT engines in
`deploy_files/trt_engines/pmode_0002/`). PillarNet baselines and MURAL m18 use
DCO (`OPTIMIZE_ATTR_CONVS: True`); the calibration manifest is 75 scenes x 5 =
375 frames for all except VALO, which uses 75 scenes x 10 = 750 samples with one
tile configuration per sample:

```bash
run_docker 1 study/calibrate_method.py --cfg cfgs/nuscenes_models/pillarnet0100.yaml --ckpt ../models/pillarnet0100_e20.pth
run_docker 1 study/calibrate_method.py --cfg cfgs/nuscenes_models/pillarnet0128.yaml --ckpt ../models/pillarnet0128_e20.pth
run_docker 1 study/calibrate_method.py --cfg cfgs/nuscenes_models/pillarnet0200.yaml --ckpt ../models/pillarnet0200_e20.pth
run_docker 1 study/calibrate_method.py --cfg cfgs/nuscenes_models/valo_pillarnet_0100.yaml --ckpt ../models/pillarnet0100_e20.pth --method 5
TILE_DROP=0 run_docker 1 study/calibrate_method.py --cfg cfgs/nuscenes_models/mural_pillarnet_0100_0128_0200.yaml --ckpt ../models/mural_pillarnet_0100_0128_0200_e20.pth --method 18
```

`PillarNetMultiBaseline` reuses the three `PillarNetOpt_p0{100,128,200}` JSONs
and loads all three checkpoints; it needs no extra calibration file.

Run the comparison sweeps (resumable; rows are appended to
`study/sweep_methods/rows.json`):

```bash
PMODE=pmode_0002 python3 -u study/sweep_methods.py --runner docker \
  --deadlines 275,225,175,125,100,75 \
  --methods pillarnet0100,pillarnet0128,pillarnet0200,pillarnetvalo,mural_m18,pillarnetmulti
```

### Regenerating the CSV and plots

From `MURAL/tools/study` (needs `matplotlib`):

```bash
python3 make_comparison.py
```

This reads `sweep_m6/rows.json` and `sweep_methods/rows.json` and rewrites
`results_comparison.csv`, `results_map_vs_deadline.png`, and
`results_nds_vs_deadline.png`.
