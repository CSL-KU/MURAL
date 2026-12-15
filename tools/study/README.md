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
commands. Raw records are in `results_trt75_opt/` (final) and `results_trt75/`
(same frames, before the engine/plumbing optimizations).

## mural_plus (adaptive densification)

`MURAL_PLUS.md` describes the runtime method: per-stage eligibility and a
per-resolution action space derived from calibration, an end-to-end WCET table
per config, and the scheduler that picks the finest feasible resolution +
densification suffix. Calibrate with `study/calibrate_mural_plus.py`, run with
`MURAL_PLUS=1 MURAL_PLUS_CALIB=...`.
