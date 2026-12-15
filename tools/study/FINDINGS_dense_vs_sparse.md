# Dense emulation vs sparse convolution in the PillarNet backbone

Status: study complete, revised after the plan-A optimizations. Numbers below come
from `tools/study/results_trt75_v4/` (7,200 evaluations; reproduces the earlier
`results_trt75_opt/` run within 0.3% on every stage).

## Question

For each sparse-backbone stage (conv1..conv4) and each of the model's six
pillar resolutions, is it faster to run the stage with spconv or to emulate it
with dense convolutions on the GPU?

## Method

- **Model**: MURAL `mural_pillarnet_0100_0128_0200_e20.pth`, resolutions
  `0.100, 0.110, 0.128, 0.152, 0.200, 0.267` m (1/3/5 are BN-interpolated).
- **Data**: nuScenes trainval, `CALIBRATION=1` (train split). All **75 train
  scenes** (val is a disjoint 75 scenes). 4 evenly spaced frames per scene =
  **300 frames**.
- **Precision**: **fp32 for both paths**. `torch.backends.cuda.matmul.allow_tf32
  = False`, `torch.backends.cudnn.allow_tf32 = False`,
  `spconv.constants.SPCONV_ALLOW_TF32 = False`. No TF32, no FP16, no Winograd.
- **Dense path**: bounding-box crop of the active pillars (plus 1-cell pad,
  rounded up to a multiple of 8), with the active mask carried through every
  conv/BN/ReLU and downsampled after the strided 3x3 transition.
- **Dense acceleration**: TensorRT, fp32, one **dynamic-shape engine per stage**
  (H,W in [16, grid]). Features and mask are **two separate inputs** (no host
  concatenation); the per-resolution BN scale/shift are runtime inputs, so one
  engine per stage serves all six resolutions. Engine filenames include a digest
  of the convolution weights baked into the graph, so changing the checkpoint
  can never silently reuse an old engine.
- **Sparse path**: spconv, fp32, same modules/weights as the model.
- **What is timed**: the dense number is the **engine call only** (the dense
  convolution). Densification is excluded: in the real pipeline the backbone is
  dense from that point on, so one densify pass is inherent and is not part of
  the sparse-vs-dense choice. Wall-clock per call is also recorded; it is
  0.1-0.2 ms above the event time, i.e. host overhead is now negligible.
- Times are medians over 300 frames, measured with CUDA events; sparse includes
  rulebook construction.

Correctness: the dense output is numerically equivalent to sparse at the active
sites. Coordinate sets matched on **7,200 / 7,200** stage evaluations. Mean
|Δ| = 1.8e-4 (conv1), 4.4e-5 (conv2), 2.8e-5 (conv3), 2.2e-5 (conv4), which is
fp32 summation-order noise.

## Results — median ms per stage (sparse / dense engine)

| res (m) | conv1 | conv2 | conv3 | conv4 |
|---:|---:|---:|---:|---:|
| 0.100 | 8.86 / 86.52 | 16.38 / 70.62 | 21.02 / 34.22 | **31.01 / 27.53** |
| 0.110 | 8.25 / 73.23 | 14.94 / 59.60 | 19.06 / 28.71 | **27.89 / 23.13** |
| 0.128 | 7.18 / 53.23 | 12.48 / 43.57 | 15.81 / 21.47 | **23.60 / 17.13** |
| 0.152 | 6.28 / 38.50 | 10.54 / 31.95 | 13.27 / 15.63 | **19.34 / 12.75** |
| 0.200 | 5.01 / 22.30 | 8.35 / 18.45 | **10.02 / 9.52** | **13.93 / 7.60** |
| 0.267 | 4.47 / 13.00 | 7.05 / 10.90 | **8.29 / 5.73** | **11.73 / 4.95** |

Speedup (sparse/dense); >1 = dense faster:

| res (m) | conv1 | conv2 | conv3 | conv4 |
|---:|---:|---:|---:|---:|
| 0.100 | 0.10 | 0.23 | 0.61 | **1.13** |
| 0.110 | 0.11 | 0.25 | 0.66 | **1.21** |
| 0.128 | 0.13 | 0.29 | 0.74 | **1.38** |
| 0.152 | 0.16 | 0.33 | 0.85 | **1.52** |
| 0.200 | 0.22 | 0.45 | **1.05** | **1.83** |
| 0.267 | 0.34 | 0.65 | **1.45** | **2.37** |

- Dense wins **conv4 at every resolution**, 1.13x .. 2.37x.
- Dense wins **conv3 from 0.200 m upward** (1.05x .. 1.45x); at 0.152 m it is
  close (0.85x).
- conv1/conv2 are 3-10x slower dense: 32/64-channel convolutions cannot amortize
  the empty cells in the crop. A fully dense backbone is never faster.

## Effect of the plan-A optimizations

The same 300 frames and engines before ("v1", `results_trt75/`) and after
(`results_trt75_opt/`). Changes: separate mask input (no per-call `cat`), profile
minimum 16 instead of 64 (no zero-padding of narrow crops), `opt_shape` at
0.75 x max instead of max/2, BN scale/shift cached per (stage, resolution),
lean executor with shape/address caching and no per-call output allocation,
crops rounded to multiples of 8, contiguous transpose in `densify`.

| res (m) | conv1 | conv2 | conv3 | conv4 |
|---:|---:|---:|---:|---:|
| 0.100 | 1.05 | 1.03 | 1.04 | 1.04 |
| 0.128 | 1.05 | 1.04 | 1.06 | 1.06 |
| 0.200 | 1.06 | 1.06 | 1.11 | 1.15 |
| 0.267 | 1.12 | 1.11 | 1.18 | 1.22 |

The gain grows as the crop shrinks because fixed per-call and padding costs were
a larger share of the stage. An A/B of two tactic variants (`opt = 0.75 x max`
vs `opt = 64` on identical crops) showed <3% difference, so only one engine per
stage is kept.

## Why: dense is flat, sparse scales

p10 / p50 / p90 (ms):

| res | stage | sparse | dense |
|---:|---:|---:|---:|
| 0.100 | conv4 | 21.1 / 31.0 / 41.9 | 20.6 / 27.5 / 28.4 |
| 0.100 | conv3 | 13.2 / 21.0 / 30.1 | 25.6 / 34.2 / 35.9 |
| 0.267 | conv4 | 11.8 / 13.9 / 17.6 | 5.9 / 7.6 / 7.7 |
| 0.267 | conv3 | 7.2 / 8.3 / 9.9 | 4.7 / 5.7 / 5.8 |

Sparse time scales with the number of active pillars (~2x p10->p90); dense is
nearly constant because the bounding box is almost always full. Dense therefore
ties on sparse frames and wins on pillar-heavy frames, so the medians understate
its benefit on busy frames.

## Is dense faster *for a given input*?

Yes for conv3, no for conv4 (at 0.200 m). Dense cost tracks the **bbox area**
(correlation 0.993), sparse cost tracks the **pillar count** (0.96), so the
winner is a function of occupancy:

| 0.200 m | sparse p50 | dense p50 | dense faster on |
|---|---:|---:|---:|
| conv1 | 5.04 | 22.30 | 0% |
| conv2 | 8.36 | 18.46 | 0% |
| conv3 | 10.14 | 9.51 | **76%** |
| conv4 | 13.94 | 7.62 | **100%** |

conv3 win rate by pillar quintile (300 frames):

| stage-3 input pillars | sparse p50 | dense p50 | win rate |
|---|---:|---:|---:|
| 3.9k-6.3k | 8.17 | 8.90 | 30% |
| 6.3k-8.3k | 8.86 | 9.01 | 55% |
| 8.3k-10.2k | 10.14 | 9.49 | 97% |
| 10.2k-12.0k | 11.11 | 9.59 | 100% |
| 12.0k-22.4k | 12.95 | 9.61 | 100% |

The 50% crossover is at **~6.5k pillars** (sparse ~8.45 ms). So the decision rule
at 0.200 m is simply: dense conv4 always, dense conv3 when the frame has more
than ~6.5k stage-3 pillars (≈75% of frames).

The **whole backbone still prefers dense on every frame**, because conv4's margin
covers conv3's occasional loss:

| 0.200 m, engine-only sums | dense faster | saving min / median / max |
|---|---:|---:|
| mix4 (dense conv4) | 100% | 10.8% / 19.4% / 25.8% |
| mix34 (dense conv3+4) | 100% | 7.7% / 23.0% / 39.2% |

At 0.267 m the crossover has moved below the observed range: conv3 and conv4
are dense-faster on 100% of frames (mix34 saves 17.1-46.1%).

## In-model backbone timing (includes densify and paste)

`tools/study/bench_mixed_pipeline.py` times `forward_up_to_dense` directly, so it
includes the densify at the merge point and the paste into the full grid - the
cost the detector actually pays. 8 frames, median ms:

| res (m) | sparse | mix4 | save | mix34 | save |
|---:|---:|---:|---:|---:|---:|
| 0.128 | 54.10 | 51.53 | 4.8% | 58.37 | -7.9% |
| 0.152 | 45.28 | 41.69 | 7.9% | 45.50 | -0.5% |
| 0.200 | 34.83 | 29.83 | 14.4% | 29.89 | 14.2% |
| 0.267 | 29.04 | 23.81 | 18.0% | 21.68 | 25.3% |

This is 1-3 percentage points below the engine-only sums, which is the merge
cost (one densify + one paste). It is the number to use for scheduling.

## Mixed pipeline

Merge points that keep the rest of the network unchanged:

- **mix4**: sparse conv1-3, then densify the stride-4 map, run dense conv4, feed
  the resulting `x_conv4` to the unchanged dense backbone.
- **mix34**: also replace conv3 (densify the stride-2 map first).

| res (m) | sparse chain | mix4 | saving | mix34 | saving |
|---:|---:|---:|---:|---:|---:|
| 0.100 | 77.28 | 73.79 | 4.5% | 86.99 | -12.6% |
| 0.110 | 70.14 | 65.38 | 6.8% | 75.03 | -7.0% |
| 0.128 | 59.07 | 52.60 | 11.0% | 58.26 | 1.4% |
| 0.152 | 49.44 | 42.84 | 13.3% | 45.21 | 8.6% |
| 0.200 | 37.31 | 30.98 | 17.0% | 30.48 | 18.3% |
| 0.267 | 31.55 | 24.76 | 21.5% | 22.21 | 29.6% |

Recommendation: **mix4 at every resolution**; add conv3 to the dense part only
from 0.200 m upward. The saving is small at 0.100-0.128 m, so there the sparse
chain is a reasonable default.

## Bounding-box note

Measured active extents (median over frames): y ≈ 0.98-1.00, x ≈ 0.86-0.89,
area ≈ 0.93-0.97. Cropping along y saves nothing; bbox is not what makes dense
win - throughput of a 256-channel 3x3 conv is.

## End-to-end validation: detection scores

The mixed path was run through the real detector, not just the stage harness. Both
configurations use the same checkpoint, the same frames and the same flags; only
`DENSE_FROM_STAGE` differs (unset vs `3`).

- **Split**: full nuScenes **val** (75 scenes, **5,823 samples**), `CALIBRATION=0`.
- **Resolution**: fixed 0.100 m (`FIXED_RES_IDX=0`); deadline-based resolution
  selection is bypassed.
- **Metric**: nuScenes detection (cvpr_2019) on the devkit, mAP and NDS.
- **Pipeline**: sparse conv1-2, densify the stride-4 map, dense TRT conv3 and
  conv4, paste the crop into the full-grid `x_conv4`, then the unchanged dense
  backbone and head.
- **Runtime**: 0.209 s/sample (sparse) and 0.215 s/sample (mixed) at 0.100 m,
  end to end including the dense head. At this resolution the mixed backbone is
  ~10 ms slower (see the table above); the pipeline is dominated by the dense
  head and post-processing.

| metric | sparse | mixed | Δ |
|---|---:|---:|---:|
| **mAP** | 0.591643 | 0.591580 | **-6.3e-05** |
| **NDS** | 0.670918 | 0.670886 | **-3.2e-05** |
| trans_err (m) | 0.2908 | 0.2908 | +2.7e-05 |
| scale_err (m) | 0.2515 | 0.2516 | +8.9e-06 |
| orient_err (rad) | 0.3487 | 0.3487 | -5.4e-06 |
| vel_err (m/s) | 0.1886 | 0.1886 | -2.4e-05 |
| attr_err | 0.1694 | 0.1694 | -3.4e-06 |
| recall@0.3 m | 0.765963 | 0.766027 | +6.4e-05 |
| avg predicted objects | 40.675 | 40.673 | -0.002 |

Per-class AP differs by at most 9.9e-4 (largest: motorcycle @0.5 m, -9.9e-4;
most classes are within 1e-4). This is the level expected from a handful of
detections flipping around the score threshold, and matches the feature-level
noise (max |Δ| 2.3e-3, mean |Δ| ~1e-5 on `x_conv4_out`). The sparse baseline was
run twice with identical flags and reproduced bit-identical metrics, so the
comparison is not confounded by the eval switches below.

Reproduction:

```bash
export NUSC_SPLIT=trainval CALIBRATION=0 FIXED_RES_IDX=0 PMODE=pmode_0000 \
       OMP_NUM_THREADS=2 SINGLE_STREAM=1 SERIAL_GENBOX=1 SERIAL_FORECAST=1
python3 test.py --cfg_file cfgs/nuscenes_models/mural_pillarnet_0100_0128_0200.yaml \
    --batch_size 1 --workers 0 --ckpt ../models/mural_pillarnet_0100_0128_0200_e20.pth \
    --eval_tag sparse_res0
DENSE_FROM_STAGE=3 python3 test.py ... --eval_tag mix34_res0
python3 study/compare_eval_metrics.py \
    output/.../sparse_res0/final_result/data/metrics_summary.json \
    output/.../mix34_res0/final_result/data/metrics_summary.json
```

Two integration details matter for exactness and are easy to get wrong:

1. A single densify feeding **k** strided stages needs its crop origin aligned to
   **2^k** and **2^k** cells of padding. With k=2 and align/pad 2, stage 4's
   stride-2 windows were offset by one cell and the last output row was clipped.
2. The dense tail is disabled automatically when the backbone is asked to record
   layer timing/indices (calibration), so the anytime calibration path still uses
   the original sparse code.

Eval-only switches added for this run (all numerically identical to the default):

- `SERIAL_GENBOX=1`: the scripted head's per-head `torch.jit.fork` tasks
  intermittently deadlock with the CUDA allocator (futex, 0% CPU, after a random
  number of frames). Running the heads serially avoids it.
- `SERIAL_FORECAST=1`: same for `forecaster.fork_forward_1tile` + `torch.jit.wait`.
- `SINGLE_STREAM=1`: runs the model on the default stream.

## Caveats

- Power mode `pmode:0002`; the repo's stored calibration JSONs are `pmode:0000`,
  so absolute times are not directly comparable across them.
- Resolutions 0.110 / 0.152 / 0.267 use interpolated BN statistics (method 6
  `RI`); timings are valid, accuracy at those resolutions is synthetic.
- The dense number is the TRT engine call. Adding one densify pass at the merge
  point (inherent to the architecture, not to the dense-vs-sparse choice) costs
  ~2-5 ms at 0.100 m and ~1-2 ms at 0.267 m.
- The earlier "18 scenes" observation was 18 **logs** (nuScenes filenames use
  the log id); the infos contain the full 75/75 disjoint scene split. Data is
  complete (331,886/331,886 LIDAR files).
- TRT engines accept H,W >= 16; crops are rounded up to multiples of 8 so buffer
  shapes repeat across frames.
- An fp32-only comparison: changing precision (TF32/FP16) or algorithm
  (Winograd) would not be a like-for-like measurement of sparse vs dense.

## Reproduction

```bash
cd MURAL/tools
export NUSC_SPLIT=trainval CALIBRATION=1
. ./env.sh
# engines are cached in study/trt_engines; delete them to rebuild
python3 study/bench_dense_vs_sparse.py --manifest ./study/results_trt75/frame_manifest.json \
    --frames 0 --trt --skip-pytorch-dense --out-dir ./study/results_trt75_v4
python3 study/summarize_dense.py study/results_trt75_v4/dense_vs_sparse.jsonl --spread
python3 study/winrate_dense.py study/results_trt75_v4/dense_vs_sparse.jsonl --res 4
```

Full pass (all ~78 frames/scene, ~5,819 frames): replace the manifest with
`--rebuild-manifest --per-scene 78`; expected ~3 h, mainly for p95/p99 tails.

## Files

- `pcdet/models/backbones_3d/dense_emulate.py` - masked dense stage (PyTorch)
- `pcdet/models/backbones_3d/dense_trt.py` - dynamic-shape TRT engines
- `tools/study/bench_dense_vs_sparse.py` - sweep harness
- `tools/study/summarize_dense.py` - tables/spread
- `tools/study/winrate_dense.py` - per-input win rates / crossover for one resolution
- `tools/study/bench_mixed_pipeline.py` - in-model backbone timing (sparse vs mix4/mix34)
- `tools/study/check_mixed_equivalence.py` - `x_conv4_out` sparse-vs-mixed check
- `tools/study/check_mixed_stages.py` - per-stage check inside the real modules
- `tools/study/compare_eval_metrics.py` - mAP/NDS diff of two eval runs
- `tools/study/results_trt75_v4/` - 7,200 records, final
- `tools/study/results_trt75_opt/` - 7,200 records, plan A (same numbers)
- `tools/study/results_trt75/` - 7,200 records, same frames before plan A
- `tools/study/results_fp32/` - PyTorch fp32 full-grid baseline
- `tools/study/trt_engines/` - cached fp32 engines (`*_2in_*`)
