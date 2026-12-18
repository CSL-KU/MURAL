# mural_plus: densification-aware anytime scheduling

`mural_plus` replaces a suffix of MURAL's sparse 3D backbone with TensorRT dense
convolutions over the bounding box of the active pillars when that is faster
and/or lowers the tail latency. The scheduler chooses both the pillar
resolution and the densification merge point per sample.

This file is the method reference; the implementation notes are in the module
docstrings (`mural_plus.py`, `tail_trt.py`, `dense_trt.py`).

## Fairness invariants

- fp32, no TF32/FP16; same GPU power mode (`PMODE`), same 8-SM Orin.
- Calibrate on the train split, test on val.
- Both arms load the **same** calibration JSON and the **same** tail engine;
  `MURAL_PLUS` only enables the suffix search.
- Both arms use the same tile-drop rule and table (`TILE_DROP=1` by default).
- Forecast stays serial (`SERIAL_FORECAST=1`) for all forecasting methods.
- No safety margins, no guard constants, no fitted dense cost.
- All p99 bounds use `method='lower'` (`tail_wcet`, tables, e2e, baselines).
- Calibration manifest: 75 scenes x 5 = 375 frames for MURAL m6/plus, m18,
  PillarNet 0.100/0.128/0.200; VALO uses 75 scenes x 10 = 750 samples with one
  tile configuration per sample.
- Bounds (`e2e_min_ms`, `e2e_p99_ms`) only from canonical full-range frames.
- Validation compares the prediction with the time left from the scheduling
  point, not end-to-end.
- DCO (`OPTIMIZE_ATTR_CONVS`) is enabled on MURAL method 6/plus, MURAL method
  18 (WS + DCO), PillarNet baselines and PillarNetVALO.
- Every MURAL method uses one dynamic-shape tail engine reused across all of
  its resolutions (no per-resolution MURAL engines). The engine key includes
  the graph signature (DCO/attr-conv mode, topk inclusion, shape profile) and
  the pipeline weight digest.

## Cost model

```
pred(res, case) = vfe_pred(res, npoints)
                + sum(sparse_stage_pred(s) for s before the merge)
                + suffix_ms[first](h_entry, w_entry)   # merge + dense stages
                + tail_ms(H, W_tail)                   # conv5 + B2D + head + topk
                + tail_wcet[res]                       # decode + NMS + post
                + glue_ms[res]                         # measured plumbing
```

- `vfe_pred` / `sparse_stage_pred`: MURAL's existing per-resolution quadratic
  regressions, unchanged.
- `suffix_ms`: measured p99 of `merge + dense stages + paste` for a suffix whose
  first dense stage is `first`. Keyed by the crop shape at that stage's entry
  lattice; measured with a **fully occupied** synthetic crop (one pillar per
  cell), which is the provable worst case for the merge. Exact-cell lookup.
- `tail_ms`: measured p99 of the tail engine, keyed by the tail's actual input
  `(H, W)`. The tail always runs at full BEV height, so a per-case merge-to-end
  table would have to be duplicated per resolution; one shared tail table is
  resolution-free.
- `tail_wcet`: p99 of the content-dependent final phase (decode + NMS + post)
  per resolution, from canonical frames.
- `glue_ms`: measured p99 of the plumbing outside the timed engines (output
  dict conversion, tensor slicing, timer bookkeeping): 1.3–1.9 ms per
  resolution. Calibrated from the same canonical pass by comparing the runtime
  prediction with the measured execution, per-resolution p99 of the residual,
  with the glue term set to zero.
- `case` = merge point: `(1,2,3,4)`, `(2,3,4)`, `(3,4)`, `(4)`, or empty
  (all sparse = MURAL). Only suffixes are allowed.
- Stages follow MURAL's grid-homogeneous split (`bb3d_layer_times`): stage 1 =
  `conv1` + `conv2` stride conv; stage 2 = conv2 post BN/ReLU + conv2 residual
  + `conv3` stride conv; stage 3 = conv3 post BN/ReLU + conv3 residual +
  `conv4` stride conv; stage 4 = conv4 post BN/ReLU + conv4 residual +
  `dense()`. A stage's operations consume one pillar grid level; the strided
  conv at its end changes the pillar count for the next stage. Dense stages
  mirror exactly this partition, so the sparse prefix and dense suffix meet at
  the raw strided-conv output without double-counting any transition conv.

Action space is an output of calibration: merge points whose stages are not
faster when dense are dropped. Empty suffix is always kept.

## Engines

- One dynamic-shape fp32 engine per dense stage (current weights), serving all
  resolutions and crops (`MURAL/trt_engines/stage*_*.engine`).
- One dynamic-shape engine for the whole tail: conv5 + 2D backbone + center-head
  convs + fixed-K topk + sliced attr convs. H and W are dynamic, and the 56
  res-aware BNs are engine inputs, so a single engine serves every resolution
  (`MURAL/trt_engines/tail_dynhw3_<pmode>_<digest>.engine`). It is 1.2–3× faster
  than the eager tail and ~4–6 ms slower than the old per-resolution engines at
  the end-to-end level.
- Engine dirs: `DENSE_TRT_DIR`, `TAIL_TRT_DIR` (both `MURAL/trt_engines`).

## Calibration (`tools/study/calibrate_plus.py`)

Three passes on the train split, `--per-scene 5` (75 scenes × 5 = 375 frames):

1. **Eligibility** (real frames): each sparse stage vs its dense emulation on the
   same frame; produces the action space.
2. **Shape tables** (synthetic, fully occupied): `suffix_ms` for every merge
   point and every admissible crop size (multiples of 8), `tail_ms` for every
   admissible tail shape. Exact cells, p99 over repeated runs.
3. **Canonical pass** (real frames, full range, no repetition): per-(resolution,
   case) execution time from the scheduling point, giving `e2e_min_ms` and
   `e2e_p99_ms`, plus `tail_wcet_ms`.

`--canonical-only` reuses the action space and tables from an existing JSON and
recomputes only the bounds. `--quick` is a code-path smoke test.

One JSON per model/PMODE: `tools/calib_files/mural_plus_<model>_<pmode>.json`,
loaded in test mode for both arms. MURAL's per-resolution regressions stay in
`tools/calib_files/<model>_m7_<pmode>_res*.json` (METHOD 7, forecasting off).

## Runtime

1. Prune resolutions whose densification-aware minimum exceeds the deadline
   (same rule as MURAL; `e2e_p99` is recorded but unused in DS).
2. Fix the sample box once from the pre-VFE points: physical extent → cell bbox
   per resolution; x slice is MURAL's per-resolution `get_minmax_inds` bins.
3. Predict every allowed case of every surviving resolution.
4. Choose the finest resolution with a feasible case, then the densest feasible
   case (longest suffix); fall back to the cheapest case at the coarsest
   resolution.
5. At the merge point (after the sparse prefix, before densify), drop as few
   x bins as needed to meet the deadline, using the actual remaining time. The
   case is never revised; dropped cells are clipped. Minimum one bin.
6. Execute: sparse prefix → densify into the fixed crop → dense stages → paste →
   tail engine → decode/NMS/post.

## Commands

From `MURAL/tools`:

```bash
USE_DOCKER=1 PMODE=pmode_0002 ./runme.sh calib      # MURAL regressions (_m7_)
USE_DOCKER=1 PMODE=pmode_0002 ./runme.sh plus       # action space + tables + bounds
USE_DOCKER=1 PMODE=pmode_0002 ./runme.sh validate   # prediction check, both arms
USE_DOCKER=1 PMODE=pmode_0002 ./runme.sh sweep      # deadline sweep

./study/progress.sh          # live calibration progress
```

Checks:

```bash
python3 study/check_tail_engine.py     # tail engine vs scripted tail, real frames
python3 study/check_fixed_crop.py      # fixed crop vs sparse x_conv4
python3 study/check_mixed_equivalence.py
```

## Current numbers (pmode_0002, 375 canonical frames)

Action space: `[sparse, (4,), (3,4)]` at all six resolutions.
Execution from the scheduling point (ms):

| res (m) | sparse min / p99 | `(4,)` min / p99 | `(3,4)` min / p99 |
|---:|---:|---:|---:|
| 0.100 | 99.4 / 229.1 | 96.9 / 201.2 | 100.5 / 200.5 |
| 0.110 | 91.4 / 206.2 | 89.2 / 180.0 | 92.0 / 177.5 |
| 0.128 | 80.6 / 172.0 | 76.6 / 147.9 | 77.1 / 143.7 |
| 0.152 | 73.9 / 142.6 | 69.3 / 121.7 | 69.3 / 115.9 |
| 0.200 | 64.2 / 106.2 | 61.4 / 90.0 | 60.1 / 84.5 |
| 0.267 | 60.7 / 86.8 | 57.7 / 74.0 | 53.9 / 68.8 |

`tail_wcet` 10.5–11.7 ms. Merge tables: merge-3 16→512 px (3.1→79.6 ms),
merge-4 16→256 px (2.5→36.0 ms). Tail table 9.7 ms (48×4) → 67.0 ms (128×128).

Validation (60 val frames × 6 deadlines, both arms, tile drop on, glue term
included):

- absolute over-deadline: MURAL 57/360 (15.8 %), mural_plus 33/360 (9.2 %);
  almost all misses are at the 80 ms deadline (51/60 vs 25/60), which is the
  feasibility boundary (res 5 `(3,4)` exec p99 69 ms + ~10 ms preprocess); at
  100–260 ms each arm has 1–3/60;
- predictions: densified configs are conservative by 1.4–12 ms (`act > pred`
  in 3–36 % of frames), MURAL's sparse configs by ~2 ms;
- scheduler overhead p50 9.0–9.1 ms, p95 ~10.3 ms;
- chosen configs are dominated by `(3,4)` (res 0 124, res 4 51, res 5 66 of
  360); all-sparse is chosen in 11 frames. Tile drop fires on 25 frames
  (96 bins) for mural_plus vs 44 frames (224 bins) for MURAL.

## Sweep results (full nuScenes val, 5823 frames, pmode_0002)

| deadline (ms) | MURAL mAP / NDS | MURAL miss% | mural_plus mAP / NDS | plus miss% |
|---:|---:|---:|---:|---:|
| 275 | 0.5683 / 0.6608 | 0.00 | 0.5683 / 0.6608 | 0.00 |
| 225 | 0.5682 / 0.6609 | 0.00 | 0.5686 / 0.6610 | 0.02 |
| 175 | 0.5618 / 0.6553 | 0.09 | 0.5624 / 0.6560 | 0.07 |
| 125 | 0.5239 / 0.6289 | 0.02 | 0.5320 / 0.6347 | 0.05 |
| 100 | 0.4548 / 0.5683 | 0.10 | 0.4902 / 0.6028 | 0.10 |
| 75 | 0.0156 / 0.1423 | 81.2 | 0.1996 / 0.3931 | 43.1 |

Both arms pick residual res 0 at 275 ms and agree exactly (dense emulation is
equivalent). From 225 ms down densification lets the scheduler take a finer
resolution or a denser config at the same deadline: mAP is equal or higher at
every deadline, with the largest gains at 100 ms (+0.035 mAP, +0.034 NDS) and
125 ms (+0.008 / +0.006). At 75 ms the deadline is below the pipeline's
feasible minimum; plus still halves the miss rate (43 % vs 81 %) and keeps a
substantially higher mAP. Miss rates differ by a fraction of a percent at 125
and 225 ms (3 vs 1 and 1 vs 0 frames).

## METHOD 6 (FRC on, overhead-optimized)

Forecasting is enabled for both arms (`METHOD: 6`, `SERIAL_FORECAST=1`,
`SERIAL_GENBOX=1`). Shared latency optimizations:

- Scheduler voxel counts computed lazily per candidate resolution and at each
  resolution's native grid; GPU `aminmax` for extent/x bins.
- Batched GPU→CPU transfer per tensor key; one ordered NMS over all six heads
  (head x-offset isolates heads, outputs use unshifted boxes).
- `record_int_vcounts` only during calibration, removing dense-tail GPU syncs
  that exposed the CPU forecaster.
- Fixed the glue/fixed-res prediction path to use `pred_res_idx`, not the
  previous frame's `self.res_idx`.
- `calibrate_plus.py --canonical-only` computes glue in one pass against the
  newly measured `tail_wcet`.

Calibration (M6, pmode_0002, shared 375-frame manifest, lower p99): action
space unchanged `[sparse,(4,),(3,4)]`; `tail_wcet` 8.48–8.64 ms; `glue_ms`
0.00–1.56 ms; res0 minima 95.2/92.4/96.2 ms and res5 minima 57.8/53.6/49.1 ms
(sparse / `(4,)` / `(3,4)`).

Validation (60 val frames × 6 deadlines, both arms):
- absolute over-deadline: MURAL 29/360 (8.1 %), plus 6/360 (1.7 %).
- scheduler overhead p50 4.3 ms (was ~9 ms); tile drops MURAL 129 bins/14
  frames, plus 111/8.

Full-val M6 sweep (5823 frames, pmode_0002):

| deadline (ms) | MURAL mAP / NDS | MURAL miss% | mural_plus mAP / NDS | plus miss% |
|---:|---:|---:|---:|---:|
| 275 | 0.5916 / 0.6709 | 0.00 | 0.5916 / 0.6709 | 0.00 |
| 225 | 0.5916 / 0.6709 | 0.00 | 0.5916 / 0.6709 | 0.00 |
| 175 | 0.5871 / 0.6675 | 0.07 | 0.5894 / 0.6693 | 0.07 |
| 125 | 0.5560 / 0.6440 | 0.15 | 0.5694 / 0.6530 | 0.07 |
| 100 | 0.5041 / 0.6041 | 0.22 | 0.5256 / 0.6214 | 0.03 |
| 75 | 0.0888 / 0.3289 | 68.4 | 0.4223 / 0.5185 | 0.05 |

Current artifacts: `study/sweep_m6` (MURAL / mural_plus),
`study/sweep_methods` (PillarNet baselines, VALO, MURAL m18 WS+DCO,
multi-baseline), and `study/results_comparison.csv` plus the mAP/NDS deadline
plots.

## Notes / open items

- The fully-occupied merge bound is conservative on sparse frames; the measured
  gap is reported by `merge` table vs real execution. If it becomes a problem,
  split the merge into its own occupancy model.
- Deadlines 75/80 ms are below the coarsest feasible minimum
  (~54 ms exec + ~50 ms preprocess/scheduling); the sweep set should be
  re-centered (e.g. 275, 225, 175, 150, 130, 110).
- All comparison methods now run with DCO enabled: MURAL m6/m18, mural_plus,
  PillarNet baselines, PillarNetVALO and PillarNetMultiBaseline.
- Every MURAL method uses a single dynamic tail engine; per-resolution MURAL
  engines are removed.
- Calibration bounds use a shared 375-frame manifest (75 scenes x 5) and lower
  p99 for all methods except VALO, which uses 75 scenes x 10 = 750 samples with
  one tile configuration per sample.
- Stage partition is MURAL's grid-homogeneous split: stage 1 = conv1 + conv2
  stride conv; stage 2 = conv2 BN/ReLU + conv2 residual + conv3 stride conv;
  stage 3 = conv3 BN/ReLU + conv3 residual + conv4 stride conv; stage 4 =
  conv4 BN/ReLU + conv4 residual + dense.
