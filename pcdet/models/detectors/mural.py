from .detector3d_template import Detector3DTemplate
from .mural_calibrator import  MURALCalibrator
from .mural_plus import (MuralPlusCalib, MuralPlusDS, build_box,
                           points_extent, suffix_to_dense_from_stage)
from ..model_utils.tensorrt_utils.trtwrapper import TRTWrapper, create_trt_engine
import torch
import time
import onnx
import json
import pickle
import os
import sys
import numpy as np
import platform
from typing import Dict, List, Tuple, Optional, Final
from .forecaster import split_dets, Forecaster
from .mural_utils import *
from ...utils import common_utils, vsize_calc
from bisect import bisect_left

import ctypes
pth = os.environ['PCDET_PATH']
pth = os.path.join(pth, "pcdet/trt_plugins/slice_and_batch_nhwc/build/libslice_and_batch_lib.so")
ctypes.CDLL(pth, mode=ctypes.RTLD_GLOBAL)

class MURAL(Detector3DTemplate):
    def method_num_to_str_list(method_num):
        if method_num == 6:
            # dynamic scheduling, dense conv opt, res interpolation, forecasting
            return ("DS", "RI", "RE", "DCO", "FRC")
        elif method_num == 7:
            return ("DS", "RI", "RE", "DCO")
        elif method_num == 8:
            return ("DS", "RI", "RE")
        elif method_num == 9:
            return ("DS",)
        elif method_num == 10:
            return ("WS",) # wcet scheduling
        elif method_num == 11:
            return ("WS", "RI", "RE", "DCO", "FRC")
        elif method_num == 12:
            return ("DS", "DCO")
        #13 is valo
        elif method_num == 14:
            return ("WS", "DCO", "FRC", "TD")
        elif method_num == 15: # MURAL-V, BEST FOR CENTERPOINTVN
            return ("DS", "DCO", "FRC", "TD")
        elif method_num == 16:
            return ("DS", "DCO", "FRC", "TD", "RE")
        elif method_num == 17:
            return ("DS", "DCO", "FRC")
        elif method_num == 18:
            return ("WS", "DCO")  # wcet scheduling + dense conv optimization
        else:
            return tuple()

    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)

        self.method = int(self.model_cfg.METHOD)
        self.method_str = MURAL.method_num_to_str_list(self.method)
        self.dettype = self.model_cfg.DETECTOR_TYPE
        assert self.dettype == 'PillarNet' or \
                self.dettype == 'PointPillarsCP' or \
                self.dettype == 'CenterPointVN'

        rd = model_cfg.get('RESOLUTION_DIV', [1.0])
        pc_range = self.dataset.point_cloud_range
        self.max_grid_l = self.dataset.grid_size[0]
        grid_slice_sz = {'PillarNet' : 32, 'CenterPointVN': 32, 'PointPillarsCP': 8}
        grid_slice_sz = grid_slice_sz[self.dettype]
        if "RI" in self.method_str:
            pc_range_l = pc_range.tolist()
            all_pc_ranges, all_pillar_sizes, all_grid_lens, new_resdivs, resdiv_mask = \
                    vsize_calc.interpolate_pillar_sizes(self.max_grid_l, rd, pc_range_l,
                    step=grid_slice_sz)
            new_resdivs = [all_grid_lens[0]/gl for gl in all_grid_lens]
            rd = new_resdivs
            all_pillar_sizes = torch.tensor(all_pillar_sizes)
        else:
            t = torch.tensor(rd) * self.dataset.voxel_size[0]
            all_pillar_sizes = t.repeat_interleave(2).reshape(-1, 2)
            all_pc_ranges = [pc_range.tolist()] * len(rd)
            all_grid_lens = [self.max_grid_l / r for r in rd]
            resdiv_mask = [True] * len(rd)
            if self.dettype == 'CenterPointVN':
                zt = torch.full((len(all_pillar_sizes), 1), self.dataset.voxel_size[2],
                       dtype=all_pillar_sizes.dtype)
                all_pillar_sizes = torch.cat((all_pillar_sizes, zt), dim=1)

        # method_str here has priority over model_cfg settings
        if "RE" in self.method_str:
            pc_range_l = pc_range.tolist()
            area_l_mm = int((pc_range_l[3] - pc_range_l[0]) * 1000000)
            area_min_l_mm = area_l_mm - 1500000
            area_max_l_mm = area_l_mm + 1500000
            min_grid_len = all_grid_lens[-1]
            all_pillar_sizes = all_pillar_sizes.tolist()
            if self.dettype == 'PointPillarsCP':
                diffs = (32, 64, 96)
            elif self.dettype == 'PillarNet':
                diffs = (128,)
            else: # CenterPointVN
                diffs = (128,)
                #diffs = (64, 96, 128)

            for diff in diffs:
                opt = vsize_calc.calc_area_and_pillar_sz(min_grid_len-diff, area_min_l_mm,
                                                         area_max_l_mm)
                new_pc_range, new_psize, new_grid_l = vsize_calc.option_to_params(opt,
                                                                                  pc_range_l,
                                                                                  pillar_h=0.2)
                all_pc_ranges.append(new_pc_range)
                all_pillar_sizes.append(new_psize)
                all_grid_lens.append(new_grid_l)
                resdiv_mask.append(False)
            new_resdivs = [all_grid_lens[0]/gl for gl in all_grid_lens]
            rd = new_resdivs
            all_pillar_sizes = torch.tensor(all_pillar_sizes) if not isinstance(all_pillar_sizes, torch.Tensor) else all_pillar_sizes

        self._eval_dict['resolution_selections'] = [0] * len(rd)

        self.model_cfg.VFE.RESOLUTION_DIV = rd
        self.model_cfg.VFE.RESDIV_MASK = resdiv_mask
        self.model_cfg.VFE.ALL_PC_RANGES = all_pc_ranges
        if self.dettype == 'PillarNet' or self.dettype == 'CenterPointVN':
            self.model_cfg.BACKBONE_3D.RESOLUTION_DIV = rd
            self.model_cfg.BACKBONE_3D.RESDIV_MASK = resdiv_mask
        elif self.dettype == 'PointPillarsCP':
            self.model_cfg.MAP_TO_BEV.RESOLUTION_DIV = rd
            self.model_cfg.MAP_TO_BEV.RESDIV_MASK = resdiv_mask
        self.model_cfg.BACKBONE_2D.RESOLUTION_DIV = rd
        self.model_cfg.BACKBONE_2D.RESDIV_MASK = resdiv_mask
        self.model_cfg.DENSE_HEAD.RESOLUTION_DIV = rd
        self.model_cfg.DENSE_HEAD.RESDIV_MASK = resdiv_mask
        self.model_cfg.DENSE_HEAD.ALL_PC_RANGES = all_pc_ranges
        self.resolution_dividers = rd
        self.resdiv_mask = resdiv_mask
        self.all_pc_ranges = torch.tensor(all_pc_ranges)

        self.interpolate_batch_norms = ("RI" in self.method_str)
        self.extrapolate_batch_norms = ("RE" in self.method_str)
        self.dense_conv_opt_on = ("DCO" in self.method_str)
        self.enable_forecasting_to_fut = ("FRC" in self.method_str) and self.ignore_dl_miss
        self.enable_forecasting = ("FRC" in self.method_str) and not self.ignore_dl_miss
        # Eval switch: ``fork_forward_1tile`` returns a future that occasionally
        # deadlocks on torch.jit.wait; the synchronous method is identical.
        self.serial_forecast = int(os.environ.get('SERIAL_FORECAST', '0')) > 0
        self.wcet_scheduling = ("WS" in self.method_str)

        # mural_plus: calibration-derived, per-resolution densification. When a
        # calibration table is available, the WCET scheduler chooses both the
        # resolution and the dense suffix for every sample.
        self.mural_plus = None
        self.mural_plus_ds = None
        self._mp_last_pred_ms = None
        self._mp_sched_ms = None
        self._mp_sched_end_ms = None
        self._mp_suffix = ()
        self._mp_ready = False
        self._mp_choices = []
        self._mp_box = None
        self._mp_dropped = 0
        self._mp_drop_total = 0
        self._mp_drop_events = 0
        # Both arms load the same calibration file: MURAL uses the all-sparse
        # config, mural_plus may pick a densification suffix. MURAL_PLUS only
        # enables the suffix search, so the tail cost model is identical for
        # both arms.
        self.use_plus = int(os.environ.get('MURAL_PLUS', '0')) > 0
        calib_path = (os.environ.get('MURAL_TAIL_CALIB')
                      or os.environ.get('MURAL_PLUS_CALIB', ''))
        if calib_path and os.path.isfile(calib_path):
            self.mural_plus = MuralPlusCalib.load(calib_path)
            candidate = MuralPlusDS.load(calib_path)
            if candidate.has_tables():
                self.mural_plus_ds = candidate
            else:
                print('mural_plus: calibration has no shape tables; densification off')
            print(f'mural_plus: loaded {calib_path} '
                  f'(densification {"on" if self.use_plus else "off"})')
            print(self.mural_plus.describe(len(self.resolution_dividers)))
            if self.use_plus:
                for r, cs in self.mural_plus.spaces.items():
                    print(f'mural_plus action space res{r}: {cs}')
        else:
            print(f'mural_plus: no calibration at {calib_path!r}; MURAL defaults')

        self.model_cfg.DENSE_HEAD.OPTIMIZE_ATTR_CONVS = self.dense_conv_opt_on

        self.deadline_based_selection = not self.ignore_dl_miss
        if self.deadline_based_selection:
            print('Deadline scheduling is enabled!')

        torch.backends.cudnn.benchmark = True
        if torch.backends.cudnn.benchmark:
            torch.backends.cudnn.benchmark_limit = 0

        allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

        torch.cuda.manual_seed(0)
        self.module_list = self.build_networks()

        self.model_name = self.model_cfg.NAME + '_' + self.model_cfg.NAME_POSTFIX

        middle_layer = {
                'PillarNet': ['Backbone3D'],
                'PointPillarsCP': ['MapToBEV'],
                'CenterPointVN': ['Backbone3D', 'MapToBEV'],
        }
        self.update_time_dict({
            'Sched' : [],
            'VFE' : [],
            'Forecast' : [],
        })
        self.update_time_dict({l : [] for l in middle_layer[self.dettype]})
        self.update_time_dict({
            'DenseOps':[],
            'CenterHead-GenBox': [],
        })

        if self.dettype == 'PillarNet':
            self.vfe, self.backbone_3d, self.backbone_2d, self.dense_head = self.module_list
            self.map_to_bev = None
        if self.dettype == 'PointPillarsCP':
            self.vfe, self.map_to_bev, self.backbone_2d, self.dense_head = self.module_list
            self.map_to_bev_scrpt = torch.jit.script(self.map_to_bev)
            self.backbone_3d = None
        if self.dettype == 'CenterPointVN':
            self.vfe, self.backbone_3d, self.map_to_bev, self.backbone_2d, self.dense_head = self.module_list
        print('Model size is:', self.get_model_size_MB(), 'MB')

        self.num_res = len(self.resolution_dividers)
        self.res_aware_1d_batch_norms, self.res_aware_2d_batch_norms = get_all_resawarebn(self)
        self.res_idx = 0

        # Eval-only switch: running everything on one stream avoids a
        # legacy-default-stream deadlock inside the scripted head's
        # torch.jit.fork block (forked threads do not inherit this stream, so
        # their D2H copies on the default stream wait on all streams while this
        # stream waits on the default one). Numerically identical.
        self.inf_stream = (
            torch.cuda.default_stream()
            if int(os.environ.get('SINGLE_STREAM', '0'))
            else torch.cuda.Stream()
        )
        self.optimization_done = [False] * self.num_res
        self.trt_outputs = [None] * self.num_res # Since output size of trt is fixed, use buffered
        self.fused_convs_trt = [None] * self.num_res

        fms = self.model_cfg.DENSE_HEAD.TARGET_ASSIGNER_CONFIG.FEATURE_MAP_STRIDE
        self.target_hw = [sz // fms for sz in self.dataset.grid_size[:2]]
        self.opt_dense_convs = None

        # narrow it a little bit to avoid numerical errors
        filter_min = torch.max(self.all_pc_ranges[:, :3], dim=0).values
        filter_max = torch.min(self.all_pc_ranges[:, 3:], dim=0).values
        filter_range = torch.cat((filter_min, filter_max))
        self.filter_pc_range =  filter_range + \
                torch.tensor([0.01, 0.01, 0.01, -0.01, -0.01, -0.01])
        self.filter_pc_range = self.filter_pc_range.cuda()
        print('Point cloud filtering range:')
        print(self.filter_pc_range)
        self.calib_pc_range = self.filter_pc_range.clone()

        mpc = MultiVoxelCounter(all_pillar_sizes, torch.tensor(all_pc_ranges),
                grid_slice_sz, self.dettype)
        mpc.eval()
        self.mpc_script = torch.jit.script(mpc)

        self.dense_head_scrpt = None
        self.inp_tensor_sizes = [np.ones(4, dtype=int)] * self.num_res
        self.dense_inp_slice_sz = 8 if self.dettype == 'PointPillarsCP' else 4
        # One dynamic-shape engine for the whole post-backbone tail (B2D + head
        # + topk), shared by every resolution. Built lazily on the first
        # ``optimize`` call; TAIL_TRT_SINGLE=0 restores the per-resolution
        # engines (development/AB only).
        self.tail_trt = None
        self.use_tail_trt_single = int(os.environ.get('TAIL_TRT_SINGLE', '1')) > 0
        self.calibrators = [MURALCalibrator(self, ri, self.mpc_script.num_slices[ri]) \
                for ri in range(self.num_res)]
        self.bb3d_timing_data_sorted = [np.ones((1, self.num_res))] * self.num_res

        self.use_oracle_res_predictor = False
        self.res_predictor = None
        if self.use_oracle_res_predictor:
            with open('oracle_test.json', 'r') as f:
                self.oracle_respred = json.load(f)
            print('USING ORACLE RESOLUTION PREDICTOR!')
        else:
            try:
                with open('random_forest_model.pkl', 'rb') as f:
                    self.res_predictor = pickle.load(f)
                    print('Loaded resolution predictor.')
            except:
                pass
        self.sched_time_point_ms = 0
        self.batch_norm_iepolated = False
        self.x_minmax = torch.empty((self.num_res, 2), dtype=torch.int)
        self.e2e_min_times_ms = None

        if self.enable_forecasting:
            pc_range, tcount = tuple(all_pc_ranges[0]), 1
            self.forecaster = torch.jit.script(Forecaster(pc_range, tcount,
                    self.score_thresh, num_det_heads=self.dense_head.num_det_heads,
                    cls_id_to_det_head_idx_map=self.dense_head.cls_id_to_det_head_idx_map,
                    buffer_size=2))

        self.use_scripted_vfe =  (self.dettype == 'CenterPointVN')
        if self.use_scripted_vfe:
            self.scripted_vfe = torch.jit.script(self.vfe)
        else:
            self.traced_vfe = [None] * self.num_res

        # Tile dropping is part of the shared protocol: both arms use the same
        # rule and the same calibration table, so densification stays the only
        # difference between them. TILE_DROP=0 disables it for an AB.
        self.enable_tile_drop = ("TD" in self.method_str) or (
            int(os.environ.get('TILE_DROP', '1')) > 0
        )

    def forward(self, batch_dict):
        if self.training:
            assert False # not supported
        else:
            return self.forward_eval(batch_dict)

    def forward_eval(self, batch_dict):
        if (self.interpolate_batch_norms or self.extrapolate_batch_norms) and not self.batch_norm_iepolated:
            interpolate_batch_norms(self.res_aware_1d_batch_norms, self.max_grid_l)
            interpolate_batch_norms(self.res_aware_2d_batch_norms, self.max_grid_l) #, True)
            self.batch_norm_iepolated = True
            print('Model size is:', self.get_model_size_MB(), 'MB')

        scene_reset = batch_dict['scene_reset']

        with torch.cuda.stream(self.inf_stream):
            # The time before this is measured as preprocess
            self.measure_time_start('Sched')
            if self.is_calibrating() and self.calibrators[self.res_idx].repeat_points > 1:
                pts = batch_dict['points']
                batch_dict['points'] = pts.repeat(self.calibrators[self.res_idx].repeat_points, 1)
            points = common_utils.pc_range_filter(batch_dict['points'],
                                self.calib_pc_range if self.is_calibrating() else
                                self.filter_pc_range)
            batch_dict['points'] = points

            fixed_res_idx = int(os.environ.get('FIXED_RES_IDX', -1))
            # Schedule by calculating the exec time of all resolutions
            for i in range(self.num_res):
                self.x_minmax[i, 0] = 0
                self.x_minmax[i, 1] = self.mpc_script.num_slices[i] - 1
            x_minmax_calculated = False

            sched_begin_ms = (time.time() - batch_dict['start_time_sec']) * 1000.0
            gmax = int(self.backbone_3d.sparse_shape[0])
            need_box = self.mural_plus_ds is not None or fixed_res_idx > -1

            all_counts = None
            if need_box:
                # Per-resolution 32-pillar bins. ``get_xminmax_from_pc0`` returns
                # bins of the res-0 coarse grid, which overrun the x_conv4 slice
                # of coarser resolutions; ``get_minmax_inds`` scales by each
                # resolution's pillar size.
                if points.numel() == 0:
                    xm = torch.empty((self.num_res, 2), dtype=torch.int)
                    for ri in range(self.num_res):
                        xm[ri, 0] = 0
                        xm[ri, 1] = int(self.mpc_script.num_slices[ri]) - 1
                    self.x_minmax = xm
                    extent = (0.0, 0.0, 0.0, 0.0)
                else:
                    self.x_minmax = self.mpc_script.get_minmax_inds(points[:, 1])
                    pxy = points[:, 1:3]
                    xmin, xmax = torch.aminmax(pxy[:, 0])
                    ymin, ymax = torch.aminmax(pxy[:, 1])
                    extent = torch.stack((xmin, xmax, ymin, ymax)).tolist()
                x_minmax_calculated = True

            chosen_box = None
            self._mp_last_pred_ms = None
            if fixed_res_idx > -1:
                pred_res_idx = fixed_res_idx
                self._mp_suffix = tuple(
                    int(s) for s in os.environ.get('FIXED_SUFFIX', '').split(',') if s
                )
            elif self.mural_plus_ds is not None:
                # Per-sample scheduling: MURAL's VFE + sparse-stage predictions
                # plus the measured merge/dense-stage and tail terms.
                elapsed_ms = (time.time() - batch_dict['start_time_sec']) * 1000.0
                npts = points.size(0)
                allow_dense = self.use_plus
                deadline_ms = batch_dict['deadline_sec'] * 1000.0
                # Densification-aware minimum: a resolution is considered when
                # *any* allowed config has been observed to fit, so plus can
                # legitimately start finer than MURAL's sparse-only minimum.
                mins = [
                    self.mural_plus.min_e2e(i, allow_dense)
                    for i in range(self.num_res)
                ]
                if all(m is not None for m in mins):
                    keep = [i for i, m in enumerate(mins) if m <= deadline_ms]
                    first_res_idx = (
                        self.num_res - 1 if len(keep) <= 1 else keep[0]
                    )
                elif self.e2e_min_times_ms is not None:
                    keep = self.e2e_min_times_ms <= deadline_ms
                    idxs = torch.where(keep)[0]
                    first_res_idx = (
                        self.num_res - 1 if idxs.numel() <= 1 else int(idxs[0])
                    )
                else:
                    first_res_idx = 0
                # When the measured minimum already rules out fine resolutions
                # we can build only the candidate suffix in one batched call.
                # Otherwise evaluate counts lazily per resolution so deadlines
                # that pick res 0 do not pay for the coarser grids at all.
                if first_res_idx > 0:
                    all_counts = self.mpc_script.forward_counts(
                        points[:, 1:3], first_res_idx
                    ).cpu()
                    counts_ready = [
                        i >= first_res_idx for i in range(self.num_res)
                    ]
                else:
                    all_counts = torch.zeros((self.num_res, 4),
                                             dtype=torch.float32)
                    counts_ready = [False] * self.num_res
                pred_res_idx = None
                self._mp_suffix = ()
                for i in range(first_res_idx, self.num_res):
                    # remaining time at decision time, as MURAL does
                    time_left = (
                        batch_dict['abs_deadline_sec'] - time.time()
                    ) * 1000.0
                    cal = self.calibrators[i]
                    if not counts_ready[i]:
                        all_counts[i] = self.mpc_script.forward_count_one(
                            points[:, 1:3], i
                        ).cpu()
                        counts_ready[i] = True
                    counts = all_counts[i].numpy()
                    vfe_ms = float(cal.quadratic_time_pred(
                        npts, cal.vfe_time_reg_coeffs,
                        cal.vfe_time_reg_intercepts, cal.num_points_normalizer,
                    )[0])
                    sp_stage = cal.quadratic_time_pred(
                        counts, cal.bb3d_time_reg_coeffs,
                        cal.bb3d_time_reg_intercepts, cal.num_voxels_normalizer,
                    )
                    grid = int(gmax / float(self.resolution_dividers[i]))
                    b0, b1 = self._mp_tail_bins(i)
                    box = build_box(extent, self.all_pc_ranges[i], grid, b0, b1)
                    got = self.mural_plus_ds.choose(
                        i, vfe_ms, sp_stage, box,
                        self.mural_plus.candidates(i), time_left, allow_dense,
                    )
                    if got is not None:
                        pred_res_idx = i
                        self._mp_suffix, self._mp_last_pred_ms = got
                        chosen_box = box
                        break
                if pred_res_idx is None:
                    # best effort: coarsest resolution, cheapest config
                    pred_res_idx = self.num_res - 1
                    cal = self.calibrators[pred_res_idx]
                    if not counts_ready[pred_res_idx]:
                        all_counts[pred_res_idx] = self.mpc_script.forward_count_one(
                            points[:, 1:3], pred_res_idx
                        ).cpu()
                        counts_ready[pred_res_idx] = True
                    counts = all_counts[pred_res_idx].numpy()
                    vfe_ms = float(cal.quadratic_time_pred(
                        npts, cal.vfe_time_reg_coeffs,
                        cal.vfe_time_reg_intercepts, cal.num_points_normalizer,
                    )[0])
                    sp_stage = cal.quadratic_time_pred(
                        counts, cal.bb3d_time_reg_coeffs,
                        cal.bb3d_time_reg_intercepts, cal.num_voxels_normalizer,
                    )
                    grid = int(gmax / float(self.resolution_dividers[pred_res_idx]))
                    b0, b1 = self._mp_tail_bins(pred_res_idx)
                    box = build_box(extent, self.all_pc_ranges[pred_res_idx], grid, b0, b1)
                    got = self.mural_plus_ds.cheapest(
                        pred_res_idx, vfe_ms, sp_stage, box,
                        self.mural_plus.candidates(pred_res_idx), allow_dense,
                    )
                    self._mp_suffix = got[0] if got is not None else ()
                    chosen_box = box
                if not self.is_calibrating():
                    self._mp_choices.append({
                        'token': batch_dict['metadata'][0]['token'],
                        'res_idx': int(pred_res_idx),
                        'suffix': list(self._mp_suffix),
                        'pred_ms': (float(self._mp_last_pred_ms)
                                    if self._mp_last_pred_ms is not None
                                    else float('nan')),
                        'deadline_ms': float(batch_dict['deadline_sec'] * 1000.0),
                        'elapsed_ms': float(elapsed_ms),
                    })
                    self._eval_dict['mural_plus'] = self._mp_choices
                n = len(self._mp_choices)
                if not self.is_calibrating() and (n <= 5 or n % 500 == 0):
                    c = self._mp_choices[-1]
                    print(f"mural_plus[{n}] res={c['res_idx']} suffix={c['suffix']} "
                          f"pred={c['pred_ms']:.1f}ms dl={c['deadline_ms']:.1f}ms "
                          f"elapsed={c['elapsed_ms']:.1f}ms")

            # Fix the box once for the chosen config. Execution uses this exact
            # box, so the predicted shape is the executed shape.
            if need_box and chosen_box is None:
                grid = int(gmax / float(self.resolution_dividers[pred_res_idx]))
                b0, b1 = self._mp_tail_bins(pred_res_idx)
                chosen_box = build_box(
                    extent, self.all_pc_ranges[pred_res_idx], grid, b0, b1
                )
            if (need_box and all_counts is None and fixed_res_idx > -1
                    and self.mural_plus_ds is not None):
                all_counts = torch.zeros((self.num_res, 4),
                                         dtype=torch.float32)
                all_counts[pred_res_idx] = self.mpc_script.forward_count_one(
                    points[:, 1:3], pred_res_idx
                ).cpu()
            if chosen_box is not None:
                self._mp_box = chosen_box
                self._mp_dropped = 0
                self.x_minmax[pred_res_idx, 0] = chosen_box.bin_x0
                self.x_minmax[pred_res_idx, 1] = chosen_box.bin_x1
                batch_dict['dense_crop'] = (
                    chosen_box.crop(self._mp_suffix[0]) if self._mp_suffix else None
                )
                if int(os.environ.get('MP_DEBUG', '0')) > 0:
                    print(f"[MPDBG] sched res={pred_res_idx} suffix={self._mp_suffix} "
                          f"box=({chosen_box.x0},{chosen_box.x1},"
                          f"{chosen_box.y0},{chosen_box.y1}) grid={chosen_box.grid} "
                          f"crop={batch_dict['dense_crop']} bins="
                          f"({chosen_box.bin_x0},{chosen_box.bin_x1}) "
                          f"resdiv={self.resolution_dividers[pred_res_idx]}", flush=True)
                batch_dict['dense_crop_clip'] = False
                batch_dict['_mp_tile_drop'] = self._mp_tile_drop
                # Fixed-resolution runs are used to calibrate the unmodelled
                # plumbing term: produce the same prediction the scheduler
                # would, without the glue constant. In normal scheduling the
                # scheduler already set _mp_last_pred_ms, so only fill it in
                # for fixed-res / fallback frames.
                if (self.mural_plus_ds is not None and all_counts is not None
                        and not self.is_calibrating()
                        and self._mp_last_pred_ms is None):
                    cal = self.calibrators[pred_res_idx]
                    counts = all_counts[pred_res_idx].numpy()
                    vfe_ms = float(cal.quadratic_time_pred(
                        points.size(0), cal.vfe_time_reg_coeffs,
                        cal.vfe_time_reg_intercepts, cal.num_points_normalizer,
                    )[0])
                    sp_stage = cal.quadratic_time_pred(
                        counts, cal.bb3d_time_reg_coeffs,
                        cal.bb3d_time_reg_intercepts, cal.num_voxels_normalizer,
                    )
                    self._mp_last_pred_ms = self.mural_plus_ds.predict(
                        pred_res_idx, self._mp_suffix, vfe_ms, sp_stage,
                        chosen_box,
                    )

            elif self.deadline_based_selection:
                conf_found = False
                abs_dl_sec = batch_dict['abs_deadline_sec']
                if self.wcet_scheduling:
                    t = time.time()
                    time_passed = (t - batch_dict['start_time_sec']) * 1000
                    time_left = (abs_dl_sec - time.time()) * 1000
                    for i in range(self.num_res):
                        pred_latency = self.calibrators[i].get_e2e_wcet_ms() - time_passed
                        if pred_latency < time_left:
                            pred_res_idx = i
                            self._mp_last_pred_ms = float(pred_latency)
                            conf_found = True
                            break
                else: # dynamic scheduling (DS)
                    if self.e2e_min_times_ms is not None:
                        keepmask = (self.e2e_min_times_ms <= (batch_dict['deadline_sec']*1000))
                        first_res_idx = torch.where(keepmask)[0]
                        if first_res_idx.size(0) <= 1: # no need for scheduling
                            first_res_idx = self.num_res - 1
                        else:
                            first_res_idx = first_res_idx[0].item()
                    else:
                        first_res_idx = 0
                    if first_res_idx < self.num_res - 1:
                        if self.backbone_3d is not None:
                            if self.dettype == 'CenterPointVN':
                                pc0, all_pillar_counts = None, None
                                # utilize the last resolution used and execution time of 3d backbone
                                # self.res_idx is the last used res idx
                                if not self.is_calibrating() and self._time_dict['Backbone3D']:
                                    last_bb3d_t = self._time_dict['Backbone3D'][-1] # last recorded time
                                    tdata = self.bb3d_timing_data_sorted[self.res_idx]
                                    tdata_last_res = tdata[:, self.res_idx]
                                    #find the entry which is closest to last_bb3d_t, note that tdata_last_res is sorted
                                    pos = bisect_left(tdata_last_res, last_bb3d_t)
                                    if pos == 0:
                                        closest_idx = 0
                                    elif pos == len(tdata_last_res):
                                        closest_idx = len(tdata_last_res) - 1
                                    else:
                                        closest_idx = pos
                                        #pos - 1 if abs(tdata_last_res[pos-1] - last_bb3d_t) \
                                        #        < abs(tdata_last_res[pos] - last_bb3d_t) else pos

                                    bb3d_timings_per_res = tdata[closest_idx, :]
                                else:
                                    bb3d_timings_per_res = self.bb3d_timing_data_sorted[0][-1, :]
                            else:
                                points_xy = points[:, 1:3]
                                pc0, all_pillar_counts = self.mpc_script(points_xy, first_res_idx)

                            if self.dettype != 'CenterPointVN':
                                if self.dense_conv_opt_on:
                                    x_minmax_tmp = torch.from_numpy(get_xminmax_from_pc0(pc0.cpu().numpy()))
                                    self.x_minmax[first_res_idx:] = x_minmax_tmp
                                    x_minmax_calculated = True
                                all_pillar_counts = all_pillar_counts.cpu()
                        else:
                            if self.dense_conv_opt_on:
                                self.x_minmax = self.mpc_script.get_minmax_inds(points[:, 1])
                                x_minmax_calculated = True

                        num_points = points.size(0)
                        for i in range(first_res_idx, self.num_res):
                            pillar_counts = all_pillar_counts[i-first_res_idx].numpy() \
                                    if self.backbone_3d is not None and self.dettype != 'CenterPointVN' else None
                            pred_latency = self.calibrators[i].pred_exec_time_ms(num_points,
                                    pillar_counts,
                                    (self.x_minmax[i, 1] - self.x_minmax[i, 0] + 1).item(),
                                    consider_prep_time=self.simulate_exec_time)
                            if self.dettype == 'CenterPointVN':
                                pred_latency += bb3d_timings_per_res[i]
                                self.calibrators[i].last_pred[2] = bb3d_timings_per_res[i]
                            if self.simulate_exec_time:
                                if pred_latency < batch_dict['deadline_sec'] * 1000:
                                    pred_res_idx = i
                                    self._mp_last_pred_ms = float(pred_latency)
                                    conf_found = True
                                    break
                            else:
                                time_left = (abs_dl_sec - time.time()) * 1000
                                if pred_latency < time_left:
                                    pred_res_idx = i
                                    self._mp_last_pred_ms = float(pred_latency)
                                    conf_found = True
                                    break

                if not conf_found:
                    pred_res_idx = self.num_res - 1
            elif self.use_oracle_res_predictor:
                sample_token = batch_dict['metadata'][0]['token']
                pred_res_idx = self.oracle_respred[sample_token]
            elif self.res_predictor is not None:
                if self.latest_batch_dict is not None:
                    # If you want to sched periodically rel to scene start, uncomment
                    tdiff = int(self.sim_cur_time_ms - self.sched_time_point_ms)
                    if self.is_calibrating() or tdiff >= 2000:
                        # takes 13 ms for 3 resolutions
                        self.sched_time_point_ms = self.sim_cur_time_ms

                        pd = self.latest_batch_dict['final_box_dicts'][0]

                        # Random forest based prediction
                        ev = self.sampled_egovels[self.dataset_indexes[0]] # current one

                        boxes = pd['pred_boxes'].numpy()
                        if len(boxes) > 0:
                            obj_velos = boxes[:, 7:9]
                            velmask = np.isnan(obj_velos).any(1)
                            obj_velos[velmask] = 0.
                            rel_velos = obj_velos - ev
                            #obj_velos = np.linalg.norm(obj_velos, axis=1)
                            rel_velos = np.linalg.norm(rel_velos, axis=1)
                            relvel_mean = np.mean(rel_velos)
                            relvel_perc5, relvel_perc95 = np.percentile(rel_velos, (5, 95))

                            objpos = boxes[:, :2]
                            objpos = np.linalg.norm(objpos, axis=1)
                            objpos_mean = np.mean(objpos)
                            objpos_perc5, objpos_perc95 = np.percentile(objpos, (5, 95))
                        else:
                            objpos_perc5, objpos_mean, objpos_perc95 = 0., 0., 0.
                            relvel_perc5, relvel_mean, relvel_perc95 = 0., 0., 0.

                        #Override x_minmax
                        pred_exec_times, self.x_minmax = self.pred_all_res_times(points)
                        x_minmax_calculated = True

                        inp_tuple = np.array([[*pred_exec_times,
                                    objpos_perc5, objpos_mean, objpos_perc95,
                                    np.linalg.norm(ev), relvel_perc5, relvel_perc95, relvel_mean,
                        ]])
                        pred_res_idx = self.res_predictor.predict(inp_tuple)[0] # takes 5 ms
                    else:
                        pred_res_idx = self.res_idx # keep the same one
                elif not self.is_calibrating():
                    self.sched_time_point_ms = -2000 #enforce scheduling next time
                    pred_res_idx = 2 # random forest was trained with its input
            else:
                pred_res_idx = self.num_res - 1
            self._mp_sched_end_ms = (time.time() - batch_dict['start_time_sec']) * 1000.0
            self._mp_sched_ms = self._mp_sched_end_ms - sched_begin_ms
            if not self.is_calibrating():
                self.res_idx = pred_res_idx
            # Always apply the chosen merge point: () maps to 0 (all sparse),
            # which is also what the fixed-resolution calibration runs need.
            self.backbone_3d.dense_from_stage = suffix_to_dense_from_stage(
                self._mp_suffix
            )

            if self.dense_conv_opt_on and not x_minmax_calculated:
                self.x_minmax = self.mpc_script.get_minmax_inds(points[:, 1])

            self._eval_dict['resolution_selections'][self.res_idx] += 1
            xmin, xmax = self.x_minmax[self.res_idx] # must do this!
            batch_dict['tensor_slice_inds'] = (xmin, xmax)

            resdiv = self.resolution_dividers[self.res_idx]
            batch_dict['resolution_divider'] = resdiv
            batch_dict['resolution_idx'] = self.res_idx

            set_bn_resolution(self.res_aware_1d_batch_norms, self.res_idx)
            if self.tail_trt is None and self.fused_convs_trt[self.res_idx] is None:
                set_bn_resolution(self.res_aware_2d_batch_norms, self.res_idx)

            if (not self.use_scripted_vfe) and self.traced_vfe[self.res_idx] is None:
                self.vfe.adjust_voxel_size_wrt_resolution(self.res_idx)
                self.traced_vfe[self.res_idx] = torch.jit.trace(self.vfe, points)

            self.measure_time_end('Sched')
            self.measure_time_start('VFE')
            points = batch_dict['points']
            if self.use_scripted_vfe:
                self.scripted_vfe.adjust_voxel_size_wrt_resolution(self.res_idx)
                batch_dict['pillar_coords'], batch_dict['pillar_features'] = \
                        self.scripted_vfe(points)
            else:
                batch_dict['pillar_coords'], batch_dict['pillar_features'] = \
                        self.traced_vfe[self.res_idx](points)

            batch_dict['voxel_coords'] = batch_dict['pillar_coords']
            batch_dict['voxel_features'] = batch_dict['pillar_features']
            self.measure_time_end('VFE')

            if self.dettype == 'PointPillarsCP':
                self.measure_time_start('MapToBEV')
                self.map_to_bev_scrpt.adjust_grid_size_wrt_resolution(self.res_idx)
                conv_inp = self.map_to_bev_scrpt(batch_dict['pillar_features'],
                        batch_dict['pillar_coords'],
                        batch_dict['batch_size'])
                self.measure_time_end('MapToBEV')

            if self.backbone_3d is not None:
                self.measure_time_start('Backbone3D')
                if self.is_calibrating():
                    batch_dict['record_time'] = True # returns bb3d_layer_time_events
                # Only the timing calibration consumes these counts. During
                # normal eval the dense tail would otherwise sync per stage
                # (int(mask.sum())), exposing CPU work and blocking overlap.
                batch_dict['record_int_vcounts'] = self.is_calibrating()
                if self.dettype == 'PillarNet':
                    batch_dict = self.backbone_3d.forward_up_to_dense(batch_dict)
                    conv_inp = batch_dict['x_conv4_out']
                elif self.dettype == 'CenterPointVN':
                    batch_dict = self.backbone_3d(batch_dict)
                self.measure_time_end('Backbone3D')

            if self.dettype == 'CenterPointVN':
                self.measure_time_start('MapToBEV')
                batch_dict = self.map_to_bev(batch_dict)
                conv_inp = batch_dict['spatial_features']
                if self.enable_tile_drop:
                    torch.cuda.synchronize()
                self.measure_time_end('MapToBEV')

            if not self.optimization_done[self.res_idx]:
                self.optimize(conv_inp)

            self.measure_time_start('DenseOps')
            # Forecasting is content-dependent (previous frame's detections) and
            # runs on CPU/GPU before the dense tail; time it separately so the
            # calibration can include it in the per-resolution tail WCET.
            self.measure_time_start('Forecast')
            forecasted_dets = self.do_forecast(batch_dict)
            self.measure_time_end('Forecast')
            if self.dense_conv_opt_on:
                # The all-sparse case has no merge point inside the backbone, so
                # its tile drop happens here; densified cases already ran it just
                # before the merge (see PillarRes18BackBone8x._run_tile_drop).
                if not self._mp_suffix:
                    self._mp_tile_drop(batch_dict)
                xmin, xmax = batch_dict['tensor_slice_inds']
                width = conv_inp.shape[-1]
                if (xmin < 0 or xmax < xmin
                        or (int(xmax) + 1) * self.dense_inp_slice_sz > width):
                    box = getattr(self, '_mp_box', None)
                    print(f"SLICE fallback res={self.res_idx} xmin={xmin} "
                          f"xmax={xmax} xm={self.x_minmax.tolist()} "
                          f"box={(box.bin_x0, box.bin_x1) if box else None} "
                          f"dropped={getattr(self, '_mp_dropped', None)}", flush=True)
                    xmin = 0
                    xmax = int(self.mpc_script.num_slices[self.res_idx]) - 1
                    batch_dict['tensor_slice_inds'] = (xmin, xmax)
                lim1 = xmin*self.dense_inp_slice_sz
                lim2 = (xmax+1)*self.dense_inp_slice_sz
                conv_inp = conv_inp[..., lim1:lim2].contiguous()
            pred_dicts, topk_outputs = self.forward_eval_dense(conv_inp)

            self.dense_head_scrpt.adjust_voxel_size_wrt_resolution(self.res_idx)
            if not self.dense_conv_opt_on:
                topk_outputs = self.dense_head_scrpt.forward_topk(pred_dicts)
            self.measure_time_end('DenseOps')

            self.measure_time_start('CenterHead-GenBox')
            if self.dense_conv_opt_on:
                if self.dettype == 'PointPillarsCP':
                    lim1 //= 4
                for i, topk_out in enumerate(topk_outputs):
                    topk_out[-1] += lim1

            if forecasted_dets is not None and self.enable_forecasting:
                if not self.serial_forecast:
                    forecasted_dets = torch.jit.wait(forecasted_dets)
                if len(forecasted_dets) != self.dense_head.num_det_heads:
                    forecasted_dets = None # NOTE this appears to be a bug
            batch_dict['final_box_dicts'] = self.dense_head_scrpt.forward_genbox(
                    batch_dict['batch_size'], pred_dicts,
                    topk_outputs, forecasted_dets)

            self.measure_time_end('CenterHead-GenBox')

            return batch_dict

    def do_forecast(self, batch_dict):
        lbd, forecasted_dets = self.latest_batch_dict, None
        if self.enable_forecasting_to_fut:
            # Pickup the already forecasted data which happened at post processing
            forecasted_dets = self.sampled_dets[self.dataset_indexes[0]]
            if forecasted_dets is not None:
                forecasted_pd = forecasted_dets[0]
                # Deprioritize the forecasted for NMS
                scores = forecasted_pd['pred_scores']
                forecasted_pred_scores = torch.full(scores.shape,
                        self.score_thresh * 0.9, dtype=scores.dtype)
                # Split
                forecasted_dets = split_dets(
                        self.dense_head_scrpt.cls_id_to_det_head_idx_map,
                        self.dense_head_scrpt.num_det_heads,
                        forecasted_pd['pred_boxes'],
                        forecasted_pred_scores,
                        forecasted_pd['pred_labels'] - 1,
                        False) # moves results to gpu if true
        elif self.enable_forecasting and lbd is not None:
            # Fully on cpu
            last_pred_dict = lbd['final_box_dicts'][0]
            last_token = lbd['metadata'][0]['token']
            last_pose = self.token_to_pose[last_token]
            last_ts = self.token_to_ts[last_token] - self.scene_init_ts
            cur_token = batch_dict['metadata'][0]['token']
            cur_pose = self.token_to_pose[cur_token]
            cur_ts = self.token_to_ts[cur_token] - self.scene_init_ts

            if self.serial_forecast:
                forecasted_dets = self.forecaster.forward_1tile(last_pred_dict,
                        last_pose, last_ts, cur_pose, cur_ts)
            else:
                # NOTE beware that that is returned here is a future object !
                forecasted_dets = self.forecaster.fork_forward_1tile(last_pred_dict,
                        last_pose, last_ts, cur_pose, cur_ts)

        return forecasted_dets

    def _mp_tail_bins(self, res: int):
        """x bins for the tail slice, with a full-range fallback.

        ``get_xminmax_from_pc0`` returns -1 for a resolution row with no
        occupied bin (possible on empty/near-empty frames); slicing on that
        would hand the tail a zero-width tensor.
        """
        b0 = int(self.x_minmax[res, 0])
        b1 = int(self.x_minmax[res, 1])
        if b0 < 0 or b1 < b0:
            b0, b1 = 0, int(self.mpc_script.num_slices[res]) - 1
        return b0, b1

    def _mp_tile_drop(self, batch_dict):
        """Drop as few x bins as needed to meet the deadline (MURAL's rule).

        Runs at the merge point: after the sparse prefix for densified cases,
        after the whole sparse backbone for the all-sparse case. Uses the actual
        remaining time, so it absorbs VFE/sparse-conv mispredictions. The case
        is never revised and the box is not recomputed from data; only the x
        extent shrinks.
        """
        if self.mural_plus_ds is None or not self.enable_tile_drop:
            return
        if self.is_calibrating() or int(os.environ.get('FIXED_RES_IDX', -1)) > -1:
            return
        box = getattr(self, '_mp_box', None)
        if box is None:
            return
        res = self.res_idx
        suffix = self._mp_suffix
        time_left = (batch_dict['abs_deadline_sec'] - time.time()) * 1000.0

        def cost(b):
            return (self.mural_plus_ds.suffix_cost(suffix, b)
                    + self.mural_plus_ds.tail_cost(res, b))

        if cost(box) <= time_left:
            return
        n = box.bin_x1 - box.bin_x0 + 1
        chosen = None
        for d in range(1, n):
            dl = d // 2
            b = box.with_x_bins(box.bin_x0 + dl, box.bin_x1 - (d - dl))
            if cost(b) <= time_left:
                chosen = b
                break
        if chosen is None:
            mid = box.bin_x0 + (n - 1) // 2
            chosen = box.with_x_bins(mid, mid)
        self._mp_box = chosen
        self._mp_dropped = n - (chosen.bin_x1 - chosen.bin_x0 + 1)
        if self._mp_dropped:
            self._mp_drop_total += self._mp_dropped
            self._mp_drop_events += 1
        self.x_minmax[res, 0] = chosen.bin_x0
        self.x_minmax[res, 1] = chosen.bin_x1
        # tensor_slice_inds is in 32-pillar *bins*; the dense limits are
        # derived from it below (lim = bin * dense_inp_slice_sz).
        batch_dict['tensor_slice_inds'] = (chosen.bin_x0, chosen.bin_x1)
        batch_dict['dense_crop'] = chosen.crop(suffix[0]) if suffix else None
        batch_dict['dense_crop_clip'] = self._mp_dropped > 0

    def post_eval(self):
        """Summarise mural_plus decisions at the end of an evaluation."""
        if self.mural_plus is None or not self._mp_choices:
            return
        from collections import Counter

        cnt = Counter(
            "res{}:{}".format(
                c["res_idx"],
                "sparse" if not c["suffix"] else "+".join(str(s) for s in c["suffix"]),
            )
            for c in self._mp_choices
        )
        print("mural_plus resolutions:", dict(sorted(cnt.items())))
        pred = sum(c["pred_ms"] for c in self._mp_choices if c["pred_ms"] == c["pred_ms"])
        print(f"mural_plus frames: {len(self._mp_choices)}, "
              f"mean predicted exec: {pred / max(1, len(self._mp_choices)):.1f} ms")
        print(f"mural_plus tile drops: {getattr(self, '_mp_drop_total', 0)} bins")

    # takes already sliced input
    def forward_eval_dense(self, conv_inp):
        if self.tail_trt is not None:
            out_dict = self.tail_trt(conv_inp, self.res_idx)
            if self.dense_conv_opt_on:
                return self.convert_trt_outputs(out_dict)
            outputs = [out_dict[nm] for nm in self.opt_outp_names]
            return self.dense_head.convert_out_to_pred_dicts(outputs), None

        if self.dense_conv_opt_on:
            outputs = self.opt_dense_convs(conv_inp)
            out_dict = {name: outp for name, outp in zip(self.opt_outp_names, outputs)}
            pred_dicts, topk_outputs = self.convert_trt_outputs(out_dict)
        else:
            outputs = self.opt_dense_convs(conv_inp)
            pred_dicts = self.dense_head.convert_out_to_pred_dicts(outputs)
            topk_outputs = None

        return pred_dicts, topk_outputs

    def optimize(self, fwd_data):
        optimize_start = time.time()

        self.inp_tensor_sizes[self.res_idx] = fwd_data.shape
        assert fwd_data.shape[-3] % self.dense_inp_slice_sz == 0

        if self.dense_head_scrpt is None:
            if self.dense_conv_opt_on:
                self.dense_head.instancenorm_mode()
            self.dense_head_scrpt = torch.jit.script(self.dense_head)

        # Not necessary but its ok
        self.dense_head.adjust_voxel_size_wrt_resolution(self.res_idx)

        if self.opt_dense_convs is None:
            self.opt_dense_convs = DenseConvsPipeline(self.backbone_3d,
                    self.backbone_2d, self.dense_head, self.dettype)
            self.opt_dense_convs.eval()

        input_names = ['conv_inp']
        print('Resolution idx:', self.res_idx, 'Input:', input_names[0], fwd_data.size())
        if self.dense_conv_opt_on:
            self.opt_dense_convs_output_names_pd = [name + str(i) for i in range(self.dense_head.num_det_heads) \
                    for name in self.dense_head.ordered_outp_names(False)]
            self.topk_outp_names = ('scores', 'class_ids', 'xs', 'ys')
            self.opt_dense_convs_output_names_topk = [name + str(i) for i in range(self.dense_head.num_det_heads) \
                    for name in self.topk_outp_names]
            self.opt_outp_names = self.opt_dense_convs_output_names_pd + self.opt_dense_convs_output_names_topk
        else:
            self.opt_outp_names = [name + str(i) for i in range(self.dense_head.num_det_heads) \
                    for name in self.dense_head.ordered_outp_names()]

        # Create a onnx and tensorrt file for each resolution

        opt = ("_opt"  if self.dense_conv_opt_on else "")
        grid_sz = fwd_data.size(2)

        # One engine for every resolution: dynamic H/W and res-aware BN inputs.
        # Every MURAL method uses the single dynamic tail engine; the graph
        # signature (DCO/attr-conv mode, topk inclusion, shape profile) is part
        # of the engine key so DCO-on and DCO-off variants never collide.
        if self.use_tail_trt_single:
            if self.tail_trt is None:
                from ..backbones_3d.tail_trt import TailTRT

                engine_dir = os.environ.get("TAIL_TRT_DIR") or os.path.abspath(
                    os.path.join(os.path.dirname(__file__), "../../../trt_engines")
                )
                num_obj = int(getattr(self.dense_head, "max_obj_per_sample", 192))
                max_hw = int(self.backbone_3d.sparse_shape[0]) // 8
                min_h = None if self.dense_conv_opt_on else 16
                min_w = None if self.dense_conv_opt_on else 4
                graph_sig = (
                    f"{self.dettype}-dco{int(self.dense_conv_opt_on)}-"
                    f"attr{int(bool(self.dense_head.optimize_attr_convs))}-"
                    f"inorm{int(self.dense_conv_opt_on)}-"
                    f"topk{int(self.dense_conv_opt_on)}-"
                    f"h{min_h or 'auto'}-{max_hw}-w{min_w or 'auto'}-{max_hw}-"
                    f"k{num_obj}"
                )
                self.tail_trt = TailTRT(
                    self.opt_dense_convs,
                    self.opt_outp_names,
                    cin=int(self.backbone_3d.backbone_channels["x_conv4"]),
                    max_grid=int(self.backbone_3d.sparse_shape[0]),
                    engine_dir=engine_dir,
                    tag=os.getenv("PMODE", "UNKNOWN_POWER_MODE"),
                    num_obj=num_obj,
                    graph_sig=graph_sig,
                    min_h=min_h,
                    min_w=min_w,
                )
                print(self.tail_trt.describe())
            self.optimization_done[self.res_idx] = True
            return

        onnx_path = self.model_cfg.ONNX_PATH + opt + f'_H{grid_sz}.onnx'
        if not os.path.exists(onnx_path):
            dynamic_axes = {
                "conv_inp": {
                    3: "width",
                },
            } if self.dense_conv_opt_on else {}

            torch.onnx.export(
                    self.opt_dense_convs,
                    fwd_data.detach(),
                    onnx_path,
                    input_names=input_names,
                    output_names=self.opt_outp_names,
                    dynamic_axes=dynamic_axes,
                    opset_version=17,
                    custom_opsets={"cuda_slicer": 17},
                    dynamo=False
            )

        power_mode = os.getenv('PMODE', 'UNKNOWN_POWER_MODE')
        if power_mode == 'UNKNOWN_POWER_MODE':
            print('WARNING! Power mode is unknown. Please export PMODE.')

        fname = onnx_path.split('/')[-1].split('.')[0]
        trt_path = f'./deploy_files/trt_engines/{power_mode}/{fname}.engine'
        print('Trying to load trt engine at', trt_path)
        try:
            self.fused_convs_trt[self.res_idx] = TRTWrapper(trt_path, input_names, self.opt_outp_names)
        except:
            print('TensorRT wrapper for fused_convs throwed exception, building the engine')
            if self.dense_conv_opt_on:
                N, C, H, W = (int(s) for s in fwd_data.shape)
                # NOTE assumes the point cloud range is a square H == max W
                max_W = H
                min_shape = (N, C, H, self.dense_inp_slice_sz)
                opt_shape = (N, C, H, max_W  - self.dense_inp_slice_sz)
                max_shape = (N, C, H, max_W)
                create_trt_engine(onnx_path, trt_path, input_names[0], min_shape, opt_shape, max_shape)
            else:
                create_trt_engine(onnx_path, trt_path, input_names[0])
            self.fused_convs_trt[self.res_idx] = TRTWrapper(trt_path, input_names, self.opt_outp_names)

        optimize_end = time.time()
        print(f'Optimization took {optimize_end-optimize_start} seconds.')

        self.optimization_done[self.res_idx] = True

    def convert_trt_outputs(self, out_tensors):
        pred_dicts = [dict() for i in range(self.dense_head.num_det_heads)]
        topk_outputs = [[None] * 4 for i in range(self.dense_head.num_det_heads)]
        for k, v in out_tensors.items():
            idx = int(k[-1]) # assumes the number at the end is 1 digit
            name = k[:-1]
            if k in self.opt_dense_convs_output_names_pd:
                pred_dicts[idx][name] = v
            else:
                topk_outputs[idx][self.topk_outp_names.index(name)] = v

        return pred_dicts, topk_outputs

    def get_training_loss(self):
        disp_dict = {}

        loss_rpn, tb_dict = self.dense_head.get_loss()
        tb_dict = {
                'loss_rpn': loss_rpn.item(),
                **tb_dict
                }

        loss = loss_rpn
        return loss, tb_dict, disp_dict

    def post_processing_pre(self, batch_dict):
        return (batch_dict,)

    def post_processing_post(self, pp_args):
        batch_dict = pp_args[0]
        post_process_cfg = self.model_cfg.POST_PROCESSING
        batch_size = batch_dict['batch_size']
        final_pred_dict = batch_dict['final_box_dicts']
        recall_dict = {}
        for index in range(batch_size):
            pred_boxes = final_pred_dict[index]['pred_boxes']

            recall_dict = self.generate_recall_record(
                    box_preds=pred_boxes.cuda(),
                    recall_dict=recall_dict, batch_index=index, data_dict=batch_dict,
                    thresh_list=post_process_cfg.RECALL_THRESH_LIST
                    )

        return final_pred_dict, recall_dict

    def calibrate(self, batch_size=1):
        if self.training:
            super().calibrate(1)
            self.res_idx = 0
            return None

        cur_res_idx = self.res_idx
        collect_calib_data = [False] * self.num_res
        calib_fnames = [""] * self.num_res
        calib_indices = None
        have_manifest = False
        for res_idx in range(self.num_res):
            self.res_idx = res_idx
            power_mode = os.getenv('PMODE', 'UNKNOWN_POWER_MODE')
            name = self.dettype + self.model_name + '_m' + str(self.method)
            calib_fnames[res_idx] = f"calib_files/{name}_{power_mode}_res{res_idx}.json"
            print('Trying to load calib file:', calib_fnames[res_idx])
            try:
                self.calibrators[res_idx].read_calib_data(calib_fnames[res_idx])
            except OSError:
                collect_calib_data[res_idx] = True

            self.calibration_on()
            print(f'Calibrating resolution {res_idx}')
            super().calibrate(1)

            if collect_calib_data[res_idx]:
                if not have_manifest:
                    from ...utils.calib_manifest import per_scene_indices
                    try:
                        calib_indices, n_scenes = per_scene_indices(self.dataset, 5)
                        print(f"Calibration manifest: {n_scenes} scenes x 5 = "
                              f"{len(calib_indices)} frames")
                    except Exception as e:
                        print(f"WARNING: shared manifest unavailable ({e}); "
                              f"using legacy frames")
                        calib_indices = None
                    have_manifest = True
                self.calibrators[res_idx].collect_data(
                    calib_fnames[res_idx], indices=calib_indices)
            self.calibration_off()
            self.sched_time_point_ms = 0
        self.clear_stats()
        self.res_idx = cur_res_idx

        self.e2e_min_times_ms = torch.tensor([c.get_e2e_min_ms() for c in self.calibrators])

        if self.calibrators[0].bb3d_exist:
            self.bb3d_timing_data = np.stack([c.bb3d_timing_data for c in self.calibrators]).T
            print('BB3D timing data collected for all resolutions.') # 512, num_res
            print(self.bb3d_timing_data.shape)
            # sort w.r.t first col (num_voxels)
            self.bb3d_timing_data_sorted = []
            for ri in range(self.num_res):
                sorted_data = self.bb3d_timing_data[np.argsort(self.bb3d_timing_data[:,ri])]
                self.bb3d_timing_data_sorted.append(sorted_data)

        if any(collect_calib_data):
            sys.exit()
        return None

    def pred_all_res_times(self, points):
        points_xy = points[:, 1:3]
        num_points = points_xy.size(0)
        pc0, all_pillar_counts = self.mpc_script(points_xy, 0)
        if self.dense_conv_opt_on:
            x_minmax = torch.from_numpy(get_xminmax_from_pc0(pc0.cpu().numpy()))
        else:
            x_minmax = torch.empty((self.num_res, 2), dtype=torch.int)
            for i in range(self.num_res):
                x_minmax[i, 0] = 0
                x_minmax[i, 1] = self.mpc_script.num_slices[i] - 1

        latencies = [0.] * self.num_res
        all_pillar_counts = all_pillar_counts.cpu().numpy()
        for i in range(self.num_res):
            pillar_counts = all_pillar_counts[i]
            latencies[i] = self.calibrators[i].pred_exec_time_ms(num_points,
                    pillar_counts, (x_minmax[i,1] - x_minmax[i,0] + 1).item())

        return latencies, x_minmax
