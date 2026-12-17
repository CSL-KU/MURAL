"""Combined PillarNet baselines: load 0.100/0.128/0.200 PillarNetOpt models
and switch between them at runtime using the same WCET rule as MURAL method 10.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from easydict import EasyDict

from .detector3d_template import Detector3DTemplate
from .pillarnet_opt import PillarNetOpt
from ...config import cfg_from_yaml_file


class PillarNetMultiBaseline(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.model_name = self.model_cfg.NAME + '_' + self.model_cfg.NAME_POSTFIX
        self.num_models = len(self.model_cfg.MULTI_BASELINES)
        self.wcet_ms = None

        models = []
        for b in self.model_cfg.MULTI_BASELINES:
            cfg_i = EasyDict()
            cfg_from_yaml_file(b["CFG"], cfg_i)
            ds_i = copy.copy(dataset)
            for proc in cfg_i.DATA_CONFIG.DATA_PROCESSOR:
                if "VOXEL_SIZE" in proc:
                    vox = list(proc["VOXEL_SIZE"])
                    ds_i.voxel_size = vox
                    pcr = np.array(ds_i.point_cloud_range, dtype=np.float32)
                    gs = (pcr[3:6] - pcr[0:3]) / np.array(vox, dtype=np.float32)
                    ds_i.grid_size = np.round(gs).astype(np.int64)
            sub = PillarNetOpt(model_cfg=cfg_i.MODEL, num_class=num_class,
                               dataset=ds_i)
            models.append(sub)
        self.baseline_models = torch.nn.ModuleList(models)
        self._eval_dict["resolution_selections"] = [0] * self.num_models

    def load_params_from_file(self, filename, logger, to_cpu=False):
        for m, b in zip(self.baseline_models, self.model_cfg.MULTI_BASELINES):
            m.load_params_from_file(b["CKPT"], logger=logger, to_cpu=to_cpu)

    def load_wcet(self):
        wcets = []
        for m in self.baseline_models:
            wcets.append(float(m.calibrators[0].get_e2e_wcet_ms()))
        self.wcet_ms = wcets

    def calibrate(self, batch_size=1):
        if self.training:
            super().calibrate(1)
            return None
        for m in self.baseline_models:
            # Loads the baseline calibration JSON and warms its TRT engine.
            m.calibrate()
        self.load_wcet()
        # Initialize outer hooks and _det_dict_copy for deadline-miss fallback.
        super().calibrate(1)
        self.clear_stats()
        self.latest_batch_dict = None
        self.latest_valid_dets = None
        self.dl_miss_streak = 0
        return None

    def forward(self, batch_dict):
        if self.training:
            assert False
        return self.forward_eval(batch_dict)

    def forward_eval(self, batch_dict):
        if self.wcet_ms is None:
            self.load_wcet()
        t = time.time()
        passed_ms = (t - batch_dict["start_time_sec"]) * 1000.0
        time_left = (batch_dict["abs_deadline_sec"] - time.time()) * 1000.0
        selected = self.num_models - 1
        for i, wc in enumerate(self.wcet_ms):
            pred_latency = wc - passed_ms
            if pred_latency < time_left:
                selected = i
                break
        self.res_idx = selected
        self._eval_dict["resolution_selections"][selected] += 1
        # Execute only the selected baseline's forward path. The outer hooks
        # handle preprocessing, deadline accounting, and postprocessing.
        return self.baseline_models[selected].forward_eval(batch_dict)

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
                box_preds=pred_boxes.cuda(), recall_dict=recall_dict,
                batch_index=index, data_dict=batch_dict,
                thresh_list=post_process_cfg.RECALL_THRESH_LIST,
            )
        return final_pred_dict, recall_dict
