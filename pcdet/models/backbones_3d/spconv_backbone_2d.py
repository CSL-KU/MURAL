from functools import partial

import os

import torch.nn as nn
import torch

from ...utils.spconv_utils import replace_feature, spconv
from pcdet.ops.norm_funcs.res_aware_bnorm import ResAwareBatchNorm1d, ResAwareBatchNorm2d
from pcdet.ops.norm_funcs.fn_instance_norm import FnInstanceNorm
from typing import Tuple

def post_act_block(in_channels, out_channels, kernel_size, indice_key=None, stride=1, padding=0,
                   conv_type='subm', norm_fn=None):

    if conv_type == 'subm':
        conv = spconv.SubMConv2d(in_channels, out_channels, kernel_size, bias=False, indice_key=indice_key)
    elif conv_type == 'spconv':
        conv = spconv.SparseConv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                                   bias=False, indice_key=indice_key)
    elif conv_type == 'inverseconv':
        conv = spconv.SparseInverseConv2d(in_channels, out_channels, kernel_size, indice_key=indice_key, bias=False)
    else:
        raise NotImplementedError

    m = spconv.SparseSequential(
        conv,
        norm_fn(out_channels),
        nn.ReLU(),
    )

    return m


def post_act_block_dense(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, norm_fn=None):
    m = nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=padding, dilation=dilation, bias=False),
        norm_fn(out_channels),
        nn.ReLU(),
    )

    return m


class SparseBasicBlock(spconv.SparseModule):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, norm_fn=None, downsample=None, indice_key=None):
        super(SparseBasicBlock, self).__init__()

        assert norm_fn is not None
        bias = norm_fn is not None
        self.conv1 = spconv.SubMConv2d(
            inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=bias, indice_key=indice_key
        )
        self.bn1 = norm_fn(planes)
        self.relu = nn.ReLU()
        self.conv2 = spconv.SubMConv2d(
            planes, planes, kernel_size=3, stride=stride, padding=1, bias=bias, indice_key=indice_key
        )
        self.bn2 = norm_fn(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = replace_feature(out, self.bn1(out.features))
        out = replace_feature(out, self.relu(out.features))

        out = self.conv2(out)
        out = replace_feature(out, self.bn2(out.features))

        if self.downsample is not None:
            identity = self.downsample(x)

        out = replace_feature(out, out.features + identity.features)
        out = replace_feature(out, self.relu(out.features))

        return out


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, norm_fn=None, downsample=None):
        super(BasicBlock, self).__init__()

        assert norm_fn is not None
        bias = norm_fn is not None
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride=stride, padding=1, bias=bias)
        self.bn1 = norm_fn(planes)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=stride, padding=1, bias=bias)
        self.bn2 = norm_fn(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = self.relu(out)

        return out
    
    
class PillarBackBone8x(nn.Module):
    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        self.sparse_shape = grid_size[[1, 0]]
        
        block = post_act_block
        dense_block = post_act_block_dense

        self.conv1 = spconv.SparseSequential(
            block(32, 32, 3, norm_fn=norm_fn, padding=1, indice_key='subm1'),
            block(32, 32, 3, norm_fn=norm_fn, padding=1, indice_key='subm1'),
        )

        self.conv2 = spconv.SparseSequential(
            # [1600, 1408] <- [800, 704]
            block(32, 64, 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='spconv2', conv_type='spconv'),
            block(64, 64, 3, norm_fn=norm_fn, padding=1, indice_key='subm2'),
            block(64, 64, 3, norm_fn=norm_fn, padding=1, indice_key='subm2'),
        )

        self.conv3 = spconv.SparseSequential(
            # [800, 704] <- [400, 352]
            block(64, 128, 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='spconv3', conv_type='spconv'),
            block(128, 128, 3, norm_fn=norm_fn, padding=1, indice_key='subm3'),
            block(128, 128, 3, norm_fn=norm_fn, padding=1, indice_key='subm3'),
        )

        self.conv4 = spconv.SparseSequential(
            # [400, 352] <- [200, 176]
            block(128, 256, 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='spconv4', conv_type='spconv'),
            block(256, 256, 3, norm_fn=norm_fn, padding=1, indice_key='subm4'),
            block(256, 256, 3, norm_fn=norm_fn, padding=1, indice_key='subm4'),
        )
        
        norm_fn = partial(nn.BatchNorm2d, eps=1e-3, momentum=0.01)
        self.conv5 = nn.Sequential(
            # [200, 176] <- [100, 88]
            dense_block(256, 256, 3, norm_fn=norm_fn, stride=2, padding=1),
            dense_block(256, 256, 3, norm_fn=norm_fn, padding=1),
            dense_block(256, 256, 3, norm_fn=norm_fn, padding=1),
        )
        
        self.num_point_features = 256
        self.backbone_channels = {
            'x_conv1': 32,
            'x_conv2': 64,
            'x_conv3': 128,
            'x_conv4': 256,
            'x_conv5': 256
        }


    def forward(self, batch_dict):
        pillar_features, pillar_coords = batch_dict['pillar_features'], batch_dict['pillar_coords']
        batch_size = batch_dict['batch_size']
        input_sp_tensor = spconv.SparseConvTensor(
            features=pillar_features,
            indices=pillar_coords.int(),
            spatial_shape=self.sparse_shape,
            batch_size=batch_size
        )
        
        x_conv1 = self.conv1(input_sp_tensor)
        x_conv2 = self.conv2(x_conv1)
        x_conv3 = self.conv3(x_conv2)
        x_conv4 = self.conv4(x_conv3)
        x_conv4 = x_conv4.dense()
        x_conv5 = self.conv5(x_conv4)

        batch_dict.update({
            'multi_scale_2d_features': {
                'x_conv1': x_conv1,
                'x_conv2': x_conv2,
                'x_conv3': x_conv3,
                'x_conv4': x_conv4,
                'x_conv5': x_conv5,
            }
        })
        batch_dict.update({
            'multi_scale_2d_strides': {
                'x_conv1': 1,
                'x_conv2': 2,
                'x_conv3': 4,
                'x_conv4': 8,
                'x_conv5': 16,
            }
        })

        return batch_dict

#static method
def PillarRes18BackBone8x_pillar_calc(bev_img : torch.Tensor, num_slices : int) \
        -> Tuple[torch.Tensor,torch.Tensor]:
    bi_sz = bev_img.shape
    p0_ = bev_img.view(bi_sz[0], bi_sz[1], bi_sz[2], num_slices, \
            bi_sz[3]//num_slices).sum(dim=[0, 2, 4])

    x1 = torch.nn.functional.max_pool2d(bev_img, kernel_size=3, stride=2, padding=1)
    x2 = torch.nn.functional.max_pool2d(x1, kernel_size=3, stride=2, padding=1)
    x3 = torch.nn.functional.max_pool2d(x2, kernel_size=3, stride=2, padding=1)
    dims = [0, 2, 3] # leave C (num res)
    p1 = x1.sum(dim=dims)
    p2 = x2.sum(dim=dims)
    p3 = x3.sum(dim=dims)
    p0 = p0_.sum(dim=1)
    return p0_, torch.stack((p0, p1, p2, p3)) # return (num_res, num_slc) (num_layer, numres)

class PillarRes18BackBone8x(nn.Module):
    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg

        self.res_divs = model_cfg.get('RESOLUTION_DIV', [1.0])
        self.resdiv_mask = self.model_cfg.get('RESDIV_MASK', [True] * len(self.res_divs))
        norm_method = self.model_cfg.get('NORM_METHOD', 'Batch')
        if norm_method == 'ResAwareBatch':
            norm_fn = partial(ResAwareBatchNorm1d, res_divs=self.res_divs, \
                    resdiv_mask=self.resdiv_mask, eps=1e-3, momentum=0.01)
        else: #norm_method == 'Batch':
            norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        #elif norm_method == 'Instance':

        self.sparse_shape = grid_size[[1, 0]]

        block = post_act_block
        dense_block = post_act_block_dense

        self.conv1 = spconv.SparseSequential(
            SparseBasicBlock(32, 32, norm_fn=norm_fn, indice_key='res1'),
            SparseBasicBlock(32, 32, norm_fn=norm_fn, indice_key='res1'),
        )

        self.conv2 = spconv.SparseSequential(
            # [1600, 1408] <- [800, 704]
            block(32, 64, 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='spconv2', conv_type='spconv'),
            SparseBasicBlock(64, 64, norm_fn=norm_fn, indice_key='res2'),
            SparseBasicBlock(64, 64, norm_fn=norm_fn, indice_key='res2'),
        )

        self.conv3 = spconv.SparseSequential(
            # [800, 704] <- [400, 352]
            block(64, 128, 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='spconv3', conv_type='spconv'),
            SparseBasicBlock(128, 128, norm_fn=norm_fn, indice_key='res3'),
            SparseBasicBlock(128, 128, norm_fn=norm_fn, indice_key='res3'),
        )

        self.conv4 = spconv.SparseSequential(
            # [400, 352] <- [200, 176]
            block(128, 256, 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='spconv4', conv_type='spconv'),
            SparseBasicBlock(256, 256, norm_fn=norm_fn, indice_key='res4'),
            SparseBasicBlock(256, 256, norm_fn=norm_fn, indice_key='res4'),
        )
        
        if norm_method == 'Batch':
            norm_fn = partial(nn.BatchNorm2d, eps=1e-3, momentum=0.01)
        elif norm_method == 'ResAwareBatch':
            norm_fn = partial(ResAwareBatchNorm2d, res_divs=self.res_divs, \
                    resdiv_mask=self.resdiv_mask, eps=1e-3, momentum=0.01)
        elif norm_method == 'Instance':
            norm_fn = partial(FnInstanceNorm, eps=1e-3, momentum=0.01)

        self.conv5 = nn.Sequential(
            # [200, 176] <- [100, 88]
            dense_block(256, 256, 3, norm_fn=norm_fn, stride=2, padding=1),
            BasicBlock(256, 256, norm_fn=norm_fn),
            BasicBlock(256, 256, norm_fn=norm_fn),
        )

        self.num_point_features = 256
        self.backbone_channels = {
            'x_conv1': 32,
            'x_conv2': 64,
            'x_conv3': 128,
            'x_conv4': 256,
            'x_conv5': 256
        }

        # Grouped with respect to having same input size
        self.num_layer_groups = 4

        # Dense emulation of the last sparse stages (0 = disabled). With
        # DENSE_FROM_STAGE=3, conv3 and conv4 run as TRT dense convolutions on
        # the bounding box of the active pillars and the result is written as a
        # full-grid dense tensor, exactly like the sparse path's ``.dense()``.
        self.dense_from_stage = int(os.environ.get('DENSE_FROM_STAGE', '0') or 0)
        self.dense_trt_dir = os.environ.get(
            'DENSE_TRT_DIR',
            os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../trt_engines')),
        )
        self._dense_trt = None

    def prepare_dense_stages(self, engine_dir=None):
        """Build/load the dense TRT stage engines (no-op when disabled).

        Stages are added on demand, so changing ``dense_from_stage`` at runtime
        (e.g. mix4 vs mix34 in a benchmark) loads only what is missing.
        """
        if not self.dense_from_stage:
            return self._dense_trt
        from .dense_trt import make_dense_trt_stages

        gmax = int(self.sparse_shape[0])
        need = {
            k: gmax >> max(0, k - 1)
            for k in range(self.dense_from_stage - 1, 4)
        }
        if self._dense_trt is None:
            self._dense_trt = {}
        missing = {k: v for k, v in need.items() if k not in self._dense_trt}
        if missing:
            self._dense_trt.update(
                make_dense_trt_stages(self, engine_dir or self.dense_trt_dir, missing)
            )
        return self._dense_trt

    @staticmethod
    def _run_tile_drop(batch_dict):
        """Apply the detector's plus tile-drop decision, if one is installed.

        Called at the merge point (after the sparse prefix, before densify), so
        a deadline misprediction can still shrink the dense work.
        """
        fn = batch_dict.get('_mp_tile_drop')
        if fn is not None:
            fn(batch_dict)

    def dense_tail(self, x_in, res_div, res_idx, num_voxels=None, crop=None,
                   clip=False):
        """Run the last ``dense_from_stage..4`` stages densely.

        ``x_in`` is the sparse output of the stage before the first dense one
        (conv2 for DENSE_FROM_STAGE=3, conv3 for =4). Returns the full-grid
        ``x_conv4`` tensor, identical to the sparse path's ``.dense()``.

        ``crop`` is the scheduler-fixed ``(y0, x0, h, w)`` at this entry lattice;
        using it keeps the executed shape equal to the predicted one.
        """
        from .dense_emulate import densify
        from .dense_trt import MIN_HW, collect_bn_params

        dense_stages = self.prepare_dense_stages()
        grid = int(self.sparse_shape[0] / res_div)
        first = self.dense_from_stage - 1
        n_stages = 4 - first

        if x_in.features.shape[0] == 0:
            if num_voxels is not None:
                num_voxels.extend([0] * n_stages)
            return torch.zeros(
                (1, self.backbone_channels['x_conv4'], grid >> 3, grid >> 3),
                device=x_in.features.device, dtype=x_in.features.dtype,
            )
        # Each chained strided stage needs one more cell of halo than the
        # previous one: k strided stages need origin % 2**k == 0 (otherwise the
        # stride-2 windows are off by one) and 2**k cells of padding (otherwise
        # the last stage loses the output row/column just past the bbox).
        stride_pad = 2 ** n_stages

        if crop is not None and int(os.environ.get('MP_DEBUG', '0')) > 0:
            _ys = x_in.indices[:, 1]
            _xs = x_in.indices[:, 2]
            print(f"[MPDBG] res={res_idx} dfs={self.dense_from_stage} grid={grid} "
                  f"resdiv={res_div} crop={tuple(int(v) for v in crop)} "
                  f"y=[{int(_ys.min())},{int(_ys.max())}] "
                  f"x=[{int(_xs.min())},{int(_xs.max())}] n={int(_ys.numel())} "
                  f"lattice={grid >> max(0, first - 1)}", flush=True)

        # input of stage ``first`` lives on the ``grid >> (first - 1)`` lattice
        if crop is not None:
            dense, mask, origin = densify(
                x_in.features, x_in.indices, grid >> max(0, first - 1),
                box=crop, clip=clip,
            )
        else:
            dense, mask, origin = densify(
                x_in.features, x_in.indices, grid >> max(0, first - 1),
                pad=stride_pad, align=stride_pad, round_to=8,
            )
        for stage_idx in range(first, 4):
            h, w = dense.shape[2], dense.shape[3]
            if h < MIN_HW or w < MIN_HW:
                import torch.nn.functional as F

                pad = (0, max(0, MIN_HW - w), 0, max(0, MIN_HW - h))
                dense = F.pad(dense, pad)
                mask = F.pad(mask, pad)
            params = collect_bn_params(self, stage_idx, res_idx)
            dense, mask = dense_stages[stage_idx](dense, mask, params)
            origin = (origin[0] // 2, origin[1] // 2)
            if num_voxels is not None:
                num_voxels.append(int(mask.sum()))

        out = torch.zeros(
            (1, dense.shape[1], grid >> 3, grid >> 3),
            device=dense.device, dtype=dense.dtype,
        )
        h, w = dense.shape[2], dense.shape[3]
        out[:, :, origin[0]:origin[0] + h, origin[1]:origin[1] + w] = dense
        return out

    def get_inds_dividers(self, tile_size_voxels):
        # numbers here are determined with respect to strides
        return [tile_size_voxels / float(s) for s in (2,4,8)]

    def sparse_outp_downscale_factor(self):
        return 8 # 3 convs with stride of 2

    def forward_up_to_dense(self, batch_dict):
        pillar_features, pillar_coords = batch_dict['pillar_features'], batch_dict['pillar_coords']
        batch_size = batch_dict['batch_size']

        record_time = batch_dict.get('record_time', False)
        record_vcounts = batch_dict.get('record_int_vcounts', False)
        # int: intermediary
        record_int_vcoords = batch_dict.get('record_int_vcoords', False)
        record_int_indices = batch_dict.get('record_int_indices', False)

        if record_time:
            events=[torch.cuda.Event(enable_timing=True)]
            events[-1].record()
        if record_vcounts:
            num_voxels=[pillar_coords.size(0)]
        if record_int_vcoords:
            vcoords = []
            tile_size_voxels = batch_dict['tile_size_voxels']
            num_tiles = batch_dict['num_tiles']
        if record_int_indices:
            vinds = []

        resdiv = batch_dict.get('resolution_divider', 1)
        sparse_shape = [int(s/resdiv) for s in self.sparse_shape]
        input_sp_tensor = spconv.SparseConvTensor(
            features=pillar_features,
            indices=pillar_coords.int(),
            spatial_shape=sparse_shape,
            batch_size=batch_size
        )

        #x_conv1 = self.conv1(input_sp_tensor)
        #x_conv2 = self.conv2(x_conv1)
        #x_conv3 = self.conv3(x_conv2)
        #x_conv4 = self.conv4(x_conv3)

        # A dense suffix is described by its first stage (0-based): 0..3 means
        # conv{start+1}..conv4 run as TensorRT dense convolutions. ``>= 5`` (or 0)
        # means the whole tail stays sparse. Recording modes always use sparse.
        dense_start = self.dense_from_stage - 1
        dense_ok = 0 <= dense_start <= 3 and not (
            record_time or record_int_vcoords or record_int_indices
        )
        if dense_ok and dense_start == 0:
            self._run_tile_drop(batch_dict)
            batch_dict['x_conv4_out'] = self.dense_tail(
                input_sp_tensor,
                resdiv,
                batch_dict.get('resolution_idx', 0),
                num_voxels if record_vcounts else None,
                crop=batch_dict.get('dense_crop'),
                clip=batch_dict.get('dense_crop_clip', False),
            )

        x_conv1 = self.conv1(input_sp_tensor)
        if dense_ok and dense_start == 1:
            # conv2..4 dense: densify right after conv1
            self._run_tile_drop(batch_dict)
            batch_dict['x_conv4_out'] = self.dense_tail(
                x_conv1,
                resdiv,
                batch_dict.get('resolution_idx', 0),
                num_voxels if record_vcounts else None,
                crop=batch_dict.get('dense_crop'),
                clip=batch_dict.get('dense_crop_clip', False),
            )
        else:
            x_conv2_0 = self.conv2[0][0](x_conv1)

            if record_time:
                events.append(torch.cuda.Event(enable_timing=True))
                events[-1].record()
            if record_vcounts:
                num_voxels.append(x_conv2_0.indices.size(0))
            if record_int_indices:
                vinds.append(x_conv2_0.indices)
            if record_int_vcoords:
                voxel_tile_coords = torch.div(x_conv2_0.indices[:, -1], tile_size_voxels // 2, \
                        rounding_mode='trunc')
                voxel_dist = torch.bincount(voxel_tile_coords, minlength=num_tiles)[:num_tiles]
                vcoords.append(voxel_dist.unsqueeze(0))

            x_conv2_0 = x_conv2_0.replace_feature(self.conv2[0][1](x_conv2_0.features))
            x_conv2_0 = x_conv2_0.replace_feature(self.conv2[0][2](x_conv2_0.features))
            x_conv2_1 = self.conv2[1](x_conv2_0)
            x_conv2 = self.conv2[2](x_conv2_1)


            # Dense emulation of conv3/conv4: skip the sparse tail entirely and write
            # the same full-grid dense tensor the sparse path's ``.dense()`` gives.
            if dense_ok and dense_start == 2:
                self._run_tile_drop(batch_dict)
                batch_dict['x_conv4_out'] = self.dense_tail(
                    x_conv2,
                    resdiv,
                    batch_dict.get('resolution_idx', 0),
                    num_voxels if record_vcounts else None,
                    crop=batch_dict.get('dense_crop'),
                    clip=batch_dict.get('dense_crop_clip', False),
                )
            else:
                x_conv3_0 = self.conv3[0][0](x_conv2)

                if record_time:
                    events.append(torch.cuda.Event(enable_timing=True))
                    events[-1].record()
                if record_vcounts:
                    num_voxels.append(x_conv3_0.indices.size(0))
                if record_int_indices:
                    vinds.append(x_conv3_0.indices)
                if record_int_vcoords:
                    voxel_tile_coords = torch.div(x_conv3_0.indices[:, -1], tile_size_voxels // 4, \
                            rounding_mode='trunc')
                    voxel_dist = torch.bincount(voxel_tile_coords, minlength=num_tiles)[:num_tiles]
                    vcoords.append(voxel_dist.unsqueeze(0))

                x_conv3_0 = x_conv3_0.replace_feature(self.conv3[0][1](x_conv3_0.features))
                x_conv3_0 = x_conv3_0.replace_feature(self.conv3[0][2](x_conv3_0.features))
                x_conv3_1 = self.conv3[1](x_conv3_0)
                x_conv3 = self.conv3[2](x_conv3_1)

                if dense_ok and dense_start == 3:
                    self._run_tile_drop(batch_dict)
                    batch_dict['x_conv4_out'] = self.dense_tail(
                        x_conv3,
                        resdiv,
                        batch_dict.get('resolution_idx', 0),
                        num_voxels if record_vcounts else None,
                        crop=batch_dict.get('dense_crop'),
                        clip=batch_dict.get('dense_crop_clip', False),
                    )
                else:
                    x_conv4_0 = self.conv4[0][0](x_conv3)

                    if record_time:
                        events.append(torch.cuda.Event(enable_timing=True))
                        events[-1].record()
                    if record_vcounts:
                        num_voxels.append(x_conv4_0.indices.size(0))
                    if record_int_indices:
                        vinds.append(x_conv4_0.indices)
                    if record_int_vcoords:
                        voxel_tile_coords = torch.div(x_conv4_0.indices[:, -1], tile_size_voxels // 8, \
                                rounding_mode='trunc')
                        voxel_dist = torch.bincount(voxel_tile_coords, minlength=num_tiles)[:num_tiles]
                        vcoords.append(voxel_dist.unsqueeze(0))

                    x_conv4_0 = x_conv4_0.replace_feature(self.conv4[0][1](x_conv4_0.features))
                    x_conv4_0 = x_conv4_0.replace_feature(self.conv4[0][2](x_conv4_0.features))
                    x_conv4_1 = self.conv4[1](x_conv4_0)
                    x_conv4 = self.conv4[2](x_conv4_1)

                    batch_dict['x_conv4_out'] = x_conv4.dense()

        if record_time:
            events.append(torch.cuda.Event(enable_timing=True))
            events[-1].record()
            batch_dict['bb3d_layer_time_events'] = events
        if record_vcounts:
            batch_dict['bb3d_num_voxels'] = num_voxels
        if record_int_indices:
            batch_dict['bb3d_intermediary_vinds'] = vinds
        if record_int_vcoords:
            batch_dict['bb3d_intermediary_vcoords'] = vcoords

        return batch_dict

    # this function emulates the sparse convolutions and calculates the
    # number of voxels for each stage
    def sparse_convs_num_pillars_calc(self, bev_img : torch.Tensor) -> torch.Tensor:
        num_pillars = torch.empty(self.num_layer_groups, device=bev_img.device)
        x1 = torch.nn.functional.max_pool2d(bev_img, kernel_size=3, stride=2, padding=1)
        x2 = torch.nn.functional.max_pool2d(x1, kernel_size=3, stride=2, padding=1)
        x3 = torch.nn.functional.max_pool2d(x2, kernel_size=3, stride=2, padding=1)
        num_pillars[0] = bev_img.sum()
        num_pillars[1] = x1.sum()
        num_pillars[2] = x2.sum()
        num_pillars[3] = x3.sum()
        return num_pillars

    def forward_dense(self, x_conv4):
        return self.conv5(x_conv4)

    def forward(self, batch_dict):
        batch_dict = self.forward_up_to_dense(batch_dict)
        x_conv4 = batch_dict['x_conv4_out']
        x_conv5 = self.forward_dense(x_conv4)

        # batch_dict.update({
        #     'encoded_spconv_tensor': out,
        #     'encoded_spconv_tensor_stride': 8
        # })
        batch_dict.update({
            'multi_scale_2d_features': {
                #'x_conv1': x_conv1,
                #'x_conv2': x_conv2,
                #'x_conv3': x_conv3,
                'x_conv4': x_conv4,
                'x_conv5': x_conv5,
            }
        })
        del batch_dict['x_conv4_out']
        batch_dict.update({
            'multi_scale_2d_strides': {
                'x_conv1': 1,
                'x_conv2': 2,
                'x_conv3': 4,
                'x_conv4': 8,
                'x_conv5': 16,
            }
        })
        
        return batch_dict
