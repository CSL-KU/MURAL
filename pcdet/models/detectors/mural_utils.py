import torch
import numba
import numpy as np
from pcdet.ops.norm_funcs.res_aware_bnorm import ResAwareBatchNorm1d, ResAwareBatchNorm2d
from pcdet.models.backbones_3d.spconv_backbone_2d import PillarRes18BackBone8x_pillar_calc
from pcdet.models.backbones_3d.spconv_backbone import VoxelResBackBone8x_voxel_calc_3d
from typing import Dict, List, Tuple, Optional, Final

def set_bn_resolution(resawarebns, res_idx):
    for rabn in resawarebns:
        rabn.setResIndex(res_idx)

def interpolate_batch_norms(resawarebns, max_grid_l):
    for rabn in resawarebns:
        rabn.interpolate(max_grid_l)

def get_all_resawarebn(model):
    resaware1dbns, resaware2dbns = [], []
    for module in model.modules():
        if isinstance(module, ResAwareBatchNorm1d):
            resaware1dbns.append(module)
        elif isinstance(module, ResAwareBatchNorm2d):
            resaware2dbns.append(module)
    return resaware1dbns, resaware2dbns

@numba.jit(nopython=True)
def get_xminmax_from_pc0(pc0):
    xminmax = np.empty((pc0.shape[0], 2), dtype=np.int32)
    for i in range(pc0.shape[0]):
        min_idx, max_idx = -1, -1
        for j in range(pc0.shape[1]):
            if pc0[i,j] != 0:
                if min_idx == -1:
                    min_idx = j
                max_idx = j
        xminmax[i, 0] = min_idx
        xminmax[i, 1] = max_idx
    return xminmax

@torch.jit.script
def get_slice_range(down_scale_factor : int, x_min: int, x_max: int, maxsz: int) \
        -> Tuple[int, int]:
    dsf = down_scale_factor
    x_min, x_max = x_min // dsf, x_max // dsf + 1
    denom = 4 # denom is dependent on strides within the dense covs
    minsz = 16

    rng = (x_max - x_min)
    if rng < minsz:
        diff = minsz - rng
        if x_max + diff <= maxsz:
            x_max += diff
        elif x_min - diff >= 0:
            x_min -= diff
        #else: # very unlikely
        #    pass
        rng = (x_max - x_min)

    pad = denom - (rng % denom)
    if pad == denom:
        pass
    elif x_min >= pad: # pad from left
        x_min -= pad
    elif (maxsz - x_max) >= pad: # pad from right
        x_max += pad
    else: # don't slice
        x_min, x_max = 0 , maxsz
    return x_min, x_max

@torch.jit.script
def slice_tensor(down_scale_factor : int, x_min: int, x_max: int, inp : torch.Tensor) \
        -> Tuple[torch.Tensor, int, int]:
    x_min, x_max = get_slice_range(down_scale_factor, x_min, x_max, inp.size(3))
    return inp[..., x_min:x_max].contiguous(), x_min, x_max

# This will be used to generate the onnx
class DenseConvsPipeline(torch.nn.Module):
    def __init__(self, backbone_3d, backbone_2d, dense_head, dettype):
        super().__init__()
        self.backbone_3d = backbone_3d
        self.backbone_2d = backbone_2d
        self.dense_head = dense_head
        self.optimize_attr_convs = dense_head.model_cfg.OPTIMIZE_ATTR_CONVS
        self.dettype = dettype

    def forward(self, x_conv4 : torch.Tensor) -> List[torch.Tensor]:
        if self.dettype == 'PillarNet':
            x_conv5 = self.backbone_3d.forward_dense(x_conv4)
            data_dict = self.backbone_2d({"multi_scale_2d_features" :
                {"x_conv4": x_conv4, "x_conv5": x_conv5}})
        elif self.dettype == 'PointPillarsCP' or self.dettype == 'CenterPointVN':
            data_dict = {'spatial_features_2d': self.backbone_2d(x_conv4)}

        if self.optimize_attr_convs:
            outputs = self.dense_head.forward_pre(data_dict['spatial_features_2d'])
            shr_conv_outp = outputs[0]
            heatmaps = outputs[1:]

            topk_outputs = self.dense_head.forward_topk_trt(heatmaps)

            ys_all = [topk_outp[2] for topk_outp in topk_outputs]
            xs_all = [topk_outp[3] for topk_outp in topk_outputs]

            sliced_inp = self.dense_head.slice_shr_conv_outp(shr_conv_outp, ys_all, xs_all)
            outputs = self.dense_head.forward_sliced_inp_trt(sliced_inp)
            for topk_output in topk_outputs:
                outputs += topk_output

            return outputs
        else:
            return self.dense_head.forward_up_to_topk(data_dict['spatial_features_2d'])

class MultiVoxelCounter(torch.nn.Module):
    # Pass the args in cpu , pillar sizes should be [N,2], pc_range should be [6]
    grid_sizes: Final[List[List[int]]]
    num_slices: Final[List[int]]
    num_res : Final[int]
    slice_sz : Final[int]
    pillar_sizes : torch.Tensor
    pc_range_min: torch.Tensor
    pillar_sizes_cpu : torch.Tensor
    pc_range_min_cpu: torch.Tensor
    dettype: str

    def __init__(self, pillar_sizes : torch.Tensor, pc_ranges : torch.Tensor,
                 slice_sz: int = 32, dettype: str = 'PillarNet'):
        super().__init__()
        self.dettype = dettype

        # For 3D (CenterPointVN), keep all 3 dimensions; for 2D (PillarNet), use only XY
        is_3d = (dettype == 'CenterPointVN')
        self.num_res = len(pillar_sizes)

        # Initialize grid sizes and other parameters
        grid_sizes = torch.zeros((self.num_res, 3), dtype=torch.int)
        dims = 3 if is_3d else 2
        w_dim = 0
        num_slices = [0] * self.num_res
        pc_range_mins = torch.empty((self.num_res, dims))
        for i, (ps, pc_range) in enumerate(zip(pillar_sizes[:, :dims], pc_ranges)):
            length = pc_range[3:3+dims] - pc_range[:dims]
            grid_sizes[i][:dims] = torch.round(length / ps)
            num_slices[i] = (grid_sizes[i, w_dim] // slice_sz).item()
            pc_range_mins[i] = pc_range[:dims]

        self.slice_sz = slice_sz
        self.grid_sizes = grid_sizes.tolist()
        self.pc_range_mins_cpu = pc_range_mins
        self.pillar_sizes_cpu = pillar_sizes[:, :dims]
        self.pillar_sizes = self.pillar_sizes_cpu.cuda()
        self.pc_range_mins = pc_range_mins.cuda()
        self.num_slices = num_slices

        print('is_3d', is_3d)
        print('pillar_sizes', self.pillar_sizes_cpu)
        print('pc_range_mins', pc_range_mins)
        print('num_slices', num_slices)
        print('grid_sizes', self.grid_sizes)
        print('dettype', dettype)

    #@torch.jit.export
    def forward_pillar(self, points_xy : torch.Tensor, first_res_idx : int = 0) \
            -> Tuple[torch.Tensor, torch.Tensor]:
        fri = first_res_idx
        cur_num_res = self.num_res - fri
        grid_sz = self.grid_sizes[fri] # get biggest grid
        batch_grid = torch.zeros([1, cur_num_res, grid_sz[0], grid_sz[1]],
                                      device=points_xy.device, dtype=torch.float32)

        expanded_pts = points_xy.unsqueeze(1).expand(-1, cur_num_res, -1)
        batch_point_coords = ((expanded_pts - self.pc_range_mins[fri:]) / \
                self.pillar_sizes[fri:]).int()

        inds = torch.arange(cur_num_res, device=points_xy.device).unsqueeze(0)
        inds = inds.expand(batch_point_coords.size(0), -1).flatten()
        batch_grid[:, inds, batch_point_coords[:, :, 1].flatten(),
                   batch_point_coords[:, :, 0].flatten()] = 1.0

        pc0, pillar_counts = PillarRes18BackBone8x_pillar_calc(batch_grid,
                self.num_slices[fri])
        return pc0, pillar_counts.T

    #@torch.jit.export
    def forward_voxel(self, points_xyz : torch.Tensor, first_res_idx : int = 0) \
            -> Tuple[torch.Tensor, torch.Tensor]:
        """
        3D version that handles XYZ points.
        Creates a 3D occupancy grid of shape (N, C, H, W, L) where C=num_res.
        Following max_pool3d convention: (N, C, D, H, W) -> in our case (N, C, Y, X, Z)
        where Y=height, X=width, Z=depth
        """
        fri = first_res_idx
        cur_num_res = self.num_res - fri
        grid_sz = self.grid_sizes[fri] # [X, Y, Z] sizes

        # Create 3D grid in NCDHW: (N=1, C=num_res, D=Z, H=Y, W=X)
        batch_grid = torch.zeros([1, cur_num_res, grid_sz[2], grid_sz[1], grid_sz[0]],
                                      device=points_xyz.device, dtype=torch.float32)

        expanded_pts = points_xyz.unsqueeze(1).expand(-1, cur_num_res, -1)
        batch_point_coords = ((expanded_pts - self.pc_range_mins[fri:]) / \
                self.pillar_sizes[fri:]).int()

        inds = torch.arange(cur_num_res, device=points_xyz.device).unsqueeze(0)
        inds = inds.expand(batch_point_coords.size(0), -1).flatten()

        # Set occupancy: grid[:, res_idx, D, H, W] = 1.0
        # NCDHW mapping: z->D (dim 2), y->H (dim 3), x->W (dim 4)
        batch_grid[:, inds,
                   batch_point_coords[:, :, 2].flatten(),  # Z -> D dimension
                   batch_point_coords[:, :, 1].flatten(),  # Y -> H dimension
                   batch_point_coords[:, :, 0].flatten()] = 1.0  # X -> W dimension

        pc0, voxel_counts = VoxelResBackBone8x_voxel_calc_3d(batch_grid,
                self.num_slices[fri])  # bulk of computation happens here
        return pc0, voxel_counts.T

    @torch.jit.export
    def forward_count_one(self, points_xy: torch.Tensor, i: int) -> torch.Tensor:
        gx = self.grid_sizes[i][0]
        gy = self.grid_sizes[i][1]
        grid = torch.zeros([1, 1, gx + 8, gy + 8],
                           device=points_xy.device, dtype=torch.float32)
        coords = ((points_xy - self.pc_range_mins[i]) /
                  self.pillar_sizes[i]).int()
        grid[0, 0, coords[:, 1], coords[:, 0]] = 1.0
        _, counts = PillarRes18BackBone8x_pillar_calc(grid, 1)
        return counts[:, 0]

    @torch.jit.export
    def forward_counts(self, points_xy : torch.Tensor, first_res_idx : int = 0) \
            -> torch.Tensor:
        """Per-resolution voxel counts, computed at each resolution's native grid.

        Only resolutions ``first_res_idx..num_res-1`` are evaluated. The
        counts are identical to ``forward()``'s second return value; the dense
        occupancy grid and its maxpools are built at each resolution's own
        size instead of padding every channel into the res-0 grid.
        """
        fri = first_res_idx
        out = torch.zeros((self.num_res, 4), dtype=torch.float32,
                          device=points_xy.device)
        for i in range(fri, self.num_res):
            gx = self.grid_sizes[i][0]
            gy = self.grid_sizes[i][1]
            # Extra zero border: maxpool boundary dilation of the old shared
            # 1024-grid must not truncate active cells near the native edge.
            grid = torch.zeros([1, 1, gx + 8, gy + 8],
                               device=points_xy.device, dtype=torch.float32)
            coords = ((points_xy - self.pc_range_mins[i]) /
                      self.pillar_sizes[i]).int()
            grid[0, 0, coords[:, 1], coords[:, 0]] = 1.0
            # Only the total counts per pyramid level are needed here, so a
            # single x slice avoids padding the width to a multiple of
            # num_slices[i].
            _, counts = PillarRes18BackBone8x_pillar_calc(grid, 1)
            out[i, :] = counts[:, 0]
        return out

    def forward(self, points_inds : torch.Tensor, first_res_idx : int = 0) \
            -> Tuple[torch.Tensor, torch.Tensor]:
        if self.dettype == 'PillarNet':
            return self.forward_pillar(points_inds, first_res_idx)
        else: # self.dettype == 'CenterPointVN':
            return self.forward_voxel(points_inds, first_res_idx)

    @torch.jit.export
    def get_minmax_inds(self, points_x : torch.Tensor) -> torch.Tensor:
        xmin, xmax = torch.aminmax(points_x)
        minmax = torch.stack((xmin, xmax))
        minmax_s = (minmax.unsqueeze(0) - self.pc_range_mins[:, 0:1]) / \
                self.pillar_sizes
        return (minmax_s.int() // self.slice_sz).cpu()

