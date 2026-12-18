"""Dense emulation of PillarNet sparse backbone stages.

A stage (conv1..conv4) is executed as dense 3x3 convolutions on the bounding
box of the active BEV pillars. The dense conv formula evaluated at active
sites is identical to spconv; to keep it exact, the active mask is carried
through the stage and reapplied after every conv/BN/ReLU, and the mask is
downsampled for the strided 3x3 transition.

The input is densified over the bounding box of its active cells, padded by
one cell. Cells outside the box are empty in the sparse tensor too, so zero
padding there is exact and no halo beyond the box is required.

BN statistics are the resolution-specific running statistics of the
``ResAwareBatchNorm`` layers (``layers[res_idx]``).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

_WEIGHT_CACHE: Dict[int, Tuple[torch.Tensor, torch.Tensor | None]] = {}


def reset_dense_caches():
    _WEIGHT_CACHE.clear()


def _conv2d_params(module):
    key = id(module)
    cached = _WEIGHT_CACHE.get(key)
    if cached is None:
        weight = module.weight.detach().permute(0, 3, 1, 2).contiguous()
        bias = None if module.bias is None else module.bias.detach()
        cached = (weight, bias)
        _WEIGHT_CACHE[key] = cached
    return cached


def _stride_of(module) -> int:
    return 2 if type(module).__name__.startswith("SparseConv") else 1


def _bn_layer(module, res_idx: int):
    layers = getattr(module, "layers", None)
    if layers is not None:
        return layers[min(res_idx, len(layers) - 1)]
    return module


def _apply_bn(module, x: torch.Tensor, res_idx: int) -> torch.Tensor:
    layer = _bn_layer(module, res_idx)
    return F.batch_norm(
        x,
        layer.running_mean,
        layer.running_var,
        layer.weight,
        layer.bias,
        training=False,
        eps=layer.eps,
    )


def densify(features, coords, grid: int, pad: int = 1, align: int = 1, full_grid: bool = False, round_to: int = 1, box=None, clip: bool = False):
    """Scatter sparse features into a dense crop (or full grid) + mask.

    ``round_to`` grows the crop at the bottom/right to a multiple of that value
    (zero cells, mask 0), which keeps the TensorRT crop shapes and output
    buffers stable across frames instead of one new shape per frame.

    ``box`` = ``(y0, x0, h, w)`` uses a caller-fixed crop instead of deriving one
    from the coordinates. The scheduling decision predicts this exact shape, so
    execution must not recompute it; the box is a superset of the active cells
    and zero padding outside is exact.
    """
    ys = coords[:, 1].long()
    xs = coords[:, 2].long()
    # A transposed (non-contiguous) source makes the index_put below ~1.8x
    # slower, so pay for one contiguous copy up front.
    feat_t = features.t().contiguous()

    if full_grid:
        channels = features.shape[1]
        dense = torch.zeros((1, channels, grid, grid), device=features.device, dtype=features.dtype)
        dense[0, :, ys, xs] = feat_t
        mask = torch.zeros((1, 1, grid, grid), device=features.device, dtype=features.dtype)
        mask[0, 0, ys, xs] = 1.0
        return dense, mask, (0, 0)

    if box is not None:
        y0, x0, h, w = (int(v) for v in box)
        inside = (
            (ys >= y0) & (ys < y0 + h) & (xs >= x0) & (xs < x0 + w)
        )
        if ys.numel() and not bool(inside.all()):
            if not clip:
                raise RuntimeError(
                    f"active cells outside the fixed crop "
                    f"y[{y0},{y0+h}) x[{x0},{x0+w}) grid={grid} "
                    f"ys=[{int(ys.min())},{int(ys.max())}] "
                    f"xs=[{int(xs.min())},{int(xs.max())}] "
                    f"n_out={int((~inside).sum())}"
                )
            # Tile drop: discard the cells in the dropped bins.
            ys, xs = ys[inside], xs[inside]
            feat_t = feat_t[:, inside]
        channels = features.shape[1]
        dense = torch.zeros((1, channels, h, w), device=features.device, dtype=features.dtype)
        dense[0, :, ys - y0, xs - x0] = feat_t
        mask = torch.zeros((1, 1, h, w), device=features.device, dtype=features.dtype)
        mask[0, 0, ys - y0, xs - x0] = 1.0
        return dense, mask, (y0, x0)

    y0 = max(0, int(ys.min()) - pad)
    x0 = max(0, int(xs.min()) - pad)
    y1 = min(grid, int(ys.max()) + 1 + pad)
    x1 = min(grid, int(xs.max()) + 1 + pad)
    if align > 1:
        y0 -= y0 % align
        x0 -= x0 % align
    if round_to > 1:
        y1 = min(grid, y0 + -(-(y1 - y0) // round_to) * round_to)
        x1 = min(grid, x0 + -(-(x1 - x0) // round_to) * round_to)

    channels = features.shape[1]
    dense = torch.zeros((1, channels, y1 - y0, x1 - x0), device=features.device, dtype=features.dtype)
    dense[0, :, ys - y0, xs - x0] = feat_t

    mask = torch.zeros((1, 1, y1 - y0, x1 - x0), device=features.device, dtype=features.dtype)
    mask[0, 0, ys - y0, xs - x0] = 1.0
    return dense, mask, (y0, x0)


def _post_act(block, x, mask, origin, res_idx: int):
    conv = block[0]
    stride = _stride_of(conv)
    weight, bias = _conv2d_params(conv)
    y = F.conv2d(x, weight, bias, stride=stride, padding=1)
    y = F.relu(_apply_bn(block[1], y, res_idx))
    if stride == 2:
        mask = (F.max_pool2d(mask, 3, 2, 1) > 0).to(mask.dtype)
        origin = (origin[0] // 2, origin[1] // 2)
    return y * mask, mask, origin


def _bn_relu_mask(block, x, mask, res_idx: int):
    """BN+ReLU from the post-act block at the start of a MURAL stage."""
    return torch.relu(_apply_bn(block[1], x, res_idx)) * mask


def _stride_conv(conv, x, mask, origin):
    """Final strided conv of a MURAL stage (no BN/ReLU; next stage owns those)."""
    weight, bias = _conv2d_params(conv)
    y = F.conv2d(x, weight, bias, stride=2, padding=1)
    mask = (F.max_pool2d(mask, 3, 2, 1) > 0).to(mask.dtype)
    origin = (origin[0] // 2, origin[1] // 2)
    return y * mask, mask, origin


def _blocks(blocks, x, mask, origin, res_idx: int):
    for block in blocks:
        identity = x
        weight, bias = _conv2d_params(block.conv1)
        y = F.conv2d(x, weight, bias, padding=1)
        y = F.relu(_apply_bn(block.bn1, y, res_idx)) * mask

        weight, bias = _conv2d_params(block.conv2)
        y = _apply_bn(block.bn2, F.conv2d(y, weight, bias, padding=1), res_idx)
        if block.downsample is not None:
            weight, bias = _conv2d_params(block.downsample)
            identity = F.conv2d(identity, weight, bias, padding=0)
        y = F.relu(y + identity) * mask
        x = y
    return x, mask, origin


def dense_stage(
    backbone,
    stage_idx: int,
    features: torch.Tensor,
    coords: torch.Tensor,
    grid: int,
    res_idx: int,
    full_grid: bool = True,
) -> Dict:
    """Run one sparse stage as dense convolutions (full grid or bounding box)."""
    strided = stage_idx < 3
    align = 2 if strided else 1
    # MURAL stages: 1 starts at pillars, 2 at x_conv2 raw, 3 at x_conv3 raw,
    # 4 at x_conv4 raw; each stage ends with the next stride conv except stage 4.
    grid_in = grid >> stage_idx

    ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    ev[0].record()
    dense, mask, origin = densify(
        features, coords, grid_in, pad=1, align=align, full_grid=full_grid
    )
    ev[1].record()

    if stage_idx == 0:
        y, mask, origin = _blocks(backbone.conv1, dense, mask, origin, res_idx)
        y, mask, origin = _stride_conv(backbone.conv2[0][0], y, mask, origin)
    elif stage_idx == 1:
        y = _bn_relu_mask(backbone.conv2[0], dense, mask, res_idx)
        y, mask, origin = _blocks([backbone.conv2[1], backbone.conv2[2]],
                                  y, mask, origin, res_idx)
        y, mask, origin = _stride_conv(backbone.conv3[0][0], y, mask, origin)
    elif stage_idx == 2:
        y = _bn_relu_mask(backbone.conv3[0], dense, mask, res_idx)
        y, mask, origin = _blocks([backbone.conv3[1], backbone.conv3[2]],
                                  y, mask, origin, res_idx)
        y, mask, origin = _stride_conv(backbone.conv4[0][0], y, mask, origin)
    else:
        y = _bn_relu_mask(backbone.conv4[0], dense, mask, res_idx)
        y, mask, origin = _blocks([backbone.conv4[1], backbone.conv4[2]],
                                  y, mask, origin, res_idx)
    ev[2].record()
    torch.cuda.synchronize()

    active = mask[0, 0] > 0
    oy, ox = active.nonzero(as_tuple=True)
    out_features = y[0, :, oy, ox].t().contiguous()
    out_coords = torch.stack(
        [
            torch.zeros(oy.numel(), dtype=torch.long, device=oy.device),
            oy + origin[0],
            ox + origin[1],
        ],
        dim=1,
    )

    convs = _stage_convs(backbone, stage_idx)
    flops = 0
    h, w = dense.shape[2], dense.shape[3]
    for module, stride in convs:
        cout, cin = module.weight.shape[0], module.weight.shape[3]
        out_h = (h + 2 - 3) // stride + 1
        out_w = (w + 2 - 3) // stride + 1
        flops += out_h * out_w * 9 * cin * cout * 2
        h, w = out_h, out_w

    return {
        "features": out_features,
        "coords": out_coords,
        "densify_ms": ev[0].elapsed_time(ev[1]),
        "conv_ms": ev[1].elapsed_time(ev[2]),
        "total_ms": ev[0].elapsed_time(ev[2]),
        "grid_in": grid_in,
        "bbox_in": (dense.shape[2], dense.shape[3]),
        "bbox_out": (y.shape[2], y.shape[3]),
        "flops": flops,
    }


def _stage_convs(backbone, stage_idx: int) -> List[Tuple[torch.nn.Module, int]]:
    if stage_idx == 0:
        convs = [
            (m, 1)
            for block in list(backbone.conv1)
            for m in (block.conv1, block.conv2)
        ]
        convs.append((backbone.conv2[0][0], _stride_of(backbone.conv2[0][0])))
        return convs
    if stage_idx == 1:
        stage, next_stage = backbone.conv2, backbone.conv3
    elif stage_idx == 2:
        stage, next_stage = backbone.conv3, backbone.conv4
    else:
        stage, next_stage = backbone.conv4, None
    convs = []
    for block in (stage[1], stage[2]):
        convs.append((block.conv1, 1))
        convs.append((block.conv2, 1))
    if next_stage is not None:
        convs.append((next_stage[0][0], _stride_of(next_stage[0][0])))
    return convs
