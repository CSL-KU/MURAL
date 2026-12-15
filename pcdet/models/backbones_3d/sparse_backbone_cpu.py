"""Stage runners for timing the PillarNet sparse backbone on GPU and CPU.

Both runners execute the same module graph as
``PillarRes18BackBone8x.forward_up_to_dense`` (conv1..conv4) and report
per-stage times. The GPU runner uses spconv; the CPU runner uses the kernels in
``pcdet.ops.cpu_sparse_conv`` with the same weights and running BN statistics.

The CPU runner is only used for inference of batch size 1 at a single pillar
resolution, which is what the sparse-layer study needs.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from ...ops.cpu_sparse_conv import (
    _kernel_weights,
    sparse_conv2d_stride2,
    subm_conv2d,
)
from ...utils.spconv_utils import replace_feature, spconv

StageResult = Tuple[torch.Tensor, torch.Tensor]


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------
def _gpu_blocks(blocks, x):
    for block in blocks:
        identity = x
        out = block.conv1(x)
        out = replace_feature(out, block.bn1(out.features))
        out = replace_feature(out, block.relu(out.features))
        out = block.conv2(out)
        out = replace_feature(out, block.bn2(out.features))
        if block.downsample is not None:
            identity = block.downsample(x)
        out = replace_feature(out, out.features + identity.features)
        out = replace_feature(out, block.relu(out.features))
        x = out
    return x


def _gpu_post_act(block, x):
    x = block[0](x)
    x = replace_feature(x, block[1](x.features))
    x = replace_feature(x, block[2](x.features))
    return x


def run_gpu_stages(
    backbone,
    features: torch.Tensor,
    coords: torch.Tensor,
    spatial_shape: Tuple[int, int],
    batch_size: int = 1,
    repeats: int = 1,
    collect: bool = False,
) -> Dict:
    """Run conv1..conv4 with spconv and return per-stage timings."""
    stage_names = ("stage1", "stage2", "stage3", "stage4")
    samples: List[List[float]] = [[] for _ in range(5)]
    last = None
    stage_outputs: Optional[List[StageResult]] = [] if collect else None
    counts = [0, 0, 0, 0]

    for _ in range(repeats):
        x = spconv.SparseConvTensor(
            features=features,
            indices=coords.int(),
            spatial_shape=list(spatial_shape),
            batch_size=batch_size,
        )
        events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
        events[0].record()

        x1 = _gpu_blocks(backbone.conv1, x)
        events[1].record()

        x2 = _gpu_post_act(backbone.conv2[0], x1)
        x2 = _gpu_blocks([backbone.conv2[1], backbone.conv2[2]], x2)
        events[2].record()

        x3 = _gpu_post_act(backbone.conv3[0], x2)
        x3 = _gpu_blocks([backbone.conv3[1], backbone.conv3[2]], x3)
        events[3].record()

        x4 = _gpu_post_act(backbone.conv4[0], x3)
        x4 = _gpu_blocks([backbone.conv4[1], backbone.conv4[2]], x4)
        events[4].record()

        dense = x4.dense()
        events[5].record()
        torch.cuda.synchronize()

        for i in range(5):
            samples[i].append(events[i].elapsed_time(events[i + 1]))
        counts = [x1.features.shape[0], x2.features.shape[0], x3.features.shape[0], x4.features.shape[0]]
        last = (x4.features.detach(), x4.indices.detach())
        del dense
        if collect:
            stage_outputs = [
                (x1.features.detach().clone(), x1.indices.detach().clone()),
                (x2.features.detach().clone(), x2.indices.detach().clone()),
                (x3.features.detach().clone(), x3.indices.detach().clone()),
                (x4.features.detach().clone(), x4.indices.detach().clone()),
            ]

    def median(values: List[float]) -> float:
        ordered = sorted(values)
        return ordered[len(ordered) // 2]

    stage_ms = {name: median(samples[i]) for i, name in enumerate(stage_names)}
    return {
        "stage_ms": stage_ms,
        "total_ms": sum(stage_ms.values()),
        "dense_ms": median(samples[4]),
        "n": counts,
        "features": last[0],
        "coords": last[1],
        "stage_outputs": stage_outputs,
    }


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------
_BN_CACHE: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]] = {}
_WEIGHT_CACHE: Dict[int, Tuple[torch.Tensor, Optional[torch.Tensor]]] = {}


def reset_cpu_caches():
    _BN_CACHE.clear()
    _WEIGHT_CACHE.clear()


def _bn_layer(module):
    """Return the BatchNorm instance for pillar resolution 0."""
    layers = getattr(module, "layers", None)
    if layers is not None:
        return layers[0]  # RESOLUTION_DIV[0] == 1.0 (0.1 m pillars)
    return module


def _cpu_bn(module, x):
    layer = _bn_layer(module)
    key = id(layer)
    cached = _BN_CACHE.get(key)
    if cached is None:
        cached = (
            layer.weight.detach().cpu(),
            layer.bias.detach().cpu(),
            layer.running_mean.detach().cpu(),
            layer.running_var.detach().cpu(),
            float(layer.eps),
        )
        _BN_CACHE[key] = cached
    weight, bias, mean, var, eps = cached
    return F.batch_norm(x, mean, var, weight, bias, training=False, eps=eps)


def _cpu_conv(module, features, coords, height, width):
    key = id(module)
    params = _WEIGHT_CACHE.get(key)
    if params is None:
        params = (
            _kernel_weights(module.weight.detach().cpu()),
            None if module.bias is None else module.bias.detach().cpu(),
        )
        _WEIGHT_CACHE[key] = params
    weight, bias = params
    if type(module).__name__.startswith("SubMConv"):
        return subm_conv2d(
            features, coords, weight, bias, height, width, weight_is_permuted=True
        )
    return sparse_conv2d_stride2(
        features, coords, weight, bias, height, width, weight_is_permuted=True
    )


def _cpu_post_act(block, features, coords, height, width):
    features, coords = _cpu_conv(block[0], features, coords, height, width)
    features = block[2](_cpu_bn(block[1], features))
    return features, coords


def _cpu_blocks(blocks, features, coords, height, width):
    for block in blocks:
        identity = features
        features, coords = _cpu_conv(block.conv1, features, coords, height, width)
        features = block.relu(_cpu_bn(block.bn1, features))
        features, coords = _cpu_conv(block.conv2, features, coords, height, width)
        features = _cpu_bn(block.bn2, features)
        if block.downsample is not None:
            identity, _ = _cpu_conv(block.downsample, identity, coords, height, width)
        features = block.relu(features + identity)
    return features, coords


def run_cpu_stages(
    backbone,
    features: torch.Tensor,
    coords: torch.Tensor,
    spatial_shape: Tuple[int, int],
    collect: bool = False,
) -> Dict:
    """Run conv1..conv4 with the CPU kernels and return per-stage timings."""
    height, width = spatial_shape
    stage_names = ("stage1", "stage2", "stage3", "stage4")
    counts = [0, 0, 0, 0]
    stage_outputs: Optional[List[StageResult]] = [] if collect else None
    stage_ms = {}

    t0 = time.perf_counter()
    features, coords = _cpu_blocks(backbone.conv1, features, coords, height, width)
    stage_ms["stage1"] = (time.perf_counter() - t0) * 1e3
    counts[0] = features.shape[0]
    if collect:
        stage_outputs.append((features.clone(), coords.clone()))

    t0 = time.perf_counter()
    features, coords = _cpu_post_act(backbone.conv2[0], features, coords, height, width)
    height, width = height // 2, width // 2
    features, coords = _cpu_blocks(
        [backbone.conv2[1], backbone.conv2[2]], features, coords, height, width
    )
    stage_ms["stage2"] = (time.perf_counter() - t0) * 1e3
    counts[1] = features.shape[0]
    if collect:
        stage_outputs.append((features.clone(), coords.clone()))

    t0 = time.perf_counter()
    features, coords = _cpu_post_act(backbone.conv3[0], features, coords, height, width)
    height, width = height // 2, width // 2
    features, coords = _cpu_blocks(
        [backbone.conv3[1], backbone.conv3[2]], features, coords, height, width
    )
    stage_ms["stage3"] = (time.perf_counter() - t0) * 1e3
    counts[2] = features.shape[0]
    if collect:
        stage_outputs.append((features.clone(), coords.clone()))

    t0 = time.perf_counter()
    features, coords = _cpu_post_act(backbone.conv4[0], features, coords, height, width)
    height, width = height // 2, width // 2
    features, coords = _cpu_blocks(
        [backbone.conv4[1], backbone.conv4[2]], features, coords, height, width
    )
    stage_ms["stage4"] = (time.perf_counter() - t0) * 1e3
    counts[3] = features.shape[0]
    if collect:
        stage_outputs.append((features.clone(), coords.clone()))

    return {
        "stage_ms": {name: stage_ms[name] for name in stage_names},
        "total_ms": sum(stage_ms.values()),
        "n": counts,
        "features": features,
        "coords": coords,
        "stage_outputs": stage_outputs,
    }
