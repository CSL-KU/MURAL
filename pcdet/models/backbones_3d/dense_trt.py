"""TensorRT dense emulation of the PillarNet sparse backbone stages.

One engine per stage (conv1..conv4). The engine takes the dense features and the
active mask as two separate inputs (no host-side concatenation), plus the
per-resolution BN scale/shift tensors. Because the BN parameters are runtime
inputs, the same engine serves every pillar resolution.

The engine is exported from PyTorch in fp32 (no FP16, matching the fp32 sparse
path) and built with a dynamic H/W optimization profile, so bounding-box crops
of any size in the profile avoid both a re-export and cudnn's per-shape engine
load. The profile minimum is 16px, so coarse-resolution crops are not padded up
to a 64px floor.
"""

from __future__ import annotations

import hashlib
import os
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

import tensorrt as trt

from ..model_utils.tensorrt_utils.utils import (
    create_trt_engine,
    load_trt_engine,
    torch_dtype_from_trt,
)


# Smallest H/W the engines are built for. Coarse pillar resolutions produce
# crops below the old 64px floor; building down to 16 avoids zero-padding area
# that the convolution then pays for.
MIN_HW = 16

# Engine graph version; bump when the exported graph/interface changes so that
# stale serialized engines are not reused.
_ENGINE_TAG = "mural4"


# ---------------------------------------------------------------------------
# Network description
# ---------------------------------------------------------------------------
class DenseStageNet(torch.nn.Module):
    """Dense stage graph with features, mask and BN affine as inputs.

    Ops are a small interpreter over the same structure as
    ``dense_emulate.dense_stage``:
      conv(idx, stride), bn, relu, mask, poolmask, save, add
    """

    def __init__(self, ops: List[Tuple], convs: List[Tuple[torch.Tensor, torch.Tensor]]):
        super().__init__()
        self.ops = ops
        self.num_bn = sum(1 for op in ops if op[0] == "bn")
        for i, (weight, bias) in enumerate(convs):
            self.register_buffer(f"w{i}", weight)
            self.register_buffer(f"b{i}", bias)

    def forward(self, x, mask, *params):
        y = x
        identity = None
        p = 0
        for op in self.ops:
            kind = op[0]
            if kind == "conv":
                w = getattr(self, f"w{op[1]}")
                b = getattr(self, f"b{op[1]}")
                y = F.conv2d(y, w, b, stride=op[2], padding=1)
            elif kind == "bn":
                scale, shift = params[p], params[p + 1]
                p += 2
                y = y * scale + shift
            elif kind == "relu":
                y = torch.relu(y)
            elif kind == "mask":
                y = y * mask
            elif kind == "poolmask":
                # clamp: maxpool pads with -inf, keep the mask binary
                mask = F.max_pool2d(mask, 3, 2, 1).clamp(0.0, 1.0)
            elif kind == "save":
                identity = y
            elif kind == "add":
                y = y + identity
            else:
                raise ValueError(kind)
        return torch.cat([y, mask], dim=1)


def _stage_spec(backbone, stage_idx: int):
    """Return (ops, convs, bn_channels) mirroring ``dense_emulate``.

    Stages follow MURAL's grid-homogeneous split:
      0: conv1 blocks + conv2 stride conv (no BN/ReLU)
      1: conv2 post BN/ReLU + conv2 residual blocks + conv3 stride conv
      2: conv3 post BN/ReLU + conv3 residual blocks + conv4 stride conv
      3: conv4 post BN/ReLU + conv4 residual blocks (no stride)
    """
    ops: List[Tuple] = []
    convs: List[Tuple[torch.Tensor, torch.Tensor]] = []
    bn_channels: List[int] = []

    def add_conv(module, stride):
        w = module.weight.detach().permute(0, 3, 1, 2).contiguous()
        b = (
            module.bias.detach()
            if module.bias is not None
            else torch.zeros(w.shape[0], device=w.device)
        )
        convs.append((w, b))
        ops.append(("conv", len(convs) - 1, stride))

    def add_bn(module):
        bn_channels.append(module.layers[0].num_features)
        ops.append(("bn",))

    def add_block(block):
        ops.append(("save",))
        add_conv(block.conv1, 1)
        add_bn(block.bn1)
        ops.append(("relu",))
        ops.append(("mask",))
        add_conv(block.conv2, 1)
        add_bn(block.bn2)
        if block.downsample is not None:
            raise NotImplementedError("downsample not used by this model")
        ops.append(("add",))
        ops.append(("relu",))
        ops.append(("mask",))

    def add_stage_stride(conv):
        add_conv(conv, 2)
        ops.append(("poolmask",))
        ops.append(("mask",))

    def add_stage_start_bn(bn_module):
        add_bn(bn_module)
        ops.append(("relu",))
        ops.append(("mask",))

    if stage_idx == 0:
        for block in backbone.conv1:
            add_block(block)
        add_stage_stride(backbone.conv2[0][0])
    elif stage_idx == 1:
        add_stage_start_bn(backbone.conv2[0][1])
        for block in (backbone.conv2[1], backbone.conv2[2]):
            add_block(block)
        add_stage_stride(backbone.conv3[0][0])
    elif stage_idx == 2:
        add_stage_start_bn(backbone.conv3[0][1])
        for block in (backbone.conv3[1], backbone.conv3[2]):
            add_block(block)
        add_stage_stride(backbone.conv4[0][0])
    else:
        add_stage_start_bn(backbone.conv4[0][1])
        for block in (backbone.conv4[1], backbone.conv4[2]):
            add_block(block)

    return ops, convs, bn_channels


def bn_affine(module, res_idx: int):
    """Per-channel scale/shift for the resolution BN layer."""
    layer = module.layers[min(res_idx, len(module.layers) - 1)]
    scale = layer.weight.detach() / torch.sqrt(layer.running_var.detach() + layer.eps)
    shift = layer.bias.detach() - layer.running_mean.detach() * scale
    return scale.view(1, -1, 1, 1).contiguous(), shift.view(1, -1, 1, 1).contiguous()


def _bn_modules(backbone, stage_idx: int):
    modules = []
    if stage_idx == 0:
        for block in backbone.conv1:
            modules += [block.bn1, block.bn2]
    elif stage_idx == 1:
        modules.append(backbone.conv2[0][1])
        for block in (backbone.conv2[1], backbone.conv2[2]):
            modules += [block.bn1, block.bn2]
    elif stage_idx == 2:
        modules.append(backbone.conv3[0][1])
        for block in (backbone.conv3[1], backbone.conv3[2]):
            modules += [block.bn1, block.bn2]
    else:
        modules.append(backbone.conv4[0][1])
        for block in (backbone.conv4[1], backbone.conv4[2]):
            modules += [block.bn1, block.bn2]
    return modules


def collect_bn_params(backbone, stage_idx: int, res_idx: int, cache: bool = True):
    """BN scale/shift tensors in graph order for a stage/resolution.

    These depend only on the (stage, resolution) pair, not on the input, so they
    are computed once and reused; recomputing them costs ~10k tiny kernel
    launches per second otherwise.
    """
    if not cache:
        return _collect_bn_params(backbone, stage_idx, res_idx)
    cache_dict = getattr(backbone, "_dense_trt_bn_cache", None)
    if cache_dict is None:
        cache_dict = {}
        backbone._dense_trt_bn_cache = cache_dict
    key = (stage_idx, res_idx)
    out = cache_dict.get(key)
    if out is None:
        out = _collect_bn_params(backbone, stage_idx, res_idx)
        cache_dict[key] = out
    return out


def _collect_bn_params(backbone, stage_idx: int, res_idx: int):
    out = []
    for module in _bn_modules(backbone, stage_idx):
        s, sh = bn_affine(module, res_idx)
        out += [s, sh]
    return out


def reset_bn_cache(backbone):
    backbone._dense_trt_bn_cache = {}


# ---------------------------------------------------------------------------
# Engine build / runtime
# ---------------------------------------------------------------------------
def _engine_paths(engine_dir: str, stage_idx: int, variant: str, tag: str):
    stem = f"stage{stage_idx + 1}_{_ENGINE_TAG}_{variant}_{tag}"
    return (
        os.path.join(engine_dir, stem + ".onnx"),
        os.path.join(engine_dir, stem + ".engine"),
    )


def _weights_tag(convs) -> str:
    """Short digest of the convolution weights baked into the engine.

    The engine is weight-specific, so two checkpoints must never share a cached
    engine. Hashing the weights (rather than the path) makes the cache safe.
    """
    digest = hashlib.sha1()
    for weight, bias in convs:
        digest.update(str(tuple(weight.shape)).encode())
        digest.update(weight.detach().cpu().contiguous().numpy().tobytes())
        if bias is not None:
            digest.update(bias.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()[:10]


def _opt_hw(max_hw: int, variant: str) -> int:
    if variant == "big":
        return max(MIN_HW * 2, (max_hw * 3) // 4)
    return min(max_hw, max(MIN_HW * 2, 64))


def build_engine(
    backbone,
    stage_idx: int,
    engine_dir: str,
    max_hw: int,
    min_hw: int = MIN_HW,
    variant: str = "big",
):
    """Export the stage to ONNX and build a dynamic-shape fp32 TRT engine."""
    os.makedirs(engine_dir, exist_ok=True)
    ops, convs, bn_channels = _stage_spec(backbone, stage_idx)
    onnx_path, engine_path = _engine_paths(
        engine_dir, stage_idx, variant, _weights_tag(convs)
    )
    if os.path.isfile(engine_path):
        return engine_path

    net = DenseStageNet(ops, convs).eval().cuda()
    cin = convs[0][0].shape[1]
    opt_hw = _opt_hw(max_hw, variant)

    x = torch.zeros(1, cin, opt_hw, opt_hw, device="cuda")
    mask = torch.ones(1, 1, opt_hw, opt_hw, device="cuda")
    params = [
        torch.zeros(1, c, 1, 1, device="cuda")
        for c in bn_channels
        for _ in range(2)
    ]
    names = ["x", "mask"]
    for i in range(len(params) // 2):
        names += [f"scale{i}", f"shift{i}"]

    with torch.no_grad():
        torch.onnx.export(
            net,
            (x, mask, *params),
            onnx_path,
            input_names=names,
            output_names=["out"],
            dynamic_axes={
                "x": {2: "h", 3: "w"},
                "mask": {2: "h", 3: "w"},
                "out": {2: "h", 3: "w"},
            },
            opset_version=17,
            dynamo=False,
        )

    shapes = {
        "x": {
            "min_shape": [1, cin, min_hw, min_hw],
            "opt_shape": [1, cin, opt_hw, opt_hw],
            "max_shape": [1, cin, max_hw, max_hw],
        },
        "mask": {
            "min_shape": [1, 1, min_hw, min_hw],
            "opt_shape": [1, 1, opt_hw, opt_hw],
            "max_shape": [1, 1, max_hw, max_hw],
        },
    }
    for i, c in enumerate(bn_channels):
        shapes[f"scale{i}"] = {
            "min_shape": [1, c, 1, 1],
            "opt_shape": [1, c, 1, 1],
            "max_shape": [1, c, 1, 1],
        }
        shapes[f"shift{i}"] = shapes[f"scale{i}"]
    serialized = create_trt_engine(onnx_path, shapes, fp16_mode=False)
    with open(engine_path, "wb") as f:
        f.write(serialized)
    return engine_path


class _EngineExecutor:
    """Minimal TRT executor: shape/address caching, no per-call allocation.

    ``TRTWrapper`` re-validates and re-binds every tensor on every call and
    allocates the output with ``torch.empty``. At these tensor sizes that is a
    measurable part of a coarse-resolution stage, so this class only touches the
    context when a shape or buffer actually changes.
    """

    def __init__(self, path: str, bn_channels: List[int], conv_meta):
        trt.init_libnvinfer_plugins(None, "")
        self.engine = load_trt_engine(path)
        self.context = self.engine.create_execution_context()
        # (out_channels, stride) in graph order: lets us derive the output shape
        # arithmetically. Querying the context can return -1 after the input
        # shape changes and the engine alternates between crop sizes.
        self.conv_meta = tuple(conv_meta)
        self.param_names = [
            f"{kind}{i}" for i in range(len(bn_channels)) for kind in ("scale", "shift")
        ]
        self._shape = None
        self._out_shape = None
        # Single-slot output cache: crop shapes change almost every frame, so
        # caching one buffer per shape grows without bound.
        self._output = None
        self._output_key = None
        self._ptr: Dict[str, int] = {}
        self._params_id = None
        self._dtype = torch_dtype_from_trt(self.engine.get_tensor_dtype("out"))

    def _bind(self, name: str, tensor: torch.Tensor):
        ptr = tensor.data_ptr()
        if self._ptr.get(name) != ptr:
            self.context.set_tensor_address(name, ptr)
            self._ptr[name] = ptr

    def __call__(self, x: torch.Tensor, mask: torch.Tensor, params: List[torch.Tensor]):
        h, w = x.shape[2], x.shape[3]
        if self._shape != (h, w):
            self.context.set_input_shape("x", (1, x.shape[1], h, w))
            self.context.set_input_shape("mask", (1, 1, h, w))
            oh, ow = h, w
            for _cout, stride in self.conv_meta:
                oh = (oh + 2 - 3) // stride + 1
                ow = (ow + 2 - 3) // stride + 1
            self._out_shape = (1, self.conv_meta[-1][0] + 1, oh, ow)
            # Cross-check against the engine when it can infer the output shape;
            # after a shape change TRT may return an unresolved dims object.
            try:
                trt_shape = tuple(self.context.get_tensor_shape("out"))
            except (ValueError, RuntimeError):
                trt_shape = None
            if (
                trt_shape is not None
                and all(d > 0 for d in trt_shape)
                and trt_shape != self._out_shape
            ):
                raise RuntimeError(
                    f"TRT output shape {trt_shape} != derived {self._out_shape}"
                )
            self._shape = (h, w)
            # a new shape may invalidate previously bound addresses
            self._ptr.clear()
            self._params_id = None

        out = self._output
        if out is None or self._output_key != (h, w):
            out = torch.empty(self._out_shape, dtype=self._dtype, device=x.device)
            self._output = out
            self._output_key = (h, w)

        self._bind("x", x)
        self._bind("mask", mask)
        self._bind("out", out)
        if params is not self._params_id:
            for name, tensor in zip(self.param_names, params):
                self._bind(name, tensor)
            self._params_id = params

        self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return out[:, :-1, :, :], out[:, -1:, :, :]


class DenseStageTRT:
    """Run one dense stage on a bbox crop with TensorRT."""

    def __init__(
        self,
        backbone,
        stage_idx: int,
        engine_dir: str,
        max_hw: int,
        min_hw: int = MIN_HW,
    ):
        ops, convs, bn_channels = _stage_spec(backbone, stage_idx)
        self.cin = convs[0][0].shape[1]
        self.bn_channels = bn_channels
        self.max_hw = max_hw
        self.min_hw = min_hw
        conv_meta = [
            (convs[op[1]][0].shape[0], op[2]) for op in ops if op[0] == "conv"
        ]
        # An A/B of opt=0.75*max vs opt=64 on identical crops showed <3%
        # difference (and a loss at coarse resolution), so one engine per stage.
        self._executor = _EngineExecutor(
            build_engine(backbone, stage_idx, engine_dir, max_hw, min_hw, "big"),
            bn_channels,
            conv_meta,
        )

    def __call__(self, x: torch.Tensor, mask: torch.Tensor, params: List[torch.Tensor]):
        """x: [1,Cin,H,W], mask: [1,1,H,W], params: list of scale/shift."""
        return self._executor(x, mask, params)


def make_dense_trt_stages(backbone, engine_dir: str, max_hw_by_stage: Dict[int, int]):
    return {
        s: DenseStageTRT(backbone, s, engine_dir, hw)
        for s, hw in max_hw_by_stage.items()
    }
