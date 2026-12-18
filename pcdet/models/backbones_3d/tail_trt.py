"""One TensorRT engine for everything after the sparse 3D backbone.

Graph (``DenseConvsPipeline``): conv5 -> 2D backbone -> center head convs ->
fixed-K topk -> sliced attr convs. The engine is built **once** for all pillar
resolutions:

* H and W are dynamic (one optimisation profile, 16..max_grid/8 in H and
  4..max_grid/8 in W), so every bounding-box crop and every resolution uses the
  same engine;
* the resolution-aware batch norms are passed as engine **inputs**
  (per-channel scale/shift), exactly like the dense-stage engines in
  ``dense_trt.py``, so no per-resolution copy is needed.

The resolution-dependent decode/NMS phase (``generate_predicted_boxes``) stays
outside the engine, as in MURAL.

Engine files are keyed by a digest of the pipeline weights, so two checkpoints
never share a cached engine.
"""

from __future__ import annotations

import hashlib
import os
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import tensorrt as trt

from ..model_utils.tensorrt_utils.utils import (
    create_trt_engine,
    load_trt_engine,
    torch_dtype_from_trt,
)
from pcdet.ops.norm_funcs.res_aware_bnorm import ResAwareBatchNorm2d
from .dense_trt import bn_affine


# Tail input is x_conv4 (grid/8). Widths are multiples of dense_inp_slice_sz (4
# for PillarNet) and heights are grid/8, so these are the real lower bounds.
_MIN_H = 16
_MIN_W = 4

_ENGINE_TAG = "dynhw3"


def _digest(module: torch.nn.Module) -> str:
    digest = hashlib.sha1()
    for name, tensor in sorted(module.state_dict().items()):
        # ResAwareBatchNorm2d keeps a ``cur_layer`` reference (a registered
        # submodule alias of layers[i]); it depends on which resolution was
        # used last, not on the weights. Exclude it so the engine key is stable
        # across resolutions.
        if ".cur_layer." in name or name.endswith(".cur_layer"):
            continue
        digest.update(name.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()[:10]


def discover_bn2d(pipeline: torch.nn.Module, x: torch.Tensor) -> List[ResAwareBatchNorm2d]:
    """Res-aware BN modules executed by ``pipeline``, in graph order.

    The order is what the exported graph consumes; it is read from one forward
    pass with hooks instead of assuming a module-tree order.
    """
    candidates = [m for m in pipeline.modules() if isinstance(m, ResAwareBatchNorm2d)]
    seen: List[ResAwareBatchNorm2d] = []
    handles = [
        m.register_forward_hook(lambda mod, inp, out, m=m: seen.append(m))
        for m in candidates
    ]
    try:
        with torch.no_grad():
            pipeline(x)
    finally:
        for h in handles:
            h.remove()
    if len(seen) != len(set(id(m) for m in seen)):
        raise RuntimeError("a res-aware BN module is executed more than once")
    if not seen:
        raise RuntimeError("no res-aware BN executed by the tail pipeline")
    return seen


def _affine_forward(params, idx: int):
    # The closure reads the graph inputs, so ONNX traces a scale/shift pair per
    # BN instead of a baked constant.
    def forward(x):
        return x * params[idx] + params[idx + 1]

    return forward


class _TailNet(torch.nn.Module):
    """Export wrapper: BN modules read scale/shift from the forward arguments."""

    def __init__(self, pipeline: torch.nn.Module, bns: Sequence[ResAwareBatchNorm2d]):
        super().__init__()
        self.pipeline = pipeline
        self.bns = list(bns)

    def forward(self, x, *params):
        saved = []
        try:
            for i, m in enumerate(self.bns):
                saved.append(m.__dict__.get("forward"))
                m.forward = _affine_forward(params, 2 * i)
            return self.pipeline(x)
        finally:
            for m, f in zip(self.bns, saved):
                if f is None:
                    m.__dict__.pop("forward", None)
                else:
                    m.forward = f


class TailTRT:
    """Single dynamic-shape engine for the post-backbone tail."""

    def __init__(
        self,
        pipeline: torch.nn.Module,
        outp_names: Sequence[str],
        cin: int,
        max_grid: int,
        engine_dir: str,
        tag: str = "",
        num_obj: int = 192,
        graph_sig: str = "",
        min_h: Optional[int] = None,
        min_w: Optional[int] = None,
        max_h: Optional[int] = None,
        max_w: Optional[int] = None,
    ):
        self.pipeline = pipeline
        self.outp_names = list(outp_names)
        self.cin = int(cin)
        self.max_h = int(max_h if max_h is not None else int(max_grid) // 8)
        self.max_w = int(max_w if max_w is not None else int(max_grid) // 8)
        # The fixed-K topk needs at least K cells in the heatmap, which has the
        # same spatial size as the tail input. Build the minimum profile so this
        # holds for the smallest real shape (H_min x 1 bin).
        self.min_h = int(min_h if min_h is not None
                         else max(_MIN_H, -(-int(num_obj) // _MIN_W)))
        self.min_w = int(min_w if min_w is not None else _MIN_W)
        self.engine_dir = engine_dir
        self.tag = tag
        self.graph_sig = graph_sig

        self.bns: List[ResAwareBatchNorm2d] = []
        self._params: Dict[int, List[torch.Tensor]] = {}
        self._ptr: Dict[str, int] = {}
        self._shape: Optional[Tuple[int, int]] = None
        self._outs: Optional[Dict[str, torch.Tensor]] = None
        self._params_id: Optional[int] = None
        self._dtypes: Dict[str, torch.dtype] = {}

        self._load_or_build()

    # ------------------------------------------------------------------ build
    def _load_or_build(self):
        os.makedirs(self.engine_dir, exist_ok=True)
        sig = f"_{self.graph_sig}" if self.graph_sig else ""
        path = os.path.join(
            self.engine_dir,
            f"tail_{_ENGINE_TAG}_{self.tag}{sig}_{_digest(self.pipeline)}.engine",
        )
        self.path = path
        trt.init_libnvinfer_plugins(None, "")
        # Discover the res-aware BN modules in graph order even when the engine
        # is loaded from disk: their scale/shift are runtime inputs and the
        # bindings must be restored for a loaded engine too.
        # The tail runs at full BEV height and, most of the time, at the full
        # x slice, so optimise for the largest shape instead of 0.75x.
        opt_h = self.max_h
        opt_w = self.max_w
        dummy = torch.zeros(1, self.cin, opt_h, opt_w, device="cuda")
        self.bns = discover_bn2d(self.pipeline, dummy)
        if not os.path.isfile(path):
            self._build(path)
        self.engine = load_trt_engine(path)
        self.context = self.engine.create_execution_context()
        for name in self.outp_names:
            self._dtypes[name] = torch_dtype_from_trt(self.engine.get_tensor_dtype(name))
        self._param_names = [
            f"{kind}{i}" for i in range(len(self.bns)) for kind in ("scale", "shift")
        ]

    def _build(self, path: str):
        # The tail runs at full BEV height and, most of the time, at the full
        # x slice, so optimise for the largest shape instead of 0.75x.
        opt_h = self.max_h
        opt_w = self.max_w
        dummy = torch.zeros(1, self.cin, opt_h, opt_w, device="cuda")
        channels = [m.layers[0].num_features for m in self.bns]

        net = _TailNet(self.pipeline, self.bns).eval().cuda()
        params = [
            torch.zeros(1, c, 1, 1, device="cuda") for c in channels for _ in range(2)
        ]
        names = ["conv_inp"]
        for i in range(len(channels)):
            names += [f"scale{i}", f"shift{i}"]

        onnx_path = path.replace(".engine", ".onnx")
        with torch.no_grad():
            torch.onnx.export(
                net,
                (dummy, *params),
                onnx_path,
                input_names=names,
                output_names=self.outp_names,
                dynamic_axes={"conv_inp": {2: "h", 3: "w"}},
                opset_version=17,
                custom_opsets={"cuda_slicer": 17},
                dynamo=False,
            )

        shapes = {
            "conv_inp": {
                "min_shape": [1, self.cin, self.min_h, self.min_w],
                "opt_shape": [1, self.cin, opt_h, opt_w],
                "max_shape": [1, self.cin, self.max_h, self.max_w],
            }
        }
        for i, c in enumerate(channels):
            shapes[f"scale{i}"] = {
                "min_shape": [1, c, 1, 1],
                "opt_shape": [1, c, 1, 1],
                "max_shape": [1, c, 1, 1],
            }
            shapes[f"shift{i}"] = shapes[f"scale{i}"]

        serialized = create_trt_engine(onnx_path, shapes, fp16_mode=False)
        with open(path, "wb") as f:
            f.write(serialized)

    # ----------------------------------------------------------------- runtime
    def params_for(self, res_idx: int) -> List[torch.Tensor]:
        out = self._params.get(res_idx)
        if out is None:
            out = []
            for m in self.bns:
                out += list(bn_affine(m, res_idx))
            self._params[res_idx] = out
        return out

    def _bind(self, name: str, tensor: torch.Tensor):
        ptr = tensor.data_ptr()
        if self._ptr.get(name) != ptr:
            self.context.set_tensor_address(name, ptr)
            self._ptr[name] = ptr

    def __call__(self, x: torch.Tensor, res_idx: int) -> Dict[str, torch.Tensor]:
        h, w = int(x.shape[2]), int(x.shape[3])
        if self._shape != (h, w):
            ok = self.context.set_input_shape("conv_inp", (1, x.shape[1], h, w))
            if not ok:
                raise RuntimeError(f"tail engine rejected input shape {(h, w)}")
            # Plugins in this graph (slice_and_batch_nhwc) do not ship shape
            # inference, so resolve output shapes explicitly before querying.
            try:
                self.context.infer_shapes()
            except Exception:
                pass
            outs = {}
            for name in self.outp_names:
                shape = tuple(int(d) for d in self.context.get_tensor_shape(name))
                if any(d < 0 for d in shape):
                    raise RuntimeError(f"tail output {name} has unresolved shape {shape}")
                outs[name] = torch.empty(shape, dtype=self._dtypes[name], device=x.device)
            self._outs = outs
            self._shape = (h, w)
            self._ptr.clear()
            self._params_id = None
        assert self._outs is not None
        self._bind("conv_inp", x)
        for name, tensor in self._outs.items():
            self._bind(name, tensor)
        params = self.params_for(res_idx)
        if params is not self._params_id:
            for name, tensor in zip(self._param_names, params):
                self._bind(name, tensor)
            self._params_id = params
        self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return self._outs

    def describe(self) -> str:
        return (
            f"tail engine {os.path.basename(self.path)}: "
            f"{len(self.bns)} res-aware BNs, H {self.min_h}..{self.max_h}, "
            f"W {self.min_w}..{self.max_w}, {len(self.outp_names)} outputs, "
            f"graph={self.graph_sig or 'default'}"
        )
