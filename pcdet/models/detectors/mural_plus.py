"""mural_plus: calibration-derived densification policy.

MURAL runs a sparse 3D backbone at a pillar resolution chosen to meet a deadline.
The deep sparse stages can instead run as dense (TensorRT) convolutions on the
bounding box of the active pillars; the output is numerically identical (see
tools/study/FINDINGS_dense_vs_sparse.md). Stages are MURAL's grid-homogeneous
groups (each stage ends at a stride-2 transition, so all operations in a stage
consume the same pillar count; see PillarRes18BackBone8x.forward_up_to_dense).
Whether a stage is faster dense depends on the stage, crop size, resolution and
platform, so the action space is an *output of calibration*:

    eligible(r, s) = dense is faster often enough at resolution r
    action_space(r) = { () }                          # all sparse
                    u { (s, ..., 4) : eligible(r, s..4) }

Only suffixes are considered, i.e. each config has one sparse->dense merge point.
A non-suffix subset would have to densify and then sparsify again.

Cost model (all terms measured, no fitted lines, no guard constants):

    pred(res, case) = VFE_pred(res, npoints)
                    + sum(sparse_stage_pred(s) for s before the merge)
                    + suffix_ms[first](h_entry, w_entry)   # merge + dense stages
                    + tail_ms(h_tail, w_tail)              # conv5 + B2D + head + topk
                    + tail_wcet[res]                       # decode + NMS + post

``suffix_ms`` is keyed by the crop the dense stages consume (they are
shape-determined and resolution-free). ``tail_ms`` is keyed by the tail input
shape: the tail always runs at full BEV height, so a per-case merge->end table
would have to be duplicated per resolution. ``tail_wcet`` is the only
content-dependent term and is bounded per resolution on canonical frames.

The tables are exact lookups: every admissible shape has a measured cell.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

Suffix = Tuple[int, ...]  # 1-based stage numbers, e.g. (3, 4)
NUM_STAGES = 4
_ALL_STAGES = tuple(range(1, NUM_STAGES + 1))


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
@dataclass
class SampleBox:
    """Box of one sample at one resolution, fixed once before VFE.

    ``grid`` is the pillar grid at this resolution. ``x0..y1`` is the occupied
    pillar-cell bounding box (inclusive). ``bin_x0..bin_x1`` is MURAL's x slice
    in 32-pillar bins (``x_minmax``), which decides the tail width.
    """

    grid: int
    x0: int
    x1: int
    y0: int
    y1: int
    bin_x0: int
    bin_x1: int
    bin_pillars: int = 32
    dense_slice: int = 4

    def tail_hw(self) -> Tuple[int, int]:
        return self.grid >> 3, self.dense_slice * (self.bin_x1 - self.bin_x0 + 1)

    def tail_slice(self) -> Tuple[int, int]:
        return (
            self.dense_slice * self.bin_x0,
            self.dense_slice * (self.bin_x1 + 1),
        )

    def crop(self, first: int) -> Tuple[int, int, int, int]:
        """(y0, x0, h, w) at the lattice entering stage ``first``.

        The crop is the initial bbox projected by ``first-1`` strides, padded by
        one output cell (``2**n`` input cells for ``n`` remaining strides) and
        aligned/rounded so every downstream division is exact. It is a superset
        of the active cells, so zero padding outside is exact.
        """
        # MURAL stages end at the strided conv:
        #   stage 1 = conv1 + conv2 stride conv, output lattice grid/2
        #   stage 2 ends at conv3 stride conv, output grid/4
        #   stage 3 ends at conv4 stride conv, output grid/8
        #   stage 4 = conv4 residual + dense, output grid/8
        # Input lattice entering stage `first` is grid >> (first-1); the
        # suffix has max(0, 4-first) remaining stride-2 transitions.
        k = max(0, first - 1)
        n = max(0, NUM_STAGES - first)
        pad = 1 << n
        g = self.grid >> k

        y0 = (self.y0 >> k) - pad
        x0 = (self.x0 >> k) - pad
        # Repeated stride-2 convs with padding=1 can push the maximum active
        # coordinate up to ceil(max / 2^k), not floor((max+1)/2^k).
        y1 = ((self.y1 + (1 << k) - 1) >> k) + pad
        x1 = ((self.x1 + (1 << k) - 1) >> k) + pad

        # The origin must be aligned to the strided stages (``pad``); aligning
        # it to 8 as well keeps the clamped size a multiple of 8, which is the
        # table's size grid.
        align = max(8, pad)
        y0 = max(0, y0)
        x0 = max(0, x0)
        y0 -= y0 % align
        x0 -= x0 % align
        # keep the crop at least MIN_CROP cells when the lattice allows it
        y0 = min(y0, max(0, g - 16))
        x0 = min(x0, max(0, g - 16))
        y1 = min(g, y1)
        x1 = min(g, x1)
        # Coarse stage-4 lattices (grid/8) can be non-multiples of 8 (e.g.
        # 928/8 = 116). Round the crop up to the 8-cell table grid and let
        # densify/paste pad outside the grid with zeros.
        h = max(0, ((y1 - y0 + 7) // 8) * 8)
        w = max(0, ((x1 - x0 + 7) // 8) * 8)
        if g >= 16:
            h = max(16, h)
            w = max(16, w)
        assert h % 8 == 0 and w % 8 == 0, (h, w)
        return y0, x0, h, w

    def with_x_bins(self, lo: int, hi: int) -> "SampleBox":
        """Same sample with the x slice reduced to bins ``lo..hi``.

        Used by the tile-drop step: the dropped bins can no longer contribute.
        """
        lo = max(lo, self.bin_x0)
        hi = min(hi, self.bin_x1)
        x0 = max(self.x0, self.bin_pillars * lo)
        x1 = min(self.x1, self.bin_pillars * (hi + 1) - 1)
        return SampleBox(
            grid=self.grid,
            x0=x0,
            x1=x1,
            y0=self.y0,
            y1=self.y1,
            bin_x0=lo,
            bin_x1=hi,
            bin_pillars=self.bin_pillars,
            dense_slice=self.dense_slice,
        )


def suffix_to_dense_from_stage(suffix: Suffix) -> int:
    """``dense_from_stage`` value understood by PillarRes18BackBone8x."""
    return suffix[0] if suffix else 0


def points_extent(points_xy) -> Tuple[float, float, float, float]:
    """Physical (xmin, xmax, ymin, ymax) of the frame, computed once."""
    return (
        float(points_xy[:, 0].min()), float(points_xy[:, 0].max()),
        float(points_xy[:, 1].min()), float(points_xy[:, 1].max()),
    )


def build_box(
    extent: Sequence[float],
    pcr: Sequence[float],
    grid: int,
    bin_x0: int,
    bin_x1: int,
    bin_pillars: int = 32,
) -> SampleBox:
    """Occupied-pillar bbox at this resolution from the physical extent.

    ``floor`` is monotone, so the cell bbox is the floor of the physical
    extremes; this is the same rule as the VFE cell assignment but O(1) instead
    of one pass over all points per resolution.
    """
    pcr = [float(v) for v in pcr]
    xmin, xmax, ymin, ymax = (float(v) for v in extent)
    length = float(pcr[3] - pcr[0])
    voxel = length / float(grid)
    x0 = int(np.floor((xmin - pcr[0]) / voxel))
    x1 = int(np.floor((xmax - pcr[0]) / voxel))
    y0 = int(np.floor((ymin - pcr[1]) / voxel))
    y1 = int(np.floor((ymax - pcr[1]) / voxel))
    x0 = min(max(x0, 0), grid - 1)
    x1 = min(max(x1, 0), grid - 1)
    y0 = min(max(y0, 0), grid - 1)
    y1 = min(max(y1, 0), grid - 1)
    return SampleBox(
        grid=int(grid), x0=x0, x1=x1, y0=y0, y1=y1,
        bin_x0=int(bin_x0), bin_x1=int(bin_x1), bin_pillars=bin_pillars,
    )


# ---------------------------------------------------------------------------
# Calibration: action space + observed bounds
# ---------------------------------------------------------------------------
def wcet(values: Iterable[float], pct: float = 99.0) -> float:
    """Percentile of a measured distribution (no guard, user decision 6)."""
    v = np.asarray(list(values), dtype=np.float64)
    if v.size == 0:
        return float("inf")
    return float(np.percentile(v, pct, method='lower'))


def compute_eligibility(
    records: Dict[Tuple[int, int], Dict[str, Sequence[float]]],
    pct: float = 99.0,
) -> Dict[Tuple[int, int], Dict[str, float]]:
    """Per (resolution, stage) decision from paired calibration timings.

    A stage is eligible only if dense wins at least once *and* its p99 is lower;
    the second condition is what matters for a latency-bounded scheduler.
    """
    out: Dict[Tuple[int, int], Dict[str, float]] = {}
    for (res_idx, stage), rec in records.items():
        sp = np.asarray(rec["sparse"], dtype=np.float64)
        dn = np.asarray(rec["dense"], dtype=np.float64)
        if sp.size == 0 or dn.size == 0:
            continue
        win = float(np.mean(dn < sp))
        sp_w = wcet(sp, pct)
        dn_w = wcet(dn, pct)
        out[(res_idx, stage)] = {
            "win_frac": win,
            "sparse_p99": sp_w,
            "dense_p99": dn_w,
            "eligible": float(win > 0.0 and dn_w < sp_w),
        }
    return out


def action_space(
    eligibility: Dict[Tuple[int, int], Dict[str, float]],
    res_idx: int,
    num_stages: int = NUM_STAGES,
) -> List[Suffix]:
    """Suffixes allowed at one resolution, least dense first."""
    out: List[Suffix] = [()]
    for first in range(num_stages, 0, -1):
        if all(
            eligibility.get((res_idx, s), {}).get("eligible", 0.0)
            for s in range(first, num_stages + 1)
        ):
            out.append(tuple(range(first, num_stages + 1)))
    return out


def _key(res_idx: int, suffix: Suffix) -> str:
    return f"{res_idx}|{','.join(str(s) for s in suffix)}"


@dataclass
class MuralPlusCalib:
    spaces: Dict[int, List[Suffix]] = field(default_factory=dict)
    e2e_min_ms: Dict[Tuple[int, Suffix], float] = field(default_factory=dict)
    e2e_p99_ms: Dict[Tuple[int, Suffix], float] = field(default_factory=dict)
    eligibility: Dict[Tuple[int, int], Dict[str, float]] = field(default_factory=dict)
    meta: Dict = field(default_factory=dict)

    # -- io ----------------------------------------------------------------
    def to_dict(self) -> Dict:
        return {
            "meta": self.meta,
            "action_space": {
                str(r): [list(c) for c in cs] for r, cs in self.spaces.items()
            },
            "e2e_min_ms": {_key(r, c): v for (r, c), v in self.e2e_min_ms.items()},
            "e2e_p99_ms": {_key(r, c): v for (r, c), v in self.e2e_p99_ms.items()},
            "eligibility": {
                f"{r},{s}": v for (r, s), v in self.eligibility.items()
            },
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "MuralPlusCalib":
        with open(path) as f:
            d = json.load(f)
        calib = cls(meta=d.get("meta", {}))
        for res_s, cs in d.get("action_space", {}).items():
            calib.spaces[int(res_s)] = [tuple(c) for c in cs]
        for name, dst in (("e2e_min_ms", calib.e2e_min_ms),
                          ("e2e_p99_ms", calib.e2e_p99_ms)):
            for key, v in d.get(name, {}).items():
                r_s, s_s = key.split("|")
                dst[(int(r_s), tuple(int(x) for x in s_s.split(",") if x))] = float(v)
        for key, v in d.get("eligibility", {}).items():
            r_s, s_s = key.split(",")
            calib.eligibility[(int(r_s), int(s_s))] = v
        return calib

    # -- policy ------------------------------------------------------------
    def min_first_stage(self) -> int:
        firsts = [c[0] for cs in self.spaces.values() for c in cs if c]
        return min(firsts) if firsts else NUM_STAGES

    def candidates(self, res_idx: int) -> List[Suffix]:
        return list(self.spaces.get(res_idx, [()]))

    def min_e2e(self, res_idx: int, allow_dense: bool = True) -> Optional[float]:
        """Observed minimum e2e at this resolution.

        ``allow_dense`` is the arm switch: MURAL's baseline uses the all-sparse
        config only, mural_plus may consider any allowed suffix.
        """
        vals = [
            v for (r, c), v in self.e2e_min_ms.items()
            if r == res_idx and (allow_dense or not c)
        ]
        return min(vals) if vals else None

    def describe(self, num_res: int = 6) -> str:
        lines = []
        for r in range(num_res):
            parts = [
                f"{c or 'sparse'}={self.e2e_min_ms.get((r, c), float('nan')):.1f}"
                for c in self.candidates(r)
            ]
            lines.append(f"res{r}: " + "  ".join(parts))
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Runtime model: measured shape tables
# ---------------------------------------------------------------------------
@dataclass
class _AxisTable:
    hs: List[int]
    ws: List[int]
    values: List[List[float]]  # [h][w]

    def get(self, h: int, w: int) -> float:
        try:
            i = self.hs.index(int(h))
            j = self.ws.index(int(w))
        except ValueError:
            raise KeyError(
                f"shape {(h, w)} not in measured table "
                f"(h {self.hs[0]}..{self.hs[-1]}, w {self.ws[0]}..{self.ws[-1]})"
            ) from None
        return float(self.values[i][j])


@dataclass
class MuralPlusDS:
    suffix_ms: Dict[int, _AxisTable] = field(default_factory=dict)  # first stage -> table
    tail_ms: Optional[_AxisTable] = None
    tail_wcet_ms: Dict[int, float] = field(default_factory=dict)
    # Measured per-resolution cost of the pipeline plumbing that is outside the
    # timed engines (dict conversion, tensor slicing, timer bookkeeping).
    glue_ms: Dict[int, float] = field(default_factory=dict)
    meta: Dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str) -> "MuralPlusDS":
        with open(path) as f:
            d = json.load(f)
        obj = cls(meta=d.get("meta", {}))
        for k, t in d.get("suffix_ms", {}).items():
            sizes = [int(x) for x in t["sizes"]]
            obj.suffix_ms[int(k)] = _AxisTable(hs=sizes, ws=sizes, values=t["ms"])
        t = d.get("tail_ms")
        if t:
            obj.tail_ms = _AxisTable(
                hs=[int(x) for x in t["h"]],
                ws=[int(x) for x in t["w"]],
                values=[[float(v) for v in row] for row in t["ms"]],
            )
        for k, v in d.get("tail_wcet_ms", {}).items():
            obj.tail_wcet_ms[int(k)] = float(v)
        for k, v in d.get("glue_ms", {}).items():
            obj.glue_ms[int(k)] = float(v)
        return obj

    def has_tables(self) -> bool:
        # The all-sparse case still needs the tail table; suffix tables only
        # exist for the merge points the calibration kept.
        return self.tail_ms is not None

    # -- prediction ---------------------------------------------------------
    def suffix_cost(self, suffix: Suffix, box: SampleBox) -> float:
        if not suffix:
            return 0.0
        first = suffix[0]
        table = self.suffix_ms.get(first)
        if table is None:
            raise KeyError(f"no suffix table for merge point {first}")
        _, _, h, w = box.crop(first)
        return table.get(h, w)

    def tail_cost(self, res: int, box: SampleBox) -> float:
        assert self.tail_ms is not None
        h, w = box.tail_hw()
        return (self.tail_ms.get(h, w)
                + self.tail_wcet_ms.get(res, 0.0)
                + self.glue_ms.get(res, 0.0))

    def predict(
        self,
        res: int,
        suffix: Suffix,
        vfe_ms: float,
        sparse_stage_ms: Sequence[float],
        box: SampleBox,
    ) -> float:
        first = suffix[0] if suffix else NUM_STAGES + 1
        prefix = float(np.sum(sparse_stage_ms[: first - 1])) if first > 1 else 0.0
        return (
            vfe_ms
            + prefix
            + self.suffix_cost(suffix, box)
            + self.tail_cost(res, box)
        )

    def choose(
        self,
        res: int,
        vfe_ms: float,
        sparse_stage_ms: Sequence[float],
        box: SampleBox,
        spaces: Sequence[Suffix],
        time_left_ms: float,
        allow_dense: bool = True,
    ) -> Optional[Tuple[Suffix, float]]:
        """Densest config at this resolution that is predicted to fit.

        Density (longest suffix) is the tie-breaker after feasibility: dense
        stages have far less latency variance than the sparse path, so the
        densest feasible config is the most predictable one. If the densest
        config does not fit, the next one is tried (user decision 5).
        """
        best = None
        for suffix in spaces:
            if suffix and not allow_dense:
                continue
            t = self.predict(res, suffix, vfe_ms, sparse_stage_ms, box)
            if t <= time_left_ms:
                key = (-len(suffix), t)
                if best is None or key < best[0]:
                    best = (key, suffix, t)
        if best is None:
            return None
        return best[1], best[2]

    def cheapest(
        self,
        res: int,
        vfe_ms: float,
        sparse_stage_ms: Sequence[float],
        box: SampleBox,
        spaces: Sequence[Suffix],
        allow_dense: bool = True,
    ) -> Optional[Tuple[Suffix, float]]:
        best = None
        for suffix in spaces:
            if suffix and not allow_dense:
                continue
            t = self.predict(res, suffix, vfe_ms, sparse_stage_ms, box)
            if best is None or t < best[0]:
                best = (t, suffix)
        return (best[1], best[0]) if best is not None else None
