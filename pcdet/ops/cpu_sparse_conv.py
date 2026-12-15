"""CPU implementations of the spconv 2D convolutions used by PillarNet.

spconv 2.x is CUDA-only, so the CPU parallel study needs CPU versions of the
submanifold and strided sparse convolutions. Both kernels evaluate the dense
convolution formula only at the active output sites, which is what spconv
does; the result is numerically equivalent to the CUDA kernels (verified on
Orin against GPU spconv).

Two neighbour-lookup strategies are implemented:

- a dense lookup table over the whole ``height x width`` grid, which is fast
  for many pillars but costs a full grid memset per layer;
- binary search over the sorted active keys, which is much cheaper for small
  pillar counts (the regime this study focuses on).

The strategy is chosen automatically from the number of active pillars.

Conventions
-----------
- ``coords``: ``[N, 3]`` integer tensor of ``(batch, y, x)`` with ``batch == 0``.
- ``features``: ``[N, C]`` float32 tensor.
- ``weight``: spconv layout ``[C_out, kH, kW, C_in]``, or already permuted to
  ``[9, C_in, C_out]`` when ``weight_is_permuted=True``.
- Only ``kH == kW == 3`` is supported (all PillarNet sparse layers).
"""

from __future__ import annotations

import torch

__all__ = ["subm_conv2d", "sparse_conv2d_stride2"]

_LUT_CACHE: dict = {}
# "lut" is measurably faster than the sorted-key search at every pillar count
# tested on Orin (500 .. 50000), so it is the default. "sorted" is kept for
# comparison and for grids where a dense LUT would not fit comfortably.
FORCE_LOOKUP = "lut"


def _augment_with_zero_row(features: torch.Tensor) -> torch.Tensor:
    """Append a zero feature row used for missing neighbours."""
    return torch.cat([features, features.new_zeros(1, features.shape[1])], dim=0)


def _kernel_weights(weight: torch.Tensor) -> torch.Tensor:
    """[C_out, 3, 3, C_in] -> [9, C_in, C_out] in (dy, dx) order."""
    cout, kh, kw, cin = weight.shape
    if kh != 3 or kw != 3:
        raise ValueError(f"only 3x3 kernels are supported, got {kh}x{kw}")
    return weight.permute(1, 2, 3, 0).reshape(kh * kw, cin, cout).contiguous()


def _prepare_lookup(coords: torch.Tensor, height: int, width: int):
    """Return (kind, data) for neighbour lookup."""
    n = coords.shape[0]
    keys = coords[:, 1].long() * width + coords[:, 2].long()
    if FORCE_LOOKUP == "sorted":
        return "sorted", torch.sort(keys).values, None

    size = height * width
    lut = _LUT_CACHE.get(size)
    if lut is None:
        lut = torch.full((size,), -1, dtype=torch.long)
        _LUT_CACHE[size] = lut
    lut[keys] = torch.arange(n, dtype=torch.long)
    return "lut", lut, keys


def _release_lookup(lookup):
    """Clear the touched LUT entries instead of memsetting the whole grid."""
    kind, data, keys = lookup
    if kind == "lut" and keys is not None:
        data[keys] = -1


def _lookup(lookup, ys, xs, height, width, zero_index):
    kind, data, _ = lookup
    valid = (ys >= 0) & (ys < height) & (xs >= 0) & (xs < width)
    if kind == "sorted":
        keys = ys.clamp(0, height - 1) * width + xs.clamp(0, width - 1)
        pos = torch.searchsorted(data, keys)
        pos_c = pos.clamp(max=data.numel() - 1)
        hit = (pos < data.numel()) & (data[pos_c] == keys) & valid
        return torch.where(hit, pos_c, torch.full_like(pos_c, zero_index))

    yc = ys.clamp(0, height - 1)
    xc = xs.clamp(0, width - 1)
    idx = data[yc * width + xc]
    return torch.where(valid & (idx >= 0), idx, torch.full_like(idx, zero_index))


def subm_conv2d(
    features: torch.Tensor,
    coords: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    height: int,
    width: int,
    weight_is_permuted: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Submanifold 3x3 convolution: output sites == input sites."""
    if features.shape[0] == 0:
        return features.new_zeros((0, weight.shape[0])), coords

    n = features.shape[0]
    lookup = _prepare_lookup(coords, height, width)
    faug = _augment_with_zero_row(features)
    ys = coords[:, 1].long()
    xs = coords[:, 2].long()

    idx = torch.empty((9, n), dtype=torch.long)
    k = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            idx[k] = _lookup(lookup, ys + dy, xs + dx, height, width, n)
            k += 1

    gathered = faug[idx]  # [9, N, C_in]
    _release_lookup(lookup)
    w = weight if weight_is_permuted else _kernel_weights(weight)
    out = torch.bmm(gathered, w).sum(dim=0)
    if bias is not None:
        out = out + bias
    return out, coords


def sparse_conv2d_stride2(
    features: torch.Tensor,
    coords: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    height: int,
    width: int,
    stride: int = 2,
    padding: int = 1,
    weight_is_permuted: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strided sparse convolution (3x3, stride 2, padding 1).

    Output sites are every dense output position whose kernel window touches an
    active input, matching spconv. Values use the dense convolution formula.
    """
    if features.shape[0] == 0:
        return features.new_zeros((0, weight.shape[0])), coords

    n = features.shape[0]
    out_h = (height + 2 * padding - 3) // stride + 1
    out_w = (width + 2 * padding - 3) // stride + 1

    ys = coords[:, 1].long()
    xs = coords[:, 2].long()

    # Active output sites: 2*oy = iy - dy for dy in {-1, 0, 1}.
    delta = torch.arange(-1, 2, dtype=torch.long)
    cand_y = ys.view(-1, 1) + delta.view(1, -1)
    cand_x = xs.view(-1, 1) + delta.view(1, -1)
    oy = cand_y // 2
    ox = cand_x // 2

    valid = (cand_y % 2 == 0).unsqueeze(2) & (cand_x % 2 == 0).unsqueeze(1)
    oy_ = oy.unsqueeze(2).expand(-1, 3, 3)
    ox_ = ox.unsqueeze(1).expand(-1, 3, 3)
    valid = valid & (oy_ >= 0) & (oy_ < out_h) & (ox_ >= 0) & (ox_ < out_w)

    keys = (oy_ * out_w + ox_)[valid]
    uniq = torch.unique(keys)
    out_y = uniq // out_w
    out_x = uniq % out_w
    m = uniq.numel()

    lookup = _prepare_lookup(coords, height, width)
    faug = _augment_with_zero_row(features)
    idx = torch.empty((9, m), dtype=torch.long)
    k = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            idx[k] = _lookup(
                lookup, 2 * out_y + dy, 2 * out_x + dx, height, width, n
            )
            k += 1

    gathered = faug[idx]  # [9, M, C_in]
    _release_lookup(lookup)
    w = weight if weight_is_permuted else _kernel_weights(weight)
    out = torch.bmm(gathered, w).sum(dim=0)
    if bias is not None:
        out = out + bias

    out_coords = torch.stack(
        [torch.zeros(m, dtype=torch.long), out_y, out_x], dim=1
    )
    return out, out_coords
