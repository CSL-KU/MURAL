"""Shared calibration frame manifest.

All calibration bounds that are compared across methods must come from the
same frames. The manifest is stratified over scenes: for each scene in the
calibration split, pick ``per_scene`` frames evenly spaced in timestamp.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def per_scene_indices(dataset, per_scene: int):
    """Return ``(indices, num_scenes)`` for the shared calibration manifest."""
    from nuscenes.nuscenes import NuScenes

    cfg = dataset.dataset_cfg
    # The metadata tables live under <root>/<version>/<version> in this
    # workspace, so point NuScenes at root_path (it appends the version).
    dataroot = str(dataset.root_path)
    nusc = NuScenes(version=cfg.VERSION, dataroot=dataroot, verbose=False)
    scene_name = {s["token"]: s["name"] for s in nusc.scene}
    sample_scene = {s["token"]: scene_name[s["scene_token"]] for s in nusc.sample}
    groups = defaultdict(list)
    for idx, info in enumerate(dataset.infos):
        groups[sample_scene[info["token"]]].append(idx)
    picked = []
    for scene in sorted(
        groups, key=lambda sc: min(dataset.infos[i]["timestamp"] for i in groups[sc])
    ):
        g = sorted(groups[scene], key=lambda i: dataset.infos[i]["timestamp"])
        k = int(per_scene)
        picks = (
            [g[round(j * (len(g) - 1) / (k - 1))] for j in range(k)]
            if k > 1 else [g[len(g) // 2]]
        )
        picked.extend(sorted(set(picks)))
    return np.array(picked), len(groups)
