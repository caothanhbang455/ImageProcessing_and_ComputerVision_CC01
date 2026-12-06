# experiments/axisrefine/frontend.py
"""S0 + S1: AADD-style crop, flips4 ensemble and map disagreement.

The first pass on the original image gives the page footprint; the crop is a
minimum-area rectangle around it (``iterative.crop_affine``). The network then
runs on the crop under each flip, every map is brought back to the original
frame and lifted to source coordinates, and the maps are averaged. Native
network outputs are cached per image digest, so every ablation variant reuses
the same forward passes.
"""

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ..ensemble import combine
from ..iterative import crop_affine, crop_image, lift_crop_map
from ..maps import MapStore, NativeMap, dense_from_native
from ..predictors import Predictor, predict_canonical
from ..uncertainty import dispersion
from .warp import CANVAS


@dataclass
class FrontEnd :
    b_ens : np.ndarray                       # h x w x 2, normalized source coordinates
    maps : list[np.ndarray]
    uncertainty : np.ndarray | None          # h x w, canvas px (None for a single map)
    info : dict[str, Any] = field(default_factory=dict)


def image_digest(image_rgb : np.ndarray) -> str :
    digest = hashlib.sha256()
    digest.update(str(image_rgb.shape).encode())
    digest.update(np.ascontiguousarray(image_rgb).tobytes())
    return digest.hexdigest()[:24]


class FrontendCache :
    """Native grids on disk (``MapStore``), keyed by model, condition, transform and image digest."""

    def __init__(self, base : str | Path | None) :
        self.store = MapStore(base) if base else None
        self.hits = 0
        self.misses = 0

    def get(self, predictor : Predictor, image_rgb : np.ndarray, key : str, condition : str,
            transform : str) -> tuple[np.ndarray, dict] :
        if (self.store is not None and self.store.exists(condition, predictor.model_id, transform, key)) :
            native = self.store.load(condition, predictor.model_id, transform, key)
            self.hits += 1
            return native.grid, {**native.info, "cached" : True}
        grid, info = predict_canonical(predictor, image_rgb, transform)
        self.misses += 1
        if (self.store is not None) :
            size = (image_rgb.shape[1], image_rgb.shape[0])
            self.store.save(NativeMap(predictor.model_id, transform, condition, key, grid, size, info))
        return grid, {**info, "cached" : False}


def run_frontend(predictor : Predictor, image_rgb : np.ndarray, crop : bool = True,
                 transforms : tuple[str, ...] = ("identity", "hflip", "vflip", "rot180"), margin : float = 0.05,
                 cache : FrontendCache | None = None) -> FrontEnd :
    cache = cache or FrontendCache(None)
    start = perf_counter()
    height, width = image_rgb.shape[:2]
    source = (width, height)
    key = image_digest(image_rgb)
    first, _ = cache.get(predictor, image_rgb, key, "original", "identity")
    info : dict[str, Any] = {"image_digest" : key, "crop" : bool(crop), "transforms" : list(transforms)}
    maps = []
    if (crop) :
        b1 = dense_from_native(first, source, predictor.family)
        affine, crop_size = crop_affine(b1, source, margin)
        cropped = crop_image(image_rgb, affine, crop_size)
        condition = f"crop{int(round(margin * 1000)):03d}"
        for transform in transforms :
            grid, _ = cache.get(predictor, cropped, key, condition, transform)
            dense = dense_from_native(grid, crop_size, predictor.family)
            maps.append(lift_crop_map(dense, affine, crop_size, source))
        info.update(crop_affine=np.asarray(affine).round(6).tolist(), crop_size=list(crop_size))
    else :
        for transform in transforms :
            grid = first if transform == "identity" else cache.get(predictor, image_rgb, key, "original", transform)[0]
            maps.append(dense_from_native(grid, source, predictor.family))
    b_ens = combine(maps, "mean") if len(maps) > 1 else maps[0]
    # Disagreement in canvas px: a CANVAS x CANVAS "source" turns normalized units into canvas px.
    uncertainty = dispersion(maps, (CANVAS, CANVAS)) if len(maps) > 1 else None
    info["frontend_ms"] = round((perf_counter() - start) * 1000, 2)
    info["forward_passes"] = 1 + (len(transforms) if crop else len([t for t in transforms if t != "identity"]))
    return FrontEnd(b_ens, maps, uncertainty, info)


__all__ = ["FrontEnd", "FrontendCache", "image_digest", "run_frontend"]
