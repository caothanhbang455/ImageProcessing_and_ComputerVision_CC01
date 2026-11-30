# experiments/maps.py
"""Native model maps, their official dense post-processing, and map storage.

Every model output is stored at *network* resolution in the canonical
(original-image) frame, normalized to [-1, 1] with ``align_corners=True``:

* DocTr / DocGeoNet ("doctr_family"): 2 x 288 x 288 or 2 x 256 x 256 after
  ``(2 * bm / scale - 1) * 0.99``; the official dense map is a per-channel
  ``cv2.resize`` to the source size followed by a 3x3 ``cv2.blur``.
* UVDoc ("uvdoc_grid"): the 2 x 45 x 31 coarse grid; its dense map is a
  bilinear ``F.interpolate(..., align_corners=True)`` to the source size.

The map fed to the UVDoc line metric is exactly what Stage 3/4 used: the
coarse grid for UVDoc, the official dense map for the DocTr family. Dense
maps are always regenerated from the stored native map, so storage stays small.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


FAMILIES = {"doctr_geotr_official" : "doctr_family", "docgeonet_official" : "doctr_family",
            "uvdoc_official" : "uvdoc_grid"}


def family_of(model_id : str) -> str :
    if (model_id not in FAMILIES) :
        raise ValueError(f"Unknown model {model_id!r}; expected one of {sorted(FAMILIES)}")
    return FAMILIES[model_id]


@dataclass
class NativeMap :
    model_id : str
    transform : str
    condition : str
    sample_id : str
    grid : np.ndarray              # 2 x h x w float32, canonical frame
    source_size : tuple[int, int]  # (W, H) of the image the map samples
    info : dict[str, Any]

    @property
    def family(self) -> str :
        return family_of(self.model_id)


def _check_grid(grid : np.ndarray) -> np.ndarray :
    values = np.asarray(grid, dtype=np.float32)
    if (values.ndim != 3 or values.shape[0] != 2 or min(values.shape[1:]) < 2 or not np.isfinite(values).all()) :
        raise ValueError(f"Native map must be a finite 2 x h x w array, got {values.shape}")
    return values


def dense_from_native(grid : np.ndarray, source_size : tuple[int, int], family : str,
                      upsample : str = "official", blur : int | str = "official") -> np.ndarray :
    """Return the H x W x 2 normalized dense map at the source size.

    ``upsample``/``blur`` = "official" reproduce each model's released code; the
    E4 variants change one of them at a time (``upsample="bicubic"``, ``blur=0``).
    """
    values = _check_grid(grid)
    width, height = int(source_size[0]), int(source_size[1])
    if (family == "doctr_family") :
        interpolation = {"official" : cv2.INTER_LINEAR, "bilinear" : cv2.INTER_LINEAR,
                         "bicubic" : cv2.INTER_CUBIC}[upsample]
        kernel = 3 if blur == "official" else int(blur)
        channels = []
        for c in range(2) :
            channel = cv2.resize(values[c], (width, height), interpolation=interpolation)
            if (kernel > 1) :
                channel = cv2.blur(channel, (kernel, kernel))
            channels.append(channel)
        return np.ascontiguousarray(np.stack(channels, axis=2), dtype=np.float32)
    if (family == "uvdoc_grid") :
        import torch
        import torch.nn.functional as F
        mode = {"official" : "bilinear", "bilinear" : "bilinear", "bicubic" : "bicubic"}[upsample]
        kernel = 0 if blur == "official" else int(blur)
        with torch.inference_mode() :
            dense = F.interpolate(torch.from_numpy(values)[None], size=(height, width), mode=mode,
                                  align_corners=True)[0].permute(1, 2, 0).numpy()
        dense = np.ascontiguousarray(dense, dtype=np.float32)
        if (kernel > 1) :
            dense = np.stack([cv2.blur(dense[..., c], (kernel, kernel)) for c in range(2)], axis=2)
        return dense
    raise ValueError(f"Unknown map family {family!r}")


def metric_map(native : NativeMap) -> np.ndarray :
    """The H x W x 2 map handed to the UVDoc line metric (same choice as Stage 3/4)."""
    if (native.family == "uvdoc_grid") :
        return np.ascontiguousarray(np.moveaxis(_check_grid(native.grid), 0, -1))
    return dense_from_native(native.grid, native.source_size, native.family)


def resample_map(map_hwc : np.ndarray, height : int, width : int, mode : str = "bilinear") -> np.ndarray :
    """Resize a normalized map's *grid* (values unchanged), align_corners=True."""
    import torch
    import torch.nn.functional as F
    values = np.asarray(map_hwc, dtype=np.float32)
    if (values.shape[:2] == (height, width)) :
        return values.copy()
    with torch.inference_mode() :
        out = F.interpolate(torch.from_numpy(np.ascontiguousarray(values.transpose(2, 0, 1)))[None],
                            size=(height, width), mode=mode, align_corners=True)
    return np.ascontiguousarray(out[0].permute(1, 2, 0).numpy(), dtype=np.float32)


def to_pixels(map_hwc : np.ndarray, width : int, height : int) -> np.ndarray :
    """Normalized (align_corners=True) -> source pixel coordinates, float64."""
    values = np.asarray(map_hwc, dtype=np.float64)
    return np.stack([(values[..., 0] + 1) * (width - 1) / 2, (values[..., 1] + 1) * (height - 1) / 2], axis=-1)


class MapStore :
    """maps/<condition>/<model_id>/<transform>/<sample_id>.npz under one run."""

    def __init__(self, base : str | Path) :
        self.base = Path(base)

    def path(self, condition : str, model_id : str, transform : str, sample_id : str) -> Path :
        for part in (condition, model_id, transform, sample_id) :
            if (not part or "/" in part or "\\" in part or part.startswith(".")) :
                raise ValueError(f"Unsafe map-store key component: {part!r}")
        return self.base / condition / model_id / transform / f"{sample_id}.npz"

    def exists(self, condition : str, model_id : str, transform : str, sample_id : str) -> bool :
        return self.path(condition, model_id, transform, sample_id).is_file()

    def save(self, native : NativeMap) -> Path :
        target = self.path(native.condition, native.model_id, native.transform, native.sample_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp.npz")
        import json
        np.savez_compressed(temporary, grid=_check_grid(native.grid),
                            source_size=np.asarray(native.source_size, dtype=np.int64),
                            model_id=np.asarray(native.model_id), transform=np.asarray(native.transform),
                            condition=np.asarray(native.condition), sample_id=np.asarray(native.sample_id),
                            info=np.asarray(json.dumps(native.info, default=str)))
        temporary.replace(target)
        return target

    def load(self, condition : str, model_id : str, transform : str, sample_id : str) -> NativeMap :
        import json
        path = self.path(condition, model_id, transform, sample_id)
        with np.load(path, allow_pickle=False) as data :
            stored = (str(data["model_id"]), str(data["transform"]), str(data["condition"]), str(data["sample_id"]))
            if (stored != (model_id, transform, condition, sample_id)) :
                raise ValueError(f"Map-store entry {path} does not match its key: {stored}")
            size = tuple(int(v) for v in data["source_size"])
            return NativeMap(model_id, transform, condition, sample_id, data["grid"].astype(np.float32),
                             (size[0], size[1]), json.loads(str(data["info"])))
