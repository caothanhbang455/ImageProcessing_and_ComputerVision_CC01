# experiments/ensemble.py
"""Combine canonical backward maps (E1) at a common resolution."""

import numpy as np

from .maps import NativeMap, dense_from_native, metric_map, resample_map


def dense_map(native : NativeMap) -> np.ndarray :
    """Official dense map at the source size, for any model family."""
    return dense_from_native(native.grid, native.source_size, native.family)


def common_maps(natives : list[NativeMap]) -> list[np.ndarray] :
    """All maps of one sample as source-size dense maps (same source image required)."""
    sizes = {n.source_size for n in natives}
    if (len(sizes) != 1) :
        raise ValueError(f"Maps refer to different source sizes: {sizes}")
    return [dense_map(n) for n in natives]


def combine(maps : list[np.ndarray], how : str) -> np.ndarray :
    stack = np.stack([np.asarray(m, dtype=np.float32) for m in maps])
    if (how == "mean") :
        return stack.mean(axis=0).astype(np.float32)
    if (how == "median") :
        return np.median(stack, axis=0).astype(np.float32)
    raise ValueError(f"Unknown combination {how!r}")


def axis_composite(map_for_x : np.ndarray, map_for_y : np.ndarray) -> np.ndarray :
    """x-coordinates from one map, y-coordinates from another (same shape)."""
    if (map_for_x.shape != map_for_y.shape) :
        raise ValueError("Axis composite needs maps of identical shape")
    return np.ascontiguousarray(np.stack([map_for_x[..., 0], map_for_y[..., 1]], axis=-1), dtype=np.float32)


def single_metric_map(native : NativeMap) -> np.ndarray :
    """Single-prediction scoring keeps the exact Stage 3/4 map choice."""
    return metric_map(native)


__all__ = ["axis_composite", "combine", "common_maps", "dense_map", "resample_map", "single_metric_map"]
