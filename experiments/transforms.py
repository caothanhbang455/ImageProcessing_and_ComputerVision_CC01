# experiments/transforms.py
"""Axis-changing test-time augmentation (E1) for backward maps.

A transform T acts on the input image as a NumPy array operation ``op``
(flip or 90-degree rotation). A geometry network does not undo the flip or
rotation, so for T(image) it returns the rectified document in the same
transformed orientation: ``R_T = op(R)``. Its backward map ``B_T`` stores, for
each output position of R_T, a normalized point of T(image).

The map in the original frame is therefore

    B(u) = t^-1( B_T( t'(u) ) )

i.e. (1) undo ``op`` on the *grid positions* (array op^-1), then (2) map the
stored *coordinate values* from the T(image) frame back to the image frame
with t^-1. With ``align_corners=True`` normalized coordinates these are sign
flips and axis swaps, independent of the aspect ratio, so the same code works
for 288 x 288, 256 x 256 and 45 x 31 grids alike.

np.rot90(m, 1) (counter-clockwise) sends pixel (row r, col c) to
(W-1-c, r): t(x, y) = (y, -x), t^-1(x', y') = (-y', x').
np.rot90(m, -1) (clockwise) sends (r, c) to (c, H-1-r):
t(x, y) = (-y, x), t^-1(x', y') = (y', -x').
"""

import numpy as np


TRANSFORMS = ("identity", "hflip", "vflip", "rot180", "rot90", "rot270")


def _check(name : str) -> str :
    if (name not in TRANSFORMS) :
        raise ValueError(f"Unknown transform {name!r}; expected one of {TRANSFORMS}")
    return name


def _array_op(array : np.ndarray, name : str) -> np.ndarray :
    """Apply op to the first two axes of an H x W [x C] array."""
    if (name == "identity") :
        result = array
    elif (name == "hflip") :
        result = array[:, ::-1]
    elif (name == "vflip") :
        result = array[::-1]
    elif (name == "rot180") :
        result = array[::-1, ::-1]
    elif (name == "rot90") :
        result = np.rot90(array, 1, axes=(0, 1))
    else :
        result = np.rot90(array, -1, axes=(0, 1))
    return np.ascontiguousarray(result)


INVERSE = {"identity" : "identity", "hflip" : "hflip", "vflip" : "vflip", "rot180" : "rot180",
           "rot90" : "rot270", "rot270" : "rot90"}


def apply_image(image : np.ndarray, name : str) -> np.ndarray :
    """T(image) for an H x W [x C] image."""
    return _array_op(np.asarray(image), _check(name))


def _values_to_original(x : np.ndarray, y : np.ndarray, name : str) -> tuple[np.ndarray, np.ndarray] :
    """t^-1 on normalized coordinates stored in the T(image) frame."""
    if (name == "identity") :
        return x, y
    if (name == "hflip") :
        return -x, y
    if (name == "vflip") :
        return x, -y
    if (name == "rot180") :
        return -x, -y
    if (name == "rot90") :
        return -y, x
    return y, -x


def canonicalize_map(map_hwc : np.ndarray, name : str) -> np.ndarray :
    """Convert an H_T x W_T x 2 map predicted on T(image) to the original frame."""
    name = _check(name)
    values = np.asarray(map_hwc, dtype=np.float32)
    if (values.ndim != 3 or values.shape[-1] != 2) :
        raise ValueError("Expected an H x W x 2 map")
    spatial = _array_op(values, INVERSE[name])
    x, y = _values_to_original(spatial[..., 0], spatial[..., 1], name)
    return np.ascontiguousarray(np.stack([x, y], axis=-1), dtype=np.float32)


def canonicalize_grid(grid_chw : np.ndarray, name : str) -> np.ndarray :
    """Same as canonicalize_map for a 2 x h x w native grid."""
    values = np.asarray(grid_chw, dtype=np.float32)
    if (values.ndim != 3 or values.shape[0] != 2) :
        raise ValueError("Expected a 2 x h x w grid")
    return np.ascontiguousarray(np.moveaxis(canonicalize_map(np.moveaxis(values, 0, -1), name), -1, 0))


def transformed_size(source_size : tuple[int, int], name : str) -> tuple[int, int] :
    """(W, H) of T(image)."""
    width, height = source_size
    return (height, width) if _check(name) in ("rot90", "rot270") else (width, height)
