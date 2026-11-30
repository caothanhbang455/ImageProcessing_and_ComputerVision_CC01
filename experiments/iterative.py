# experiments/iterative.py
"""E6: training-free second pass (map composition) and an AADD-style crop pass.

Maps are composed as functions, B = B1 o B2 (sample B1 at B2's points), so the
RGB image is resampled once. Composition uses grid_sample with *border*
padding: this differs from ``geometry.composition.compose_backward_maps``
(which zeroes invalid points and returns a mask) and is therefore its own,
separately named sampling variant, as that function's docstring allows.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .maps import to_pixels


def rectify(image_rgb : np.ndarray, map_hwc : np.ndarray) -> np.ndarray :
    """Upstream-style warp: bilinear, zero padding, align_corners=True, uint8 truncation."""
    source = torch.from_numpy(np.ascontiguousarray(image_rgb.transpose(2, 0, 1) / 255.0)).float()[None]
    with torch.inference_mode() :
        out = F.grid_sample(source, torch.from_numpy(np.ascontiguousarray(map_hwc, dtype=np.float32))[None],
                            mode="bilinear", padding_mode="zeros", align_corners=True)
    return (out[0].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)


def compose(map_first : np.ndarray, map_second : np.ndarray) -> np.ndarray :
    """B(u) = B1(B2(u)); B1: frame1 -> source, B2: frame2 -> frame1 (both normalized)."""
    first = torch.from_numpy(np.ascontiguousarray(map_first.transpose(2, 0, 1), dtype=np.float32))[None]
    second = torch.from_numpy(np.ascontiguousarray(map_second, dtype=np.float32))[None]
    with torch.inference_mode() :
        out = F.grid_sample(first, second, mode="bilinear", padding_mode="border", align_corners=True)
    return np.ascontiguousarray(out[0].permute(1, 2, 0).numpy(), dtype=np.float32)


def crop_affine(map_hwc : np.ndarray, source_size : tuple[int, int], margin : float = 0.05) -> tuple[np.ndarray, tuple[int, int]] :
    """Minimum-area rectangle around the predicted page footprint.

    Returns A (2 x 3, crop pixel -> source pixel) and the crop size (W, H). The
    rectangle is oriented to stay within +-45 degrees of the image axes, so the
    page is never turned on its side.
    """
    width, height = source_size
    # The whole border (where the footprint's extremes are) plus a sparse interior.
    sample = np.concatenate([map_hwc[0], map_hwc[-1], map_hwc[:, 0], map_hwc[:, -1],
                             map_hwc[::8, ::8].reshape(-1, 2)])
    points = to_pixels(sample, width, height).reshape(-1, 2).astype(np.float32)
    (cx, cy), (rw, rh), angle = cv2.minAreaRect(points)
    if (angle > 45) :
        angle -= 90
        rw, rh = rh, rw
    elif (angle < -45) :
        angle += 90
        rw, rh = rh, rw
    rw, rh = rw * (1 + 2 * margin), rh * (1 + 2 * margin)
    crop_w, crop_h = max(8, int(round(rw))), max(8, int(round(rh)))
    theta = np.deg2rad(angle)
    ux = np.array([np.cos(theta), np.sin(theta)])
    uy = np.array([-np.sin(theta), np.cos(theta)])
    scale_x, scale_y = rw / max(crop_w - 1, 1), rh / max(crop_h - 1, 1)
    origin = np.array([cx, cy]) - ux * rw / 2 - uy * rh / 2
    affine = np.stack([ux * scale_x, uy * scale_y, origin], axis=1)
    return affine.astype(np.float64), (crop_w, crop_h)


def crop_image(image_rgb : np.ndarray, affine : np.ndarray, crop_size : tuple[int, int]) -> np.ndarray :
    return cv2.warpAffine(image_rgb, affine, crop_size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def lift_crop_map(map_crop : np.ndarray, affine : np.ndarray, crop_size : tuple[int, int],
                  source_size : tuple[int, int]) -> np.ndarray :
    """Express a map predicted on the crop (normalized in the crop) in source-normalized coordinates."""
    crop_w, crop_h = crop_size
    width, height = source_size
    px = to_pixels(map_crop, crop_w, crop_h)
    sx = affine[0, 0] * px[..., 0] + affine[0, 1] * px[..., 1] + affine[0, 2]
    sy = affine[1, 0] * px[..., 0] + affine[1, 1] * px[..., 1] + affine[1, 2]
    return np.stack([2 * sx / (width - 1) - 1, 2 * sy / (height - 1) - 1], axis=-1).astype(np.float32)


def sharpness(image_rgb : np.ndarray) -> float :
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
