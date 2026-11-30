# experiments/texture_swap.py
"""E5: same benchmark geometry, different page content.

The UVDoc Benchmark gives, per sample, the rendered photo (``img``), the UV map
(image pixel -> flat texture coordinate), and the warped *unshaded* texture
(``warped_textures``). A new flat texture is warped with the same UV map as the
official ``warp_texture`` does (``grid_sample(texture, uv * 2 - 1,
align_corners=False)``) and composited into the photo inside the document
region, multiplied by a low-frequency shading ratio estimated from the photo
and its own warped texture. The line metric depends only on the UV map and the
predicted backward map, so it stays valid on these inputs.

This is a *benchmark variant* (own protocol ID). The ``original`` texture goes
through the identical synthesis and is the control: content effects are
measured against it, and control-vs-real measures the synthesis artifact.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F


TEXTURES = ("original", "blank", "sparse_text", "rotated_text", "grid")


def paper_colour(texture_rgb : np.ndarray) -> np.ndarray :
    lum = texture_rgb.astype(np.float32).mean(axis=-1)
    bright = texture_rgb[lum >= np.quantile(lum, 0.5)]
    return np.median(bright, axis=0).astype(np.uint8)


def make_texture(name : str, reference_rgb : np.ndarray, seed : int = 0) -> np.ndarray :
    if (name not in TEXTURES) :
        raise ValueError(f"Unknown texture {name!r}; expected one of {TEXTURES}")
    h, w = reference_rgb.shape[:2]
    if (name == "original") :
        return reference_rgb.copy()
    if (name == "rotated_text") :
        # Text lines run vertically; the page keeps its size (content is resampled).
        return cv2.resize(np.ascontiguousarray(np.rot90(reference_rgb)), (w, h), interpolation=cv2.INTER_AREA)
    page = np.empty_like(reference_rgb)
    page[:] = paper_colour(reference_rgb)
    ink = (30, 30, 30)
    if (name == "sparse_text") :
        rng = np.random.default_rng(seed)
        words = ["document", "unwarping", "geometry", "sample", "page", "line", "text", "figure"]
        scale = max(h, w) / 900
        for i in range(6) :
            y = int(h * (0.12 + 0.13 * i))
            line = " ".join(rng.choice(words, size=int(rng.integers(2, 5))))
            cv2.putText(page, line, (int(0.1 * w), y), cv2.FONT_HERSHEY_SIMPLEX, 1.2 * scale, ink,
                        max(1, int(2 * scale)), cv2.LINE_AA)
    elif (name == "grid") :
        step = max(8, min(h, w) // 12)
        thickness = max(1, min(h, w) // 400)
        for y in range(step, h, step) :
            cv2.line(page, (0, y), (w - 1, y), ink, thickness)
        for x in range(step, w, step) :
            cv2.line(page, (x, 0), (x, h - 1), ink, thickness)
    return page


def warp_with_uv(texture_rgb : np.ndarray, uvmap : np.ndarray) -> tuple[np.ndarray, np.ndarray] :
    """Float [0,1] warped texture at the UV map's resolution and its valid mask."""
    uv = np.asarray(uvmap, dtype=np.float64)
    valid = np.isfinite(uv).all(axis=-1)
    grid = np.where(valid[..., None], uv * 2 - 1, -2.0)   # outside -> zero padding
    source = torch.from_numpy(np.ascontiguousarray(texture_rgb.transpose(2, 0, 1))).float()[None]
    with torch.inference_mode() :
        warped = F.grid_sample(source, torch.from_numpy(grid).float()[None], align_corners=False)
    return np.clip(warped[0].numpy().transpose(1, 2, 0), 0, 255) / 255.0, valid


def _masked_blur(values : np.ndarray, mask : np.ndarray, sigma : float) -> np.ndarray :
    weight = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
    blurred = cv2.GaussianBlur((values * mask).astype(np.float32), (0, 0), sigma)
    return blurred / np.maximum(weight, 1e-6)


def synthesize(image_rgb : np.ndarray, uvmap : np.ndarray, warped_reference_rgb : np.ndarray,
               new_texture_rgb : np.ndarray, sigma : float = 25.0) -> tuple[np.ndarray, dict] :
    """Composite a new texture into the photo, keeping background and low-frequency shading."""
    h, w = image_rgb.shape[:2]
    warped_new, valid = warp_with_uv(new_texture_rgb, uvmap)
    warped_new = cv2.resize(warped_new.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(valid.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    mask = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    reference = cv2.resize(warped_reference_rgb, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    photo = image_rgb.astype(np.float32) / 255.0
    lum_photo, lum_ref = photo.mean(axis=-1), reference.mean(axis=-1)
    shading = _masked_blur(lum_photo, mask, sigma) / np.maximum(_masked_blur(lum_ref, mask, sigma), 1e-3)
    shading = np.clip(shading, 0.05, 3.0)
    out = photo.copy()
    out[mask] = np.clip(warped_new[mask] * shading[mask][:, None], 0, 1)
    result = (out * 255).astype(np.uint8)
    info = {"document_pixels" : int(mask.sum()), "shading_p05" : float(np.quantile(shading[mask], 0.05)),
            "shading_p95" : float(np.quantile(shading[mask], 0.95)),
            "mae_vs_photo_in_document" : float(np.abs(result[mask].astype(np.float32) -
                                                      image_rgb[mask].astype(np.float32)).mean())}
    return result, info
