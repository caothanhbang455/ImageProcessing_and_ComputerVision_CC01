# experiments/resampling.py
"""E4: separate geometric error from resampling error, measured by OCR.

The input is the *unshaded* warped texture of the benchmark, so shading
cannot dominate CER. The baseline variant reproduces the shared texture
protocol exactly (``unwarp_texture_from_grid``): the map is interpolated to
the texture size (bilinear, align_corners=True) and sampled with bilinear
``grid_sample``; uint8 by truncation. Variants change one factor at a time.
"""

import re

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .maps import NativeMap, dense_from_native, resample_map, to_pixels


SAMPLERS = ("bilinear", "bicubic", "lanczos")


def render_with_map(texture_rgb : np.ndarray, map_hwc : np.ndarray, sampler : str = "bilinear") -> np.ndarray :
    """Unwarp an RGB texture with a normalized map, at the texture's size."""
    h, w = texture_rgb.shape[:2]
    grid = resample_map(map_hwc, h, w)
    if (sampler in ("bilinear", "bicubic")) :
        source = torch.from_numpy(np.ascontiguousarray(texture_rgb.transpose(2, 0, 1) / 255.0)).float()[None]
        with torch.inference_mode() :
            out = F.grid_sample(source, torch.from_numpy(grid)[None], mode=sampler, align_corners=True)
        values = out[0].numpy().transpose(1, 2, 0)
        if (sampler == "bicubic") :
            values = np.clip(values, 0.0, 1.0)
        return (values * 255).astype(np.uint8)
    if (sampler == "lanczos") :
        px = to_pixels(grid, w, h).astype(np.float32)
        values = cv2.remap(texture_rgb.astype(np.float32) / 255.0, px[..., 0], px[..., 1], cv2.INTER_LANCZOS4,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return (np.clip(values, 0.0, 1.0) * 255).astype(np.uint8)
    raise ValueError(f"Unknown sampler {sampler!r}")


def variant_map(native : NativeMap, variant : dict) -> np.ndarray | None :
    """Map handed to render_with_map for one variant; None if the variant does not apply.

    * DocTr family: official dense map at the source size with the variant's
      upsampling / blur (the shared texture protocol then resizes it bilinearly
      to the texture size, an identity when sizes match).
    * UVDoc: the coarse grid itself (official, bilinear) or, for map_bicubic, the
      coarse grid bicubically resized once; UVDoc has no blur, so blur variants
      are not applicable rather than silently identical.
    """
    upsample = variant.get("upsample", "official")
    blur = variant.get("blur", "official")
    if (native.family == "uvdoc_grid") :
        if (blur != "official") :
            return None
        coarse = np.ascontiguousarray(np.moveaxis(native.grid, 0, -1))
        if (upsample in ("official", "bilinear")) :
            return coarse
        width, height = native.source_size
        return resample_map(coarse, height, width, mode="bicubic")
    return dense_from_native(native.grid, native.source_size, native.family, upsample=upsample, blur=blur)


def baseline_map(native : NativeMap) -> np.ndarray :
    """Map used by the shared texture protocol: coarse grid for UVDoc, official dense otherwise."""
    return variant_map(native, {"upsample" : "official", "blur" : "official"})


def normalize_text(text : str) -> str :
    return re.sub(r"\s+", " ", text).strip()


def edit_distance(a : str, b : str) -> int :
    try :
        from rapidfuzz.distance import Levenshtein
        return int(Levenshtein.distance(a, b))
    except ImportError :
        pass
    if (len(a) < len(b)) :
        a, b = b, a
    previous = np.arange(len(b) + 1)
    codes_b = np.frombuffer(b.encode("utf-32-le"), dtype=np.uint32) if b else np.zeros(0, np.uint32)
    for i, ch in enumerate(a, start=1) :
        cost = (codes_b != ord(ch)).astype(np.int64)
        current = np.empty_like(previous)
        current[0] = i
        substitution = previous[:-1] + cost
        deletion = previous[1:] + 1
        best = np.minimum(substitution, deletion)
        # Insertions depend on the running row value; resolve with a cumulative minimum.
        current[1:] = best
        current = np.minimum.accumulate(current - np.arange(len(current))) + np.arange(len(current))
        previous = current
    return int(previous[-1])


def cer(reference : str, hypothesis : str) -> float | None :
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    if (not ref) :
        return None
    return edit_distance(ref, hyp) / len(ref)


def ocr_text(image_rgb : np.ndarray, lang : str = "eng", psm : int = 3) -> str :
    import pytesseract
    return pytesseract.image_to_string(image_rgb, lang=lang, config=f"--psm {psm}")
