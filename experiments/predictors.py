# experiments/predictors.py
"""Run the pinned shared models and return their native maps (no warp, no saving).

The functions call the shared adapters' own preprocessing and their loaded
networks unchanged. The only difference from ``predict_*_from_rgb`` is that
the full-resolution image warp is skipped: the experiments regenerate dense
maps from the native map (``experiments.maps.dense_from_native``), which is
tested to equal the shared post-processing exactly.
"""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import numpy as np
import torch

from data.images import read_image
from models.deep.uvdoc import decode_official_rgb, preprocess_official_rgb
from models.deep.doctr_family import preprocess_upstream_rgb

from .maps import family_of
from .transforms import apply_image, canonicalize_grid


@dataclass
class Predictor :
    model_id : str
    predict : Callable[[np.ndarray], tuple[np.ndarray, dict[str, Any]]]   # uint8 RGB -> (2 x h x w, info)
    decode : Callable[[Path], np.ndarray]

    @property
    def family(self) -> str :
        return family_of(self.model_id)


def _sync(device : torch.device) -> None :
    if (device.type == "cuda") :
        torch.cuda.synchronize(device)


def doctr_family_predictor(loaded) -> Predictor :
    """Wrap a shared LoadedBaseline (DocTr GeoTr or DocGeoNet)."""
    inference = loaded.config["inference"]
    w_in, h_in = inference["input_width"], inference["input_height"]

    def predict(image_rgb : np.ndarray) -> tuple[np.ndarray, dict[str, Any]] :
        tensor, _ = preprocess_upstream_rgb(image_rgb, w_in, h_in)
        _sync(loaded.device)
        start = perf_counter()
        with torch.inference_mode() :
            bm, msk = loaded.model(tensor.to(loaded.device))
            bm, msk = bm.cpu(), msk.cpu()
        _sync(loaded.device)
        if (tuple(bm.shape) != (1, 2, h_in, w_in) or bm.dtype != torch.float32 or not bool(torch.isfinite(bm).all())) :
            raise ValueError(f"{loaded.model_id} returned an invalid backward map {tuple(bm.shape)}")
        return bm[0].numpy().copy(), {"forward_ms" : (perf_counter() - start) * 1000,
                                      "mask_foreground_fraction" : float(msk.mean())}

    # The shared baseline runner decodes with PIL like the authors' inference.py.
    return Predictor(loaded.model_id, predict, lambda path : read_image(Path(path)))


def uvdoc_predictor(loaded) -> Predictor :
    """Wrap a shared LoadedUVDoc."""

    def predict(image_rgb : np.ndarray) -> tuple[np.ndarray, dict[str, Any]] :
        tensor, _ = preprocess_official_rgb(image_rgb, loaded.device)
        _sync(loaded.device)
        start = perf_counter()
        with torch.inference_mode() :
            grid2, _ = loaded.model(tensor)
        _sync(loaded.device)
        if (tuple(grid2.shape) != (1, 2, 45, 31) or grid2.dtype != torch.float32 or
            not bool(torch.isfinite(grid2).all())) :
            raise ValueError(f"UVDoc returned an invalid grid {tuple(grid2.shape)}")
        return grid2[0].detach().cpu().numpy().copy(), {"forward_ms" : (perf_counter() - start) * 1000}

    return Predictor("uvdoc_official", predict, decode_official_rgb)


def predict_canonical(predictor : Predictor, image_rgb : np.ndarray, transform : str) -> tuple[np.ndarray, dict] :
    """Predict on T(image) and return the native grid in the original frame."""
    grid_t, info = predictor.predict(apply_image(image_rgb, transform))
    return canonicalize_grid(grid_t, transform), {**info, "native_shape_transformed" : list(grid_t.shape)}
