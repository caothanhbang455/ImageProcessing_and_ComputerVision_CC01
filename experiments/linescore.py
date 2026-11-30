# experiments/linescore.py
"""Batched UVDoc line metric with cached warped stripes (CPU, exact).

``evaluation.protocols.uvdoc.compute_sample_lines`` warps 50 synthetic
stripes with the ground-truth UV map and unwarps each with the predicted map.
The warp depends only on the geometry, so it is computed once per sample (with
the shared ``warp_synthetic_line``) and cached. The unwarp uses the identical
operations -- float64 /255 -> float32, one ``F.interpolate`` of the map to
1000 x 1000 (bilinear, align_corners=True), ``F.grid_sample`` (align_corners
=True) -- batched over stripes and on channel 0 only (the three stripe channels
are identical). Tests assert bitwise-equal per-line values against the shared
function; the notebook additionally runs the independent official parity.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from evaluation.protocols.uvdoc import CANVAS, LINE_POSITIONS, warp_synthetic_line


DIRECTIONS = ("horizontal", "vertical")


def line_keys(positions : np.ndarray = LINE_POSITIONS) -> list[tuple[str, int]] :
    return [(direction, int(position)) for direction in DIRECTIONS for position in positions]


def warp_stripes(uvmap : np.ndarray, positions : np.ndarray = LINE_POSITIONS) -> np.ndarray :
    """N x H x W uint8 channel-0 stripes, in line_keys order."""
    stripes = []
    for direction, position in line_keys(positions) :
        warped = warp_synthetic_line(uvmap, position, direction, device="cpu")
        if (not (np.array_equal(warped[..., 0], warped[..., 1]) and np.array_equal(warped[..., 0], warped[..., 2]))) :
            raise AssertionError("Warped stripe channels differ; channel-0 batching would not be exact")
        stripes.append(warped[..., 0])
    return np.stack(stripes)


class LineScorer :
    """Score any number of maps against one sample's geometry."""

    def __init__(self, uvmap : np.ndarray | None = None, cache_path : str | Path | None = None,
                 positions : np.ndarray = LINE_POSITIONS, chunk_size : int = 10) :
        self.positions = np.asarray(positions)
        self.keys = line_keys(self.positions)
        self.chunk_size = int(chunk_size)
        cache = Path(cache_path) if cache_path else None
        if (cache is not None and cache.is_file()) :
            with np.load(cache, allow_pickle=False) as data :
                self.stripes = data["stripes"]
                if (not np.array_equal(data["positions"], self.positions)) :
                    raise ValueError(f"Stripe cache {cache} was built for different line positions")
        else :
            if (uvmap is None) :
                raise ValueError("A UV map is required when no stripe cache exists")
            self.stripes = warp_stripes(uvmap, self.positions)
            if (cache is not None) :
                cache.parent.mkdir(parents=True, exist_ok=True)
                temporary = cache.with_suffix(".tmp.npz")
                np.savez_compressed(temporary, stripes=self.stripes, positions=self.positions)
                temporary.replace(cache)
        if (self.stripes.ndim != 3 or len(self.stripes) != len(self.keys)) :
            raise ValueError("Stripe cache does not match the line layout")
        # Same conversion as unwarp_synthetic_line: float64 / 255, then float32.
        self._images = torch.from_numpy(self.stripes.astype(np.float64) / 255.0).float()[:, None]

    def unwarp(self, predicted_bm : np.ndarray) -> np.ndarray :
        """N x 1000 x 1000 channel-0 unwarped stripes (for diagnostics)."""
        bm = np.asarray(predicted_bm)
        if (bm.ndim != 3 or bm.shape[2] != 2 or min(bm.shape[:2]) < 2 or not np.isfinite(bm).all()) :
            raise ValueError("Invalid predicted backward map")
        coarse = torch.from_numpy(np.ascontiguousarray(bm.transpose(2, 0, 1))).float()[None]
        outputs = []
        with torch.inference_mode() :
            grid = F.interpolate(coarse, size=(CANVAS, CANVAS), mode="bilinear", align_corners=True)
            grid = grid.permute(0, 2, 3, 1)
            for start in range(0, len(self._images), self.chunk_size) :
                batch = self._images[start : start + self.chunk_size]
                out = F.grid_sample(batch, grid.expand(len(batch), -1, -1, -1), align_corners=True)
                outputs.append(out[:, 0].numpy())
        return np.concatenate(outputs)

    def score(self, predicted_bm : np.ndarray) -> tuple[list[dict], dict] :
        """Per-line rows and the summary, in the same format as compute_sample_lines."""
        corrected = self.unwarp(predicted_bm)
        rows = []
        for (direction, position), image in zip(self.keys, corrected) :
            axis = 0 if direction == "horizontal" else 1
            coords = np.where(image < 0.5)[axis]
            value = float(np.std(coords)) if len(coords) else None
            rows.append({"direction" : direction, "position" : position, "value" : value,
                         "status" : "OK" if value is not None else "METRIC_FAILED",
                         "reason" : "" if value is not None else "No black pixels after rectification"})
        summary = {}
        for direction in DIRECTIONS :
            subset = [row["value"] for row in rows if row["direction"] == direction]
            valid = [x for x in subset if x is not None]
            summary[direction] = float(np.mean(valid)) if valid else None
            summary[f"{direction}_valid_lines"] = len(valid)
            summary[f"{direction}_missing_lines"] = len(subset) - len(valid)
        return rows, summary
