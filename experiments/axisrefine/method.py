# experiments/axisrefine/method.py
"""AxisRefine as a ``Callable[[uint8 RGB], MethodResult]`` for ``scripts.run_method``.

The output image and the dense backward map are at the source size, like the
shared adapters. The map is in ``normalized_minus1_plus1`` coordinates, so the
shared UVDoc line protocol scores it directly. For UVDoc, even the A0 variant
is therefore scored from a dense map (the coarse 45 x 31 grid upsampled to the
source size) rather than from the coarse grid itself; all variants share this
choice, so their paired differences stay comparable.

A failure of the network is a FAILED result. A failure inside the refinement
is not: the front-end map is a valid output, so the result stays OK and
``metadata["refine_status"]`` records the fallback reason.
"""

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from functools import partial
from time import perf_counter
from typing import Any

import numpy as np

from models.interfaces import MethodResult

from ..maps import resample_map
from ..predictors import Predictor
from ..resampling import render_with_map
from .cues import extract_cues, render_r0
from .energy import FIELD_OF_AXIS, solve_axis
from .frontend import FrontEnd, FrontendCache, run_frontend
from .gate import coverage, geometry_check, holdout_gains
from .warp import ControlGrid, canvas_to_norm, compose_extended, invert_residual


@dataclass(frozen=True)
class Variant :
    name : str
    crop : bool
    transforms : tuple[str, ...]
    refine : tuple[str, ...]          # subset of ("h", "v")
    uncertainty : bool
    gate : bool
    sampler : str = "bilinear"

    @classmethod
    def from_config(cls, name : str, config : dict) -> "Variant" :
        entry = config["ablations"][name]
        refine = tuple(entry.get("refine", []))
        if (set(refine) - {"h", "v"}) :
            raise ValueError(f"{name}: refine must list 'h' and/or 'v'")
        return cls(name, bool(entry["crop"]), tuple(entry["transforms"]), refine, bool(entry["uncertainty"]),
                   bool(entry["gate"]), entry.get("sampler", config.get("default_sampler", "bilinear")))


def _clean(value : Any) -> Any :
    """JSON-safe metadata (run_method writes it with allow_nan=False)."""
    if (isinstance(value, dict)) :
        return {str(k) : _clean(v) for k, v in value.items()}
    if (isinstance(value, (list, tuple))) :
        return [_clean(v) for v in value]
    if (isinstance(value, (np.floating, float))) :
        return float(value) if math.isfinite(float(value)) else None
    if (isinstance(value, (np.integer,))) :
        return int(value)
    if (isinstance(value, np.bool_)) :
        return bool(value)
    return value


def node_prior_weights(grid : ControlGrid, uncertainty : np.ndarray | None) -> tuple[np.ndarray | None, dict] :
    """mu_j / mu = 1 / (1 + U_j / U0): weaker prior where the ensemble members disagree."""
    if (uncertainty is None) :
        return None, {}
    height, width = uncertainty.shape
    nodes = canvas_to_norm(grid.nodes())
    cols = np.clip(np.round((nodes + 1) * (width - 1) / 2).astype(int), 0, width - 1)
    rows = np.clip(np.round((nodes + 1) * (height - 1) / 2).astype(int), 0, height - 1)
    values = uncertainty[np.ix_(rows, cols)].astype(np.float64)
    u0 = float(np.median(uncertainty))
    if (u0 <= 1e-9) :
        return None, {"u0_px" : u0}
    return 1.0 / (1.0 + values / u0), {"u0_px" : u0}


class SolutionCache :
    """Per-image S2-S3 results (two n x n control grids + their info) for resuming a run.

    Cue extraction and the solves are the slow CPU part; the inversion and the
    composition are deterministic and cheap, so they are recomputed on a hit.
    The key covers the model, the image, the front-end, the refinement flags
    and the config sections that influence the solution.
    """

    SECTIONS = ("frontend", "cues", "energy", "gate")

    def __init__(self, base : str | Path | None) :
        self.base = Path(base) if base else None
        self.hits = 0

    def key(self, model_id : str, image_key : str, variant : Variant, config : dict) -> str :
        fields = {k : v for k, v in asdict(variant).items() if k not in ("name", "sampler")}
        payload = json.dumps({"model" : model_id, "image" : image_key, "variant" : fields,
                              "config" : {s : config.get(s) for s in self.SECTIONS}}, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]

    def _path(self, key : str) -> Path :
        return self.base / key[:2] / f"{key}.npz"

    def load(self, key : str) -> tuple[dict[str, np.ndarray], dict] | None :
        if (self.base is None or not self._path(key).is_file()) :
            return None
        with np.load(self._path(key), allow_pickle=False) as data :
            thetas = {"x" : data["theta_x"].astype(np.float64), "y" : data["theta_y"].astype(np.float64)}
            info = json.loads(str(data["info"]))
        self.hits += 1
        return thetas, info

    def save(self, key : str, thetas : dict[str, np.ndarray], info : dict) -> None :
        if (self.base is None) :
            return
        target = self._path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, theta_x=thetas["x"], theta_y=thetas["y"],
                            info=np.asarray(json.dumps(_clean(info), allow_nan=False)))
        temporary.replace(target)


class AxisRefineMethod :
    def __init__(self, predictor : Predictor, config : dict, variant : Variant, cache : FrontendCache | None = None,
                 solutions : SolutionCache | None = None) :
        self.predictor = predictor
        self.config = config
        self.variant = variant
        self.cache = cache or FrontendCache(None)
        self.solutions = solutions or SolutionCache(None)

    # ----------------------------------------------------------------- S2-S5

    def refine(self, image_rgb : np.ndarray, front : FrontEnd) -> tuple[np.ndarray, dict] :
        key = self.solutions.key(self.predictor.model_id, front.info["image_digest"], self.variant, self.config)
        cached = self.solutions.load(key)
        if (cached is None) :
            thetas, info = self.solve(image_rgb, front)
            self.solutions.save(key, thetas, info)
        else :
            thetas, info = cached
            info["solution_cached"] = True
        return self.apply(front, thetas, info)

    def solve(self, image_rgb : np.ndarray, front : FrontEnd) -> tuple[dict[str, np.ndarray], dict] :
        """S2 + S3 + the cue-based part of S5; returns the accepted control grids."""
        cfg = self.config
        v = self.variant
        info : dict[str, Any] = {}
        timings = {}
        start = perf_counter()
        pad = cfg["cues"]["pad"]
        rendered = render_r0(image_rgb, front.b_ens, pad, cfg["cues"]["render_long_side"])
        cues, cue_stats = extract_cues(rendered, cfg["cues"])
        timings["cues_ms"] = (perf_counter() - start) * 1000
        info["cues"] = cue_stats

        energy = cfg["energy"]
        grid = ControlGrid.for_pad(energy["grid"], pad)
        weights, prior_info = node_prior_weights(grid, front.uncertainty if v.uncertainty else None)
        info.update(prior_info)
        solve = partial(solve_axis, grid=grid, bend=energy["bend"], prior=energy["prior"],
                        boundary=energy["boundary"], prior_weights=weights, huber_px=energy["huber_px"],
                        reject_factor=energy["reject_factor"], irls_iterations=energy["irls_iterations"],
                        max_shift_px=energy["max_shift_px"])
        start = perf_counter()
        thetas = {"x" : np.zeros((grid.n, grid.n)), "y" : np.zeros((grid.n, grid.n))}
        gate_cfg = cfg["gate"]
        for axis in ("h", "v") :
            field_name = "y" if FIELD_OF_AXIS[axis] == 1 else "x"
            record : dict[str, Any] = {"requested" : axis in v.refine, "accepted" : False}
            info[f"axis_{axis}"] = record
            if (axis not in v.refine) :
                continue
            if (v.gate) :
                ok, cov = coverage(cues, axis, gate_cfg["min_cues"][axis], gate_cfg["min_cover"])
                record.update(cov)
                if (not ok) :
                    record["reason"] = "insufficient_cues"
                    continue
                gains = holdout_gains(cues, axis, grid, lambda c, a : solve(c, a))
                record["holdout_gains"] = list(gains) if gains else None
                if (gains is None or min(gains) < gate_cfg["min_gain"]) :
                    record["reason"] = "no_holdout_gain" if gains else "too_few_free_cues"
                    continue
            solution = solve(cues, axis)
            thetas[field_name] = solution.theta
            record.update(accepted=True, n_cues_used=solution.n_kept, n_cues_rejected=len(solution.kept) - solution.n_kept,
                          straightness_before_px=solution.rms_before_px, straightness_after_px=solution.rms_after_px,
                          max_shift_px=float(np.abs(solution.theta).max()))
        timings["solve_ms"] = (perf_counter() - start) * 1000
        info["timings_refine_ms"] = timings
        return thetas, info

    def apply(self, front : FrontEnd, thetas : dict[str, np.ndarray], info : dict) -> tuple[np.ndarray, dict] :
        """S4 + the geometric part of S5 (deterministic, recomputed even on a cache hit)."""
        cfg = self.config
        v = self.variant
        pad = cfg["cues"]["pad"]
        gate_cfg = cfg["gate"]
        timings = info.setdefault("timings_refine_ms", {})
        if (not any(info[f"axis_{a}"]["accepted"] for a in ("h", "v"))) :
            info["refine_status"] = "unchanged"
            return front.b_ens, info
        grid = ControlGrid.for_pad(cfg["energy"]["grid"], pad)
        start = perf_counter()
        warp = cfg["warp"]
        h, w = front.b_ens.shape[:2]
        scale = warp["work_long_side"] / max(h, w)
        inversion = invert_residual(grid, thetas["x"], thetas["y"], max(8, int(round(h * scale))),
                                    max(8, int(round(w * scale))), warp["inversion_iterations"],
                                    warp["inversion_tol_px"])
        refined = compose_extended(front.b_ens, inversion.correction, pad)
        timings["warp_ms"] = (perf_counter() - start) * 1000
        info["inversion"] = {"max_error_px" : inversion.max_error_px, "converged" : inversion.converged,
                             "iterations" : inversion.iterations}
        if (v.gate) :
            ok, geometry = geometry_check(front.b_ens, refined, gate_cfg["max_anisotropy_increase"])
            info["geometry"] = geometry
            if (not ok or not inversion.converged) :
                for a in ("h", "v") :
                    info[f"axis_{a}"]["accepted"] = False
                info["refine_status"] = "fallback:geometry" if not ok else "fallback:inversion"
                return front.b_ens, info
        info["refine_status"] = "refined"
        return refined, info

    # ----------------------------------------------------------------- entry point

    def __call__(self, image_rgb : np.ndarray) -> MethodResult :
        start = perf_counter()
        v = self.variant
        try :
            front = run_frontend(self.predictor, image_rgb, v.crop, v.transforms,
                                 self.config["frontend"]["crop_margin"], self.cache)
        except Exception as error :
            return MethodResult("FAILED", None, failure_reason=f"front-end: {type(error).__name__}: {error}")
        metadata : dict[str, Any] = {"variant" : v.name, "model_id" : self.predictor.model_id, **front.info}
        if (front.uncertainty is not None) :
            metadata["mean_uncertainty_px"] = float(front.uncertainty.mean())
            threshold = self.config["gate"].get("review_threshold_px")
            metadata["review_flag"] = bool(threshold is not None and metadata["mean_uncertainty_px"] > threshold)
        final = front.b_ens
        if (v.refine) :
            try :
                final, refine_info = self.refine(image_rgb, front)
                metadata.update(refine_info)
            except Exception as error :
                metadata["refine_status"] = f"fallback:{type(error).__name__}: {error}"
                final = front.b_ens
        else :
            metadata["refine_status"] = "not_requested"
        height, width = image_rgb.shape[:2]
        backward = resample_map(final, height, width)
        if (not np.isfinite(backward).all()) :
            metadata["refine_status"] = "fallback:non_finite_map"
            backward = resample_map(front.b_ens, height, width)
        if (metadata.get("refine_status") == "refined") :
            # The correction is extrapolated past the page frame, so a few border pixels can point just
            # outside the source image. Sample the image border there instead of the zero padding: zero
            # padding turns those pixels black, which the UVDoc line metric counts as line pixels.
            outside = (np.abs(backward) > 1.0).any(axis=-1)
            metadata["clamped_fraction"] = float(outside.mean())
            backward = np.clip(backward, -1.0, 1.0)
        image = render_with_map(image_rgb, backward, v.sampler)
        metadata["sampler"] = v.sampler
        metadata["end_to_end_ms"] = (perf_counter() - start) * 1000
        return MethodResult("OK", image, backward, "normalized_minus1_plus1", metadata=_clean(metadata))


__all__ = ["AxisRefineMethod", "SolutionCache", "Variant", "node_prior_weights"]
