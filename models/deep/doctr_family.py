# models/deep/doctr_family.py
"""Reference-faithful inference for the pinned DocTr (GeoTr) and DocGeoNet sources.

Both official fh2019ustc repositories share one geometric pipeline:

1. decode with PIL, ``np.array(img)[:, :, :3] / 255.`` (float64, RGB);
2. resize to a fixed square network input (288 for GeoTr, 256 for DocGeoNet);
3. U2NETP document mask ``(msk > 0.5)`` multiplied into the input;
4. backward map in network-input pixels -> ``(2 * (bm / scale) - 1) * 0.99``;
5. per-channel ``cv2.resize`` to the source size and a 3x3 ``cv2.blur``;
6. CPU ``F.grid_sample(..., align_corners=True)`` on the full-resolution image,
   then ``(out * 255).astype(np.uint8)`` (truncation, like upstream).

The architecture code is imported from an unmodified Git checkout at a pinned
commit; no upstream code or weights are distributed with this project. The
upstream modules call ``.cuda()`` inside ``forward``, so the network requires a
CUDA device. Only the small network input lives on the GPU; the full-resolution
warp runs on CPU exactly as upstream does, which keeps VRAM use small (T4-safe).
IllTr illumination correction is out of scope.
"""

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from types import ModuleType
from typing import Any
import gc
import importlib
import re
import subprocess
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from geometry.grids import grid_statistics, sampling_valid_mask
from models.deep.uvdoc import hash_file
from models.interfaces import MethodResult


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs/models"
MODEL_IDS = ("doctr_geotr_official", "docgeonet_official")
DEFAULT_SOURCE_ROOT = Path("/content/baseline_sources")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
ROLES = ("segmentation", "rectification")

# Values transcribed from the pinned upstream inference.py files. The YAML
# configs must agree exactly, so an edited config cannot silently change them.
COMMON_INFERENCE = {"decode" : "pil_rgb", "mask_threshold" : 0.5, "bm_margin" : 0.99,
                    "bm_blur_kernel" : 3, "dtype" : "float32", "batch_size" : 1,
                    "interpolation" : "bilinear", "padding_mode" : "zeros",
                    "align_corners" : True, "warp_device" : "cpu"}
PINNED = {
    "doctr_geotr_official" : {
        "commit" : "044648919b6b28f2cb1b288db6d8fd97749db537",
        "segmentation" : ("seg.pth", 6),
        "rectification" : ("geotr.pth", 7),
        "architecture" : {"segmentation" : "U2NETP", "rectification" : "GeoTr",
                          "rectification_kwargs" : {"num_attn_layers" : 6}, "output_index" : None},
        "inference" : {"input_width" : 288, "input_height" : 288, "bm_scale" : 286.8},
        "modules" : {"segmentation" : "seg", "rectification" : "GeoTr"},
    },
    "docgeonet_official" : {
        "commit" : "ead1d371b3c6eefdc054b4d6e633e561c83ef80e",
        "segmentation" : ("preprocess.pth", 6),
        "rectification" : ("DocGeoNet.pth", 7),
        "architecture" : {"segmentation" : "U2NETP", "rectification" : "DocGeoNet",
                          "rectification_kwargs" : {}, "output_index" : 2},
        "inference" : {"input_width" : 256, "input_height" : 256, "bm_scale" : 255.0},
        "modules" : {"segmentation" : "seg", "rectification" : "model"},
    },
}


@dataclass
class LoadedBaseline :
    model_id : str
    model : torch.nn.Module
    device : torch.device
    config : dict[str, Any]
    source_dir : Path
    source_commit : str
    source_file_sha256 : dict[str, str]
    checkpoint_paths : dict[str, Path]
    checkpoint_sha256 : dict[str, str]
    checkpoint_pinned : bool
    parameter_counts : dict[str, int] = field(default_factory=dict)
    weight_loading : dict[str, dict[str, int]] = field(default_factory=dict)


@dataclass
class BaselinePrediction :
    result : MethodResult
    model_bm : np.ndarray            # (2, H_in, W_in) normalized backward map at network resolution
    mask_foreground_fraction : float
    timings_ms : dict[str, float]
    peak_vram_mb : float | None
    input_size : tuple[int, int]     # source (W, H)
    output_size : tuple[int, int]


def config_path(model_id : str) -> Path :
    if (model_id not in MODEL_IDS) :
        raise ValueError(f"Unknown baseline model {model_id!r}; expected one of {MODEL_IDS}")
    return CONFIG_DIR / f"{model_id}.yaml"


def _same_value(actual : Any, expected : Any) -> bool :
    if (isinstance(expected, dict)) :
        return (isinstance(actual, dict) and set(actual) == set(expected) and
                all(_same_value(actual[k], v) for k, v in expected.items()))
    return type(actual) is type(expected) and actual == expected


def load_baseline_config(model : str | Path) -> dict[str, Any] :
    """Load a model config by ID or path and enforce the pinned upstream settings."""
    text = str(model)
    file = Path(model) if text.endswith((".yaml", ".yml")) else config_path(text)
    config = yaml.safe_load(file.read_text(encoding="utf-8"))
    if (not isinstance(config, dict) or config.get("model_id") not in PINNED) :
        raise ValueError(f"Unsupported baseline config: {file}")
    pin = PINNED[config["model_id"]]
    required = {"source", "checkpoints", "architecture", "inference"}
    if (not required.issubset(config)) :
        raise ValueError(f"Baseline config missing sections: {sorted(required - set(config))}")
    if (config["source"].get("commit") != pin["commit"]) :
        raise ValueError(f"{config['model_id']} source commit does not match the pinned release")
    for role in ROLES :
        entry = config["checkpoints"].get(role) or {}
        filename, prefix = pin[role]
        if (entry.get("filename") != filename or not _same_value(entry.get("state_dict_prefix_length"), prefix)) :
            raise ValueError(f"{config['model_id']} {role} checkpoint must be {filename} with prefix length {prefix}")
        digest = entry.get("sha256")
        if (digest is not None and not SHA256_PATTERN.fullmatch(str(digest))) :
            raise ValueError(f"{role} sha256 must be null or 64 lowercase hex characters")
    if (not _same_value(config["architecture"], pin["architecture"])) :
        raise ValueError(f"{config['model_id']} architecture must match the pinned upstream network")
    expected = {**COMMON_INFERENCE, **pin["inference"]}
    if (not _same_value(config["inference"], expected)) :
        raise ValueError(f"{config['model_id']} inference settings must match upstream inference.py: {expected}")
    return config


def checkpoints_pinned(config : dict[str, Any]) -> bool :
    return all(config["checkpoints"][role].get("sha256") for role in ROLES)


def verify_baseline_source(source_dir : str | Path, config : dict[str, Any]) -> dict[str, str] :
    """Require the exact pinned commit and unmodified upstream inference files."""
    source = Path(source_dir).expanduser().resolve()
    names = list(config["source"]["inference_files"])
    for name in names :
        if (not (source / name).is_file()) :
            raise FileNotFoundError(f"Official {config['model_id']} source is missing {name}: {source}")
    try :
        head = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.PIPE).strip()
        edited = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain", "--", *names],
                                         text=True, stderr=subprocess.PIPE).strip()
    except (OSError, subprocess.CalledProcessError) as error :
        raise RuntimeError(f"Official {config['model_id']} source must be an accessible Git checkout") from error
    expected = config["source"]["commit"]
    if (head != expected) :
        raise RuntimeError(f"{config['model_id']} commit mismatch: expected {expected}, found {head}")
    if (edited) :
        raise RuntimeError(f"{config['model_id']} inference files have local changes: {edited}")
    return {name : hash_file(source / name) for name in names}


def import_upstream_modules(source_dir : str | Path, local_modules : list[str] | tuple[str, ...],
                            wanted : list[str] | tuple[str, ...]) -> dict[str, ModuleType] :
    """Import upstream top-level modules from one checkout without leaking them.

    DocTr and DocGeoNet both ship bare modules named ``seg``, ``extractor``
    and ``position_encoding``. Those names are removed from ``sys.modules``
    before and after the import, so the two checkouts never mix and nothing
    shadows this project's own packages.
    """
    source = Path(source_dir).expanduser().resolve()
    names = set(local_modules) | set(wanted)
    saved = {name : sys.modules.pop(name) for name in names if name in sys.modules}
    sys.path.insert(0, str(source))
    importlib.invalidate_caches()
    try :
        modules = {}
        for name in wanted :
            module = importlib.import_module(name)
            origin = Path(getattr(module, "__file__", "") or "").resolve().parent
            if (origin != source) :
                raise ImportError(f"Module {name!r} resolved to {origin}, not the pinned checkout {source}")
            modules[name] = module
        return modules
    finally :
        if (str(source) in sys.path) :
            sys.path.remove(str(source))
        for name in names :
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def load_prefixed_state(module : torch.nn.Module, checkpoint : Path, prefix_length : int,
                        allow_unsafe_pickle : bool = False) -> dict[str, int] :
    """Mirror upstream reload_*: strip a fixed key prefix, keep keys the model has.

    Upstream silently ignores keys it cannot match; here every model parameter
    and buffer must be supplied, otherwise a wrong checkpoint would load
    partially and produce plausible-looking but meaningless output.
    """
    try :
        state = torch.load(checkpoint, map_location="cpu", weights_only=not allow_unsafe_pickle)
    except Exception as error :
        raise RuntimeError(f"Could not load {checkpoint} as a weights-only state dict "
                           "(inspect the file before retrying with allow_unsafe_pickle=True)") from error
    if (not isinstance(state, dict) or not state) :
        raise ValueError(f"Checkpoint is not a nonempty state dictionary: {checkpoint}")
    model_state = module.state_dict()
    selected = {key[prefix_length:] : value for key, value in state.items()
                if isinstance(key, str) and key[prefix_length:] in model_state}
    missing = sorted(set(model_state) - set(selected))
    # BatchNorm step counters do not affect eval-mode outputs; anything else must load.
    required_missing = [key for key in missing if not key.endswith("num_batches_tracked")]
    if (required_missing) :
        raise ValueError(f"{checkpoint.name}: {len(required_missing)} model keys absent after stripping "
                         f"{prefix_length} prefix characters, e.g. {required_missing[:5]}")
    module.load_state_dict(selected, strict=not missing)
    return {"checkpoint_keys" : len(state), "loaded_keys" : len(selected),
            "ignored_checkpoint_keys" : len(state) - len(selected),
            "missing_batchnorm_counters" : len(missing)}


class SegmentedBackwardMapNet(torch.nn.Module) :
    """Same forward as upstream ``GeoTr_Seg`` (DocTr) and ``Net`` (DocGeoNet)."""

    def __init__(self, segmentation : torch.nn.Module, rectification : torch.nn.Module,
                 output_index : int | None, bm_scale : float, bm_margin : float, mask_threshold : float) :
        super().__init__()
        self.msk = segmentation
        self.rectifier = rectification
        self.output_index = output_index
        self.bm_scale = bm_scale
        self.bm_margin = bm_margin
        self.mask_threshold = mask_threshold

    def forward(self, x : torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] :
        outputs = self.msk(x)
        if (not isinstance(outputs, (tuple, list)) or len(outputs) != 7) :
            raise ValueError("U2NETP must return its 7 sigmoid outputs, like upstream")
        msk = (outputs[0] > self.mask_threshold).float()
        x = msk * x
        bm = self.rectifier(x)
        if (self.output_index is not None) :
            bm = bm[self.output_index]
        bm = (2 * (bm / self.bm_scale) - 1) * self.bm_margin
        return bm, msk


def resolve_baseline_paths(config : dict[str, Any], source_dir : str | Path | None = None,
                           checkpoint_dir : str | Path | None = None) -> tuple[Path, dict[str, Path]] :
    source = Path(source_dir or DEFAULT_SOURCE_ROOT / config["model_id"]).expanduser().resolve()
    folder = Path(checkpoint_dir).expanduser().resolve() if checkpoint_dir else source / "model_pretrained"
    return source, {role : folder / config["checkpoints"][role]["filename"] for role in ROLES}


def verify_checkpoints(config : dict[str, Any], paths : dict[str, Path],
                       require_pinned : bool = False) -> dict[str, str] :
    """Hash both checkpoints; enforce pinned digests when the config has them."""
    digests = {}
    for role in ROLES :
        path = paths[role]
        if (not path.is_file()) :
            raise FileNotFoundError(f"{config['model_id']} {role} checkpoint missing: {path}")
        if (path.stat().st_size < 1024 * 1024) :
            raise ValueError(f"Checkpoint is too small (incomplete download or HTML page?): {path}")
        expected_bytes = config["checkpoints"][role].get("bytes")
        if (expected_bytes is not None and path.stat().st_size != expected_bytes) :
            raise ValueError(f"{path.name} has {path.stat().st_size} bytes; the authors' file has {expected_bytes} "
                             "(incomplete download?)")
        digests[role] = hash_file(path)
        pinned = config["checkpoints"][role].get("sha256")
        if (pinned and digests[role] != pinned) :
            raise RuntimeError(f"{path.name} SHA-256 mismatch: expected {pinned}, got {digests[role]}")
        if (not pinned and require_pinned) :
            raise RuntimeError(f"{config['model_id']} {role} checkpoint SHA-256 is not pinned in its config")
    return digests


def load_baseline_model(model : str | dict[str, Any], device : str = "cuda",
                        source_dir : str | Path | None = None, checkpoint_dir : str | Path | None = None,
                        require_pinned_checkpoints : bool = False,
                        allow_unsafe_pickle : bool = False) -> LoadedBaseline :
    """Verify source and weights, then build the upstream network in float32 eval mode."""
    cfg = model if isinstance(model, dict) else load_baseline_config(model)
    pinned_cfg = load_baseline_config(cfg.get("model_id", ""))
    if (cfg != pinned_cfg) :
        raise ValueError("Baseline configuration must match the pinned YAML file")
    model_id = cfg["model_id"]
    device_obj = torch.device(device)
    if (device_obj.type != "cuda" or not torch.cuda.is_available()) :
        raise RuntimeError(f"{model_id} upstream code calls .cuda() internally; use a CUDA GPU runtime")
    if (device_obj.index is not None and device_obj.index != torch.cuda.current_device()) :
        raise RuntimeError("Upstream .cuda() uses the current CUDA device; select it with torch.cuda.set_device")
    source, checkpoints = resolve_baseline_paths(cfg, source_dir, checkpoint_dir)
    source_hashes = verify_baseline_source(source, cfg)
    digests = verify_checkpoints(cfg, checkpoints, require_pinned=require_pinned_checkpoints)

    pin = PINNED[model_id]
    modules = import_upstream_modules(source, cfg["source"]["local_modules"],
                                      sorted(set(pin["modules"].values())))
    arch = cfg["architecture"]
    segmentation = getattr(modules[pin["modules"]["segmentation"]], arch["segmentation"])(3, 1)
    rectification = getattr(modules[pin["modules"]["rectification"]], arch["rectification"])(**arch["rectification_kwargs"])
    loading = {}
    for role, network in (("segmentation", segmentation), ("rectification", rectification)) :
        loading[role] = load_prefixed_state(network, checkpoints[role],
                                            cfg["checkpoints"][role]["state_dict_prefix_length"],
                                            allow_unsafe_pickle=allow_unsafe_pickle)
    inference = cfg["inference"]
    net = SegmentedBackwardMapNet(segmentation, rectification, arch["output_index"],
                                  inference["bm_scale"], inference["bm_margin"], inference["mask_threshold"])
    net = net.to(device_obj).float().eval()
    counts = {"segmentation" : sum(p.numel() for p in segmentation.parameters()),
              "rectification" : sum(p.numel() for p in rectification.parameters())}
    return LoadedBaseline(model_id, net, device_obj, cfg, source, cfg["source"]["commit"], source_hashes,
                          checkpoints, digests, checkpoints_pinned(cfg), counts, loading)


def release_baseline(loaded : LoadedBaseline | None) -> None :
    """Move a model off the GPU and return cached blocks before loading the next one."""
    if (loaded is not None and loaded.model is not None) :
        loaded.model.to("cpu")
    gc.collect()
    if (torch.cuda.is_available()) :
        torch.cuda.empty_cache()


def preprocess_upstream_rgb(image_rgb : np.ndarray, input_width : int,
                            input_height : int) -> tuple[torch.Tensor, np.ndarray] :
    """Return the CPU network tensor and float64 source image exactly as upstream."""
    rgb = np.asarray(image_rgb)
    if (rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8 or min(rgb.shape[:2]) < 2) :
        raise ValueError("Expected an H x W x 3 uint8 RGB image")
    im_ori = rgb / 255.
    im = cv2.resize(im_ori, (input_width, input_height))
    im = im.transpose(2, 0, 1)
    tensor = torch.from_numpy(im).float().unsqueeze(0)
    return tensor, im_ori


def warp_upstream(source_float : np.ndarray, bm : torch.Tensor,
                  blur_kernel : int = 3) -> tuple[np.ndarray, np.ndarray] :
    """Resize/blur the normalized map and sample the source on CPU, like upstream."""
    h, w = source_float.shape[:2]
    bm0 = cv2.resize(bm[0, 0].numpy(), (w, h))
    bm1 = cv2.resize(bm[0, 1].numpy(), (w, h))
    bm0 = cv2.blur(bm0, (blur_kernel, blur_kernel))
    bm1 = cv2.blur(bm1, (blur_kernel, blur_kernel))
    lbl = torch.from_numpy(np.stack([bm0, bm1], axis=2)).unsqueeze(0)
    out = F.grid_sample(torch.from_numpy(source_float).permute(2, 0, 1).unsqueeze(0).float(), lbl,
                        mode="bilinear", padding_mode="zeros", align_corners=True)
    image = ((out[0] * 255).permute(1, 2, 0).numpy()).astype(np.uint8)
    return image, lbl[0].numpy()


def _timestamp(device : torch.device) -> float :
    if (device.type == "cuda") :
        torch.cuda.synchronize(device)
    return perf_counter()


def predict_baseline_from_rgb(loaded : LoadedBaseline, image_rgb : np.ndarray,
                              return_dense_map : bool = False) -> BaselinePrediction :
    device = loaded.device
    inference = loaded.config["inference"]
    w_in, h_in = inference["input_width"], inference["input_height"]
    start = perf_counter()
    tensor, source_float = preprocess_upstream_rgb(image_rgb, w_in, h_in)
    preprocess_ms = (perf_counter() - start) * 1000
    h, w = source_float.shape[:2]

    if (device.type == "cuda") :
        torch.cuda.reset_peak_memory_stats(device)
    t0 = _timestamp(device)
    with torch.inference_mode() :
        bm, msk = loaded.model(tensor.to(device))
        bm, msk = bm.cpu(), msk.cpu()
    forward_ms = (_timestamp(device) - t0) * 1000
    peak = torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == "cuda" else None
    if (tuple(bm.shape) != (1, 2, h_in, w_in)) :
        raise ValueError(f"{loaded.model_id} unexpected backward-map shape {tuple(bm.shape)}")
    if (bm.dtype != torch.float32 or not bool(torch.isfinite(bm).all())) :
        raise ValueError(f"{loaded.model_id} produced a non-finite or non-float32 backward map")

    t1 = perf_counter()
    image, dense = warp_upstream(source_float, bm, inference["bm_blur_kernel"])
    warp_ms = (perf_counter() - t1) * 1000
    model_bm = bm[0].numpy().copy()
    mask_fraction = float(msk.mean())
    timings = {"preprocess_ms" : preprocess_ms, "forward_ms" : forward_ms, "warp_ms" : warp_ms}
    dense_map = dense.copy() if return_dense_map else None
    valid = sampling_valid_mask(dense_map, "normalized_minus1_plus1", w, h) if return_dense_map else None
    metadata = {"method_id" : loaded.model_id, "source_size" : [w, h], "network_input_size" : [w_in, h_in],
                "coordinate_space" : "normalized_minus1_plus1",
                "grid_diagnostics" : grid_statistics(model_bm),
                "mask_foreground_fraction" : mask_fraction, "timings_ms" : timings,
                "peak_vram_mb" : peak}
    result = MethodResult(status="OK", image=image, backward_map=dense_map,
                          map_space="normalized_minus1_plus1" if dense_map is not None else None,
                          valid_mask=valid, metadata=metadata)
    return BaselinePrediction(result, model_bm, mask_fraction, timings, peak, (w, h), (image.shape[1], image.shape[0]))
