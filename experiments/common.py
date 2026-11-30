# experiments/common.py
"""Resumable experiment runs, append-only CSV tables, and code provenance."""

import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs/experiments/dewarp_diagnostics.yaml"
SOURCE_VERSION_FILE = "SOURCE_VERSION.json"


def load_experiment_config(path : str | Path | None = None) -> dict[str, Any] :
    file = Path(path) if path else DEFAULT_CONFIG
    config = yaml.safe_load(file.read_text(encoding="utf-8"))
    if (not isinstance(config, dict) or "experiment_id" not in config or "models" not in config) :
        raise ValueError(f"Not an experiment config: {file}")
    return config


def canonical_json(data : Any) -> str :
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False, default=_json_default)


def config_digest(config : dict[str, Any]) -> str :
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


def _json_default(value : Any) :
    if (isinstance(value, (np.integer,))) :
        return int(value)
    if (isinstance(value, (np.floating,))) :
        return float(value)
    if (isinstance(value, np.ndarray)) :
        return value.tolist()
    if (isinstance(value, Path)) :
        return str(value)
    raise TypeError(f"Not JSON serializable: {type(value)}")


def write_json(path : Path, data : Any) -> None :
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, default=_json_default),
                    encoding="utf-8")


def sha256_file(path : Path) -> str :
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle :
        for chunk in iter(lambda : handle.read(8 * 1024 * 1024), b"") :
            digest.update(chunk)
    return digest.hexdigest()


def source_version(root : str | Path = REPO_ROOT) -> dict[str, Any] :
    """Identify the code: the release manifest on Drive, else the local Git checkout."""
    root = Path(root)
    manifest = root / SOURCE_VERSION_FILE
    if (manifest.is_file()) :
        data = json.loads(manifest.read_text(encoding="utf-8"))
        return {"kind" : "release_zip", "commit" : data.get("commit"), "branch" : data.get("branch"),
                "created_utc" : data.get("created_utc"), "files" : len(data.get("files", {}))}
    try :
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
                                         stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True,
                                             stderr=subprocess.DEVNULL).strip())
        return {"kind" : "git_checkout", "commit" : commit, "dirty" : dirty}
    except (OSError, subprocess.CalledProcessError) :
        return {"kind" : "unknown", "commit" : None}


def environment_info() -> dict[str, Any] :
    import cv2
    import torch
    info = {"python" : sys.version.split()[0], "platform" : platform.platform(), "numpy" : np.__version__,
            "opencv" : cv2.__version__, "torch" : torch.__version__,
            "cuda_available" : torch.cuda.is_available()}
    if (torch.cuda.is_available()) :
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def clean_value(value : Any) -> Any :
    """CSV cell: finite numbers as-is, None/NaN as empty."""
    if (value is None) :
        return ""
    if (isinstance(value, (float, np.floating))) :
        return "" if not math.isfinite(float(value)) else float(value)
    if (isinstance(value, np.integer)) :
        return int(value)
    if (isinstance(value, (dict, list, tuple))) :
        return json.dumps(value, default=_json_default)
    return value


class ExperimentRun :
    """One run directory. Re-opening it is allowed only with the identical config."""

    def __init__(self, run_dir : str | Path, config : dict[str, Any], root : str | Path = REPO_ROOT,
                 extra : dict[str, Any] | None = None) :
        self.dir = Path(run_dir).expanduser().resolve()
        self.config = config
        self.digest = config_digest(config)
        stored = self.dir / "config.json"
        if (stored.is_file()) :
            previous = json.loads(stored.read_text(encoding="utf-8"))
            if (previous.get("config_sha256") != self.digest) :
                raise RuntimeError(f"{self.dir} was created with a different experiment config; "
                                   "use a new run label instead of mixing results")
            self.resumed = True
        else :
            self.dir.mkdir(parents=True, exist_ok=True)
            write_json(stored, {"config" : config, "config_sha256" : self.digest,
                                "created_utc" : datetime.now(timezone.utc).isoformat()})
            write_json(self.dir / "provenance.json", {"code" : source_version(root),
                                                      "environment" : environment_info(), **(extra or {})})
            self.resumed = False

    def path(self, *parts : str) -> Path :
        target = self.dir.joinpath(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def table_path(self, name : str) -> Path :
        return self.path("tables", f"{name}.csv")

    def append_rows(self, name : str, rows : Iterable[dict[str, Any]], fields : list[str] | tuple[str, ...]) -> int :
        rows = list(rows)
        if (not rows) :
            return 0
        path = self.table_path(name)
        new = not path.is_file()
        if (not new) :
            with path.open(encoding="utf-8", newline="") as handle :
                header = next(csv.reader(handle), [])
            if (list(header) != list(fields)) :
                raise ValueError(f"Table {name} has columns {header}, expected {list(fields)}")
        with path.open("a", encoding="utf-8", newline="") as handle :
            writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="raise")
            if (new) :
                writer.writeheader()
            for row in rows :
                writer.writerow({key : clean_value(row.get(key)) for key in fields})
        return len(rows)

    def read_rows(self, name : str) -> list[dict[str, str]] :
        path = self.table_path(name)
        if (not path.is_file()) :
            return []
        with path.open(encoding="utf-8", newline="") as handle :
            return list(csv.DictReader(handle))

    def done_keys(self, name : str, key_fields : tuple[str, ...]) -> set[tuple[str, ...]] :
        return {tuple(row[k] for k in key_fields) for row in self.read_rows(name)}

    def write_table(self, name : str, rows : list[dict[str, Any]], fields : list[str] | tuple[str, ...]) -> Path :
        """Replace a derived (analysis) table; raw measurement tables use append_rows."""
        path = self.table_path(name)
        with path.open("w", encoding="utf-8", newline="") as handle :
            writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
            writer.writeheader()
            for row in rows :
                writer.writerow({key : clean_value(row.get(key)) for key in fields})
        return path


def as_float(value : str | float | None) -> float | None :
    if (value is None or value == "") :
        return None
    number = float(value)
    return number if math.isfinite(number) else None
