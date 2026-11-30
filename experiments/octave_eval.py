# experiments/octave_eval.py
"""E0: run the UVDoc authors' MATLAB visual metrics (MS-SSIM, LD, AD) under GNU Octave.

The pinned UVDoc checkout ships ``eval/eval_code`` (evalScriptUVDoc.m,
evalUnwarp.m, evalAlignedUnwarp.m, alignLD.m, siftFlow.m) and the C++ sources
of SIFT flow. The eval folder is *copied* into the run directory, SIFT flow is
compiled there with ``mkoctfile --mex``, and evalScriptUVDoc.m is run
unchanged. Octave is not MATLAB: results get their own protocol ID and are
only called "consistent with MATLAB" if they agree with published aggregates
within the configured tolerance. If an Octave function is missing, the run is
repeated with *documented* shims only when allowed, and the protocol ID is
suffixed ``_shimmed``.
"""

import re
import shutil
import subprocess
from pathlib import Path


MEX_TARGETS = {
    "mexDenseSIFT" : ["mexDenseSIFT.cpp", "Matrix.cpp", "Vector.cpp"],
    "mexDiscreteFlow" : ["mexDiscreteFlow.cpp", "BPFlow.cpp", "Stochastic.cpp"],
}

# Shims are used only after a reported "undefined" error and change the protocol ID.
SHIMS = {
    "lsqr" : """function [x, flag, relres, iter] = lsqr(A, b, varargin)
% SHIM (experiments.octave_eval): least-squares solve via QR instead of MATLAB's
% iterative LSQR. Same minimizer for the full-rank systems built by alignLD.m.
x = A \\ b;
flag = 0;
relres = norm(A * x - b) / max(norm(b), eps);
iter = 0;
end
""",
}


def octave_status() -> dict :
    octave = shutil.which("octave-cli") or shutil.which("octave")
    mkoct = shutil.which("mkoctfile")
    info = {"octave" : octave, "mkoctfile" : mkoct}
    if (octave) :
        out = subprocess.run([octave, "--no-gui", "--eval", "disp(version()); pkg load image; disp('IMAGE_OK')"],
                             capture_output=True, text=True, timeout=300)
        info["version"] = out.stdout.splitlines()[0].strip() if out.stdout else None
        info["image_package"] = "IMAGE_OK" in out.stdout
        info["stderr"] = out.stderr[-500:]
    info["ready"] = bool(octave and mkoct and info.get("image_package"))
    return info


def prepare_eval_dir(uvdoc_source : Path, work_dir : Path) -> Path :
    source = Path(uvdoc_source) / "eval/eval_code"
    if (not (source / "evalScriptUVDoc.m").is_file()) :
        raise FileNotFoundError(f"UVDoc eval code missing: {source}")
    target = Path(work_dir) / "eval_code"
    if (target.exists()) :
        return target
    shutil.copytree(source, target)
    return target


def compile_siftflow(eval_dir : Path) -> dict :
    report = {}
    for target, sources in MEX_TARGETS.items() :
        folder = Path(eval_dir) / "SIFTflow" / target
        built = list(folder.glob(f"{target}.mex"))
        if (built) :
            report[target] = "already built"
            continue
        run = subprocess.run(["mkoctfile", "--mex", "-O2", *sources, "-o", target], cwd=folder,
                             capture_output=True, text=True, timeout=1800)
        if (run.returncode != 0) :
            raise RuntimeError(f"mkoctfile failed for {target}:\n{run.stdout[-2000:]}\n{run.stderr[-3000:]}")
        report[target] = "built"
    return report


def _driver(gt_dir : Path, pred_dir : Path) -> str :
    return (f"pkg load image; addpath(genpath('./SIFTflow')); "
            f"[ms, ad] = evalScriptUVDoc('{gt_dir.as_posix()}', '{pred_dir.as_posix()}', false); "
            f"printf('OCTAVE_RESULT %.10f %.10f\\n', ms, ad);")


def run_uvdoc_visual(eval_dir : Path, gt_dir : Path, pred_dir : Path, allow_shims : str | bool = "auto",
                     timeout : int = 6 * 3600) -> dict :
    """Run evalScriptUVDoc.m; returns mean MS-SSIM / AD plus per-sample rows from individual_res.txt."""
    eval_dir, gt_dir, pred_dir = Path(eval_dir), Path(gt_dir), Path(pred_dir)
    result_file = pred_dir / "individual_res.txt"
    if (result_file.exists()) :
        raise FileExistsError(f"Refusing to overwrite {result_file}")
    shims_used = []
    for attempt in range(2) :
        run = subprocess.run(["octave-cli", "--no-gui", "--eval", _driver(gt_dir, pred_dir)], cwd=eval_dir,
                             capture_output=True, text=True, timeout=timeout)
        match = re.search(r"OCTAVE_RESULT\s+(\S+)\s+(\S+)", run.stdout)
        if (run.returncode == 0 and match) :
            break
        missing = re.findall(r"'(\w+)' undefined", run.stderr)
        fixable = [name for name in missing if name in SHIMS and name not in shims_used]
        if (attempt == 0 and fixable and allow_shims in ("auto", True)) :
            for name in fixable :
                (eval_dir / f"{name}.m").write_text(SHIMS[name], encoding="utf-8")
                shims_used.append(name)
            if (result_file.exists()) :
                result_file.unlink()
            continue
        return {"status" : "FAILED", "reason" : (run.stderr or run.stdout)[-3000:], "shims" : shims_used}
    rows = []
    if (result_file.is_file()) :
        for line in result_file.read_text().splitlines() :
            values = [float(v) for v in line.split()]
            if (len(values) == 4) :
                rows.append({"k" : values[0], "ad" : values[1], "ms_ssim" : values[2], "ld" : values[3]})
    per_sample = rows[:-1] if rows else []   # the script appends the mean row last
    return {"status" : "OK", "ms_ssim" : float(match.group(1)), "ad" : float(match.group(2)),
            "ld" : rows[-1]["ld"] if rows else None, "per_sample" : per_sample, "shims" : shims_used,
            "stdout_tail" : run.stdout[-1000:]}
