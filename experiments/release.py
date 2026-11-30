# experiments/release.py
"""Build the Drive code zip from exactly the commit that is on GitHub, and verify it.

Colab cannot clone the private GitHub repository, so code reaches Colab as a
zip on Google Drive. To guarantee that the zip *is* the pushed code:

* the working tree must be clean and HEAD must equal its upstream branch;
* files come from ``git archive`` of HEAD with ``core.autocrlf=false``, i.e.
  the committed blobs byte-for-byte (what GitHub serves), not the Windows
  checkout;
* the zip carries ``SOURCE_VERSION.json`` with the commit, branch and the
  SHA-256 of every file, which ``verify_release`` re-checks after extraction;
* ``notebooks/`` is left out by default (notebooks are uploaded to Drive on
  their own and their saved outputs make the zip exceed upload limits). The
  manifest lists every excluded path with its SHA-256, so nothing is silent.

Usage (repository root)::

    python -m experiments.release --out <path/document_unwarping_code.zip>
"""

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path


MANIFEST = "SOURCE_VERSION.json"
FORBIDDEN_TOP = ("dataset", "checkpoints", "runs")
DEFAULT_EXCLUDE = ("notebooks/",)


def _git(root : Path, *args : str) -> str :
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def build_release(root : str | Path, out_zip : str | Path, require_pushed : bool = True,
                  exclude_prefixes : tuple[str, ...] = DEFAULT_EXCLUDE) -> dict :
    root, out_zip = Path(root).resolve(), Path(out_zip).resolve()
    if (_git(root, "status", "--porcelain", "--untracked-files=no")) :
        raise RuntimeError("Commit or stash tracked changes first: the zip must equal a commit")
    head = _git(root, "rev-parse", "HEAD")
    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    upstream = None
    if (require_pushed) :
        try :
            upstream = _git(root, "rev-parse", "@{u}")
        except subprocess.CalledProcessError as error :
            raise RuntimeError(f"Branch {branch} has no upstream; push it first") from error
        if (upstream != head) :
            raise RuntimeError(f"HEAD {head[:10]} differs from its upstream {upstream[:10]}; push first")
    archive = subprocess.run(["git", "-C", str(root), "-c", "core.autocrlf=false", "archive", "--format=tar", head],
                             capture_output=True, check=True).stdout
    files, excluded = {}, {}
    if (out_zip.exists()) :
        out_zip.unlink()
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar, \
         zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf :
        for member in sorted(tar.getmembers(), key=lambda m : m.name) :
            if (not member.isfile()) :
                continue
            if (member.name.split("/")[0] in FORBIDDEN_TOP or member.name == MANIFEST) :
                raise RuntimeError(f"Refusing to package {member.name}")
            data = tar.extractfile(member).read()
            if (member.name.startswith(tuple(exclude_prefixes))) :
                excluded[member.name] = hashlib.sha256(data).hexdigest()
                continue
            files[member.name] = hashlib.sha256(data).hexdigest()
            info = zipfile.ZipInfo(member.name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (member.mode & 0o777) << 16
            zf.writestr(info, data)
        manifest = {"commit" : head, "branch" : branch, "upstream" : upstream,
                    "created_utc" : datetime.now(timezone.utc).isoformat(), "files" : files,
                    "excluded_prefixes" : list(exclude_prefixes), "excluded_files" : excluded}
        zf.writestr(zipfile.ZipInfo(MANIFEST, date_time=(1980, 1, 1, 0, 0, 0)),
                    json.dumps(manifest, indent=1, sort_keys=True))
    digest = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    return {"zip" : str(out_zip), "sha256" : digest, "bytes" : out_zip.stat().st_size,
            "commit" : head, "branch" : branch, "files" : len(files), "excluded_files" : len(excluded)}


def verify_release(extracted_root : str | Path) -> dict :
    """Re-hash every file listed in SOURCE_VERSION.json after extraction."""
    root = Path(extracted_root)
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    mismatched, missing = [], []
    for name, expected in manifest["files"].items() :
        path = root / name
        if (not path.is_file()) :
            missing.append(name)
        elif (hashlib.sha256(path.read_bytes()).hexdigest() != expected) :
            mismatched.append(name)
    return {"commit" : manifest["commit"], "branch" : manifest["branch"], "files" : len(manifest["files"]),
            "missing" : missing, "mismatched" : mismatched, "ok" : not missing and not mismatched}


def main() -> int :
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", required=True)
    parser.add_argument("--allow-unpushed", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build_release(args.root, args.out, require_pushed=not args.allow_unpushed), indent=2))
    return 0


if (__name__ == "__main__") :
    sys.exit(main())
