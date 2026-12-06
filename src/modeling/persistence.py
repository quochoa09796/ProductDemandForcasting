"""Versioned, traceable run artifacts.

Every experiment writes to a new directory `models/runs/<run_id>/` (git-ignored via `runs/`).
`run_id = <UTC timestamp>_<kind>_<6 hex>`; an existing directory is never reused, so previous
runs cannot be overwritten. The quarantined legacy paths (`models/lgbm_demand_model.pkl`,
`reports/model_metrics.json`) are never written.
"""

from __future__ import annotations

import json
import platform
import secrets
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.prepare_data import find_project_root
from src.modeling.data_contract import OBSOLETE_ACTIVE_ARTIFACT_PATHS, compute_file_sha256

RUNS_SUBDIR = Path("models") / "runs"
DATA_FILES = ("sales_clean.parquet", "train.parquet", "valid.parquet", "test.parquet")


def new_run_dir(kind: str, root: Path | None = None) -> tuple[str, Path]:
    root = find_project_root(root)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}_{kind}_{secrets.token_hex(3)}"
    path = root / RUNS_SUBDIR / run_id
    path.mkdir(parents=True, exist_ok=False)
    return run_id, path


def _guard_path(path: Path, root: Path) -> None:
    rel = path.resolve().relative_to(root.resolve()).as_posix()
    if rel in OBSOLETE_ACTIVE_ARTIFACT_PATHS:
        raise PermissionError(f"refusing to write quarantined legacy path {rel}")


def git_info(root: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    status = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD") or None, "dirty": bool(status), "n_changed_paths": len(status.splitlines())}


def code_fingerprint(root: Path) -> dict[str, Any]:
    """SHA-256 of every tracked source/config file, so a run is traceable even from a dirty tree."""
    import hashlib

    files = sorted([*root.glob("src/**/*.py"), *root.glob("configs/*.yaml")])
    per_file = {f.relative_to(root).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    combined = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in per_file.items()).encode()).hexdigest()
    return {"combined_sha256": combined, "files": per_file}


def environment_info() -> dict[str, Any]:
    import lightgbm
    import pyarrow
    import sklearn

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
            "lightgbm": lightgbm.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }


def data_hashes(root: Path | None = None) -> dict[str, str]:
    root = find_project_root(root)
    proc = root / "data" / "processed"
    return {name: compute_file_sha256(proc / name) for name in DATA_FILES}


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


def write_json(path: Path, obj: Any, root: Path | None = None) -> Path:
    root = find_project_root(root)
    _guard_path(path, root)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    return path


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_parquet(path: Path, frame: pd.DataFrame, root: Path | None = None) -> Path:
    root = find_project_root(root)
    _guard_path(path, root)
    frame.to_parquet(path, index=False)
    return path


def markdown_table(frame: pd.DataFrame, digits: int = 4) -> str:
    """Render a DataFrame as a GitHub markdown table (no `tabulate` dependency)."""
    def fmt(v: Any) -> str:
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.{digits}f}"
        return "" if v is None else str(v)

    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)
