"""Shared logging + run-metadata helpers.

`get_logger(script_name, run_name, output_dir)` returns a logger that
writes to both stdout and `<output_dir>/<run_name>/run.log`.

`emit_header(logger, …)` prints a human-readable run summary AND writes
`_manifest.json` alongside it for machine-readable provenance.
"""
from __future__ import annotations

import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from src import __version__
from src.country_groups import classify_country


# ------------------------------------------------------------------------
# Logger factory
# ------------------------------------------------------------------------

def get_logger(
    script_name: str,
    run_name: str,
    output_dir: Path,
) -> logging.Logger:
    """Return a logger scoped to `<script_name>/<run_name>`.

    Writes to stdout + `<output_dir>/<run_name>/run.log` (dir is created).
    """
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(f"{script_name}.{run_name}")
    logger.setLevel(logging.INFO)
    # Avoid duplicate handlers if get_logger is called twice in one process.
    if logger.handlers:
        return logger

    fmt = logging.Formatter("[%(asctime)s] %(levelname)s  %(message)s", "%Y-%m-%d %H:%M:%S")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(run_dir / "run.log", mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# ------------------------------------------------------------------------
# Git hash helper (best-effort — never raises)
# ------------------------------------------------------------------------

def _git_hash(repo: Path) -> tuple[str, bool]:
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "-C", str(repo), "status", "--porcelain"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip())
        return commit, dirty
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unknown", False


# ------------------------------------------------------------------------
# Run header + manifest
# ------------------------------------------------------------------------

def _group_countries(countries: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {"EU": [], "AU": [], "US": [], "unknown": []}
    for cc in countries:
        groups[classify_country(cc)].append(cc)
    return {k: sorted(v) for k, v in groups.items() if v}


def emit_header(
    logger: logging.Logger,
    script_name: str,
    run_name: str,
    output_dir: Path,
    *,
    countries: list[str],
    crops: list[str],
    year_range: tuple[int, int] | None,
    models: list[str] | None = None,
    extra: dict | None = None,
    repo_root: Path | None = None,
) -> Path:
    """Log the header block AND write _manifest.json.

    Returns the path to the manifest file.
    """
    groups = _group_countries(sorted(set(countries)))
    commit, dirty = _git_hash(repo_root or Path.cwd())
    start = datetime.now(timezone.utc).isoformat(timespec="seconds")

    sep = "=" * 72
    logger.info(sep)
    logger.info(f"  {script_name} v{__version__}")
    logger.info(sep)
    logger.info(f"  run_name          : {run_name}")
    for group_name, cc_list in groups.items():
        label = f"{group_name} ({len(cc_list)})"
        logger.info(f"  country group     : {label:<10}  {', '.join(cc_list)}")
    logger.info(f"  crops             : {', '.join(sorted(crops))}")
    if year_range is not None:
        logger.info(f"  year range        : {year_range[0]}–{year_range[1]}")
    if models:
        logger.info(f"  models            : {', '.join(models)}")
    logger.info(f"  output            : {output_dir / run_name}")
    logger.info(f"  git hash          : {commit}{' (dirty)' if dirty else ''}")
    logger.info(f"  started           : {start}")
    if extra:
        for k, v in extra.items():
            logger.info(f"  {k:<18}: {v}")
    logger.info(sep)

    manifest = {
        "script": script_name,
        "version": __version__,
        "run_name": run_name,
        "country_groups": groups,
        "countries": sorted(set(countries)),
        "crops": sorted(set(crops)),
        "year_range": list(year_range) if year_range else None,
        "models": models,
        "git_hash": commit,
        "git_dirty": dirty,
        "started_at": start,
        "extra": extra or {},
    }
    manifest_path = output_dir / run_name / "_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest_path


def finalize_manifest(manifest_path: Path, **extra_fields) -> None:
    """Merge additional fields into the manifest (e.g. finished_at, counts)."""
    if not manifest_path.exists():
        return
    existing = json.loads(manifest_path.read_text())
    existing.update(extra_fields)
    existing["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest_path.write_text(json.dumps(existing, indent=2) + "\n")
