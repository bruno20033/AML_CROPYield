"""Backfill the AverageYieldModel column into existing per-fold benchmark CSVs.

Reads results/benchmarks/<run_name>/<ds>_year_<YYYY>.csv, computes the
per-(adm_id) training-yield mean exactly as
`cybench.models.naive_models.AverageYieldModel` would, and appends an
``AverageYieldModel`` column. Existing columns, row order and row count
are preserved. The write is atomic (tmp file + os.replace).

See plan: /home/sant6886/.claude/plans/does-my-comparison-here-recursive-panda.md

Usage
-----
    # Preview only (writes <csv>.preview, leaves originals untouched):
    python scripts/backfill_average_yield.py --run-name full_all_2025 --dry-run

    # Real write (atomic, idempotent):
    python scripts/backfill_average_yield.py --run-name full_all_2025
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import BENCHMARKS_DIR  # noqa: E402
from src.data_loader import load_yield_dataset  # noqa: E402

NEW_COL = "AverageYieldModel"
EXPECTED_EVAL_SCHEME = "expanding"
_FNAME_RE = re.compile(r"^(?P<crop>[^_]+)_(?P<cc>[^_]+)_year_(?P<year>\d{4})\.csv$")

logger = logging.getLogger("backfill_average_yield")


def _setup_logger() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def _git_rev() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _parse_filename(name: str) -> tuple[str, str, int] | None:
    m = _FNAME_RE.match(name)
    if not m:
        return None
    return m.group("crop"), m.group("cc"), int(m.group("year"))


def _read_manifest_eval_scheme(run_dir: Path) -> str | None:
    manifest = run_dir / "_manifest.json"
    if not manifest.exists():
        return None
    try:
        data = json.loads(manifest.read_text())
    except json.JSONDecodeError:
        return None
    return data.get("extra", {}).get("eval_scheme")


def _compute_average_yield_column(
    csv_df: pd.DataFrame, crop: str, cc: str, test_year: int, ds_cache: dict,
) -> pd.Series:
    """Compute AverageYieldModel predictions aligned to csv_df's row order.

    Matches cybench.models.naive_models.AverageYieldModel exactly:
      - fit: per-adm_id training-yield mean (over all years strictly before test_year).
      - predict: lookup per adm_id; fallback to global training mean if unseen.
    """
    key = (crop, cc)
    if key not in ds_cache:
        ds = load_yield_dataset(crop, cc)
        # Dataset stores (adm_id, year) -> yield. Flatten to a small DataFrame once.
        tgt = ds.targets()
        idx = pd.MultiIndex.from_tuples(
            list(ds.indices()), names=["adm_id", "year"]
        )
        yield_df = pd.DataFrame({"yield": tgt}, index=idx).reset_index()
        ds_cache[key] = yield_df

    yield_df = ds_cache[key]
    train_df = yield_df[yield_df["year"] < test_year]
    if train_df.empty:
        raise RuntimeError(
            f"No training rows for {crop}_{cc} year={test_year} "
            f"(dataset min year: {yield_df['year'].min()})"
        )

    per_loc_mean = train_df.groupby("adm_id", observed=True)["yield"].mean()
    global_mean = float(train_df["yield"].mean())

    # Align to the CSV's adm_id column. Missing adm_ids fall back to global mean.
    adm_ids = csv_df["adm_id"].astype(str)
    preds = adm_ids.map(per_loc_mean).astype(float)
    missing = int(preds.isna().sum())
    if missing:
        logger.warning(
            "  %s year=%d: %d rows had adm_id missing from train; falling back to global mean (%.4f).",
            f"{crop}_{cc}", test_year, missing, global_mean,
        )
        preds = preds.fillna(global_mean)
    return preds


def _validate_and_write(
    csv_path: Path, df_in: pd.DataFrame, new_col: pd.Series, dry_run: bool,
) -> None:
    # 1. Same length
    if len(new_col) != len(df_in):
        raise AssertionError(
            f"{csv_path.name}: new column length {len(new_col)} != rows {len(df_in)}"
        )
    # 2. No NaNs (fallback should have filled them)
    if new_col.isna().any():
        raise AssertionError(f"{csv_path.name}: new column contains NaN after fallback")
    # 3. Positive & finite — predictions are per-adm_id means of the `yield`
    #    column, so they inherit its units. This catches NaN/inf from edge
    #    cases; unit swaps are impossible because we reuse the same column.
    if not (new_col > 0).all() or not pd.Series(new_col).replace([float("inf"), float("-inf")], pd.NA).notna().all():
        bad = new_col[~((new_col > 0) & new_col.apply(lambda x: x == x and abs(x) < float("inf")))].head(3).tolist()
        raise AssertionError(
            f"{csv_path.name}: AverageYieldModel preds contain non-positive/non-finite values e.g. {bad}"
        )

    # 4. Byte-level append: preserve the original file's bytes verbatim and
    #    concatenate `,<value>` to each data line. This avoids any
    #    pandas.to_csv float-representation drift on the original columns.
    raw = csv_path.read_text()
    lines = raw.splitlines()
    if len(lines) - 1 != len(new_col):
        raise AssertionError(
            f"{csv_path.name}: raw line count {len(lines) - 1} != new column length {len(new_col)}"
        )
    new_lines = [lines[0] + "," + NEW_COL]
    for i, line in enumerate(lines[1:]):
        # `repr(float)` in Python 3 is the shortest string that round-trips
        # through eval() / float() back to the identical IEEE-754 double.
        new_lines.append(f"{line},{float(new_col.iloc[i])!r}")
    trailing = "\n" if raw.endswith("\n") else ""
    out_text = "\n".join(new_lines) + trailing

    # 5. Atomic write to final path (or .preview for dry-run).
    final = csv_path.with_suffix(csv_path.suffix + ".preview") if dry_run else csv_path
    tmp = final.with_suffix(final.suffix + ".tmp")
    tmp.write_text(out_text)
    os.replace(tmp, final)


def backfill(run_name: str, dry_run: bool) -> dict:
    run_dir = BENCHMARKS_DIR / run_name
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    scheme = _read_manifest_eval_scheme(run_dir)
    if scheme is not None and scheme != EXPECTED_EVAL_SCHEME:
        raise ValueError(
            f"Manifest eval_scheme={scheme!r} != expected {EXPECTED_EVAL_SCHEME!r}. "
            f"Backfill split rule (train years < test_year) assumes expanding window."
        )
    logger.info("Run dir: %s (eval_scheme=%s)", run_dir, scheme or "<unknown, assuming expanding>")

    csv_paths = sorted(run_dir.glob("*_year_*.csv"))
    logger.info("Found %d per-fold CSVs.", len(csv_paths))
    if dry_run:
        logger.info("DRY RUN — previews will be written to *.preview; originals untouched.")

    ds_cache: dict = {}
    stats = {
        "touched": 0, "skipped_existing": 0, "skipped_bad_name": 0,
        "folds_per_dataset": {},
    }
    t0 = time.perf_counter()
    for i, p in enumerate(csv_paths, start=1):
        parsed = _parse_filename(p.name)
        if parsed is None:
            logger.warning("  [%d/%d] SKIP unparseable filename: %s", i, len(csv_paths), p.name)
            stats["skipped_bad_name"] += 1
            continue
        crop, cc, test_year = parsed

        df_in = pd.read_csv(p, dtype={"adm_id": str})
        if NEW_COL in df_in.columns:
            logger.info("  [%d/%d] SKIP %s — %s already present.", i, len(csv_paths), p.name, NEW_COL)
            stats["skipped_existing"] += 1
            continue

        new_col = _compute_average_yield_column(df_in, crop, cc, test_year, ds_cache)
        _validate_and_write(p, df_in, new_col, dry_run=dry_run)
        stats["touched"] += 1
        ds_key = f"{crop}_{cc}"
        stats["folds_per_dataset"][ds_key] = stats["folds_per_dataset"].get(ds_key, 0) + 1

        if i % 50 == 0 or i == len(csv_paths):
            logger.info("  progress: %d/%d (touched=%d, skipped=%d)",
                        i, len(csv_paths), stats["touched"],
                        stats["skipped_existing"] + stats["skipped_bad_name"])

    stats["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    logger.info(
        "Done in %.1fs. touched=%d skipped_existing=%d skipped_bad_name=%d",
        stats["elapsed_seconds"], stats["touched"],
        stats["skipped_existing"], stats["skipped_bad_name"],
    )

    if not dry_run:
        manifest_path = run_dir / "AVERAGE_BACKFILL.json"
        manifest = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "run_name": run_name,
            "script": "scripts/backfill_average_yield.py",
            "git_rev": _git_rev(),
            "new_column": NEW_COL,
            "eval_scheme": scheme,
            "stats": stats,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
        logger.info("Wrote audit manifest: %s", manifest_path)
    return stats


def main() -> None:
    _setup_logger()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", required=True, help="Benchmark run directory name under results/benchmarks/.")
    p.add_argument("--dry-run", action="store_true",
                   help="Write *.preview files next to originals; do not overwrite.")
    args = p.parse_args()
    backfill(args.run_name, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
