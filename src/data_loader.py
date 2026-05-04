"""Single entry point for loading yield data from the consolidated scratch tree.

  load_yield_dataset(crop, country, year_range=None) -> cybench.datasets.dataset.Dataset

Reads exactly one CSV per (crop, country) from
`<DATA_ROOT>/yield/<crop>/<country>/yield_<crop>_<country>.csv`, normalizes
it to `(adm_id, year) -> yield`, validates that the minimum continuous
training window is present, and returns a `Dataset(data_target=…,
data_inputs={})` ready for `.split_on_years(...)`.

Bypasses `cybench.datasets.configured.Dataset.load()` (which expects a
predictor-heavy CSV tree). All four yield-only models we use ignore
predictors, so `data_inputs={}` is the correct minimal input.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd

# Make `cybench.*` importable no matter the CWD.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cybench.config import KEY_LOC, KEY_YEAR, KEY_TARGET  # noqa: E402
from cybench.datasets.dataset import Dataset  # noqa: E402

from src.config import (  # noqa: E402
    YIELD_DIR, DATA_MANIFEST, DEFAULT_N_LAGS, DEFAULT_TIMESFM_CONTEXT_YEARS,
)

__all__ = ["load_yield_dataset", "list_available_datasets", "load_manifest"]


# ------------------------------------------------------------------------
# Loading
# ------------------------------------------------------------------------

def _yield_csv_path(crop: str, country: str) -> Path:
    return YIELD_DIR / crop / country / f"yield_{crop}_{country}.csv"


def _read_yield_csv(path: Path) -> pd.DataFrame:
    """Return a DataFrame with the canonical ``(adm_id, year) -> yield`` schema."""
    df = pd.read_csv(path)
    expected = {"adm_id", "harvest_year", "yield"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    df = df.rename(columns={"harvest_year": KEY_YEAR, "yield": KEY_TARGET})
    df[KEY_LOC] = df["adm_id"].astype(str)
    df[KEY_YEAR] = pd.to_numeric(df[KEY_YEAR], errors="coerce").astype("Int64")
    df[KEY_TARGET] = pd.to_numeric(df[KEY_TARGET], errors="coerce").astype(float)
    df = df.dropna(subset=[KEY_YEAR, KEY_TARGET])
    df = df[df[KEY_TARGET] > 0]
    df[KEY_YEAR] = df[KEY_YEAR].astype(int)
    df = df[[KEY_LOC, KEY_YEAR, KEY_TARGET]].copy()
    return df.set_index([KEY_LOC, KEY_YEAR]).sort_index()


def _validate_min_years(
    df_indexed: pd.DataFrame, crop: str, country: str, min_years: int
) -> None:
    """Ensure that at least one admin region has ≥ min_years contiguous years."""
    if df_indexed.empty:
        raise ValueError(f"{crop}_{country}: yield data is empty after cleaning")
    years_per_loc = df_indexed.reset_index().groupby(KEY_LOC)[KEY_YEAR].nunique()
    max_years = int(years_per_loc.max())
    if max_years < min_years:
        raise ValueError(
            f"{crop}_{country}: no admin region has ≥ {min_years} years of yield history "
            f"(best region has {max_years}). Cannot train models requiring that context."
        )


def load_yield_dataset(
    crop: str,
    country: str,
    year_range: tuple[int, int] | None = None,
    *,
    min_years: int | None = None,
) -> Dataset:
    """Build a minimal `Dataset(crop, data_target=…, data_inputs={})`.

    Parameters
    ----------
    crop, country : e.g. "maize", "NL".
    year_range : (inclusive_min, inclusive_max). None = all years in the file.
    min_years : minimum history per region. Defaults to max(DEFAULT_N_LAGS + 1,
                DEFAULT_TIMESFM_CONTEXT_YEARS + 1) so both downstream models
                have enough training history.
    """
    path = _yield_csv_path(crop, country)
    if not path.exists():
        raise FileNotFoundError(
            f"No yield CSV for {crop}_{country} under {YIELD_DIR}. "
            f"Did you run scripts/fetch_data.py?"
        )
    df = _read_yield_csv(path)

    if year_range is not None:
        lo, hi = year_range
        years = df.index.get_level_values(KEY_YEAR)
        df = df[(years >= lo) & (years <= hi)]

    if min_years is None:
        min_years = max(DEFAULT_N_LAGS + 1, DEFAULT_TIMESFM_CONTEXT_YEARS + 1)
    _validate_min_years(df, crop, country, min_years)

    return Dataset(crop=crop, data_target=df, data_inputs={})


# ------------------------------------------------------------------------
# Discovery
# ------------------------------------------------------------------------

def list_available_datasets(
    crops: Iterable[str] | None = None,
    countries: Iterable[str] | None = None,
) -> list[tuple[str, str]]:
    """Return the (crop, country) pairs present on /scratch, filtered."""
    if not YIELD_DIR.is_dir():
        return []
    crops_set = set(crops) if crops else None
    countries_set = set(countries) if countries else None
    out: list[tuple[str, str]] = []
    for crop_dir in sorted(YIELD_DIR.iterdir()):
        if not crop_dir.is_dir():
            continue
        if crops_set and crop_dir.name not in crops_set:
            continue
        for country_dir in sorted(crop_dir.iterdir()):
            if not country_dir.is_dir():
                continue
            if countries_set and country_dir.name not in countries_set:
                continue
            if _yield_csv_path(crop_dir.name, country_dir.name).exists():
                out.append((crop_dir.name, country_dir.name))
    return out


def load_manifest() -> dict | None:
    """Return the data manifest written by scripts/fetch_data.py, or None."""
    if not DATA_MANIFEST.exists():
        return None
    return json.loads(DATA_MANIFEST.read_text())


# ------------------------------------------------------------------------
# CLI for quick inspection
# ------------------------------------------------------------------------

def _cli() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--crop", help="e.g. maize, wheat")
    p.add_argument("--country", help="ISO2, e.g. NL")
    p.add_argument("--year-range", nargs=2, type=int, metavar=("MIN", "MAX"))
    p.add_argument("--list", action="store_true", help="List available (crop, country) pairs on /scratch")
    p.add_argument("--manifest", action="store_true", help="Print the data manifest summary")
    args = p.parse_args()

    if args.manifest:
        m = load_manifest()
        if m is None:
            print(f"no manifest at {DATA_MANIFEST}", file=sys.stderr)
            sys.exit(1)
        print(json.dumps(m["summary"], indent=2))
        return

    if args.list:
        for crop, cc in list_available_datasets():
            print(f"{crop}_{cc}")
        return

    if not (args.crop and args.country):
        p.error("--crop and --country required (or use --list / --manifest)")

    ds = load_yield_dataset(
        args.crop, args.country,
        year_range=tuple(args.year_range) if args.year_range else None,
    )
    years = sorted(ds.years)
    print(f"loaded {args.crop}_{args.country}: {len(ds.targets()):,} (adm_id, year) rows")
    print(f"  years: {years[0]}-{years[-1]}  (n={len(years)})")
    print(f"  admin regions: {len({loc for loc, _ in ds.indices()})}")


if __name__ == "__main__":
    _cli()
