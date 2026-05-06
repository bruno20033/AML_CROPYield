#!/usr/bin/env python3
"""Consolidate scattered CY-Bench yield sources into a single scratch folder.

Reads:
  - /home/sant6886/cybench/AgML-CY-Bench/AllCrops_subnstats_2025.csv  (reference)
  - /home/sant6886/cybench/AgML-CY-Bench/OOD_data/YIELD_EU.csv        (EU wide, 1975-2024)
  - /home/sant6886/cybench/AgML-CY-Bench/cybench/data/<crop>/<country>/yield_<crop>_<country>.csv
      (Zenodo per-country, primarily non-EU)
  - /home/sant6886/cybench/AgML-CY-Bench/OOD_data/<crop>/<country>/yield_<country>.csv
      (post-2020 supplement)

Writes to CYBENCH_DATA_ROOT (default /scratch/sant6886/timesfm_benchmarking_data/):
  yield/<crop>/<country>/yield_<crop>_<country>.csv   # adm_id, harvest_year, yield
  reference/{AllCrops_subnstats_2025.csv, YIELD_EU.csv, _coverage_summary.csv}
  manifest.json

Idempotent — re-running overwrites existing outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# ------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------

DEFAULT_SOURCE_ROOT = Path("/home/sant6886/cybench/AgML-CY-Bench")
DEFAULT_DEST_ROOT = Path("/scratch/sant6886/timesfm_benchmarking_data")

# Countries that are authoritative in YIELD_EU.csv.
EU_COUNTRIES = [
    "AT", "BE", "BG", "CZ", "DE", "DK", "EE", "EL", "ES", "FI",
    "FR", "HR", "HU", "IE", "IT", "LT", "LV", "NL", "PL", "PT",
    "RO", "SE", "SI", "SK",
]
AU_COUNTRIES = ["AU"]
US_COUNTRIES = ["US"]

CROPS = ["maize", "wheat"]

# (crop, country) pairs to build. AU has wheat only.
DATASETS = (
    [("maize", c) for c in EU_COUNTRIES + US_COUNTRIES] +
    [("wheat", c) for c in EU_COUNTRIES + AU_COUNTRIES + US_COUNTRIES]
)

CROP_NAME_MAP = {"grain maize": "maize", "soft wheat": "wheat"}


# ------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------

def _normalize_eu(df: pd.DataFrame, crop: str, country: str) -> pd.DataFrame:
    """Filter YIELD_EU.csv rows to (crop, country); return adm_id/harvest_year/yield."""
    target_crop_name = {"maize": "Grain maize", "wheat": "Soft wheat"}[crop]
    mask = (df["crop_name"] == target_crop_name) & (df["country_code"] == country)
    sub = df.loc[mask, ["adm_id", "harvest_year", "yield"]].copy()
    return sub


def _normalize_zenodo(path: Path) -> pd.DataFrame:
    """Zenodo per-country CSV → adm_id/harvest_year/yield."""
    df = pd.read_csv(path)
    cols_needed = {"adm_id", "harvest_year", "yield"}
    missing = cols_needed - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return df[["adm_id", "harvest_year", "yield"]].copy()


def _normalize_ood(path: Path) -> pd.DataFrame:
    """OOD post-2020 file → adm_id/harvest_year/yield."""
    df = pd.read_csv(path)
    return df[["adm_id", "harvest_year", "yield"]].copy()


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Dedup (adm_id, harvest_year), drop NaN / non-positive yields, sort."""
    df = df.copy()
    df["adm_id"] = df["adm_id"].astype(str)
    df["harvest_year"] = pd.to_numeric(df["harvest_year"], errors="coerce").astype("Int64")
    df["yield"] = pd.to_numeric(df["yield"], errors="coerce")
    df = df.dropna(subset=["harvest_year", "yield"])
    df = df[df["yield"] > 0]
    df = df.drop_duplicates(subset=["adm_id", "harvest_year"], keep="first")
    df = df.sort_values(["adm_id", "harvest_year"]).reset_index(drop=True)
    return df


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_one(
    crop: str,
    country: str,
    source_root: Path,
    dest_root: Path,
    yield_eu_df: pd.DataFrame | None,
) -> dict | None:
    """Build /scratch/.../yield/<crop>/<country>/yield_<crop>_<country>.csv."""
    primary_source = None
    primary_df = None

    # 1. Primary historical source
    zenodo_path = source_root / "cybench" / "data" / crop / country / f"yield_{crop}_{country}.csv"
    if zenodo_path.exists():
        primary_df = _normalize_zenodo(zenodo_path)
        primary_source = str(zenodo_path)
    elif country in EU_COUNTRIES and yield_eu_df is not None:
        primary_df = _normalize_eu(yield_eu_df, crop, country)
        primary_source = str(source_root / "OOD_data" / "YIELD_EU.csv")
    else:
        print(f"  [{crop}_{country}] no primary source — SKIP", file=sys.stderr)
        return None

    if primary_df.empty:
        print(f"  [{crop}_{country}] primary source empty — SKIP", file=sys.stderr)
        return None

    # 2. OOD supplement (2021-2024)
    ood_path = source_root / "OOD_data" / crop / country / f"yield_{country}.csv"
    frames = [primary_df]
    ood_rows = 0
    if ood_path.exists():
        ood_df = _normalize_ood(ood_path)
        ood_rows = len(ood_df)
        frames.append(ood_df)

    combined = pd.concat(frames, ignore_index=True)
    combined = _clean(combined)

    if combined.empty:
        print(f"  [{crop}_{country}] empty after cleaning — SKIP", file=sys.stderr)
        return None

    # 3. Write output
    out_dir = dest_root / "yield" / crop / country
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"yield_{crop}_{country}.csv"
    combined.to_csv(out_path, index=False)

    entry = {
        "crop": crop,
        "country": country,
        "output": str(out_path),
        "primary_source": primary_source,
        "ood_supplement": str(ood_path) if ood_path.exists() else None,
        "rows": int(len(combined)),
        "year_min": int(combined["harvest_year"].min()),
        "year_max": int(combined["harvest_year"].max()),
        "adm_regions": int(combined["adm_id"].nunique()),
        "ood_rows_merged": ood_rows,
        "sha256": _sha256(out_path),
    }
    print(
        f"  [{crop}_{country}] rows={entry['rows']:>6}  "
        f"years={entry['year_min']}-{entry['year_max']}  "
        f"adm_n={entry['adm_regions']}  ood+{ood_rows}"
    )
    return entry


def copy_reference(source_root: Path, dest_root: Path) -> list[dict]:
    """Copy the pristine reference CSVs for provenance."""
    ref_dir = dest_root / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    refs: list[dict] = []
    for relpath in (
        "AllCrops_subnstats_2025.csv",
        "OOD_data/YIELD_EU.csv",
        "OOD_data/_coverage_summary.csv",
    ):
        src = source_root / relpath
        if not src.exists():
            print(f"  reference {src} missing — SKIP", file=sys.stderr)
            continue
        dst = ref_dir / Path(relpath).name
        shutil.copy2(src, dst)
        refs.append({
            "relpath": f"reference/{Path(relpath).name}",
            "source": str(src),
            "size_bytes": dst.stat().st_size,
            "sha256": _sha256(dst),
        })
    return refs


# ------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
        help=f"Root of AgML-CY-Bench checkout. Default: {DEFAULT_SOURCE_ROOT}",
    )
    parser.add_argument(
        "--dest-root",
        type=Path,
        default=Path(os.environ.get("CYBENCH_DATA_ROOT", str(DEFAULT_DEST_ROOT))),
        help=f"Target scratch root (default via $CYBENCH_DATA_ROOT or {DEFAULT_DEST_ROOT}).",
    )
    parser.add_argument(
        "--crops",
        nargs="+",
        default=CROPS,
        help="Crops to process (default: maize wheat).",
    )
    parser.add_argument(
        "--countries",
        nargs="+",
        default=None,
        help="Limit to specific country codes (default: all EU + AU + US).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be written but don't touch disk.",
    )
    args = parser.parse_args()

    if not args.source_root.is_dir():
        parser.error(f"--source-root {args.source_root} is not a directory")

    if args.dry_run:
        print(f"[DRY RUN] would create {args.dest_root}")
    else:
        args.dest_root.mkdir(parents=True, exist_ok=True)
        (args.dest_root / "yield").mkdir(exist_ok=True)

    print(f"source : {args.source_root}")
    print(f"dest   : {args.dest_root}")
    print()

    # Reference copies
    print("=== reference/ ===")
    refs = [] if args.dry_run else copy_reference(args.source_root, args.dest_root)

    # Load YIELD_EU once
    eu_path = args.source_root / "OOD_data" / "YIELD_EU.csv"
    if eu_path.exists():
        yield_eu_df = pd.read_csv(eu_path)
        print(f"loaded {eu_path} ({len(yield_eu_df):,} rows)")
    else:
        yield_eu_df = None
        print(f"WARNING: {eu_path} not found — EU coverage will rely on Zenodo per-country files only",
              file=sys.stderr)

    # Filter datasets
    datasets = DATASETS
    if args.countries is not None:
        datasets = [(c, cc) for (c, cc) in datasets if cc in args.countries]
    datasets = [(c, cc) for (c, cc) in datasets if c in args.crops]

    print(f"\n=== building {len(datasets)} (crop, country) pairs ===")
    entries: list[dict] = []
    for crop, country in datasets:
        if args.dry_run:
            print(f"  [DRY RUN] {crop}_{country}")
            continue
        entry = build_one(crop, country, args.source_root, args.dest_root, yield_eu_df)
        if entry is not None:
            entries.append(entry)

    # Manifest
    if args.dry_run:
        return
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_root": str(args.source_root),
        "dest_root": str(args.dest_root),
        "reference_files": refs,
        "datasets": entries,
        "summary": {
            "n_datasets": len(entries),
            "crops": sorted({e["crop"] for e in entries}),
            "countries": sorted({e["country"] for e in entries}),
            "total_rows": sum(e["rows"] for e in entries),
            "year_min": min((e["year_min"] for e in entries), default=None),
            "year_max": max((e["year_max"] for e in entries), default=None),
        },
    }
    manifest_path = args.dest_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"\n=== summary ===")
    s = manifest["summary"]
    print(f"  n_datasets  : {s['n_datasets']}")
    print(f"  crops       : {', '.join(s['crops'])}")
    print(f"  countries   : {len(s['countries'])} ({', '.join(s['countries'])})")
    print(f"  total rows  : {s['total_rows']:,}")
    print(f"  year range  : {s['year_min']}-{s['year_max']}")
    print(f"  manifest    : {manifest_path}")


if __name__ == "__main__":
    main()
