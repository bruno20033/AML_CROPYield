"""Script 1 — expanding-window CV benchmark.

Trains TimesFM_simple + yield-only baselines per (crop, country) under a
leave-one-year-out / expanding-window cross-validation scheme, and writes
per-fold raw prediction CSVs into:

    results/benchmarks/<run_name>/<dataset>_year_<YYYY>.csv

These per-year CSVs are the canonical input for `src.analysis` and
`src.hypothesis_testing` downstream.

Usage
-----
    python -m src.run_benchmark --country-group EU --run-name eu_v1
    python -m src.run_benchmark --datasets maize_NL wheat_NL --run-name nl_quick
    python -m src.run_benchmark --country-group ALL --include-ood --run-name all_plus_ood
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

# Make cybench.* importable from any CWD.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cybench.config import KEY_COUNTRY, KEY_LOC, KEY_YEAR, KEY_TARGET  # noqa: E402
from cybench.runs.run_benchmark_fast import (  # noqa: E402
    _BASELINE_MODEL_CONSTRUCTORS,
    _BASELINE_MODEL_INIT_KWARGS,
    _BASELINE_MODEL_FIT_KWARGS,
)

from src import __version__  # noqa: E402
from src.config import (  # noqa: E402
    BENCHMARKS_DIR, DEFAULT_MIN_TRAIN_YEARS, DEFAULT_MODELS, DEFAULT_N_LAGS,
)
from src.country_groups import COUNTRY_GROUPS, resolve_datasets  # noqa: E402
from src.data_loader import load_yield_dataset  # noqa: E402
from src.logging_config import emit_header, finalize_manifest, get_logger  # noqa: E402


# ------------------------------------------------------------------------
# Core: one dataset, one fold loop
# ------------------------------------------------------------------------

def _resolve_test_years(
    all_years: list[int],
    eval_scheme: str,
    min_train_years: int,
    year_range: tuple[int, int] | None,
    include_ood: bool,
) -> list[int]:
    """Given the sorted list of years present in a dataset, return test years."""
    if not all_years:
        return []
    lo, hi = year_range if year_range else (all_years[0], all_years[-1])
    # Without --include-ood, cap the test year at 2020 (in-distribution).
    if not include_ood:
        hi = min(hi, 2020)

    if eval_scheme == "expanding":
        eligible = [y for y in all_years if y >= all_years[0] + min_train_years]
    else:  # loyo
        eligible = list(all_years)

    return [y for y in eligible if lo <= y <= hi]


def _run_single_dataset(
    dataset_name: str,
    output_dir: Path,
    models: list[str],
    n_lags: int,
    eval_scheme: str,
    min_train_years: int,
    year_range: tuple[int, int] | None,
    include_ood: bool,
    resume: bool,
    logger,
) -> dict:
    """Execute CV for one dataset. Returns a status dict."""
    crop, country = dataset_name.split("_", 1)
    t0 = time.perf_counter()

    # Resume check: if every test year CSV already exists with all models, skip.
    if resume:
        existing = sorted(output_dir.glob(f"{dataset_name}_year_*.csv"))
        if existing:
            try:
                sample = pd.read_csv(existing[0], nrows=1)
                if all(m in sample.columns for m in models):
                    logger.info(f"  SKIP {dataset_name} — already complete ({len(existing)} folds).")
                    return {"status": "skipped", "seconds": 0.0, "error": None}
            except Exception:
                pass

    try:
        dataset = load_yield_dataset(crop, country)
    except (FileNotFoundError, ValueError) as exc:
        logger.warning(f"  SKIP {dataset_name} — {exc}")
        return {"status": "no_data", "seconds": 0.0, "error": str(exc)}

    all_years = sorted(dataset.years)
    test_years = _resolve_test_years(
        all_years, eval_scheme, min_train_years, year_range, include_ood,
    )
    if not test_years:
        logger.warning(f"  SKIP {dataset_name} — no eligible test years "
                       f"(years={all_years[0]}-{all_years[-1]}, min_train_years={min_train_years}).")
        return {"status": "no_test_years", "seconds": 0.0, "error": None}

    logger.info(
        f"  {dataset_name}: {len(all_years)} years ({all_years[0]}-{all_years[-1]}), "
        f"testing {len(test_years)} ({test_years[0]}-{test_years[-1]})."
    )

    for test_year in test_years:
        csv_path = output_dir / f"{dataset_name}_year_{test_year}.csv"
        if resume and csv_path.exists():
            try:
                sample = pd.read_csv(csv_path, nrows=1)
                if all(m in sample.columns for m in models):
                    continue  # fold already done
            except Exception:
                pass

        if eval_scheme == "expanding":
            train_years = [y for y in all_years if y < test_year]
        else:  # loyo
            train_years = [y for y in all_years if y != test_year]

        train_ds, test_ds = dataset.split_on_years((train_years, [test_year]))

        labels = test_ds.targets()
        output: dict = {
            KEY_LOC: [loc for loc, _ in test_ds.indices()],
            KEY_YEAR: [yr for _, yr in test_ds.indices()],
            KEY_TARGET: labels,
        }

        for mn in models:
            ctor = _BASELINE_MODEL_CONSTRUCTORS.get(mn)
            if ctor is None:
                logger.error(f"    model {mn!r} not registered; available: "
                             f"{sorted(k for k, v in _BASELINE_MODEL_CONSTRUCTORS.items() if v)}")
                raise KeyError(mn)
            init_kw = dict(_BASELINE_MODEL_INIT_KWARGS[mn])
            # Honor --n-lags for the yield-only family.
            if "n_lags" in init_kw:
                init_kw["n_lags"] = n_lags
            fit_kw = dict(_BASELINE_MODEL_FIT_KWARGS[mn])
            model = ctor(**init_kw)
            model.fit(train_ds, **fit_kw)
            preds, _ = model.predict(test_ds)
            output[mn] = preds

        df = pd.DataFrame.from_dict(output)
        df[KEY_COUNTRY] = df[KEY_LOC].str[:2]
        df.set_index([KEY_COUNTRY, KEY_LOC, KEY_YEAR], inplace=True)
        df.to_csv(csv_path)

    dt = time.perf_counter() - t0
    logger.info(f"    wrote {len(test_years)} folds in {dt / 60:.2f} min.")
    return {"status": "ok", "seconds": dt, "error": None}


# ------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--run-name", required=True,
        help="Run ID. Output lands at results/benchmarks/<run_name>/.",
    )
    ds_group = p.add_mutually_exclusive_group()
    ds_group.add_argument(
        "--datasets", nargs="+", metavar="crop_cc",
        help="Explicit list of <crop>_<ISO2> pairs.",
    )
    ds_group.add_argument(
        "--country-group", choices=sorted(COUNTRY_GROUPS.keys()),
        default="EU",
        help="Preset country group (default: EU).",
    )
    p.add_argument(
        "--crops", nargs="+", default=None,
        help="Filter crops (default: all crops for the chosen group).",
    )
    p.add_argument(
        "--countries", nargs="+", default=None,
        help="Filter countries by ISO2 (overrides --country-group).",
    )
    p.add_argument(
        "--year-range", nargs=2, type=int, metavar=("MIN", "MAX"),
        default=None,
        help="Test-year window (inclusive). Default: full dataset range capped at 2020 unless --include-ood.",
    )
    p.add_argument(
        "--include-ood", action="store_true",
        help="Allow test years >2020 (the 2021-2024 OOD period).",
    )
    p.add_argument(
        "--eval-scheme", choices=["expanding", "loyo"], default="expanding",
        help="Temporal split scheme. expanding = train on strictly prior years (default).",
    )
    p.add_argument(
        "--min-train-years", type=int, default=DEFAULT_MIN_TRAIN_YEARS,
        help=f"Expanding-window minimum prior years (default: {DEFAULT_MIN_TRAIN_YEARS}).",
    )
    p.add_argument(
        "--models", nargs="+", default=DEFAULT_MODELS,
        help=f"Models to run (default: {DEFAULT_MODELS}).",
    )
    p.add_argument(
        "--n-lags", type=int, default=DEFAULT_N_LAGS,
        help=f"Past-yield lags for the yield-only baselines (default: {DEFAULT_N_LAGS}).",
    )
    p.add_argument(
        "--no-resume", action="store_true",
        help="Re-run folds even if their output CSVs already exist.",
    )
    p.add_argument(
        "--output-root", type=Path, default=BENCHMARKS_DIR,
        help=f"Override results/benchmarks/ root (default: {BENCHMARKS_DIR}).",
    )
    args = p.parse_args()

    # Resolve datasets
    if args.datasets:
        datasets = list(args.datasets)
    else:
        datasets = resolve_datasets(
            country_group=args.country_group,
            countries=args.countries,
            crops=args.crops,
        )
    if not datasets:
        p.error("No datasets resolved. Check --country-group / --countries / --crops / --datasets.")

    crops_in_run = sorted({d.split("_", 1)[0] for d in datasets})
    countries_in_run = sorted({d.split("_", 1)[1] for d in datasets})

    output_dir = args.output_root
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("run_benchmark", args.run_name, output_dir)

    run_dir = output_dir / args.run_name
    manifest = emit_header(
        logger, "run_benchmark", args.run_name, output_dir,
        countries=countries_in_run,
        crops=crops_in_run,
        year_range=tuple(args.year_range) if args.year_range else None,
        models=list(args.models),
        extra={
            "eval_scheme": args.eval_scheme,
            "min_train_years": args.min_train_years,
            "n_lags": args.n_lags,
            "include_ood": args.include_ood,
            "datasets": datasets,
        },
        repo_root=_REPO_ROOT,
    )

    # Fold loop
    overall_t0 = time.perf_counter()
    statuses: dict[str, dict] = {}
    for idx, ds in enumerate(datasets, start=1):
        logger.info(f"[{idx:>3}/{len(datasets)}] {ds}")
        try:
            statuses[ds] = _run_single_dataset(
                dataset_name=ds,
                output_dir=run_dir,
                models=list(args.models),
                n_lags=args.n_lags,
                eval_scheme=args.eval_scheme,
                min_train_years=args.min_train_years,
                year_range=tuple(args.year_range) if args.year_range else None,
                include_ood=args.include_ood,
                resume=not args.no_resume,
                logger=logger,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(f"  FAILED {ds}: {exc}")
            logger.error(traceback.format_exc(limit=4))
            statuses[ds] = {"status": "failed", "seconds": 0.0, "error": f"{type(exc).__name__}: {exc}"}

    total_min = (time.perf_counter() - overall_t0) / 60
    ok = [d for d, v in statuses.items() if v["status"] == "ok"]
    sk = [d for d, v in statuses.items() if v["status"] == "skipped"]
    nd = [d for d, v in statuses.items() if v["status"] in ("no_data", "no_test_years")]
    fl = [d for d, v in statuses.items() if v["status"] == "failed"]
    logger.info("=" * 72)
    logger.info(f"  done: ok={len(ok)} skipped={len(sk)} no_data={len(nd)} failed={len(fl)}")
    logger.info(f"  total wall-clock: {total_min:.2f} min")
    if fl:
        (run_dir / "failed_datasets.txt").write_text("\n".join(fl) + "\n")
        logger.warning(f"  failed datasets written to {run_dir / 'failed_datasets.txt'}")

    finalize_manifest(
        manifest,
        total_wall_clock_minutes=round(total_min, 2),
        dataset_statuses={k: v["status"] for k, v in statuses.items()},
    )


if __name__ == "__main__":
    main()
