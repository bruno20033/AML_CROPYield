"""Compare TimesFM_simple against yield-only CY-Bench baselines.

Pipeline:
  1. (optional) Run `run_benchmark` with TimesFM_simple + yield-only baselines per dataset.
     * Resume-safe: skips datasets whose per-year CSVs are already complete.
     * Resilient: per-dataset exceptions are logged, the next dataset continues.
  2. Aggregate per-year prediction CSVs into per-(country, model) median metrics
     — matching the published baseline format which uses median-over-LOYO-folds.
  3. Parse `results_baselines/tables/<baseline-table>.md` into a DataFrame.
  4. Emit four tables:
       1 — TimesFM metrics per (crop, country, model).
       2 — Published baseline metrics filtered to the datasets you ran.
       3 — Combined ranking, with `is_best_timesfm` and `is_best_overall` flags
           and delta-to-best.
       4 — Per-(crop, country) headline: best TimesFM vs best baseline, delta,
           % gap, and winner. Plus dataset-level win/loss/tie summary.

Usage (single datasets):
    python compare_timesfm_vs_baselines.py --datasets maize_NL maize_ES

Usage (all datasets discovered from cybench/data):
    python compare_timesfm_vs_baselines.py --datasets all

Usage (re-produce tables from an earlier run, no training):
    python compare_timesfm_vs_baselines.py --datasets all --skip-run
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cybench.config import KEY_COUNTRY, PATH_DATA_DIR, PATH_RESULTS_DIR  # noqa: E402
from cybench.runs.run_benchmark_fast import run_benchmark, compute_metrics  # noqa: E402

TIMESFM_MODELS = ["TimesFM_simple"]
# Yield-only baselines (use only past yield history, same info as TimesFM_simple).
# LSTMYieldOnly is intentionally excluded for now.
YIELD_ONLY_BASELINES = [
    "SklearnRidgeYieldOnly",
    "SklearnRFYieldOnly",
    "XGBoostYieldOnly",
]
ALL_LIVE_MODELS = TIMESFM_MODELS + YIELD_ONLY_BASELINES
METRICS = ["normalized_rmse", "mape", "r2"]
RANK_METRIC = "normalized_rmse"  # lower is better

DEFAULT_DATASETS = ["maize_NL", "maize_ES", "wheat_NL", "wheat_ES"]
DEFAULT_BASELINE_TABLE = "tables_march2025_v1_8.md"


# ---------------------------------------------------------------------------
# Discovery + resume helpers
# ---------------------------------------------------------------------------

def discover_datasets(data_dir: Path) -> list[str]:
    """Return all `<crop>_<country>` pairs present on disk."""
    out: list[str] = []
    if not data_dir.exists():
        return out
    for crop_dir in sorted(data_dir.iterdir()):
        if not crop_dir.is_dir() or crop_dir.name.startswith("."):
            continue
        for country_dir in sorted(crop_dir.iterdir()):
            if country_dir.is_dir() and not country_dir.name.startswith("."):
                out.append(f"{crop_dir.name}_{country_dir.name}")
    return out


def run_is_complete(
    run_name: str, dataset_name: str, expected_models: list[str] | None = None
) -> bool:
    """True if every required model has a prediction column in the run output.

    Heuristic: at least one per-year CSV exists AND it contains every column
    in ``expected_models``. Defaults to TIMESFM_MODELS for backward compat.
    """
    path = Path(PATH_RESULTS_DIR) / run_name
    if not path.exists():
        return False
    year_files = sorted(path.glob(f"{dataset_name}_year_*.csv"))
    if not year_files:
        return False
    try:
        sample = pd.read_csv(year_files[0], nrows=1)
    except Exception:
        return False
    if expected_models is None:
        expected_models = TIMESFM_MODELS
    return all(m in sample.columns for m in expected_models)


# ---------------------------------------------------------------------------
# 1. Run TimesFM-only benchmark (resume + resilient)
# ---------------------------------------------------------------------------

def run_timesfm(
    datasets: list[str],
    resilient: bool = True,
    resume: bool = True,
    eval_scheme: str = "expanding",
    min_train_years: int = 10,
    run_prefix: str = "",
    timesfm_models: list[str] | None = None,
) -> dict[str, dict]:
    """Run run_benchmark on each dataset with the selected TimesFM models + yield-only baselines.

    Returns a per-dataset dict: {"status": "ok|skipped|failed",
                                 "seconds": float, "error": str|None}.
    """
    if timesfm_models is None:
        timesfm_models = list(TIMESFM_MODELS)
    active_models = list(timesfm_models) + list(YIELD_ONLY_BASELINES)

    results: dict[str, dict] = {}
    total = len(datasets)
    for idx, ds in enumerate(datasets, start=1):
        run_name = f"{run_prefix}timesfm_only_{ds}"
        header = f"[{idx:>3}/{total}]  {ds}"
        print(f"\n{'=' * 72}\n  {header}\n{'=' * 72}")

        if resume and run_is_complete(run_name, ds, expected_models=active_models):
            print(f"  SKIP (already complete under {PATH_RESULTS_DIR}/{run_name})")
            results[ds] = {"status": "skipped", "seconds": 0.0, "error": None}
            continue

        t0 = time.perf_counter()
        try:
            run_benchmark(
                run_name=run_name,
                dataset_name=ds,
                baseline_models=active_models,
                eval_scheme=eval_scheme,
                min_train_years=min_train_years,
            )
            dt = time.perf_counter() - t0
            print(f"  OK  in {dt / 60:.2f} min")
            results[ds] = {"status": "ok", "seconds": dt, "error": None}
        except Exception as exc:  # noqa: BLE001
            dt = time.perf_counter() - t0
            tb = traceback.format_exc(limit=4)
            print(f"  FAILED after {dt / 60:.2f} min: {exc}")
            if not resilient:
                raise
            print(tb)
            results[ds] = {
                "status": "failed",
                "seconds": dt,
                "error": f"{type(exc).__name__}: {exc}",
            }
    return results


# ---------------------------------------------------------------------------
# 2. Aggregate TimesFM per-year CSVs -> per-(country, model) medians
# ---------------------------------------------------------------------------

def _collect_model_results(
    datasets: list[str], model_names: list[str], run_prefix: str = ""
) -> pd.DataFrame:
    """Per-(crop, country, model) medians across folds for a given model set."""
    frames = []
    for ds in datasets:
        run_name = f"{run_prefix}timesfm_only_{ds}"
        try:
            df = compute_metrics(run_name, model_names=model_names).reset_index()
        except FileNotFoundError:
            continue
        if df.empty:
            continue
        metric_cols = [c for c in METRICS if c in df.columns]
        medians = (
            df.groupby([KEY_COUNTRY, "model"])[metric_cols]
            .median()
            .reset_index()
        )
        medians["crop"] = ds.split("_")[0]
        frames.append(medians)
    if not frames:
        return pd.DataFrame(columns=["crop", KEY_COUNTRY, "model", *METRICS])
    out = pd.concat(frames, ignore_index=True)
    return out[["crop", KEY_COUNTRY, "model", *[c for c in METRICS if c in out.columns]]]


def collect_timesfm_results(
    datasets: list[str],
    run_prefix: str = "",
    timesfm_models: list[str] | None = None,
) -> pd.DataFrame:
    """Per-(crop, country, model) medians for the selected TimesFM model set."""
    models = list(timesfm_models) if timesfm_models else list(TIMESFM_MODELS)
    return _collect_model_results(datasets, models, run_prefix=run_prefix)


def collect_yield_only_results(datasets: list[str], run_prefix: str = "") -> pd.DataFrame:
    """Per-(crop, country, model) medians for the live yield-only baselines."""
    return _collect_model_results(datasets, YIELD_ONLY_BASELINES, run_prefix=run_prefix)


# ---------------------------------------------------------------------------
# 3. Parse published baseline markdown tables
# ---------------------------------------------------------------------------

_SECTION_RE = re.compile(r"^##\s+(?P<crop>\w+)\s+(?P<metric>[\w_]+)\s*$", re.M)


def _clean_cell(s: str) -> float | None:
    s = s.strip().replace("*", "").strip()
    if not s or s in ("---", "—") or s.lower() == "nan":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_baseline_md(path: Path) -> pd.DataFrame:
    content = path.read_text()
    sections = list(_SECTION_RE.finditer(content))
    rows = []
    for i, m in enumerate(sections):
        crop = m.group("crop")
        metric = m.group("metric")
        chunk = content[m.end(): sections[i + 1].start() if i + 1 < len(sections) else len(content)]
        lines = [ln.strip() for ln in chunk.splitlines() if ln.strip().startswith("|")]
        if len(lines) < 3:
            continue
        header = [c.strip() for c in lines[0].strip("|").split("|")]
        body = [ln for ln in lines[2:] if "---" not in ln]
        model_cols = header[2:]
        for line in body:
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) != len(header):
                continue
            country = cells[1].replace("*", "").strip()
            if country.upper() == "ALL":
                continue
            for model_name, cell in zip(model_cols, cells[2:]):
                val = _clean_cell(cell)
                if val is not None:
                    rows.append({
                        "crop": crop,
                        KEY_COUNTRY: country,
                        "model": model_name,
                        "metric": metric,
                        "value": val,
                    })
    return pd.DataFrame(rows)


def load_baselines(table_file: str) -> pd.DataFrame:
    path = _REPO_ROOT / "results_baselines" / "tables" / table_file
    if not path.exists():
        raise FileNotFoundError(f"Baseline table not found: {path}")
    long_df = parse_baseline_md(path)
    if long_df.empty:
        return pd.DataFrame(columns=["crop", KEY_COUNTRY, "model"])
    wide = long_df.pivot_table(
        index=["crop", KEY_COUNTRY, "model"],
        columns="metric",
        values="value",
        aggfunc="first",
    ).reset_index()
    wide.columns.name = None
    return wide


def filter_baselines(baselines: pd.DataFrame, datasets: list[str]) -> pd.DataFrame:
    wanted = {(ds.split("_")[0], ds.split("_")[1]) for ds in datasets}
    mask = baselines.apply(lambda r: (r["crop"], r[KEY_COUNTRY]) in wanted, axis=1)
    return baselines[mask].copy().reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. Combined comparison (Table 3) — with is_best flags
# ---------------------------------------------------------------------------

def compose_summary(
    timesfm_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
) -> pd.DataFrame:
    metric_cols = [m for m in METRICS if m in timesfm_df.columns or m in baseline_df.columns]

    tfm = timesfm_df.copy()
    tfm["source"] = "timesfm"
    bas = baseline_df.copy()
    bas["source"] = "baseline"

    keep = ["crop", KEY_COUNTRY, "model", "source", *metric_cols]
    combined = pd.concat(
        [tfm.reindex(columns=keep), bas.reindex(columns=keep)],
        ignore_index=True,
    )

    # Rank per (crop, country) by RANK_METRIC (ascending: lower is better).
    grp = combined.groupby(["crop", KEY_COUNTRY])[RANK_METRIC]
    combined["rank"] = grp.rank(method="min").astype("Int64")
    combined["delta_vs_best"] = (combined[RANK_METRIC] - grp.transform("min")).round(3)

    # Per-(crop, country) best TimesFM flag.
    combined["is_best_timesfm"] = False
    tfm_mask = combined["source"] == "timesfm"
    if tfm_mask.any():
        best_tfm = (
            combined.loc[tfm_mask]
            .groupby(["crop", KEY_COUNTRY])[RANK_METRIC]
            .idxmin()
        )
        combined.loc[best_tfm.values, "is_best_timesfm"] = True

    # Per-(crop, country) overall winner flag.
    overall_best = combined.groupby(["crop", KEY_COUNTRY])[RANK_METRIC].idxmin()
    combined["is_best_overall"] = False
    combined.loc[overall_best.values, "is_best_overall"] = True

    combined = combined.sort_values(
        ["crop", KEY_COUNTRY, RANK_METRIC],
        kind="stable",
    ).reset_index(drop=True)
    return combined


# ---------------------------------------------------------------------------
# 5. Headline comparison (Table 4) — TimesFM vs best baseline per dataset
# ---------------------------------------------------------------------------

def compose_headline(
    timesfm_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    tolerance_pct: float = 1.0,
) -> pd.DataFrame:
    """One row per (crop, country): best TimesFM vs best baseline, delta, winner."""
    if timesfm_df.empty or baseline_df.empty:
        return pd.DataFrame()

    def _best(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty or RANK_METRIC not in df.columns:
            return df.iloc[0:0]
        idx = df.groupby(["crop", KEY_COUNTRY])[RANK_METRIC].idxmin()
        return df.loc[idx].reset_index(drop=True)

    best_tfm = _best(timesfm_df).rename(columns={
        "model": "best_timesfm_model",
        RANK_METRIC: "best_timesfm_nrmse",
    })[["crop", KEY_COUNTRY, "best_timesfm_model", "best_timesfm_nrmse"]]

    best_bas = _best(baseline_df).rename(columns={
        "model": "best_baseline_model",
        RANK_METRIC: "best_baseline_nrmse",
    })[["crop", KEY_COUNTRY, "best_baseline_model", "best_baseline_nrmse"]]

    headline = best_tfm.merge(best_bas, on=["crop", KEY_COUNTRY], how="outer")

    headline["delta"] = (
        headline["best_timesfm_nrmse"] - headline["best_baseline_nrmse"]
    ).round(3)
    headline["pct_gap"] = (
        100.0 * headline["delta"] / headline["best_baseline_nrmse"]
    ).round(2)

    def _verdict(row: pd.Series) -> str:
        if pd.isna(row["delta"]):
            return "incomplete"
        if abs(row["pct_gap"]) <= tolerance_pct:
            return "tie"
        return "timesfm_wins" if row["delta"] < 0 else "baseline_wins"

    headline["winner"] = headline.apply(_verdict, axis=1)

    headline = headline.sort_values(["crop", KEY_COUNTRY]).reset_index(drop=True)
    return headline[[
        "crop", KEY_COUNTRY,
        "best_timesfm_model", "best_timesfm_nrmse",
        "best_baseline_model", "best_baseline_nrmse",
        "delta", "pct_gap", "winner",
    ]]


def summarize_headline(headline: pd.DataFrame) -> str:
    if headline.empty:
        return "(no datasets with both TimesFM and baseline numbers)"
    counts = headline["winner"].value_counts().to_dict()
    n = len(headline)
    lines = [
        f"  Datasets compared : {n}",
        f"  TimesFM wins      : {counts.get('timesfm_wins', 0)}",
        f"  Baseline wins     : {counts.get('baseline_wins', 0)}",
        f"  Ties (≤1%)        : {counts.get('tie', 0)}",
    ]
    if counts.get("incomplete"):
        lines.append(f"  Incomplete        : {counts['incomplete']}")
    # Distribution of % gap (TimesFM - baseline, normalised by baseline).
    valid = headline.dropna(subset=["pct_gap"])
    if not valid.empty:
        lines.append(
            f"  pct_gap (TimesFM - best baseline, % of baseline nRMSE):"
        )
        lines.append(
            f"    median = {valid['pct_gap'].median():+.2f}%   "
            f"min = {valid['pct_gap'].min():+.2f}%   "
            f"max = {valid['pct_gap'].max():+.2f}%"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 6. Pretty printing
# ---------------------------------------------------------------------------

def _format_table(df: pd.DataFrame, float_cols: list[str]) -> str:
    if df.empty:
        return "(empty)"
    fmt = {c: "{:.2f}".format for c in float_cols if c in df.columns}
    return df.to_string(index=False, formatters=fmt)


def _print_per_dataset(summary_df: pd.DataFrame) -> None:
    for (crop, country), grp in summary_df.groupby(["crop", KEY_COUNTRY], sort=True):
        print(f"\n--- {crop.upper()} × {country}  (ranked by {RANK_METRIC}) ---")
        cols = [c for c in (
            "rank", "model", "source", *METRICS,
            "delta_vs_best", "is_best_timesfm", "is_best_overall",
        ) if c in grp.columns]
        float_cols = [c for c in METRICS + ["delta_vs_best"] if c in grp.columns]
        print(_format_table(grp[cols], float_cols))


# ---------------------------------------------------------------------------
# 7. Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--datasets", nargs="+", default=DEFAULT_DATASETS,
        help=(f"Datasets to run. Default: {DEFAULT_DATASETS}. "
              "Use `all` to auto-discover from cybench/data."),
    )
    parser.add_argument(
        "--skip-run", action="store_true",
        help="Skip the benchmark; aggregate existing CSVs only.",
    )
    parser.add_argument(
        "--no-resume", action="store_true",
        help="Re-run even if outputs are already complete on disk.",
    )
    parser.add_argument(
        "--no-resilient", action="store_true",
        help="Fail-fast on the first dataset exception (default: continue).",
    )
    parser.add_argument(
        "--baseline-table", default=DEFAULT_BASELINE_TABLE,
        help="Filename under results_baselines/tables/. "
             "Use tables_aug2024.md for DL-inclusive baselines.",
    )
    parser.add_argument(
        "--output-dir", default="benchmark_comparison",
        help="Where to write the four CSVs.",
    )
    parser.add_argument(
        "--tie-tolerance", type=float, default=1.0,
        help="Absolute %% gap considered a tie in the headline table (default 1.0).",
    )
    parser.add_argument(
        "--eval-scheme",
        choices=["loyo", "expanding"],
        default="expanding",
        help="Year-split scheme passed through to run_benchmark. "
             "expanding (default) = train on strictly prior years; "
             "loyo = legacy train-on-all-but-test.",
    )
    parser.add_argument(
        "--min-train-years",
        type=int,
        default=10,
        help="Expanding-window only: minimum prior years required before a year is testable.",
    )
    parser.add_argument(
        "--run-prefix",
        default="",
        help="Prefix added to every run directory name. Use e.g. 'expanding_' to "
             "keep expanding-window results separate from legacy loyo runs on disk.",
    )
    parser.add_argument(
        "--baseline-source",
        choices=["yield_only", "published"],
        default="yield_only",
        help="yield_only (default) = Table 2 uses live yield-only baselines "
             "(apples-to-apples vs TimesFM). published = Table 2 uses the "
             "covariate-using numbers from the markdown table (legacy behaviour).",
    )
    parser.add_argument(
        "--timesfm-models",
        nargs="+",
        default=None,
        help=f"Which TimesFM variants to run. Default: {TIMESFM_MODELS}. "
             "Only TimesFM_simple is available in this trimmed repo.",
    )
    args = parser.parse_args()

    # Resolve `--datasets all`
    if args.datasets == ["all"] or args.datasets == ["ALL"]:
        args.datasets = discover_datasets(Path(PATH_DATA_DIR))
        print(f"Discovered {len(args.datasets)} datasets under {PATH_DATA_DIR}")
        for ds in args.datasets:
            print(f"   {ds}")

    if not args.datasets:
        parser.error("No datasets to run. Check your data directory.")

    out_dir = _REPO_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Step 1: run (optional) ------------------------------------------
    if not args.skip_run:
        overall = time.perf_counter()
        run_info = run_timesfm(
            args.datasets,
            resilient=not args.no_resilient,
            resume=not args.no_resume,
            eval_scheme=args.eval_scheme,
            min_train_years=args.min_train_years,
            run_prefix=args.run_prefix,
            timesfm_models=args.timesfm_models,
        )
        # Timings + status summary
        print("\n" + "=" * 72)
        print("  Run summary")
        print("=" * 72)
        ok = [d for d, v in run_info.items() if v["status"] == "ok"]
        sk = [d for d, v in run_info.items() if v["status"] == "skipped"]
        fl = [d for d, v in run_info.items() if v["status"] == "failed"]
        print(f"  completed : {len(ok)}   skipped : {len(sk)}   failed : {len(fl)}")
        for ds, meta in run_info.items():
            print(f"  {meta['status']:<8} {ds:<14} {meta['seconds']/60:>7.2f} min"
                  + (f"  ({meta['error']})" if meta["error"] else ""))
        print(f"\n  TOTAL wall-clock: {(time.perf_counter() - overall) / 60:.2f} min")

        if fl:
            # Persist a failures file so the user can rerun just those.
            fail_txt = out_dir / "failed_datasets.txt"
            fail_txt.write_text("\n".join(fl) + "\n")
            print(f"  failed datasets written to: {fail_txt}")

    # --- Step 2: Table 1 — TimesFM results -------------------------------
    print("\n" + "=" * 72)
    print("  Table 1 — TimesFM models (median over LOYO folds)")
    print("=" * 72)
    timesfm_df = collect_timesfm_results(
        args.datasets, run_prefix=args.run_prefix, timesfm_models=args.timesfm_models,
    )
    tfm_csv = out_dir / "01_timesfm_results.csv"
    timesfm_df.to_csv(tfm_csv, index=False)
    print(_format_table(timesfm_df, METRICS))
    print(f"\n  -> {tfm_csv}")

    # --- Step 3: Table 2 — baselines (live yield-only OR published) -----
    print("\n" + "=" * 72)
    if args.baseline_source == "yield_only":
        print("  Table 2 — live yield-only baselines (apples-to-apples vs TimesFM)")
        print("=" * 72)
        baseline_df = collect_yield_only_results(args.datasets, run_prefix=args.run_prefix)
    else:
        print(f"  Table 2 — published baselines ({args.baseline_table}) for these countries")
        print("=" * 72)
        baselines_all = load_baselines(args.baseline_table)
        baseline_df = filter_baselines(baselines_all, args.datasets)
    base_csv = out_dir / "02_baseline_results.csv"
    baseline_df.to_csv(base_csv, index=False)
    print(_format_table(baseline_df, METRICS))
    print(f"\n  -> {base_csv}")

    # --- Step 4: Table 3 — ranked comparison with is_best flags ----------
    print("\n" + "=" * 72)
    print("  Table 3 — per-(country, crop) ranked comparison")
    print("=" * 72)
    summary_df = compose_summary(timesfm_df, baseline_df)
    sum_csv = out_dir / "03_comparison_summary.csv"
    summary_df.to_csv(sum_csv, index=False)
    _print_per_dataset(summary_df)
    print(f"\n  -> {sum_csv}")

    # --- Step 5: Table 4 — headline: best TimesFM vs best baseline -------
    print("\n" + "=" * 72)
    print("  Table 4 — headline: best TimesFM vs. best baseline")
    print("=" * 72)
    headline_df = compose_headline(
        timesfm_df, baseline_df, tolerance_pct=args.tie_tolerance,
    )
    head_csv = out_dir / "04_headline.csv"
    headline_df.to_csv(head_csv, index=False)
    print(_format_table(
        headline_df,
        ["best_timesfm_nrmse", "best_baseline_nrmse", "delta", "pct_gap"],
    ))
    print(f"\n  -> {head_csv}")
    print("\n  Headline summary:")
    print(summarize_headline(headline_df))


if __name__ == "__main__":
    main()
