"""The default analysis plug-in — reproduces the 4 comparison tables.

Matches the legacy `compare_timesfm_vs_baselines.py` output byte-for-byte
(within rounding): Table 1 TimesFM medians, Table 2 baseline medians,
Table 3 combined ranking with `is_best_*` flags, Table 4 headline
winner per (crop, country).

Entry point:
    run(benchmark_dir: Path, output_dir: Path, logger, **kwargs)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cybench.config import KEY_COUNTRY, KEY_LOC, KEY_YEAR, KEY_TARGET  # noqa: E402
from cybench.evaluation.eval import (  # noqa: E402
    evaluate_predictions, get_default_metrics, prepare_targets_preds,
)
from src.config import BASELINE_TABLES_DIR, DEFAULT_BASELINE_TABLE  # noqa: E402

__all__ = ["run", "DEFAULTS"]

DEFAULTS = {
    "baseline_source": "yield_only",   # vs "published"
    "baseline_table": DEFAULT_BASELINE_TABLE,
    "tie_tolerance_pct": 1.0,
    "metrics": ["normalized_rmse", "mape", "r2"],
    "rank_metric": "normalized_rmse",
    "timesfm_models": ["TimesFM_simple"],
    "yield_only_baselines": [
        "AverageYieldModel",
        "SklearnRidgeYieldOnly", "SklearnRFYieldOnly", "XGBoostYieldOnly",
    ],
}


# ------------------------------------------------------------------------
# Fold-CSV → per-(country, model, year) metrics
# ------------------------------------------------------------------------

def _load_fold_csvs(benchmark_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for csv in sorted(benchmark_dir.glob("*_year_*.csv")):
        try:
            df = pd.read_csv(csv)
        except (pd.errors.EmptyDataError, OSError):
            continue
        if df.empty or KEY_TARGET not in df.columns:
            continue
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _compute_metrics_long(
    all_df: pd.DataFrame, model_names: list[str], metrics: list[str],
) -> pd.DataFrame:
    """Per-(country, model, year) metrics. Returns long DataFrame."""
    if all_df.empty:
        return pd.DataFrame(columns=[KEY_COUNTRY, "model", KEY_YEAR, *metrics])
    if KEY_COUNTRY not in all_df.columns:
        all_df = all_df.copy()
        all_df[KEY_COUNTRY] = all_df[KEY_LOC].str[:2]

    rows = []
    for cn in all_df[KEY_COUNTRY].unique():
        df_cn = all_df[all_df[KEY_COUNTRY] == cn]
        for yr in sorted(df_cn[KEY_YEAR].unique()):
            df_yr = df_cn[df_cn[KEY_YEAR] == yr]
            for mn in model_names:
                if mn not in df_yr.columns:
                    continue
                y_true, y_pred = prepare_targets_preds(df_yr, mn, None, False)
                mx = evaluate_predictions(
                    y_true, y_pred, metrics=get_default_metrics(residual=False),
                )
                rows.append({KEY_COUNTRY: cn, "model": mn, KEY_YEAR: yr, **mx})

    long = pd.DataFrame(rows)
    return long


def _collect_medians(
    benchmark_dir: Path, model_names: list[str], metrics: list[str],
) -> pd.DataFrame:
    """One row per (crop, country, model): median of each metric across folds."""
    frames = []
    for ds_dir_match in sorted({p.name.split("_year_", 1)[0] for p in benchmark_dir.glob("*_year_*.csv")}):
        crop = ds_dir_match.split("_")[0]
        # For a single benchmark_dir all CSVs are mixed — compute on the full frame.
        pass  # handled below

    full = _load_fold_csvs(benchmark_dir)
    if full.empty:
        return pd.DataFrame(columns=["crop", KEY_COUNTRY, "model", *metrics])
    if KEY_COUNTRY not in full.columns:
        full[KEY_COUNTRY] = full[KEY_LOC].str[:2]

    # Tag crop from the filename since it's not always in the CSV.
    # Rebuild a (crop, country, year) long frame by walking CSVs, keeping filename → crop.
    rows = []
    for csv in sorted(benchmark_dir.glob("*_year_*.csv")):
        ds_name = csv.name.split("_year_", 1)[0]
        crop = ds_name.split("_")[0]
        try:
            df = pd.read_csv(csv)
        except (pd.errors.EmptyDataError, OSError):
            continue
        if df.empty or KEY_TARGET not in df.columns:
            continue
        if KEY_COUNTRY not in df.columns:
            df[KEY_COUNTRY] = df[KEY_LOC].str[:2]
        for yr in sorted(df[KEY_YEAR].unique()):
            df_yr = df[df[KEY_YEAR] == yr]
            for cn in df_yr[KEY_COUNTRY].unique():
                df_cn_yr = df_yr[df_yr[KEY_COUNTRY] == cn]
                for mn in model_names:
                    if mn not in df_cn_yr.columns:
                        continue
                    y_true, y_pred = prepare_targets_preds(df_cn_yr, mn, None, False)
                    mx = evaluate_predictions(
                        y_true, y_pred, metrics=get_default_metrics(residual=False),
                    )
                    rows.append({"crop": crop, KEY_COUNTRY: cn, "model": mn, KEY_YEAR: yr, **mx})
    long = pd.DataFrame(rows)
    if long.empty:
        return pd.DataFrame(columns=["crop", KEY_COUNTRY, "model", *metrics])
    metric_cols = [m for m in metrics if m in long.columns]
    medians = long.groupby(["crop", KEY_COUNTRY, "model"])[metric_cols].median().reset_index()
    return medians[["crop", KEY_COUNTRY, "model", *metric_cols]]


# ------------------------------------------------------------------------
# Published baselines markdown parsing
# ------------------------------------------------------------------------

_SECTION_RE = re.compile(r"^##\s+(?P<crop>\w+)\s+(?P<metric>[\w_]+)\s*$", re.M)


def _clean_cell(s: str):
    s = s.strip().replace("*", "").strip()
    if not s or s in ("---", "—") or s.lower() == "nan":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_baseline_md(path: Path) -> pd.DataFrame:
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
                    rows.append({"crop": crop, KEY_COUNTRY: country, "model": model_name,
                                 "metric": metric, "value": val})
    return pd.DataFrame(rows)


def _load_published_baselines(table_file: str) -> pd.DataFrame:
    path = BASELINE_TABLES_DIR / table_file
    if not path.exists():
        raise FileNotFoundError(f"Baseline table not found: {path}")
    long_df = _parse_baseline_md(path)
    if long_df.empty:
        return pd.DataFrame(columns=["crop", KEY_COUNTRY, "model"])
    wide = long_df.pivot_table(
        index=["crop", KEY_COUNTRY, "model"], columns="metric",
        values="value", aggfunc="first",
    ).reset_index()
    wide.columns.name = None
    return wide


def _filter_published(published: pd.DataFrame, datasets_in_run: list[str]) -> pd.DataFrame:
    wanted = {(d.split("_")[0], d.split("_")[1]) for d in datasets_in_run}
    mask = published.apply(lambda r: (r["crop"], r[KEY_COUNTRY]) in wanted, axis=1)
    return published[mask].copy().reset_index(drop=True)


# ------------------------------------------------------------------------
# Tables 3 + 4
# ------------------------------------------------------------------------

def _compose_summary(
    timesfm_df: pd.DataFrame, baseline_df: pd.DataFrame, rank_metric: str, metrics: list[str],
) -> pd.DataFrame:
    if timesfm_df.empty and baseline_df.empty:
        return pd.DataFrame()
    metric_cols = [m for m in metrics if m in timesfm_df.columns or m in baseline_df.columns]
    tfm = timesfm_df.copy(); tfm["source"] = "timesfm"
    bas = baseline_df.copy(); bas["source"] = "baseline"
    keep = ["crop", KEY_COUNTRY, "model", "source", *metric_cols]
    combined = pd.concat([tfm.reindex(columns=keep), bas.reindex(columns=keep)], ignore_index=True)
    grp = combined.groupby(["crop", KEY_COUNTRY])[rank_metric]
    combined["rank"] = grp.rank(method="min").astype("Int64")
    combined["delta_vs_best"] = (combined[rank_metric] - grp.transform("min")).round(3)
    combined["is_best_timesfm"] = False
    tfm_mask = combined["source"] == "timesfm"
    if tfm_mask.any():
        best = combined.loc[tfm_mask].groupby(["crop", KEY_COUNTRY])[rank_metric].idxmin()
        combined.loc[best.values, "is_best_timesfm"] = True
    overall = combined.groupby(["crop", KEY_COUNTRY])[rank_metric].idxmin()
    combined["is_best_overall"] = False
    combined.loc[overall.values, "is_best_overall"] = True
    return combined.sort_values(["crop", KEY_COUNTRY, rank_metric], kind="stable").reset_index(drop=True)


def _compose_headline(
    timesfm_df: pd.DataFrame, baseline_df: pd.DataFrame, rank_metric: str, tolerance_pct: float,
) -> pd.DataFrame:
    if timesfm_df.empty or baseline_df.empty:
        return pd.DataFrame()

    def _best(df):
        if df.empty or rank_metric not in df.columns:
            return df.iloc[0:0]
        idx = df.groupby(["crop", KEY_COUNTRY])[rank_metric].idxmin()
        return df.loc[idx].reset_index(drop=True)

    bt = _best(timesfm_df).rename(columns={"model": "best_timesfm_model", rank_metric: "best_timesfm_nrmse"})
    bt = bt[["crop", KEY_COUNTRY, "best_timesfm_model", "best_timesfm_nrmse"]]
    bb = _best(baseline_df).rename(columns={"model": "best_baseline_model", rank_metric: "best_baseline_nrmse"})
    bb = bb[["crop", KEY_COUNTRY, "best_baseline_model", "best_baseline_nrmse"]]
    h = bt.merge(bb, on=["crop", KEY_COUNTRY], how="outer")
    h["delta"] = (h["best_timesfm_nrmse"] - h["best_baseline_nrmse"]).round(3)
    h["pct_gap"] = (100.0 * h["delta"] / h["best_baseline_nrmse"]).round(2)

    def _v(r):
        if pd.isna(r["delta"]):
            return "incomplete"
        if abs(r["pct_gap"]) <= tolerance_pct:
            return "tie"
        return "timesfm_wins" if r["delta"] < 0 else "baseline_wins"

    h["winner"] = h.apply(_v, axis=1)
    return h.sort_values(["crop", KEY_COUNTRY]).reset_index(drop=True)[[
        "crop", KEY_COUNTRY, "best_timesfm_model", "best_timesfm_nrmse",
        "best_baseline_model", "best_baseline_nrmse", "delta", "pct_gap", "winner",
    ]]


def _summarize_headline(h: pd.DataFrame, logger) -> None:
    if h.empty:
        logger.info("  (no headline rows — check benchmark outputs)")
        return
    counts = h["winner"].value_counts().to_dict()
    logger.info(f"  Datasets compared : {len(h)}")
    logger.info(f"  TimesFM wins      : {counts.get('timesfm_wins', 0)}")
    logger.info(f"  Baseline wins     : {counts.get('baseline_wins', 0)}")
    logger.info(f"  Ties (<=1%)       : {counts.get('tie', 0)}")
    if counts.get("incomplete"):
        logger.info(f"  Incomplete        : {counts['incomplete']}")
    valid = h.dropna(subset=["pct_gap"])
    if not valid.empty:
        logger.info(f"  pct_gap: median={valid['pct_gap'].median():+.2f}%  "
                    f"min={valid['pct_gap'].min():+.2f}%  max={valid['pct_gap'].max():+.2f}%")


# ------------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------------

def run(benchmark_dir: Path, output_dir: Path, logger, **kwargs) -> None:
    cfg = {**DEFAULTS, **kwargs}
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"=== comparison: loading benchmark CSVs from {benchmark_dir} ===")

    # Table 1 — TimesFM medians
    timesfm_df = _collect_medians(benchmark_dir, cfg["timesfm_models"], cfg["metrics"])
    (output_dir / "01_timesfm_results.csv").write_text(timesfm_df.to_csv(index=False))
    logger.info(f"  -> 01_timesfm_results.csv ({len(timesfm_df)} rows)")

    # Table 2 — baselines
    datasets_in_run = sorted(
        {p.name.split("_year_", 1)[0] for p in benchmark_dir.glob("*_year_*.csv")}
    )
    if cfg["baseline_source"] == "published":
        logger.info(f"  Table 2 source: published baseline table {cfg['baseline_table']}")
        all_pub = _load_published_baselines(cfg["baseline_table"])
        baseline_df = _filter_published(all_pub, datasets_in_run)
    else:
        logger.info("  Table 2 source: live yield-only baselines (apples-to-apples vs TimesFM)")
        baseline_df = _collect_medians(benchmark_dir, cfg["yield_only_baselines"], cfg["metrics"])
    (output_dir / "02_baseline_results.csv").write_text(baseline_df.to_csv(index=False))
    logger.info(f"  -> 02_baseline_results.csv ({len(baseline_df)} rows)")

    # Table 3 — combined ranking
    summary = _compose_summary(timesfm_df, baseline_df, cfg["rank_metric"], cfg["metrics"])
    (output_dir / "03_comparison_summary.csv").write_text(summary.to_csv(index=False))
    logger.info(f"  -> 03_comparison_summary.csv ({len(summary)} rows)")

    # Table 4 — headline
    headline = _compose_headline(timesfm_df, baseline_df, cfg["rank_metric"], cfg["tie_tolerance_pct"])
    (output_dir / "04_headline.csv").write_text(headline.to_csv(index=False))
    logger.info(f"  -> 04_headline.csv ({len(headline)} rows)")
    logger.info("  ---- headline summary ----")
    _summarize_headline(headline, logger)
