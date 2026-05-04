"""Slice-aware tables that the paper's §5 Results section reads from.

Computes two CSVs per run:
  - `pooled_by_slice.csv`: one row per (slice, model) with n_obs, nRMSE, MAPE, R2.
  - `dm_by_slice.csv`    : one row per (slice, loss, comparator) with n, delta_loss, DM, p.

Slices (paper-aligned):
  - in_dist_2000_2020       : harvest years [2000, 2020]
  - ood_release_2021_2023   : harvest years [2021, 2023]
  - ood_strict_2024         : harvest year 2024
  - pooled_2000_2024        : everything from 2000 onwards

Invoke via the dispatcher:
    python -m src.analysis --run-name full_all_2025 --analysis paper_tables
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cybench.config import KEY_COUNTRY, KEY_LOC, KEY_YEAR, KEY_TARGET  # noqa: E402
from src.hypothesis_testing import diebold_mariano, _point_loss  # noqa: E402

__all__ = ["run", "DEFAULTS"]


DEFAULTS = {
    "reference": "TimesFM_simple",
    "comparators": [
        "AverageYieldModel",
        "SklearnRidgeYieldOnly",
        "SklearnRFYieldOnly",
        "XGBoostYieldOnly",
    ],
    "slices": {
        "in_dist_2000_2020":     (2000, 2020),
        "ood_release_2021_2023": (2021, 2023),
        "ood_strict_2024":       (2024, 2024),
        "pooled_2000_2024":      (2000, 2024),
    },
    "alpha_sig": 0.05,
    "horizon": 1,
}


def _load_pooled(benchmark_dir: Path) -> pd.DataFrame:
    frames = []
    for csv in sorted(benchmark_dir.glob("*_year_*.csv")):
        year = int(csv.stem.rsplit("_", 1)[-1])
        try:
            df = pd.read_csv(csv)
        except (pd.errors.EmptyDataError, OSError):
            continue
        if df.empty or KEY_TARGET not in df.columns:
            continue
        df = df[df[KEY_TARGET] > 0].copy()
        if KEY_COUNTRY not in df.columns:
            df[KEY_COUNTRY] = df[KEY_LOC].str[:2]
        df[KEY_YEAR] = year
        ds_name = csv.stem.rsplit("_year_", 1)[0]
        df["_dataset"] = ds_name
        df["_crop"] = ds_name.split("_", 1)[0]
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _pooled_metrics(df: pd.DataFrame, model: str) -> dict:
    if df.empty or model not in df.columns:
        return {"n_obs": 0, "nrmse": np.nan, "mape": np.nan,
                "mae": np.nan, "r2": np.nan}
    y = df[KEY_TARGET].values.astype(float)
    p = df[model].values.astype(float)
    mask = np.isfinite(p) & np.isfinite(y) & (y > 0)
    y, p = y[mask], p[mask]
    if len(y) == 0:
        return {"n_obs": 0, "nrmse": np.nan, "mape": np.nan,
                "mae": np.nan, "r2": np.nan}
    mean_y = float(np.mean(y))
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    nrmse = 100.0 * rmse / mean_y if mean_y > 0 else np.nan
    mape = 100.0 * float(np.mean(np.abs((y - p) / y)))
    mae = float(np.mean(np.abs(y - p)))
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - mean_y) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return {"n_obs": int(len(y)), "nrmse": round(nrmse, 4),
            "mape": round(mape, 4), "mae": round(mae, 4),
            "r2": round(r2, 4)}


def run(benchmark_dir: Path, output_dir: Path, logger, **kwargs) -> None:
    cfg = {**DEFAULTS, **kwargs}
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"=== paper_tables: loading {benchmark_dir} ===")
    pooled = _load_pooled(benchmark_dir)
    if pooled.empty:
        logger.error("no per-year CSVs found; nothing to do")
        return

    models = [cfg["reference"], *cfg["comparators"]]
    slices = cfg["slices"]

    # ----- pooled_by_slice.csv -----
    rows = []
    for slice_name, (lo, hi) in slices.items():
        sdf = pooled[pooled[KEY_YEAR].between(lo, hi)]
        for m in models:
            mx = _pooled_metrics(sdf, m)
            rows.append({"slice": slice_name, "year_min": lo, "year_max": hi,
                         "model": m, **mx})
    pooled_df = pd.DataFrame(rows)
    pooled_csv = output_dir / "pooled_by_slice.csv"
    pooled_df.to_csv(pooled_csv, index=False)
    logger.info(f"  -> {pooled_csv} ({len(pooled_df)} rows)")

    # Readable pretty-print to the log
    pivot = pooled_df.pivot_table(
        index="slice", columns="model", values="nrmse", aggfunc="first",
    )[models]  # preserve model order
    logger.info("  pooled nRMSE (%) per slice:\n" + pivot.round(2).to_string())

    # ----- dm_by_slice.csv -----
    ref = cfg["reference"]
    dm_rows = []
    for slice_name, (lo, hi) in slices.items():
        sdf = pooled[pooled[KEY_YEAR].between(lo, hi)]
        if sdf.empty or ref not in sdf.columns:
            continue
        y = sdf[KEY_TARGET].values.astype(float)
        for loss in ("squared", "ape", "mae"):
            lr = _point_loss(y, sdf[ref].values.astype(float), loss)
            for comp in cfg["comparators"]:
                if comp not in sdf.columns:
                    continue
                lc = _point_loss(y, sdf[comp].values.astype(float), loss)
                mask = np.isfinite(lr) & np.isfinite(lc)
                la, lb = lr[mask], lc[mask]
                dm, p, n = diebold_mariano(la, lb, horizon=cfg["horizon"])
                d_bar = float((la - lb).mean()) if n else np.nan
                if np.isnan(p):
                    verdict = "insufficient_data"
                elif p >= cfg["alpha_sig"]:
                    verdict = f"not_significant (p={p:.3g})"
                elif dm < 0:
                    verdict = f"{ref} better (p={p:.3g})"
                else:
                    verdict = f"{comp} better (p={p:.3g})"
                dm_rows.append({
                    "slice": slice_name, "loss": loss, "reference": ref,
                    "comparator": comp, "n_obs": n,
                    "mean_loss_ref": round(float(la.mean()), 6) if n else np.nan,
                    "mean_loss_comp": round(float(lb.mean()), 6) if n else np.nan,
                    "delta_loss": round(d_bar, 6),
                    "dm_stat": round(float(dm), 4) if np.isfinite(dm) else np.nan,
                    "p_value": round(float(p), 8) if np.isfinite(p) else np.nan,
                    "verdict": verdict,
                })
    dm_df = pd.DataFrame(dm_rows)
    dm_csv = output_dir / "dm_by_slice.csv"
    dm_df.to_csv(dm_csv, index=False)
    logger.info(f"  -> {dm_csv} ({len(dm_df)} rows)")

    # Readable pretty-print of the key DM numbers
    key = dm_df[dm_df["slice"] != "pooled_2000_2024"][[
        "slice", "loss", "comparator", "n_obs", "delta_loss", "dm_stat", "p_value"
    ]]
    logger.info("\n" + key.to_string(index=False))

    # ----- pooled_by_slice_crop.csv -----
    rows = []
    for slice_name, (lo, hi) in slices.items():
        sdf = pooled[pooled[KEY_YEAR].between(lo, hi)]
        for crop in sorted(sdf["_crop"].dropna().unique()):
            cdf = sdf[sdf["_crop"] == crop]
            for m in models:
                mx = _pooled_metrics(cdf, m)
                rows.append({"slice": slice_name, "year_min": lo, "year_max": hi,
                             "crop": crop, "model": m, **mx})
    crop_df = pd.DataFrame(rows)
    crop_csv = output_dir / "pooled_by_slice_crop.csv"
    crop_df.to_csv(crop_csv, index=False)
    logger.info(f"  -> {crop_csv} ({len(crop_df)} rows)")

    # ----- dm_by_slice_crop.csv -----
    # Per-crop variant of dm_by_slice.csv: one row per
    # (slice, loss, comparator, crop). Mirrors the per-crop loop used
    # by pooled_by_slice_crop.csv above and the DM loop used by
    # dm_by_slice.csv, so per-crop counts can be summed to reconstruct
    # the pooled numbers as a sanity check.
    dm_crop_rows = []
    for slice_name, (lo, hi) in slices.items():
        sdf = pooled[pooled[KEY_YEAR].between(lo, hi)]
        if sdf.empty or ref not in sdf.columns:
            continue
        for crop in sorted(sdf["_crop"].dropna().unique()):
            cdf = sdf[sdf["_crop"] == crop]
            if cdf.empty:
                continue
            y = cdf[KEY_TARGET].values.astype(float)
            for loss in ("squared", "ape", "mae"):
                lr = _point_loss(y, cdf[ref].values.astype(float), loss)
                for comp in cfg["comparators"]:
                    if comp not in cdf.columns:
                        continue
                    lc = _point_loss(y, cdf[comp].values.astype(float), loss)
                    mask = np.isfinite(lr) & np.isfinite(lc)
                    la, lb = lr[mask], lc[mask]
                    dm, p, n = diebold_mariano(la, lb, horizon=cfg["horizon"])
                    d_bar = float((la - lb).mean()) if n else np.nan
                    if np.isnan(p):
                        verdict = "insufficient_data"
                    elif p >= cfg["alpha_sig"]:
                        verdict = f"not_significant (p={p:.3g})"
                    elif dm < 0:
                        verdict = f"{ref} better (p={p:.3g})"
                    else:
                        verdict = f"{comp} better (p={p:.3g})"
                    dm_crop_rows.append({
                        "slice": slice_name, "loss": loss, "crop": crop,
                        "reference": ref, "comparator": comp, "n_obs": n,
                        "mean_loss_ref": round(float(la.mean()), 6) if n else np.nan,
                        "mean_loss_comp": round(float(lb.mean()), 6) if n else np.nan,
                        "delta_loss": round(d_bar, 6),
                        "dm_stat": round(float(dm), 4) if np.isfinite(dm) else np.nan,
                        "p_value": round(float(p), 8) if np.isfinite(p) else np.nan,
                        "verdict": verdict,
                    })
    dm_crop_df = pd.DataFrame(dm_crop_rows)
    dm_crop_csv = output_dir / "dm_by_slice_crop.csv"
    dm_crop_df.to_csv(dm_crop_csv, index=False)
    logger.info(f"  -> {dm_crop_csv} ({len(dm_crop_df)} rows)")

    # ----- pooled_by_slice_country.csv -----
    rows = []
    for slice_name, (lo, hi) in slices.items():
        sdf = pooled[pooled[KEY_YEAR].between(lo, hi)]
        if sdf.empty:
            continue
        for (crop, country), gdf in sdf.groupby(["_crop", KEY_COUNTRY], sort=True):
            for m in models:
                mx = _pooled_metrics(gdf, m)
                rows.append({"slice": slice_name, "year_min": lo, "year_max": hi,
                             "crop": crop, "country": country, "model": m, **mx})
    country_df = pd.DataFrame(rows)
    country_csv = output_dir / "pooled_by_slice_country.csv"
    country_df.to_csv(country_csv, index=False)
    logger.info(f"  -> {country_csv} ({len(country_df)} rows)")

    # ----- dm_winrate_summary.csv (Table C, no ties, across 3 slices x 3 losses) -----
    #   vs Baseline : 1 comparator (AverageYieldModel) x 3 slices x 3 losses = 9 cells
    #   vs ML       : 3 comparators (Ridge/RF/XGB)     x 3 slices x 3 losses = 27 cells
    real_slices = [s for s in slices if s != "pooled_2000_2024"]
    dm_eval = dm_df[dm_df["slice"].isin(real_slices)].copy()
    baseline_group = {"AverageYieldModel"}
    ml_group = {"SklearnRidgeYieldOnly", "SklearnRFYieldOnly", "XGBoostYieldOnly"}

    def _tally(sub: pd.DataFrame) -> dict:
        finite = sub["dm_stat"].notna()
        total_n = int(finite.sum())
        total_wins = int(((sub["dm_stat"] < 0) & finite).sum())
        sig = finite & (sub["p_value"] < cfg["alpha_sig"])
        sig_wins = int(((sub["dm_stat"] < 0) & sig).sum())
        sig_n = int(sig.sum() + ((~sig) & finite).sum())  # same as total_n
        return {"total_wins": total_wins, "total_n": total_n,
                "sig_wins": sig_wins, "sig_n": total_n}

    baseline_rows = dm_eval[dm_eval["comparator"].isin(baseline_group)]
    ml_rows = dm_eval[dm_eval["comparator"].isin(ml_group)]
    win_rows = [
        {"comparison_group": "vs Baseline (AverageYieldModel)", **_tally(baseline_rows)},
        {"comparison_group": "vs ML (Ridge, RF, XGBoost)",      **_tally(ml_rows)},
        {"comparison_group": "Total",                            **_tally(dm_eval)},
    ]
    win_df = pd.DataFrame(win_rows)
    win_csv = output_dir / "dm_winrate_summary.csv"
    win_df.to_csv(win_csv, index=False)
    logger.info(f"  -> {win_csv}\n" + win_df.to_string(index=False))
