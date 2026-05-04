"""Per-year median nRMSE across EU countries for TimesFM_simple + 3 yield-only
baselines, with an OOD boundary at 2020→2021.

Expects benchmark runs from `src.run_benchmark`:
- `results/benchmarks/<in_dist_run>/`      (in-distribution, ≤ 2020)
- `results/benchmarks/<ood_run>/`          (OOD, 2021–2024, --include-ood)

Writes PNG to results/ood_timeline.png by default.

NOTE: The constants RUN_IN_DIST and RUN_OOD below are placeholders — set
them to match the run names you used with src.run_benchmark.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# This file lives in src/, so the repo root is its parent's parent.
REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.config import BENCHMARKS_DIR, RESULTS_ROOT  # noqa: E402

# Override these with your actual run names or pass via CLI.
# Under the new pipeline, a single run with --include-ood already contains
# every year; we pass the same run name twice.
RUN_IN_DIST = "full_all_2025"
RUN_OOD = "full_all_2025"

RUNS = BENCHMARKS_DIR
OUT_PNG = RESULTS_ROOT / "ood_timeline.png"

MODELS = [
    "TimesFM_simple",
    "SklearnRidgeYieldOnly",
    "SklearnRFYieldOnly",
    "XGBoostYieldOnly",
]
COLORS = {
    "TimesFM_simple":        "#d62728",   # red  — highlight
    "SklearnRidgeYieldOnly": "#1f77b4",
    "SklearnRFYieldOnly":    "#2ca02c",
    "XGBoostYieldOnly":      "#ff7f0e",
}
LABEL = {
    "TimesFM_simple":        "TimesFM_simple",
    "SklearnRidgeYieldOnly": "Ridge (yield-only)",
    "SklearnRFYieldOnly":    "Random Forest (yield-only)",
    "XGBoostYieldOnly":      "XGBoost (yield-only)",
}

EU_CODES = "AT BE BG CZ DE DK EE EL ES FI FR HR HU IE IT LT LV NL PL PT RO SE SK".split()


def nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mean = float(np.mean(y_true)) if len(y_true) else np.nan
    if mean <= 0 or np.isnan(mean):
        return np.nan
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    return 100.0 * rmse / mean


def collect_per_year_nrmse(run_name: str) -> pd.DataFrame:
    """Load each per-year CSV under `results/benchmarks/<run_name>/`, compute
    per-(country, year, model) nRMSE, return long-format DataFrame."""
    rows = []
    d = RUNS / run_name
    if not d.exists():
        return pd.DataFrame(rows)
    for crop in ("maize", "wheat"):
        for country in EU_CODES:
            ds = f"{crop}_{country}"
            for csv in sorted(d.glob(f"{ds}_year_*.csv")):
                year = int(csv.stem.rsplit("_", 1)[-1])
                df = pd.read_csv(csv)
                if df.empty or "yield" not in df.columns:
                    continue
                y_true = df["yield"].values
                if np.mean(y_true) <= 0:
                    continue
                for m in MODELS:
                    if m not in df.columns:
                        continue
                    rows.append(
                        {
                            "crop": crop,
                            "country": country,
                            "year": year,
                            "model": m,
                            "nrmse": nrmse(y_true, df[m].values),
                        }
                    )
    return pd.DataFrame(rows)


def main():
    in_dist = collect_per_year_nrmse(RUN_IN_DIST)
    ood = collect_per_year_nrmse(RUN_OOD)
    all_data = pd.concat([in_dist, ood], ignore_index=True)

    if all_data.empty:
        raise RuntimeError("No per-year CSVs found. Did the runs complete?")

    print(f"Rows: in_dist={len(in_dist)}, ood={len(ood)}, total={len(all_data)}")
    print(f"Year range: {all_data['year'].min()}..{all_data['year'].max()}")
    print(f"Models: {sorted(all_data['model'].unique())}")

    # Drop NaN / inf nRMSE (broken rows)
    all_data = all_data.replace([np.inf, -np.inf], np.nan).dropna(subset=["nrmse"])
    # Cap extreme values for display.
    all_data = all_data[all_data["nrmse"] < 500]

    # Median across countries for each (year, model)
    med = (
        all_data.groupby(["year", "model"])["nrmse"].median().reset_index()
    )
    # Also track N countries per year for the legend / tooltip.
    ncountries = (
        all_data.groupby(["year", "model"])["country"].nunique().reset_index()
        .rename(columns={"country": "n_countries"})
    )
    summary = med.merge(ncountries, on=["year", "model"])
    print("\nPer-year summary (first 20 rows):")
    print(summary.sort_values(["year", "model"]).head(20).to_string(index=False))

    # Plot
    fig, ax = plt.subplots(figsize=(11, 6))
    for m in MODELS:
        sub = med[med["model"] == m].sort_values("year")
        if sub.empty:
            continue
        ax.plot(
            sub["year"],
            sub["nrmse"],
            marker="o",
            linewidth=2 if m == "TimesFM_simple" else 1.5,
            markersize=6 if m == "TimesFM_simple" else 4,
            color=COLORS[m],
            label=LABEL[m],
            zorder=3 if m == "TimesFM_simple" else 2,
        )

    # OOD boundary
    ax.axvline(x=2020.5, color="#555555", linestyle="--", linewidth=1.2, alpha=0.85, zorder=1)
    ax.text(
        2020.5 + 0.05, ax.get_ylim()[1] * 0.96 if False else 0.97,
        " ← in-distribution  |  out-of-distribution →",
        transform=ax.get_xaxis_transform(),
        fontsize=9, color="#555555", va="top",
    )

    # OOD shaded region
    yr_max = med["year"].max()
    ax.axvspan(2020.5, yr_max + 0.5, alpha=0.08, color="#d62728", zorder=0)

    ax.set_xlabel("Test year")
    ax.set_ylabel("Median nRMSE across EU countries (%)")
    ax.set_title(
        "Yield-forecasting median nRMSE per year — EU, expanding-window evaluation\n"
        "(in-distribution ≤ 2020; OOD = 2021–2023, evaluated on post-cutoff yield data)"
    )
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", framealpha=0.95)

    # X-ticks every 2 years
    yr_min = int(med["year"].min())
    yr_max = int(med["year"].max())
    ax.set_xticks(range(yr_min, yr_max + 1, 2))
    ax.set_xlim(yr_min - 0.5, yr_max + 0.5)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=160)
    print(f"\n-> wrote {OUT_PNG}")
    # Also save the underlying data for reproducibility
    csv_out = OUT_PNG.with_suffix(".csv")
    summary.to_csv(csv_out, index=False)
    print(f"-> wrote {csv_out}")


if __name__ == "__main__":
    main()
