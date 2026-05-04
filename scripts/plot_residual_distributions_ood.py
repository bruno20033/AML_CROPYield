"""
Diagnostic plot: TimesFM_simple vs SklearnRFYieldOnly residual distributions
on the OOD 2021-2023 slice.

Hypothesis: TimesFM has lower median |residual| but heavier tails, which would
explain why DM rejects under APE (p=0.0094) but not squared error (p=0.125)
for Random Forest -- squared error's quadratic penalty amplifies the few
large TimesFM misses.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BENCH_DIR = Path("/home/sant6886/cybench/timesfm_benchmarking_fixed/results/benchmarks/full_all_2025")
OUT_PNG = Path("/home/sant6886/cybench/timesfm_benchmarking_fixed/results/analysis/full_all_2025/paper_tables/timesfm_vs_rf_residual_distribution.png")
OOD_YEARS = {2021, 2022, 2023}
TARGET = "yield"
MODELS = ("TimesFM_simple", "SklearnRFYieldOnly")
COLORS = {"TimesFM_simple": "#d1495b", "SklearnRFYieldOnly": "#2e4057"}
LABELS = {"TimesFM_simple": "TimesFM", "SklearnRFYieldOnly": "Random Forest"}

frames = []
for csv in sorted(BENCH_DIR.glob("*_year_*.csv")):
    year = int(csv.stem.rsplit("_", 1)[-1])
    if year not in OOD_YEARS:
        continue
    df = pd.read_csv(csv)
    if not {TARGET, *MODELS}.issubset(df.columns):
        continue
    frames.append(df[["adm_id", "year", TARGET, *MODELS]])

data = pd.concat(frames, ignore_index=True).dropna(subset=[TARGET, *MODELS])
print(f"Loaded {len(data)} OOD observations from {len(frames)} files")

resid = {m: (data[m] - data[TARGET]).to_numpy() for m in MODELS}
abs_resid = {m: np.abs(r) for m, r in resid.items()}

stats_rows = []
for m in MODELS:
    r = abs_resid[m]
    stats_rows.append({
        "model": LABELS[m],
        "median": np.median(r),
        "mean": np.mean(r),
        "p90": np.percentile(r, 90),
        "p95": np.percentile(r, 95),
        "p99": np.percentile(r, 99),
        "max": r.max(),
        "mean_sq": np.mean(r ** 2),
    })
stats_df = pd.DataFrame(stats_rows)
print(stats_df.to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

ax = axes[0]
xlim = np.percentile(np.concatenate([resid[m] for m in MODELS]), [1, 99])
bins = np.linspace(xlim[0], xlim[1], 60)
for m in MODELS:
    ax.hist(np.clip(resid[m], xlim[0], xlim[1]), bins=bins, alpha=0.45,
            color=COLORS[m], label=LABELS[m], density=True)
ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
ax.set_xlabel("Residual (predicted - observed, t/ha)")
ax.set_ylabel("Density")
ax.set_title("(a) Residual distribution\n(clipped at 1st/99th pct)")
ax.legend(frameon=False)

ax = axes[1]
parts = ax.boxplot(
    [abs_resid[m] for m in MODELS],
    labels=[LABELS[m] for m in MODELS],
    showfliers=True, patch_artist=True, widths=0.5,
)
for patch, m in zip(parts["boxes"], MODELS):
    patch.set_facecolor(COLORS[m])
    patch.set_alpha(0.6)
ax.set_yscale("log")
ax.set_ylabel("|Residual| (t/ha, log scale)")
ax.set_title("(b) Absolute residuals\n(log scale, fliers shown)")

ax = axes[2]
for m in MODELS:
    sorted_r = np.sort(abs_resid[m])
    ccdf = 1.0 - np.arange(1, len(sorted_r) + 1) / len(sorted_r)
    ax.plot(sorted_r, ccdf, color=COLORS[m], label=LABELS[m], linewidth=1.6)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("|Residual| (t/ha)")
ax.set_ylabel("P(|residual| > x)")
ax.set_title("(c) Tail of |residual|\n(log-log CCDF)")
ax.legend(frameon=False)
ax.grid(True, which="both", linewidth=0.3, alpha=0.5)

table_text = (
    "                  median    mean    p90     p95     p99     max     mean_sq\n"
    + "\n".join(
        f"{r['model']:<14}  "
        f"{r['median']:>6.3f}  {r['mean']:>6.3f}  {r['p90']:>6.3f}  "
        f"{r['p95']:>6.3f}  {r['p99']:>6.3f}  {r['max']:>6.2f}  {r['mean_sq']:>6.3f}"
        for r in stats_rows
    )
)
fig.suptitle(
    f"TimesFM vs Random Forest residuals — OOD 2021-2023 (n={len(data)})\n"
    f"DM test: APE rejects (p=0.0094), squared error does not (p=0.125)",
    fontsize=11,
)
fig.text(0.5, -0.04, table_text, ha="center", family="monospace", fontsize=9)

fig.tight_layout(rect=[0, 0.02, 1, 0.93])
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
print(f"Saved: {OUT_PNG}")
