"""
Country-level paired hypothesis test for the robustness check (full CY-Bench
with covariates). Each (crop, country) pair contributes one paired observation:
TimesFM_simple per-country median metric vs. baseline per-country median metric.

Squared column = nRMSE (%), APE column = MAPE (%). Paired t-test over the
country-level differences (one-sided is implicit; we report two-sided p as in
the slice tables).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/home/sant6886/cybench")
TIMESFM_CSV = ROOT / "AgML-CY-Bench/my_results/run_2026_04_18/01_timesfm_results.csv"
BASELINES_MD = ROOT / "AgML-CY-Bench/results_baselines/tables/tables_aug2024.md"

BASELINES = ["SklearnRidge", "SklearnRF", "LSTM", "InceptionTime"]
LABELS = {
    "SklearnRidge": "Ridge",
    "SklearnRF": "Random Forest",
    "LSTM": "LSTM",
    "InceptionTime": "InceptionTime",
}


def parse_baseline_md(path: Path) -> dict[tuple[str, str], pd.DataFrame]:
    """Return {(crop, metric): DataFrame[country -> model -> value]}."""
    text = path.read_text()
    if text.startswith("## "):
        text = text[3:]
    blocks = re.split(r"\n## ", text)
    out: dict[tuple[str, str], pd.DataFrame] = {}
    for block in blocks:
        m = re.match(r"(\w+) (\w+)", block)
        if not m:
            continue
        crop, metric = m.group(1), m.group(2)
        if crop not in {"maize", "wheat"} or metric not in {"normalized_rmse", "mape", "r2"}:
            continue
        rows = re.findall(r"^\| (\w+) \| (\w+) \|(.+)$", block, re.MULTILINE)
        if not rows:
            continue
        header_line = next(
            line for line in block.splitlines()
            if line.startswith("| crop | country |")
        )
        cols = [c.strip() for c in header_line.strip("|").split("|")][2:]
        records = []
        for r_crop, country, vals in rows:
            if r_crop != crop:
                continue
            cells = [c.strip() for c in vals.strip().strip("|").split("|")]
            if len(cells) != len(cols):
                continue
            row = {"country": country}
            for col, cell in zip(cols, cells):
                v = re.sub(r"\*\*(.+?)\*\*", r"\1", cell)
                v = re.sub(r"\*(.+?)\*", r"\1", v)
                row[col] = np.nan if v == "TBU" else float(v)
            records.append(row)
        df = pd.DataFrame(records).set_index("country")
        out[(crop, metric)] = df
    return out


def load_timesfm() -> pd.DataFrame:
    df = pd.read_csv(TIMESFM_CSV)
    df = df[df.model == "TimesFM_simple"][["crop", "country_code", "normalized_rmse", "mape"]]
    df["mape"] = df["mape"] * 100
    return df.rename(columns={"country_code": "country"}).set_index(["crop", "country"])


def fmt_p(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return f"{p:.3f}"


def paired_test(diffs: np.ndarray) -> tuple[float, float, float, int]:
    diffs = diffs[np.isfinite(diffs)]
    n = len(diffs)
    if n < 2:
        return np.nan, np.nan, np.nan, n
    t_stat, p_two = stats.ttest_rel(diffs, np.zeros_like(diffs))
    return float(np.mean(diffs)), float(t_stat), float(p_two), n


def main() -> None:
    tsfm = load_timesfm()
    baselines = parse_baseline_md(BASELINES_MD)

    rows = []
    for slice_name, crop_filter in [
        ("Pooled", ["maize", "wheat"]),
        ("Maize",  ["maize"]),
        ("Wheat",  ["wheat"]),
    ]:
        for baseline in BASELINES:
            for metric_label, base_key in [("Squared", "normalized_rmse"), ("APE", "mape")]:
                tsfm_metric = "normalized_rmse" if base_key == "normalized_rmse" else "mape"
                diffs_all = []
                for crop in crop_filter:
                    base_nrmse = baselines[(crop, "normalized_rmse")]
                    base_mape = baselines[(crop, "mape")]
                    if baseline not in base_nrmse.columns or baseline not in base_mape.columns:
                        continue
                    for country in base_nrmse.index:
                        nrmse_b = base_nrmse[baseline].get(country, np.nan)
                        mape_b = base_mape[baseline].get(country, np.nan)
                        if not (np.isfinite(nrmse_b) and np.isfinite(mape_b)):
                            continue
                        try:
                            tsfm_val = tsfm.loc[(crop, country), tsfm_metric]
                        except KeyError:
                            continue
                        base_val_use = nrmse_b if base_key == "normalized_rmse" else mape_b
                        diffs_all.append(tsfm_val - base_val_use)
                mean_diff, t_stat, p_val, n = paired_test(np.asarray(diffs_all))
                rows.append({
                    "slice": slice_name,
                    "comparator": LABELS[baseline],
                    "metric": metric_label,
                    "n": n,
                    "mean_diff": mean_diff,
                    "t_stat": t_stat,
                    "p_value": p_val,
                    "marker": fmt_p(p_val) if np.isfinite(p_val) else "n/a",
                })

    df = pd.DataFrame(rows)
    print("\n=== Detailed results ===")
    print(df.to_string(index=False))

    print("\n=== Summary table (rows=comparator, cols=Pooled-Sq, Pooled-APE, Maize-Sq, Maize-APE, Wheat-Sq, Wheat-APE) ===")
    pivot = df.pivot_table(index="comparator", columns=["slice", "metric"], values="marker", aggfunc="first")
    pivot = pivot.reindex(columns=pd.MultiIndex.from_product(
        [["Pooled", "Maize", "Wheat"], ["Squared", "APE"]]))
    pivot = pivot.reindex(index=[LABELS[b] for b in BASELINES])
    print(pivot.to_string())

    print("\n=== Sample sizes (rows=comparator, cols=Pooled-Sq, Pooled-APE, Maize-Sq, Maize-APE, Wheat-Sq, Wheat-APE) ===")
    npiv = df.pivot_table(index="comparator", columns=["slice", "metric"], values="n", aggfunc="first")
    npiv = npiv.reindex(columns=pd.MultiIndex.from_product(
        [["Pooled", "Maize", "Wheat"], ["Squared", "APE"]]))
    npiv = npiv.reindex(index=[LABELS[b] for b in BASELINES])
    print(npiv.to_string())


if __name__ == "__main__":
    main()
