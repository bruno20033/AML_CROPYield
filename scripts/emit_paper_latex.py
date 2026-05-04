"""Emit LaTeX table fragments for the paper's Results section.

Reads the per-(slice, crop) and per-(slice, crop, country) CSVs written
by `src/analyses/paper_tables.py` and emits 10 self-contained
`\\begin{table}...\\end{table}` fragments plus an audit file.

Usage
-----
    /opt/anaconda/envs/nlp2025/bin/python scripts/emit_paper_latex.py \\
        --run-name full_all_2025
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import ANALYSIS_DIR  # noqa: E402


SLICE_LABEL = {
    "in_dist_2000_2020":     ("in-distribution", "2000--2020"),
    "ood_release_2021_2023": ("data-release OOD", "2021--2023"),
    "ood_strict_2024":       ("strict post-cutoff OOD", "2024"),
}
SLICE_KEY_TEX = {
    "in_dist_2000_2020":     "indist",
    "ood_release_2021_2023": "oodrelease",
    "ood_strict_2024":       "oodstrict",
}
MODELS_ORDERED = [
    ("TimesFM_simple",        "TimesFM\\_simple",        "tsfm"),
    ("AverageYieldModel",     "AverageYieldModel",       "baseline"),
    ("SklearnRidgeYieldOnly", "SklearnRidgeYieldOnly",   "ml"),
    ("SklearnRFYieldOnly",    "SklearnRFYieldOnly",      "ml"),
    ("XGBoostYieldOnly",      "XGBoostYieldOnly",        "ml"),
]
GROUP_LABELS = {
    "tsfm":     "Foundation Model (Zero-Shot)",
    "baseline": "Baseline",
    "ml":       "Machine Learning",
}


def _fmt(val, precision: int = 2) -> str:
    if pd.isna(val):
        return "---"
    return f"{val:.{precision}f}"


# ---------------------------------------------------------------------------
# Table A — performance by crop (nested columns)
# ---------------------------------------------------------------------------

def _emit_table_a(crop_df: pd.DataFrame, slice_name: str) -> str:
    label, yrange = SLICE_LABEL[slice_name]
    key = SLICE_KEY_TEX[slice_name]
    sdf = crop_df[crop_df["slice"] == slice_name]

    # Determine best per (crop, metric) column.
    best = {}
    for crop in ("maize", "wheat"):
        sub = sdf[sdf["crop"] == crop]
        if sub.empty:
            continue
        for metric, direction in [("nrmse", "min"), ("mape", "min"), ("mae", "min")]:
            vals = sub[["model", metric]].dropna()
            if vals.empty:
                continue
            winner = vals.loc[vals[metric].idxmin(), "model"]
            best[(crop, metric)] = winner

    lines = [
        "\\begin{table}[h]",
        "\\centering",
        "\\footnotesize",
        ("\\caption{Performance by crop on the " + label + " slice ("
         + yrange + "). Reference model (TimesFM\\_simple) highlighted."
         " Bold = best per (crop, metric) column.}"),
        "\\label{tab:A:" + key + "}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        " & \\multicolumn{3}{c}{Maize} & \\multicolumn{3}{c}{Wheat} \\\\",
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
        "Model & nRMSE (\\%) & MAPE (\\%) & MAE (t/ha) & "
        "nRMSE (\\%) & MAPE (\\%) & MAE (t/ha) \\\\",
        "\\midrule",
    ]

    current_group = None
    for model, tex, group in MODELS_ORDERED:
        if group != current_group:
            lines.append("\\multicolumn{7}{l}{\\itshape "
                         + GROUP_LABELS[group] + "} \\\\")
            current_group = group

        row_cells = []
        row_prefix = ""
        if group == "tsfm":
            row_prefix = "\\rowcolor{gray!15} "

        for crop in ("maize", "wheat"):
            sub = sdf[(sdf["crop"] == crop) & (sdf["model"] == model)]
            if sub.empty:
                row_cells.extend(["---", "---", "---"])
                continue
            row = sub.iloc[0]
            for metric in ("nrmse", "mape", "mae"):
                val = row[metric]
                cell = _fmt(val, 2)
                if best.get((crop, metric)) == model:
                    cell = "\\textbf{" + cell + "}"
                row_cells.append(cell)

        lines.append(f"{row_prefix}{tex} & " + " & ".join(row_cells) + " \\\\")
        lines.append("\\addlinespace[2pt]")

    if lines[-1] == "\\addlinespace[2pt]":
        lines.pop()
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Table B — performance by country, per (crop, slice)
# ---------------------------------------------------------------------------

def _emit_table_b(country_df: pd.DataFrame, slice_name: str, crop: str) -> str:
    label, yrange = SLICE_LABEL[slice_name]
    key = SLICE_KEY_TEX[slice_name]
    sdf = country_df[(country_df["slice"] == slice_name)
                     & (country_df["crop"] == crop)]
    if sdf.empty:
        return ""

    # Pivot to (country) x (model) of nRMSE.
    pivot = sdf.pivot_table(
        index="country", columns="model", values="nrmse", aggfunc="first",
    )
    n_pivot = sdf.pivot_table(
        index="country", columns="model", values="n_obs", aggfunc="first",
    )
    # Keep model order consistent.
    display_cols = [m for m, _, _ in MODELS_ORDERED if m in pivot.columns]
    pivot = pivot[display_cols]

    lines = [
        "\\begin{table}[h]",
        "\\centering",
        "\\footnotesize",
        ("\\caption{" + crop.capitalize() + " performance by country on the "
         + label + " slice (" + yrange + "): pooled nRMSE (\\%)."
         " Bold = row minimum.}"),
        "\\label{tab:B:" + crop + ":" + key + "}",
        "\\begin{tabular}{lcccccr}",
        "\\toprule",
        "Country & TSFM & Baseline & Ridge & RF & XGB & $n$ \\\\",
        "\\midrule",
    ]
    for country, row in pivot.iterrows():
        best_col = row.idxmin() if row.notna().any() else None
        cells = []
        for col in display_cols:
            v = row[col]
            cell = _fmt(v, 2) if pd.notna(v) else "---"
            if col == best_col and pd.notna(v):
                cell = "\\textbf{" + cell + "}"
            cells.append(cell)
        n = int(n_pivot.loc[country, display_cols[0]]) if display_cols else 0
        lines.append(f"{country} & " + " & ".join(cells) + f" & {n:,} \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Table C — DM win rates summary (no ties)
# ---------------------------------------------------------------------------

def _emit_table_c(win_df: pd.DataFrame) -> str:
    rows = {r["comparison_group"]: r for _, r in win_df.iterrows()}
    vs_base = rows["vs Baseline (AverageYieldModel)"]
    vs_ml = rows["vs ML (Ridge, RF, XGBoost)"]
    total = rows["Total"]

    lines = [
        "\\begin{table}[h]",
        "\\centering",
        "\\small",
        ("\\caption{Diebold--Mariano test results: TSFM (reference ="
         " TimesFM\\_simple) win rates against each baseline class,"
         " pooled across three temporal slices and three loss functions"
         " (squared, APE, MAE). No tie tolerance; cells are classified by the"
         " sign of the DM statistic. ``Total'' counts directional wins;"
         " ``$p<0.05$'' counts significant wins under the HLN small-sample"
         " corrected test. Baseline group: AverageYieldModel. ML group:"
         " SklearnRidgeYieldOnly, SklearnRFYieldOnly, XGBoostYieldOnly.}"),
        "\\label{tab:C:dm-winrate}",
        "\\begin{tabular}{lcc}",
        "\\toprule",
        " & \\multicolumn{2}{c}{TSFM wins} \\\\",
        "\\cmidrule(lr){2-3}",
        "Comparison & Total & $p < 0.05$ \\\\",
        "\\midrule",
        (f"vs Baseline (AverageYieldModel) & {vs_base['total_wins']}/"
         f"{vs_base['total_n']} & {vs_base['sig_wins']}/{vs_base['sig_n']} \\\\"),
        (f"vs ML (Ridge, RF, XGBoost)      & {vs_ml['total_wins']}/"
         f"{vs_ml['total_n']} & {vs_ml['sig_wins']}/{vs_ml['sig_n']} \\\\"),
        "\\midrule",
        (f"\\textbf{{Total}} & \\textbf{{{total['total_wins']}/"
         f"{total['total_n']}}} & \\textbf{{{total['sig_wins']}/"
         f"{total['sig_n']}}} \\\\"),
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Numbers-for-prose audit
# ---------------------------------------------------------------------------

def _write_audit(
    out_dir: Path, crop_df: pd.DataFrame, win_df: pd.DataFrame,
    dm_by_slice: pd.DataFrame,
) -> None:
    lines = ["# Numbers for prose — audit trail",
             "",
             "All numbers cited in the rewritten Results prose come from the",
             "CSVs under `paper_tables/`. Source trails below.",
             ""]

    for slice_name in ("in_dist_2000_2020", "ood_release_2021_2023", "ood_strict_2024"):
        label, yrange = SLICE_LABEL[slice_name]
        n = int(dm_by_slice[dm_by_slice["slice"] == slice_name]["n_obs"].iloc[0])
        lines.append(f"## {label} ({yrange})")
        lines.append(f"- n_admin_year_predictions = **{n:,}** (dm_by_slice.csv `n_obs`)")
        sdf = crop_df[crop_df["slice"] == slice_name]
        for crop in ("maize", "wheat"):
            csub = sdf[sdf["crop"] == crop]
            if csub.empty:
                continue
            lines.append(f"- {crop.capitalize()}:")
            for _, r in csub.iterrows():
                lines.append(
                    f"  - {r['model']:<25s} n={int(r['n_obs']):>6,}  "
                    f"nRMSE={r['nrmse']:.2f}%  MAPE={r['mape']:.2f}%  "
                    f"MAE={r['mae']:.3f} t/ha  R²={r['r2']:.3f}"
                )
        lines.append("")

    lines.append("## Table C — DM win rates")
    for _, r in win_df.iterrows():
        lines.append(
            f"- {r['comparison_group']}: total={r['total_wins']}/{r['total_n']}, "
            f"p<0.05={r['sig_wins']}/{r['sig_n']}"
        )
    lines.append("")
    (out_dir / "NUMBERS_FOR_PROSE.md").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", required=True)
    p.add_argument("--analysis-root", type=Path, default=ANALYSIS_DIR)
    args = p.parse_args()

    src_dir = args.analysis_root / args.run_name / "paper_tables"
    if not src_dir.is_dir():
        sys.exit(f"ERROR: {src_dir} does not exist — run src.analysis paper_tables first.")

    crop_df = pd.read_csv(src_dir / "pooled_by_slice_crop.csv")
    country_df = pd.read_csv(src_dir / "pooled_by_slice_country.csv")
    win_df = pd.read_csv(src_dir / "dm_winrate_summary.csv")
    dm_df = pd.read_csv(src_dir / "dm_by_slice.csv")

    out_dir = args.analysis_root / args.run_name / "paper_latex"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Table A × 3 slices
    for slice_name in SLICE_LABEL:
        tex = _emit_table_a(crop_df, slice_name)
        (out_dir / f"tab_A_{SLICE_KEY_TEX[slice_name]}.tex").write_text(tex)

    # Table B × 6 (crop × slice)
    for slice_name in SLICE_LABEL:
        for crop in ("maize", "wheat"):
            tex = _emit_table_b(country_df, slice_name, crop)
            if tex:
                (out_dir / f"tab_B_{crop}_{SLICE_KEY_TEX[slice_name]}.tex"
                 ).write_text(tex)

    # Table C
    (out_dir / "tab_C_summary.tex").write_text(_emit_table_c(win_df))

    # Audit file
    _write_audit(out_dir, crop_df, win_df, dm_df)

    print(f"Wrote LaTeX fragments to {out_dir}")
    for f in sorted(out_dir.glob("*.tex")):
        print(f"  {f.name}")
    print(f"  NUMBERS_FOR_PROSE.md")


if __name__ == "__main__":
    main()
