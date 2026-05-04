"""Script 3 — Diebold-Mariano significance testing.

Given a benchmark run produced by `src.run_benchmark` (per-year prediction
CSVs under `results/benchmarks/<run_name>/`), this script:

    1. Pools all (admin-region, year) predictions across the run.
    2. For each pair (reference-model, comparator-model), computes the
       Diebold-Mariano (1995) test statistic with Newey-West HAC variance
       and the Harvey-Leybourne-Newbold (1997) small-sample correction.
    3. Writes `results/hypothesis_tests/<run_name>/dm_{squared,ape}.csv`
       with per-comparator n_obs, mean loss diff, DM statistic, p-value,
       and verdict.

Loss functions:
- `squared` — classical MSE-based DM.
- `ape`     — absolute percentage error (matches Hussein & Colson 2026).

NEGATIVE DM statistic -> reference model has LOWER loss (reference wins).
POSITIVE                -> comparator wins.

Usage
-----
    python -m src.hypothesis_testing --run-name eu_v1
    python -m src.hypothesis_testing --run-name eu_v1 \\
        --reference TimesFM_simple \\
        --comparators SklearnRidgeYieldOnly SklearnRFYieldOnly XGBoostYieldOnly \\
        --loss both

References:
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy.
  *Journal of Business & Economic Statistics*, 13(3), 253-263.
- Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of
  prediction mean squared errors. *International Journal of Forecasting*,
  13(2), 281-291.
- Hussein, M., & Colson, G. (2026). The Promise of Time-Series Foundation
  Models for Agricultural Forecasting. arXiv:2601.06371.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy import stats as _stats
except ImportError as e:  # defensive — scipy is a standard dep of the env
    raise RuntimeError("scipy is required for dm_test.py. pip install scipy") from e

# Resolve repo root: script lives in src/, so the repo root is its parent's parent.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import BENCHMARKS_DIR, HYPOTHESIS_DIR  # noqa: E402
from src.country_groups import classify_country  # noqa: E402
from src.logging_config import emit_header, finalize_manifest, get_logger  # noqa: E402


# ---------------------------------------------------------------------------
# Core statistics
# ---------------------------------------------------------------------------

def diebold_mariano(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    horizon: int = 1,
) -> tuple[float, float, int]:
    """One-sample Diebold-Mariano test with HAC variance and HLN correction.

    Parameters
    ----------
    loss_a, loss_b : 1-D arrays of per-observation losses for models A and B.
                     Must already be aligned (same length, same observation ordering).
                     NaN or inf values are dropped jointly.
    horizon        : Forecast horizon. For 1-step-ahead (LOYO/expanding on
                     annual yields), use ``horizon=1``. Larger horizons widen
                     the HAC bandwidth. The Diebold-Mariano bandwidth convention
                     is h-1 covariance terms, so horizon=1 reduces to sample
                     variance.

    Returns
    -------
    (dm_stat, p_value, n_obs) where
        dm_stat  — DM test statistic after HLN small-sample correction.
                   Negative => model A wins; positive => model B wins.
        p_value  — Two-sided p-value under t_{n_obs - 1}.
        n_obs    — Effective sample size (after NaN/inf drops).

    Returns ``(nan, nan, 0)`` if the effective sample is too small (<4) or
    the variance estimate collapses to zero.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")

    la = np.asarray(loss_a, dtype=float)
    lb = np.asarray(loss_b, dtype=float)
    if la.shape != lb.shape:
        raise ValueError(
            f"loss arrays must have same shape; got {la.shape} vs {lb.shape}"
        )
    d = la - lb
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 4:
        return float("nan"), float("nan"), n

    d_bar = float(d.mean())

    # HAC variance estimator: var = gamma_0 + 2 * sum_{k=1..h-1} gamma_k
    gamma_0 = float(np.var(d, ddof=0))
    variance = gamma_0
    for k in range(1, horizon):
        if k >= n:
            break
        gamma_k = float(np.cov(d[k:], d[:-k], ddof=0)[0, 1])
        variance += 2.0 * gamma_k
    if not np.isfinite(variance) or variance <= 0.0:
        return float("nan"), float("nan"), n

    se = (variance / n) ** 0.5
    if se <= 0.0 or not np.isfinite(se):
        return float("nan"), float("nan"), n

    # Guard against numerically-degenerate case: if the standard error is
    # many orders of magnitude smaller than the mean difference, the test is
    # effectively undefined (e.g. all d_i are identical up to floating-point
    # noise). A naive DM = d_bar / se would blow up to ~1e16.
    # Require SE to be non-trivially positive in a relative sense.
    abs_d_bar = abs(d_bar)
    if abs_d_bar > 0 and se < abs_d_bar * 1e-10:
        return float("nan"), float("nan"), n
    # Also guard against absolute-tiny SE that yields ridiculous |DM|.
    if se < 1e-12:
        return float("nan"), float("nan"), n

    dm_raw = d_bar / se

    # Harvey-Leybourne-Newbold small-sample correction.
    # Multiplier scales DM down for small n and large horizon.
    hln_num = n + 1 - 2 * horizon + horizon * (horizon - 1) / n
    if hln_num <= 0:
        return float("nan"), float("nan"), n
    hln = (hln_num / n) ** 0.5
    dm_stat = dm_raw * hln

    # Reference distribution: t with n-1 degrees of freedom (HLN convention).
    p_value = 2.0 * (1.0 - _stats.t.cdf(abs(dm_stat), df=n - 1))
    return float(dm_stat), float(p_value), int(n)


# ---------------------------------------------------------------------------
# Loss function
# ---------------------------------------------------------------------------

def _point_loss(y_true: np.ndarray, y_pred: np.ndarray, kind: str) -> np.ndarray:
    """Per-observation loss; returns a 1-D array of finite values.

    Non-finite losses (NaN prediction, y_true <= 0 for APE, etc.) are masked
    to NaN so they can be dropped later.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if kind == "squared":
        loss = (y_true - y_pred) ** 2
    elif kind == "ape":
        # APE is 100 * |err| / y_true; undefined for y_true <= 0.
        with np.errstate(divide="ignore", invalid="ignore"):
            loss = 100.0 * np.abs((y_true - y_pred) / y_true)
        loss = np.where(y_true > 0, loss, np.nan)
    elif kind == "mae":
        loss = np.abs(y_true - y_pred)
    else:
        raise ValueError(f"unknown loss kind {kind!r}; expected 'squared', 'ape' or 'mae'")
    loss = np.where(np.isfinite(loss), loss, np.nan)
    return loss


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def _iter_prediction_csvs(run_dir: Path, dataset: str) -> list[Path]:
    """List per-year CSVs for a given dataset under the run directory.

    New flat layout (results/benchmarks/<run_name>/<dataset>_year_YYYY.csv).
    """
    if not run_dir.is_dir():
        return []
    return sorted(run_dir.glob(f"{dataset}_year_*.csv"))


def _load_long_predictions(
    datasets: list[str],
    run_dir: Path,
    required_models: list[str] | None = None,
) -> pd.DataFrame:
    """Load all per-year CSVs into one long DataFrame.

    Returns columns: ``crop, country, adm_id, year, yield, <model_1>, ...``.
    Rows with non-finite or non-positive ``yield`` are dropped.

    If ``required_models`` is provided, only rows where all of them are
    non-NaN get returned (i.e. complete-case analysis). This guarantees the
    downstream DM test sees pairs of comparable losses.
    """
    frames: list[pd.DataFrame] = []
    for ds in datasets:
        crop, country = (ds.split("_", 1) + [""])[:2]
        for csv in _iter_prediction_csvs(run_dir, ds):
            try:
                df = pd.read_csv(csv)
            except (pd.errors.EmptyDataError, OSError) as e:
                print(f"  WARN: could not read {csv}: {e}", file=sys.stderr)
                continue
            if df.empty:
                continue
            if "yield" not in df.columns:
                continue
            # Admin-region column might be called adm_id or absent; handle both.
            for col in ("crop", "country", "adm_id", "country_code"):
                pass  # we just document the possibilities; selection below
            df = df.copy()
            df["_dataset"] = ds
            df["_crop"] = crop
            df["_country"] = country
            if "year" not in df.columns:
                try:
                    df["year"] = int(csv.stem.rsplit("_", 1)[-1])
                except ValueError:
                    continue
            frames.append(df)

    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)
    out = out[np.isfinite(out["yield"]) & (out["yield"] > 0)].reset_index(drop=True)

    if required_models:
        missing = [m for m in required_models if m not in out.columns]
        if missing:
            print(
                f"  WARN: models {missing} not present in any CSV under "
                f"{run_dir}. Dropping them.",
                file=sys.stderr,
            )
            required_models = [m for m in required_models if m in out.columns]
        if required_models:
            mask = np.all(
                [np.isfinite(out[m].values) for m in required_models], axis=0,
            )
            out = out[mask].reset_index(drop=True)
    return out


def _autodiscover_models(long_df: pd.DataFrame) -> list[str]:
    """Heuristically find prediction columns in the loaded long frame.

    Excludes the known index / metadata columns. A model column must have at
    least one finite numeric value across the frame.
    """
    reserved = {
        "crop", "country", "country_code", "adm_id", "year", "yield",
        "_dataset", "_crop", "_country",
    }
    candidates = []
    for c in long_df.columns:
        if c in reserved:
            continue
        if not np.issubdtype(long_df[c].dtype, np.number):
            continue
        if not long_df[c].notna().any():
            continue
        candidates.append(c)
    return candidates


# ---------------------------------------------------------------------------
# Pairwise DM aggregation
# ---------------------------------------------------------------------------

def compute_dm_matrix(
    long_df: pd.DataFrame,
    reference: str,
    comparators: list[str],
    loss: str = "squared",
    horizon: int = 1,
    alpha_sig: float = 0.05,
) -> pd.DataFrame:
    """Pairwise DM test: reference model vs each comparator.

    Parameters
    ----------
    long_df     : Long-format DataFrame from ``_load_long_predictions``.
    reference   : Column name of the reference model (e.g. TimesFM_simple).
    comparators : Column names to test against the reference.
    loss        : "squared" or "ape".
    horizon     : Forecast horizon for HAC bandwidth. Typically 1.
    alpha_sig   : Significance threshold for the human-readable verdict.

    Returns
    -------
    DataFrame with one row per comparator and columns:
        comparator, n_obs, mean_loss_ref, mean_loss_comp, mean_loss_diff,
        dm_stat, p_value, verdict.
    """
    if reference not in long_df.columns:
        raise KeyError(f"reference model {reference!r} not in long_df columns")

    y_true = long_df["yield"].values
    loss_ref = _point_loss(y_true, long_df[reference].values, loss)

    rows = []
    for m in comparators:
        if m not in long_df.columns:
            rows.append(
                {
                    "comparator": m,
                    "n_obs": 0,
                    "mean_loss_ref": float("nan"),
                    "mean_loss_comp": float("nan"),
                    "mean_loss_diff": float("nan"),
                    "dm_stat": float("nan"),
                    "p_value": float("nan"),
                    "verdict": "missing_column",
                }
            )
            continue
        loss_m = _point_loss(y_true, long_df[m].values, loss)
        mask = np.isfinite(loss_ref) & np.isfinite(loss_m)
        la, lb = loss_ref[mask], loss_m[mask]
        dm, p, n = diebold_mariano(la, lb, horizon=horizon)

        if n == 0:
            mean_ref = float("nan")
            mean_comp = float("nan")
            mean_diff = float("nan")
        else:
            mean_ref = float(la.mean())
            mean_comp = float(lb.mean())
            mean_diff = mean_ref - mean_comp

        if not np.isfinite(p):
            verdict = "insufficient_data"
        elif p >= alpha_sig:
            verdict = f"not_significant (p={p:.3g})"
        elif dm < 0:
            verdict = f"{reference} better (p={p:.3g})"
        else:
            verdict = f"{m} better (p={p:.3g})"

        rows.append(
            {
                "comparator": m,
                "n_obs": n,
                "mean_loss_ref": mean_ref,
                "mean_loss_comp": mean_comp,
                "mean_loss_diff": mean_diff,
                "dm_stat": dm,
                "p_value": p,
                "verdict": verdict,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Pretty printing
# ---------------------------------------------------------------------------

def _format_table(dm_df: pd.DataFrame, loss: str) -> str:
    if dm_df.empty:
        return "  (no results)"
    # Select + reorder columns for display.
    show = dm_df[
        ["comparator", "n_obs", "mean_loss_ref", "mean_loss_comp",
         "mean_loss_diff", "dm_stat", "p_value", "verdict"]
    ].copy()
    # Round numeric columns for readability.
    for col in ("mean_loss_ref", "mean_loss_comp", "mean_loss_diff", "dm_stat"):
        show[col] = show[col].round(4)
    show["p_value"] = show["p_value"].round(5)
    rename = {
        "comparator":    "comparator",
        "n_obs":         "n",
        "mean_loss_ref": f"mean_{loss}_ref",
        "mean_loss_comp": f"mean_{loss}_comp",
        "mean_loss_diff": "Δloss (ref−comp)",
        "dm_stat":       "DM_stat",
        "p_value":       "p_value",
        "verdict":       "verdict",
    }
    show = show.rename(columns=rename)
    return show.to_string(index=False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--run-name",
        required=True,
        help="Benchmark run ID. Reads CSVs from results/benchmarks/<run_name>/.",
    )
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        default=BENCHMARKS_DIR,
        help=f"Root where benchmark CSVs live (default: {BENCHMARKS_DIR}).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Datasets to include. Default: all <dataset>_year_*.csv files found under the run.",
    )
    parser.add_argument(
        "--reference",
        default="TimesFM_simple",
        help="Reference model column name. Default: TimesFM_simple.",
    )
    parser.add_argument(
        "--comparators",
        nargs="+",
        default=[
            "SklearnRidgeYieldOnly",
            "SklearnRFYieldOnly",
            "XGBoostYieldOnly",
        ],
        help="Columns to compare against the reference. Default: the three yield-only baselines.",
    )
    parser.add_argument(
        "--auto-discover",
        action="store_true",
        help="Auto-detect all numeric prediction columns (ignores --comparators).",
    )
    parser.add_argument(
        "--loss",
        choices=["squared", "ape", "mae", "both", "all"],
        default="both",
        help="Loss function. 'both' = squared + ape (legacy default); "
             "'all' = squared + ape + mae.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=1,
        help="Forecast horizon for HAC bandwidth. Default: 1.",
    )
    parser.add_argument(
        "--alpha-sig",
        type=float,
        default=0.05,
        help="Significance threshold. Default: 0.05.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=HYPOTHESIS_DIR,
        help=f"Output root (default: {HYPOTHESIS_DIR}).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-dataset status messages.",
    )
    args = parser.parse_args()

    run_dir = args.benchmark_root / args.run_name
    if not run_dir.is_dir():
        parser.error(f"--run-name {args.run_name!r}: directory {run_dir} not found. "
                     "Run src.run_benchmark first.")

    # Auto-discover datasets from the benchmark dir if not explicit.
    if args.datasets is None:
        args.datasets = sorted({p.name.split("_year_", 1)[0] for p in run_dir.glob("*_year_*.csv")})
    if not args.datasets:
        parser.error(f"No per-year CSVs found in {run_dir}.")

    args.output_root.mkdir(parents=True, exist_ok=True)
    logger = get_logger("hypothesis_testing", args.run_name, args.output_root)

    # Emit header with scope
    crops = sorted({d.split("_", 1)[0] for d in args.datasets})
    countries = sorted({d.split("_", 1)[1] for d in args.datasets})
    out_dir = args.output_root / args.run_name

    manifest = emit_header(
        logger, "hypothesis_testing", args.run_name, args.output_root,
        countries=countries, crops=crops, year_range=None,
        models=[args.reference] + list(args.comparators),
        extra={
            "benchmark_dir": str(run_dir),
            "loss": args.loss,
            "horizon": args.horizon,
            "alpha_sig": args.alpha_sig,
            "n_datasets": len(args.datasets),
        },
        repo_root=_REPO_ROOT,
    )

    long_df = _load_long_predictions(args.datasets, run_dir, required_models=None)
    if long_df.empty:
        logger.error(f"No per-year CSVs found in {run_dir}.")
        sys.exit(2)

    if args.reference not in long_df.columns:
        logger.error(
            f"reference model {args.reference!r} not found. "
            f"Available numeric columns: {sorted(_autodiscover_models(long_df))}"
        )
        sys.exit(2)

    if args.auto_discover:
        comparators = [c for c in _autodiscover_models(long_df) if c != args.reference]
        if not comparators:
            logger.error("auto-discovery found no other numeric columns.")
            sys.exit(2)
        logger.info(f"[auto-discover] comparators: {comparators}")
    else:
        comparators = list(args.comparators)

    n_total = len(long_df)
    n_datasets = long_df["_dataset"].nunique() if "_dataset" in long_df else "?"
    logger.info(f"Loaded {n_total:,} admin-region-year predictions across {n_datasets} datasets.")

    if args.loss == "both":
        losses_to_run = ["squared", "ape"]
    elif args.loss == "all":
        losses_to_run = ["squared", "ape", "mae"]
    else:
        losses_to_run = [args.loss]

    for loss in losses_to_run:
        dm_df = compute_dm_matrix(
            long_df,
            reference=args.reference,
            comparators=comparators,
            loss=loss,
            horizon=args.horizon,
            alpha_sig=args.alpha_sig,
        )
        logger.info("=" * 72)
        logger.info(f"  Diebold-Mariano (reference={args.reference}, loss={loss}, "
                    f"horizon={args.horizon}, alpha={args.alpha_sig})")
        logger.info("=" * 72)
        logger.info("\n" + _format_table(dm_df, loss))

        csv_path = out_dir / f"dm_{loss}.csv"
        dm_df.to_csv(csv_path, index=False)
        logger.info(f"  -> {csv_path}")

    finalize_manifest(manifest, comparators=comparators)


if __name__ == "__main__":
    main()
