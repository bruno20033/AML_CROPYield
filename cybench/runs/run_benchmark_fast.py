"""Fast benchmark runner for TimesFM_simple + yield-only baselines.

Imports ``TimesFMModelFast`` (BF16 autocast, larger batch size) and
uses a pickle-cached Dataset loader for resumable LOYO / expanding-
window CV.
"""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from collections import defaultdict

import argparse
import pandas as pd
import torch

from cybench.config import (
    DATASETS,
    PATH_DATA_DIR,
    PATH_RESULTS_DIR,
    KEY_COUNTRY,
    KEY_LOC,
    KEY_YEAR,
    KEY_TARGET,
)

from cybench.datasets._dataset_cache import load_dataset_cached
from cybench.evaluation.eval import (
    evaluate_predictions,
    get_default_metrics,
    prepare_targets_preds,
)
from cybench.models.naive_models import AverageYieldModel
from cybench.models.trend_models import TrendModel
from cybench.models.sklearn_models import SklearnRidge, SklearnRandomForest
from cybench.models.xgboost_model import XGBoostModel

# Guarded NN / residual baselines
try:
    from cybench.models.nn_models import (
        BaselineLSTM,
        BaselineInceptionTime,
        BaselineTransformer,
    )
    from cybench.models.residual_models import (
        RidgeRes,
        RandomForestRes,
        XGBoostRes,
        LSTMRes,
        InceptionTimeRes,
        TransformerRes,
    )
except Exception as _nn_import_err:                                     # noqa: BLE001
    import warnings as _warnings
    _warnings.warn(f"NN/residual baselines unavailable: {_nn_import_err}")
    BaselineLSTM = BaselineInceptionTime = BaselineTransformer = None
    RidgeRes = RandomForestRes = XGBoostRes = None
    LSTMRes = InceptionTimeRes = TransformerRes = None

# ↓ Fast TimesFM_simple variant.
from cybench.models.TimeFM_simple_fast import TimesFMModelFast as _TimesFMModelFast

# Yield-only baselines (lagged yield history only; apples-to-apples vs TimesFM_simple).
from cybench.models.yield_only_models import (
    SklearnRidgeYieldOnly,
    SklearnRandomForestYieldOnly,
    XGBoostYieldOnly,
)


_BASELINE_MODEL_CONSTRUCTORS = {
    "AverageYieldModel": AverageYieldModel,
    "LinearTrend": TrendModel,
    "SklearnRidge": SklearnRidge,
    "RidgeRes": RidgeRes,
    "SklearnRF": SklearnRandomForest,
    "RFRes": RandomForestRes,
    "XGBoostModel": XGBoostModel,
    "XGBoostRes": XGBoostRes,
    "LSTM": BaselineLSTM,
    "LSTMRes": LSTMRes,
    "InceptionTime": BaselineInceptionTime,
    "InceptionTimeRes": InceptionTimeRes,
    "Transformer": BaselineTransformer,
    "TransformerRes": TransformerRes,
    # Fast TimesFM_simple, registered under its original name.
    "TimesFM_simple":  _TimesFMModelFast,
    # Yield-only baselines (only past yields per location; no covariates).
    # Names match the convention already used in upstream run_benchmark.py.
    "SklearnRidgeYieldOnly": SklearnRidgeYieldOnly,
    "SklearnRFYieldOnly":    SklearnRandomForestYieldOnly,
    "XGBoostYieldOnly":      XGBoostYieldOnly,
}

BASELINE_MODELS = [k for k, v in _BASELINE_MODEL_CONSTRUCTORS.items() if v is not None]

_BASELINE_MODEL_INIT_KWARGS = defaultdict(dict)
_BASELINE_MODEL_INIT_KWARGS["TimesFM_simple"] = {"context_years": 10}
# n_lags=10 per user instruction (bumped from upstream CY-Bench default of 5).
_BASELINE_MODEL_INIT_KWARGS["SklearnRidgeYieldOnly"] = {"n_lags": 10}
_BASELINE_MODEL_INIT_KWARGS["SklearnRFYieldOnly"]    = {"n_lags": 10}
_BASELINE_MODEL_INIT_KWARGS["XGBoostYieldOnly"]      = {"n_lags": 10}

NN_MODELS_EPOCHS = 50
_BASELINE_MODEL_FIT_KWARGS = defaultdict(dict)
for _nn in ("LSTM", "LSTMRes", "InceptionTime", "InceptionTimeRes", "Transformer", "TransformerRes"):
    _BASELINE_MODEL_FIT_KWARGS[_nn] = {
        "epochs": NN_MODELS_EPOCHS,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }


def run_benchmark(
    run_name: str,
    model_name: str = None,
    model_constructor: callable = None,
    model_init_kwargs: dict = None,
    model_fit_kwargs: dict = None,
    baseline_models: list = None,
    dataset_name: str = "maize_NL",
    sel_years: list = None,
    nn_models_epochs: int = None,
    eval_scheme: str = "expanding",
    min_train_years: int = 10,
) -> dict:
    baseline_models = baseline_models or BASELINE_MODELS
    assert all(name in BASELINE_MODELS for name in baseline_models)

    model_init_kwargs = model_init_kwargs or {}
    model_fit_kwargs = model_fit_kwargs or {}

    path_results = os.path.join(PATH_RESULTS_DIR, run_name)
    os.makedirs(path_results, exist_ok=True)

    assert model_name not in BASELINE_MODELS, (
        f"Model name {model_name} already occurs in the baseline"
    )

    model_constructors = {k: _BASELINE_MODEL_CONSTRUCTORS[k] for k in baseline_models}

    models_init_kwargs: dict = defaultdict(dict)
    for name in baseline_models:
        models_init_kwargs[name] = dict(_BASELINE_MODEL_INIT_KWARGS[name])

    models_fit_kwargs: dict = defaultdict(dict)
    for name in baseline_models:
        kwargs = dict(_BASELINE_MODEL_FIT_KWARGS[name])
        if "epochs" in kwargs and nn_models_epochs is not None:
            kwargs["epochs"] = nn_models_epochs
        models_fit_kwargs[name] = kwargs

    if model_name is not None:
        assert model_constructor is not None
        model_constructors[model_name] = model_constructor
        models_init_kwargs[model_name] = model_init_kwargs
        models_fit_kwargs[model_name] = model_fit_kwargs

    # Pickle-cached Dataset.load (audit #6).
    dataset = load_dataset_cached(dataset_name)
    all_years = sorted(dataset.years)
    if sel_years is not None:
        assert all(yr in all_years for yr in sel_years)

    assert eval_scheme in {"loyo", "expanding"}, (
        f"Unknown eval_scheme={eval_scheme!r}; expected 'loyo' or 'expanding'"
    )

    sorted_years = sorted(all_years)
    if eval_scheme == "expanding":
        eligible_test_years = sorted_years[min_train_years:]
        if not eligible_test_years:
            print(
                f"  [expanding] Dataset {dataset_name} has only {len(sorted_years)} years "
                f"but min_train_years={min_train_years}. No testable folds."
            )
        if sel_years is None:
            final_test_years = list(eligible_test_years)
        else:
            final_test_years = [y for y in sel_years if y in eligible_test_years]
            skipped = sorted(set(sel_years) - set(final_test_years))
            if skipped:
                print(
                    f"  [expanding] Skipping {skipped} — "
                    f"fewer than {min_train_years} prior years of data."
                )
    else:  # loyo
        final_test_years = list(sel_years) if sel_years is not None else list(sorted_years)

    for test_year in final_test_years:
        if eval_scheme == "expanding":
            i = sorted_years.index(test_year)
            train_years = sorted_years[:i]
        else:  # loyo
            train_years = [y for y in sorted_years if y != test_year]
        test_years = [test_year]
        train_dataset, test_dataset = dataset.split_on_years((train_years, test_years))

        models_init_kwargs["Transformer"] = {
            "seq_len": train_dataset.max_season_window_length,
        }
        models_init_kwargs["TransformerRes"] = {
            "seq_len": train_dataset.max_season_window_length,
        }

        labels = test_dataset.targets()
        model_output = {
            KEY_LOC: [loc_id for loc_id, _ in test_dataset.indices()],
            KEY_YEAR: [year for _, year in test_dataset.indices()],
            KEY_TARGET: labels,
        }

        for mn, mc in model_constructors.items():
            init_kwargs = models_init_kwargs[mn]
            model = mc(**init_kwargs)
            model.fit(train_dataset, **models_fit_kwargs[mn])
            predictions, _ = model.predict(test_dataset)
            model_output[mn] = predictions

        df = pd.DataFrame.from_dict(model_output)
        df[KEY_COUNTRY] = df[KEY_LOC].str[:2]
        df.set_index([KEY_COUNTRY, KEY_LOC, KEY_YEAR], inplace=True)
        df.to_csv(os.path.join(path_results, f"{dataset_name}_year_{test_year}.csv"))

    df_metrics = compute_metrics(run_name, list(model_constructors.keys()))
    return {"df_metrics": df_metrics}


# ---------------------------------------------------------------------------
# Result loading + metric helpers (kept verbatim so downstream tools still
# work — they import from this module's public names).
# ---------------------------------------------------------------------------

def load_results(run_name: str) -> pd.DataFrame:
    path_results = os.path.join(PATH_RESULTS_DIR, run_name)
    files = []
    for f in os.listdir(path_results):
        path = os.path.join(path_results, f)
        if not os.path.isfile(path):
            continue
        if not f.endswith(".csv"):
            continue
        if f.startswith(".") or f.startswith("_") or f == "summary_per_model.csv":
            continue
        try:
            if os.path.getsize(path) == 0:
                continue
        except OSError:
            continue
        files.append(f)
    if not files:
        return pd.DataFrame(columns=[KEY_COUNTRY, KEY_LOC, KEY_YEAR, KEY_TARGET])

    frames = []
    for f in files:
        try:
            frames.append(pd.read_csv(os.path.join(path_results, f)))
        except (pd.errors.EmptyDataError, UnicodeDecodeError, pd.errors.ParserError):
            continue
    if not frames:
        return pd.DataFrame(columns=[KEY_COUNTRY, KEY_LOC, KEY_YEAR, KEY_TARGET])
    df_all = pd.concat(frames, axis=0)
    if KEY_COUNTRY not in df_all.columns:
        df_all[KEY_COUNTRY] = df_all[KEY_LOC].str[:2]
    return df_all


def get_prediction_residuals(run_name: str, model_names: dict) -> pd.DataFrame:
    df_all = load_results(run_name)
    if df_all.empty:
        return df_all
    for model_name, short in model_names.items():
        df_all[short + "_res"] = df_all[model_name] - df_all[KEY_TARGET]
    df_all.set_index([KEY_COUNTRY, KEY_LOC, KEY_YEAR], inplace=True)
    return df_all


def compute_metrics(
    run_name: str,
    model_names: list = None,
    residual: bool = False,
) -> pd.DataFrame:
    df_all = load_results(run_name)
    if df_all.empty:
        return pd.DataFrame(columns=[KEY_COUNTRY, "model", KEY_YEAR])

    rows = []
    for cn in df_all[KEY_COUNTRY].unique():
        df_cn = df_all[df_all[KEY_COUNTRY] == cn]
        y_loc_mean = df_cn.groupby(KEY_LOC)[KEY_TARGET].mean() if residual else None

        for yr in sorted(df_cn[KEY_YEAR].unique()):
            df_yr = df_cn[df_cn[KEY_YEAR] == yr]
            if model_names is None:
                model_names = [
                    c for c in df_yr.columns
                    if c not in (KEY_COUNTRY, KEY_LOC, KEY_YEAR, KEY_TARGET)
                ]
            for mn in model_names:
                y_true, y_pred = prepare_targets_preds(df_yr, mn, y_loc_mean, residual)
                metrics = evaluate_predictions(
                    y_true, y_pred, metrics=get_default_metrics(residual=residual)
                )
                rows.append({KEY_COUNTRY: cn, "model": mn, KEY_YEAR: yr, **metrics})

    df_out = pd.DataFrame(rows)
    df_out.set_index([KEY_COUNTRY, "model", KEY_YEAR], inplace=True)
    return df_out


def run_benchmark_on_all_data() -> None:
    for crop in DATASETS:
        for cn in DATASETS[crop]:
            if os.path.exists(os.path.join(PATH_DATA_DIR, crop, cn)):
                dataset_name = crop + "_" + cn
                run_benchmark(run_name=dataset_name, dataset_name=dataset_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="run_benchmark_fast.py",
        description="Run CY-Bench (fast: BF16, bigbatch, pickle + embed cache)",
    )
    parser.add_argument("-r", "--run-name")
    parser.add_argument("-d", "--dataset-name", required=True)
    parser.add_argument("-m", "--mode")
    parser.add_argument("-y", "--years", nargs="+", type=str, default=None)
    parser.add_argument(
        "--eval-scheme",
        choices=["loyo", "expanding"],
        default="expanding",
        help="Year-split scheme. expanding = train on strictly prior years "
             "(default). loyo = train on all-but-test (legacy CY-Bench).",
    )
    parser.add_argument(
        "--min-train-years",
        type=int,
        default=10,
        help="Expanding-window only: minimum prior years required before a year is testable.",
    )
    args = parser.parse_args()

    dataset_name = args.dataset_name
    run_name = args.run_name or dataset_name

    if args.years is None or [y.lower() for y in args.years] in (["none"], ["all"]):
        args.years = None
    else:
        args.years = [int(y) for y in args.years]
    sel_years = args.years

    if args.mode == "test":
        baseline_models = [
            "AverageYieldModel",
            "LinearTrend",
            "SklearnRidge",
            "RidgeRes",
            "LSTM",
            "LSTMRes",
        ]
        results = run_benchmark(
            run_name=run_name,
            dataset_name=dataset_name,
            baseline_models=baseline_models,
            nn_models_epochs=5,
            eval_scheme=args.eval_scheme,
            min_train_years=args.min_train_years,
        )
    else:
        results = run_benchmark(
            run_name=run_name,
            dataset_name=dataset_name,
            sel_years=sel_years,
            eval_scheme=args.eval_scheme,
            min_train_years=args.min_train_years,
        )

    index_cols = results["df_metrics"].index.names
    df_metrics = results["df_metrics"].reset_index()
    metric_cols = [c for c in df_metrics.columns if c not in index_cols]

    agg_df = df_metrics.groupby("model")[metric_cols].mean().round(3)
    flat_csv = os.path.join(PATH_RESULTS_DIR, run_name, "summary_per_model.csv")
    agg_df.to_csv(flat_csv)

    print(f"\nRun:     {run_name}")
    print(f"Dataset: {dataset_name}")
    print(f"Metrics written to: {flat_csv}\n")
    print(agg_df.to_string())
