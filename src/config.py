"""Central config for the refactored pipeline.

Paths default to /scratch but every value is overridable via env vars or
CLI flags on the individual scripts.
"""
from __future__ import annotations

import os
from pathlib import Path

# ------------------------------------------------------------------------
# Repo root (this file's parent's parent)
# ------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent

# ------------------------------------------------------------------------
# Data root (consolidated yield tree built by scripts/fetch_data.py)
# ------------------------------------------------------------------------

DATA_ROOT = Path(os.environ.get(
    "CYBENCH_DATA_ROOT",
    "/scratch/sant6886/timesfm_benchmarking_data",
))

YIELD_DIR = DATA_ROOT / "yield"
REFERENCE_DIR = DATA_ROOT / "reference"
DATA_MANIFEST = DATA_ROOT / "manifest.json"

# ------------------------------------------------------------------------
# Results root
# ------------------------------------------------------------------------

RESULTS_ROOT = Path(os.environ.get(
    "CYBENCH_RESULTS_ROOT",
    str(REPO_ROOT / "results"),
))

BENCHMARKS_DIR = RESULTS_ROOT / "benchmarks"
ANALYSIS_DIR = RESULTS_ROOT / "analysis"
HYPOTHESIS_DIR = RESULTS_ROOT / "hypothesis_tests"

# ------------------------------------------------------------------------
# Baseline tables (published markdown tables from CY-Bench paper)
# ------------------------------------------------------------------------

BASELINE_TABLES_DIR = REPO_ROOT / "results_baselines" / "tables"
DEFAULT_BASELINE_TABLE = "tables_march2025_v1_8.md"

# ------------------------------------------------------------------------
# Model defaults
# ------------------------------------------------------------------------

# Yield-only baselines use 10 lagged past yields (per user instruction).
DEFAULT_N_LAGS = 10

# TimesFM_simple context length (years of past yield fed to the foundation model).
DEFAULT_TIMESFM_CONTEXT_YEARS = 10

# Expanding-window CV: a year is eligible for testing only if at least
# this many prior years of training data are available.
DEFAULT_MIN_TRAIN_YEARS = 10

# Default models run by src/run_benchmark.py.
DEFAULT_MODELS = [
    "TimesFM_simple",
    "SklearnRidgeYieldOnly",
    "SklearnRFYieldOnly",
    "XGBoostYieldOnly",
]
