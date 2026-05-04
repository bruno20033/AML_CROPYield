# TimesFM vs Yield-Only Baselines — Subnational Crop-Yield Forecasting

Refactored extraction of the TimesFM-vs-baselines analysis from [AgML-CY-Bench](https://github.com/WUR-AI/AgML-CY-Bench). Evaluates Google's [TimesFM](https://github.com/google-research/timesfm) foundation model (zero-shot, yield-history only) against three classical yield-only baselines on EU + AU + US subnational yield data.

## What is compared

| Group | Models | Inputs |
|---|---|---|
| TimesFM | `TimesFM_simple` (10-year context, zero-shot) | past yield only |
| Yield-only baselines | `SklearnRidgeYieldOnly`, `SklearnRFYieldOnly`, `XGBoostYieldOnly` (**`n_lags=10`**) | past yield only |
| Optional: published baselines | from `results_baselines/tables/*.md` | covariate-using (weather, NDVI, soil moisture, …) |

The robustness check using the covariate-using published baselines (third row) is documented in the [**Robustness check (Dataset 2)**](#robustness-check-dataset-2) section below.

## Pipeline — three sequential scripts

```
┌─────────────────┐     ┌────────────────┐     ┌───────────────────────┐
│ run_benchmark   │ ──> │ analysis       │ ──> │ hypothesis_testing    │
│ (expanding CV)  │     │ (comparison    │     │ (Diebold-Mariano)     │
│                 │     │   tables)      │     │                       │
└─────────────────┘     └────────────────┘     └───────────────────────┘
   results/benchmarks/       results/analysis/      results/hypothesis_tests/
   <run>/*.csv                <run>/comparison/*.csv <run>/dm_*.csv
```

All three scripts log their scope on start (countries grouped as EU/AU/US, year range, crops, models, git hash) and write a machine-readable `_manifest.json` alongside their output.

## Repository layout

```
.
├── src/
│   ├── run_benchmark.py           # Script 1: train + predict
│   ├── analysis.py                # Script 2: aggregation dispatcher
│   ├── analyses/
│   │   ├── comparison.py          # default plug-in: 4 comparison tables
│   │   └── (add your own here)
│   ├── hypothesis_testing.py      # Script 3: DM significance tests
│   ├── plot_ood_timeline.py       # optional visualization
│   ├── data_loader.py             # single entry point to yield data
│   ├── country_groups.py          # EU/AU/US constants + helpers
│   ├── config.py                  # paths, defaults (n_lags=10, min_train_years=10)
│   └── logging_config.py          # shared logger + manifest helpers
├── cybench/                       # library subset (models, Dataset, metrics)
├── scripts/
│   └── fetch_data.py              # build the consolidated /scratch data tree
├── results/
│   ├── benchmarks/<run>/          # per-fold prediction CSVs + run.log + _manifest.json
│   ├── analysis/<run>/<plugin>/   # comparison tables per analysis
│   └── hypothesis_tests/<run>/    # DM test CSVs
├── results_baselines/tables/      # published CY-Bench baseline markdown tables
├── benchmark_comparison/          # legacy sample outputs (kept for reference)
├── compare_timesfm_vs_baselines.py  # legacy single-file driver (kept as reference)
├── pyproject.toml
└── README.md
```

## Install

Python 3.9 – 3.12.

```bash
poetry install
poetry run pip install timesfm       # foundation model — user-installed
```

A CUDA GPU is strongly recommended for TimesFM inference; the pipeline falls back to CPU automatically.

## Data setup

All yield data is anchored to a single consolidated tree on scratch (configurable via `CYBENCH_DATA_ROOT`):

```
/scratch/sant6886/timesfm_benchmarking_data/
├── yield/<crop>/<country>/yield_<crop>_<country>.csv      # adm_id, harvest_year, yield
├── reference/{AllCrops_subnstats_2025.csv, YIELD_EU.csv, _coverage_summary.csv}
└── manifest.json
```

Build it with:

```bash
/opt/anaconda/bin/python scripts/fetch_data.py
```

The script reads from the existing `AgML-CY-Bench/` checkout on this host:
- EU historical + OOD: `OOD_data/YIELD_EU.csv` (1975–2024, 24 EU countries × maize + wheat)
- AU + US historical: `cybench/data/<crop>/{AU,US}/yield_<crop>_<country>.csv` (Zenodo, ≤ 2020)
- 2021–2024 OOD supplement: `OOD_data/<crop>/<country>/yield_<country>.csv`

After running, the pipeline loads any `(crop, country)` via:

```python
from src.data_loader import load_yield_dataset
ds = load_yield_dataset("wheat", "NL", year_range=(1985, 2020))
```

## Usage

### 1. Run the benchmark

```bash
# Full EU run (expanding-window CV, in-distribution, 1975–2020)
python -m src.run_benchmark --country-group EU --run-name eu_v1

# EU + include OOD years 2021–2024
python -m src.run_benchmark --country-group EU --include-ood --run-name eu_plus_ood

# All countries (EU + AU + US)
python -m src.run_benchmark --country-group ALL --run-name global_v1

# Single dataset
python -m src.run_benchmark --datasets wheat_AU --run-name wheat_au_debug

# Resume a partial run (default)
python -m src.run_benchmark --country-group EU --run-name eu_v1    # skips completed folds
```

Per-fold CSVs land in `results/benchmarks/<run_name>/<dataset>_year_<YYYY>.csv`.

### 2. Aggregate + compare

```bash
# Run all analyses on benchmark run "eu_v1"
python -m src.analysis --run-name eu_v1

# Only the comparison plug-in, with published-baseline comparison
python -m src.analysis --run-name eu_v1 --analysis comparison --baseline-source published

# List registered analysis plug-ins
python -m src.analysis --run-name eu_v1 --list-analyses
```

Output: `results/analysis/<run>/comparison/{01…04}.csv`.

### 3. Significance testing

```bash
python -m src.hypothesis_testing --run-name eu_v1
python -m src.hypothesis_testing --run-name eu_v1 --loss ape --alpha-sig 0.01
```

Output: `results/hypothesis_tests/<run>/dm_{squared,ape}.csv`.

## Writing a new analysis

Drop a module into `src/analyses/`:

```python
# src/analyses/myanalysis.py
from pathlib import Path

DEFAULTS = {"threshold": 0.1}

def run(benchmark_dir: Path, output_dir: Path, logger, **kwargs):
    cfg = {**DEFAULTS, **kwargs}
    logger.info(f"MyAnalysis with threshold={cfg['threshold']}")
    # ... read benchmark_dir/*_year_*.csv, write output_dir/*.csv ...
```

It's auto-discovered by `src.analysis`; no other edits required.

## Country coverage

| Group | Countries | Crops |
|---|---|---|
| EU | AT, BE, BG, CZ, DE, DK, EE, EL, ES, FI, FR, HR, HU, IE, IT, LT, LV, NL, PL, PT, RO, SE, SI, SK | maize + wheat |
| AU | AU | wheat |
| US | US | maize + wheat |

Run `/opt/anaconda/bin/python -m src.data_loader --list` to see exactly what's available on /scratch right now.

## Robustness check (Dataset 2)

A secondary analysis tests whether TimesFM's advantage holds against the *covariate-using* CY-Bench baselines (Ridge, Random Forest, LSTM, InceptionTime), using a country-level paired t-test on per-(crop, country) median nRMSE and MAPE. The output corresponds to Table C.full in the paper.

### Inputs needed

| File | What it is | Where to get it |
|---|---|---|
| `tables_aug2024.md` | Published per-country median nRMSE / MAPE for the four covariate-using baselines | Already in this repo at `results_baselines/tables/tables_aug2024.md`. Mirror of [the AgML-CY-Bench leaderboard table](https://github.com/WUR-AI/AgML-CY-Bench/blob/main/results_baselines/tables/tables_aug2024.md). |
| `01_timesfm_results.csv` | TimesFM_simple per-country median nRMSE / MAPE on the full CY-Bench scope | Produced by running the TimesFM pipeline on the full CY-Bench dataset within an `AgML-CY-Bench` checkout (not in this repo). |

### Setup

1. Clone the AgML-CY-Bench repo as a sibling of this directory:

   ```bash
   cd /path/to/parent
   git clone https://github.com/WUR-AI/AgML-CY-Bench.git
   ```

2. Download the full CY-Bench dataset (Zenodo [DOI 10.5281/zenodo.11502142](https://doi.org/10.5281/zenodo.11502142)) into `AgML-CY-Bench/cybench/data/` per the upstream README.

3. Produce the TimesFM per-country medians:

   ```bash
   cd AgML-CY-Bench
   poetry install
   # Output lands at AgML-CY-Bench/my_results/run_<YYYY_MM_DD>/01_timesfm_results.csv
   poetry run python compare_timesfm_vs_baselines.py --datasets all
   ```

### Run the test

The hardcoded paths in `scripts/dm_robustness_country_level.py` assume the layout `/path/to/parent/{timesfm_benchmarking_fixed, AgML-CY-Bench}/`. If your checkout differs, edit the `ROOT`, `TIMESFM_CSV`, and `BASELINES_MD` constants at the top of the script.

```bash
python scripts/dm_robustness_country_level.py
```

### Output

The script prints a per-comparator paired t-test table (4 baselines × 2 losses × 3 partitions = 24 rows: pooled, maize, wheat). Significance reported as `*` for p<0.05, `**` for p<0.01, `***` for p<0.001; cells with p≥0.05 report the numeric p-value.

### Optional: residual-distribution diagnostic

`scripts/plot_residual_distributions_ood.py` produces the diagnostic figure illustrating why squared error and APE diverge for the Random Forest comparator on the data-release OOD slice. Same input dependencies as above.

## Legacy artifacts (kept for reference)

- `compare_timesfm_vs_baselines.py` — original monolithic driver. Still works if you have the old `cybench/data/<crop>/<country>/` tree set up. Use the three-script flow for new work.
- `benchmark_comparison/`, `benchmark_comparison_au/` — sample outputs from past runs.

## Credits

- **CY-Bench** — [WUR-AI/AgML-CY-Bench](https://github.com/WUR-AI/AgML-CY-Bench).
- **TimesFM** — [google-research/timesfm](https://github.com/google-research/timesfm).
