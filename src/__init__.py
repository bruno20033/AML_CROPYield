"""TimesFM vs yield-only baselines — refactored pipeline.

Three sequential scripts:
  1. src.run_benchmark          — expanding-window CV, trains models, writes raw predictions.
  2. src.analysis               — aggregates benchmark CSVs into comparison tables.
  3. src.hypothesis_testing     — Diebold-Mariano significance tests.

All data anchored to CYBENCH_DATA_ROOT (default: /scratch/sant6886/timesfm_benchmarking_data/).
"""

__version__ = "0.1.0"
