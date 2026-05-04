"""Script 2 — analysis dispatcher.

Reads benchmark CSVs produced by `src.run_benchmark` and invokes one or
more analysis plug-ins from `src.analyses.`.

Each plug-in is a module in `src/analyses/` exposing a `run(benchmark_dir,
output_dir, logger, **kwargs)` function. New analyses drop in as new
modules — no edits to this driver required.

Ships with:
  - comparison  — the legacy 4-table comparison (Tables 1-4).

Usage
-----
    python -m src.analysis --run-name eu_v1
    python -m src.analysis --run-name eu_v1 --analysis comparison --baseline-source published
    python -m src.analysis --run-name eu_v1 --list-analyses
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.analyses import discover  # noqa: E402
from src.config import (  # noqa: E402
    BENCHMARKS_DIR, ANALYSIS_DIR, DEFAULT_BASELINE_TABLE,
)
from src.country_groups import classify_country  # noqa: E402
from src.logging_config import emit_header, finalize_manifest, get_logger  # noqa: E402


def _datasets_in_run(benchmark_dir: Path) -> list[str]:
    return sorted({p.name.split("_year_", 1)[0] for p in benchmark_dir.glob("*_year_*.csv")})


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--run-name", required=True, help="Benchmark run to analyse.")
    p.add_argument(
        "--benchmark-root", type=Path, default=BENCHMARKS_DIR,
        help=f"Root where benchmark CSVs live (default: {BENCHMARKS_DIR}).",
    )
    p.add_argument(
        "--output-root", type=Path, default=ANALYSIS_DIR,
        help=f"Root where analysis outputs go (default: {ANALYSIS_DIR}).",
    )
    p.add_argument(
        "--analysis", nargs="+", default=None,
        help="Which plug-in(s) to run. Default: all registered (currently: comparison).",
    )
    p.add_argument(
        "--list-analyses", action="store_true",
        help="List registered analysis plug-ins and their defaults.",
    )
    # Pass-through flags for the comparison plug-in (most common use).
    p.add_argument(
        "--baseline-source", choices=["yield_only", "published"], default=None,
        help="comparison plug-in: baseline source.",
    )
    p.add_argument(
        "--baseline-table", default=None,
        help=f"comparison plug-in: markdown table file name (default: {DEFAULT_BASELINE_TABLE}).",
    )
    p.add_argument(
        "--tie-tolerance-pct", type=float, default=None,
        help="comparison plug-in: %% gap counted as a tie (default: 1.0).",
    )
    args = p.parse_args()

    analyses = discover()
    if args.list_analyses:
        print("Registered analyses:")
        for name, a in analyses.items():
            print(f"  - {name}")
            for k, v in a.defaults.items():
                print(f"      {k}: {v}")
        return

    if not analyses:
        print("ERROR: no analyses discovered in src/analyses/", file=sys.stderr)
        sys.exit(2)

    chosen_names = args.analysis or list(analyses.keys())
    unknown = [n for n in chosen_names if n not in analyses]
    if unknown:
        print(f"ERROR: unknown analyses: {unknown}. Available: {list(analyses)}", file=sys.stderr)
        sys.exit(2)

    benchmark_dir = args.benchmark_root / args.run_name
    if not benchmark_dir.is_dir():
        print(f"ERROR: benchmark dir {benchmark_dir} does not exist. Run src.run_benchmark first.",
              file=sys.stderr)
        sys.exit(2)

    datasets = _datasets_in_run(benchmark_dir)
    if not datasets:
        print(f"ERROR: no *_year_*.csv files in {benchmark_dir}.", file=sys.stderr)
        sys.exit(2)

    crops = sorted({d.split("_", 1)[0] for d in datasets})
    countries = sorted({d.split("_", 1)[1] for d in datasets})

    # Build kwargs for the comparison plug-in from CLI (applies to all plug-ins that accept them).
    kwargs: dict = {}
    if args.baseline_source is not None:
        kwargs["baseline_source"] = args.baseline_source
    if args.baseline_table is not None:
        kwargs["baseline_table"] = args.baseline_table
    if args.tie_tolerance_pct is not None:
        kwargs["tie_tolerance_pct"] = args.tie_tolerance_pct

    args.output_root.mkdir(parents=True, exist_ok=True)
    logger = get_logger("analysis", args.run_name, args.output_root)

    manifest = emit_header(
        logger, "analysis", args.run_name, args.output_root,
        countries=countries, crops=crops, year_range=None,
        models=None,
        extra={
            "analyses": chosen_names,
            "benchmark_dir": str(benchmark_dir),
            "datasets_found": datasets,
        },
        repo_root=_REPO_ROOT,
    )

    for name in chosen_names:
        plugin = analyses[name]
        plugin_out = args.output_root / args.run_name / name
        plugin_out.mkdir(parents=True, exist_ok=True)
        logger.info(f"=== running analysis: {name} ===")
        plugin.run(benchmark_dir, plugin_out, logger, **kwargs)

    finalize_manifest(manifest, analyses_run=chosen_names)


if __name__ == "__main__":
    main()
