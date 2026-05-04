"""Analysis plug-ins registry.

Each module under `src/analyses/` exposes a `run(benchmark_dir, output_dir,
logger, **kwargs)` function that reads per-year prediction CSVs and emits
its own result artefacts.

Add a new analysis:
  1. Create `src/analyses/<name>.py` with a `run()` function (signature above).
  2. Optionally expose CLI-argument defaults via `DEFAULTS: dict`.
  3. It auto-registers here via module discovery; no other edits required.

Call `src.analyses.discover()` to get the live registry.
"""
from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path
from typing import Callable

__all__ = ["discover", "Analysis"]


class Analysis:
    """Minimal descriptor for a registered analysis plug-in."""

    def __init__(self, name: str, run: Callable, defaults: dict | None):
        self.name = name
        self.run = run
        self.defaults = dict(defaults or {})


def discover() -> dict[str, Analysis]:
    """Scan `src/analyses/` for modules exposing `run(...)` and return them."""
    pkg_dir = Path(__file__).resolve().parent
    out: dict[str, Analysis] = {}
    for info in pkgutil.iter_modules([str(pkg_dir)]):
        if info.name.startswith("_"):
            continue
        module = importlib.import_module(f"src.analyses.{info.name}")
        run_fn = getattr(module, "run", None)
        if not callable(run_fn):
            continue
        defaults = getattr(module, "DEFAULTS", None)
        out[info.name] = Analysis(info.name, run_fn, defaults)
    return out
