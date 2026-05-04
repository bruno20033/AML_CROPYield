"""Pickle cache for ``Dataset.load`` (#6 from the optimization audit).

Saves the fully-aligned ``Dataset`` object to
``cybench/output/_dataset_cache/<dataset_name>.pkl`` and invalidates
the cache via a fingerprint of the raw CSV mtimes + sizes.

Only helps across separate process invocations — inside a single run
``Dataset.load`` is called once anyway.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
from pathlib import Path

from cybench.config import (
    DATASETS,
    PATH_DATA_DIR,
    PATH_OUTPUT_DIR,
)
from cybench.datasets.dataset import Dataset

logger = logging.getLogger(__name__)

_CACHE_DIR = Path(PATH_OUTPUT_DIR) / "_dataset_cache"


def _parse_dataset_name(name: str) -> tuple[str, list[str]]:
    """Return ``(crop, [country_codes])`` for a ``<crop>_<ISO2>`` dataset name."""
    parts = name.split("_")
    if len(parts) < 2:
        raise ValueError(f"Unrecognized dataset name: {name!r}")
    crop = parts[0]
    if crop not in DATASETS:
        raise ValueError(f"Unknown crop {crop!r}; valid crops: {list(DATASETS)}")
    country_codes = parts[1:] if parts[1] != "all" else list(DATASETS[crop])
    return crop, country_codes


def _fingerprint(dataset_name: str) -> str:
    """Hash of (relpath, mtime, size) over every CSV in the dataset folder."""
    crop, countries = _parse_dataset_name(dataset_name)
    entries: list[tuple[str, float, int]] = []
    for country in countries:
        folder = Path(PATH_DATA_DIR) / crop / country
        if not folder.exists():
            continue
        for f in sorted(folder.glob("*.csv")):
            st = f.stat()
            entries.append((str(f.relative_to(PATH_DATA_DIR)), st.st_mtime, st.st_size))
    h = hashlib.sha256()
    h.update(json.dumps(entries, sort_keys=True).encode())
    return h.hexdigest()


def _atomic_pickle(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load_dataset_cached(dataset_name: str, *, force_refresh: bool = False) -> Dataset:
    """Load a CY-Bench ``Dataset``, hitting a pickle cache when available.

    The cache is keyed on CSV mtimes + sizes so any change to the raw
    data invalidates it automatically. Pass ``force_refresh=True`` to
    bypass the cache and rebuild.
    """
    fp = _fingerprint(dataset_name)
    pkl = _CACHE_DIR / f"{dataset_name}.pkl"
    meta = _CACHE_DIR / f"{dataset_name}.meta.json"

    if not force_refresh and pkl.exists() and meta.exists():
        try:
            meta_obj = json.loads(meta.read_text())
            if meta_obj.get("fp") == fp:
                with open(pkl, "rb") as fh:
                    ds = pickle.load(fh)
                logger.info("[dataset_cache] HIT  %s (fp=%s…)", dataset_name, fp[:8])
                return ds
        except Exception as exc:                                        # noqa: BLE001
            logger.warning("[dataset_cache] read failed (%s); rebuilding", exc)

    logger.info("[dataset_cache] MISS %s — loading from CSVs", dataset_name)
    ds = Dataset.load(dataset_name)

    try:
        _atomic_pickle(ds, pkl)
        meta.write_text(json.dumps({"fp": fp, "dataset": dataset_name}))
        logger.info("[dataset_cache] wrote %s (fp=%s…)", pkl.name, fp[:8])
    except Exception as exc:                                            # noqa: BLE001
        logger.warning("[dataset_cache] write failed (%s); continuing", exc)

    return ds
