"""Fast variant of ``TimeFM_simple.py`` (see audit items #2, #3).

Deltas vs ``TimesFMModel``:
  * ``per_core_batch_size`` raised from 32 → 128 (#3) — A100 has ample headroom.
  * Backbone ``forecast`` call wrapped in ``tfm_inference_ctx`` for BF16
    autocast + ``torch.inference_mode()`` (#2). Autocast only activates
    on CUDA; CPU runs fall back to FP32 automatically.
No change to fit-time logic, prediction semantics, or output scaling.
"""

from __future__ import annotations

import pickle
import logging
from collections import defaultdict

import numpy as np

from cybench.models.model import BaseModel
from cybench.models._timesfm_precision import tfm_inference_ctx
from cybench.datasets.dataset import Dataset
from cybench.config import KEY_LOC, KEY_YEAR, KEY_TARGET


class TimesFMModelFast(BaseModel):
    """Fast BF16+bigbatch variant of ``TimesFMModel``."""

    _shared_tfm = None  # process-wide cache; safe because backbone is frozen

    def __init__(self, context_years: int = 10, timesfm_model=None):
        self.context_years = context_years
        self._tfm_model = timesfm_model

        self.yield_history: dict = {}
        self.global_mean_yield = 0.0
        self._logger = logging.getLogger(__name__)

    def _ensure_model_loaded(self) -> None:
        if self._tfm_model is not None:
            return
        if TimesFMModelFast._shared_tfm is None:
            self._logger.info("Loading TimesFM 1.0-200M backbone (first time)...")
            import timesfm
            TimesFMModelFast._shared_tfm = timesfm.TimesFm(
                hparams=timesfm.TimesFmHparams(
                    backend="torch",
                    per_core_batch_size=128,      # ↑ from 32 (audit #3)
                    horizon_len=1,
                    context_len=512,
                    num_layers=20,
                    model_dims=1280,
                ),
                checkpoint=timesfm.TimesFmCheckpoint(
                    huggingface_repo_id="google/timesfm-1.0-200m-pytorch"
                ),
            )
            self._logger.info("TimesFM backbone loaded.")
        self._tfm_model = TimesFMModelFast._shared_tfm

    def fit(self, dataset: Dataset, **fit_params) -> tuple:
        history = defaultdict(list)
        all_yields: list[float] = []
        for sample in dataset:
            history[sample[KEY_LOC]].append((sample[KEY_YEAR], sample[KEY_TARGET]))
            all_yields.append(sample[KEY_TARGET])
        self.yield_history = {
            loc: sorted(entries, key=lambda x: x[0]) for loc, entries in history.items()
        }
        self.global_mean_yield = float(np.mean(all_yields)) if all_yields else 0.0
        return self, {}

    def predict(self, dataset: Dataset, **predict_params) -> tuple:
        batch = [s for s in dataset]
        return self.predict_items(batch, **predict_params)

    def predict_items(self, X: list, **predict_params) -> tuple:
        self._ensure_model_loaded()

        context_arrays = []
        fallback_indices: list[int] = []
        for i, sample in enumerate(X):
            ctx = self._build_context(sample[KEY_LOC], sample[KEY_YEAR])
            if ctx is None:
                fallback_indices.append(i)
                context_arrays.append(np.array([self.global_mean_yield]))
            else:
                context_arrays.append(ctx)

        with tfm_inference_ctx():                           # BF16 + inference_mode (audit #2)
            point_forecast, _ = self._tfm_model.forecast(
                inputs=context_arrays,
                freq=[2] * len(context_arrays),
            )
        point_forecast = np.asarray(point_forecast)
        predictions = (
            point_forecast[:, 0].astype(np.float64, copy=True)
            if point_forecast.ndim == 2
            else point_forecast.astype(np.float64, copy=True)
        )
        predictions = np.clip(predictions, 0.0, None)
        for idx in fallback_indices:
            predictions[idx] = self.global_mean_yield
        return predictions, {"context_years": self.context_years}

    def _build_context(self, loc_id: str, test_year: int):
        if loc_id not in self.yield_history:
            return None
        past = [(y, v) for y, v in self.yield_history[loc_id] if y < test_year]
        if not past:
            return None
        past = past[-self.context_years:]
        return np.array([v for _, v in past], dtype=np.float32)

    def save(self, model_name: str) -> None:
        with open(model_name, "wb") as f:
            pickle.dump(
                {
                    "context_years": self.context_years,
                    "yield_history": self.yield_history,
                    "global_mean_yield": self.global_mean_yield,
                },
                f,
            )

    def load(self, model_name: str):
        with open(model_name, "rb") as f:
            state = pickle.load(f)
        self.context_years = state["context_years"]
        self.yield_history = state["yield_history"]
        self.global_mean_yield = state["global_mean_yield"]
        return self
