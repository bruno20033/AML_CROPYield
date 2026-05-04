"""Yield-only baseline models for CY-Bench.

These baselines forecast yield using ONLY past yield history per
location -- no meteorological, remote-sensing, soil, or static
covariates. They are intended as a lower-bound comparison for the
covariate-using baselines (Ridge, RF, XGBoost, LSTM).

Feature representation: per (location, year), the predictors are
``yield_lag_1, yield_lag_2, ..., yield_lag_k`` where ``yield_lag_1``
is the most recent prior year's yield for that same location.
"""

import logging
import pickle
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from cybench.config import KEY_LOC, KEY_TARGET, KEY_YEAR
from cybench.datasets.dataset import Dataset
from cybench.models.model import BaseModel
from cybench.util.data import data_to_pandas


def build_lagged_yield_features(dataset: Dataset, n_lags: int) -> tuple:
    """Build lagged-yield training features from a Dataset.

    For each (location, year) with at least ``n_lags`` strictly prior
    training observations for the same location, emit a row with columns
    ``yield_lag_1 ... yield_lag_n_lags`` where ``yield_lag_1`` is the
    most recent prior year. Rows without enough history are dropped.

    Returns a tuple ``(features_df, history)`` where ``history`` maps
    location id to the full sorted list of ``(year, yield)`` pairs seen
    during training. ``history`` is used at predict time to build lag
    vectors for test rows.
    """
    assert n_lags >= 1
    df = data_to_pandas(dataset, data_cols=[KEY_LOC, KEY_YEAR, KEY_TARGET])
    df = df.sort_values([KEY_LOC, KEY_YEAR]).reset_index(drop=True)

    history: dict = {}
    rows = []
    feature_cols = [f"yield_lag_{k}" for k in range(1, n_lags + 1)]

    for loc, group in df.groupby(KEY_LOC, observed=True, sort=False):
        years = group[KEY_YEAR].tolist()
        yields = group[KEY_TARGET].tolist()
        history[loc] = list(zip(years, yields))
        for i, (yr, y_val) in enumerate(zip(years, yields)):
            if i < n_lags:
                continue
            # yields[i - n_lags : i] is chronological (oldest -> newest).
            # yield_lag_1 is the most recent prior year, so index from the end.
            lag_window = yields[i - n_lags : i]
            row = {KEY_LOC: loc, KEY_YEAR: yr, KEY_TARGET: y_val}
            for k in range(1, n_lags + 1):
                row[f"yield_lag_{k}"] = lag_window[n_lags - k]
            rows.append(row)

    if not rows:
        features_df = pd.DataFrame(
            columns=[KEY_LOC, KEY_YEAR, KEY_TARGET] + feature_cols
        )
    else:
        features_df = pd.DataFrame(rows)

    return features_df, history


def _build_lag_vector(
    loc: str, year: int, n_lags: int, history: dict
) -> Optional[np.ndarray]:
    """Return the lag vector [yield_lag_1, ..., yield_lag_n] for (loc, year).

    Uses strictly prior years from ``history``. Returns None if fewer
    than ``n_lags`` prior years are available for this location.
    """
    if loc not in history:
        return None
    past = [(yr, y) for yr, y in history[loc] if yr < year]
    if len(past) < n_lags:
        return None
    past_desc = sorted(past, key=lambda t: -t[0])[:n_lags]
    return np.array([y for _, y in past_desc], dtype=float)


class _TabularYieldOnlyBase(BaseModel):
    """Shared base for tabular yield-only wrappers.

    Subclasses must set ``self._est`` in ``__init__`` to a fitted-sklearn
    pipeline-like object supporting ``fit(X, y)`` and ``predict(X)``.
    """

    def __init__(self, n_lags: int = 5):
        assert n_lags >= 1
        self._n_lags = n_lags
        self._history: dict = {}
        self._global_mean: Optional[float] = None
        self._est = None
        self._trained = False
        self._logger = logging.getLogger(self.__class__.__name__)

    def fit(self, dataset: Dataset, **fit_params) -> tuple:
        features_df, history = build_lagged_yield_features(dataset, self._n_lags)
        self._history = history

        raw_df = data_to_pandas(dataset, data_cols=[KEY_LOC, KEY_YEAR, KEY_TARGET])
        self._global_mean = float(raw_df[KEY_TARGET].mean())

        if features_df.empty:
            self._logger.warning(
                "No (location, year) pair has >=%d prior training yields; "
                "predictions will fall back to the global mean.",
                self._n_lags,
            )
            return self, {}

        feature_cols = [f"yield_lag_{k}" for k in range(1, self._n_lags + 1)]
        X = features_df[feature_cols].values
        y = features_df[KEY_TARGET].values
        self._est.fit(X, y)
        self._trained = True
        return self, {}

    def predict_items(self, X: list, **predict_params) -> tuple:
        preds = np.zeros(len(X))
        fallback = self._global_mean if self._global_mean is not None else 0.0
        for i, item in enumerate(X):
            if not self._trained:
                preds[i] = fallback
                continue
            vec = _build_lag_vector(
                item[KEY_LOC], item[KEY_YEAR], self._n_lags, self._history
            )
            if vec is None:
                preds[i] = fallback
                continue
            preds[i] = float(self._est.predict(vec.reshape(1, -1))[0])
        return preds, {}

    def save(self, model_name: str):
        with open(model_name, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, model_name: str):
        with open(model_name, "rb") as f:
            return pickle.load(f)


class SklearnRidgeYieldOnly(_TabularYieldOnlyBase):
    """Ridge regression on lagged-yield features only."""

    def __init__(self, n_lags: int = 10, alpha: float = 1.0):
        super().__init__(n_lags=n_lags)
        self._est = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("estimator", Ridge(alpha=alpha)),
            ]
        )


class SklearnRandomForestYieldOnly(_TabularYieldOnlyBase):
    """Random forest regression on lagged-yield features only."""

    def __init__(
        self,
        n_lags: int = 10,
        n_estimators: int = 100,
        min_samples_leaf: int = 5,
    ):
        super().__init__(n_lags=n_lags)
        self._est = RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            n_jobs=-1,
            random_state=42,
        )


class XGBoostYieldOnly(_TabularYieldOnlyBase):
    """XGBoost regression on lagged-yield features only."""

    def __init__(
        self,
        n_lags: int = 10,
        n_estimators: int = 300,
        max_depth: int = 6,
        learning_rate: float = 0.05,
    ):
        super().__init__(n_lags=n_lags)
        self._est = XGBRegressor(
            objective="reg:squarederror",
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        )


class _SimpleYieldLSTM(nn.Module):
    def __init__(self, hidden_size: int, num_layers: int):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


class BaselineLSTMYieldOnly(BaseModel):
    """Univariate LSTM on a location's lagged yield history only.

    Does not inherit BaseNNModel because BaseNNModel's fit path assumes
    covariate tensors keyed by TIME_SERIES_PREDICTORS/STATIC_PREDICTORS.
    Here the input is a simple (batch, n_lags, 1) sequence.
    """

    def __init__(
        self,
        n_lags: int = 5,
        hidden_size: int = 32,
        num_layers: int = 1,
        epochs: int = 50,
        lr: float = 1e-3,
        batch_size: int = 64,
        device: Optional[str] = None,
    ):
        assert n_lags >= 1
        self._n_lags = n_lags
        self._hidden_size = hidden_size
        self._num_layers = num_layers
        self._epochs = epochs
        self._lr = lr
        self._batch_size = batch_size
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._net: Optional[_SimpleYieldLSTM] = None
        self._mean: float = 0.0
        self._std: float = 1.0
        self._history: dict = {}
        self._global_mean: float = 0.0
        self._logger = logging.getLogger(self.__class__.__name__)

    def fit(self, dataset: Dataset, **fit_params) -> tuple:
        epochs = int(fit_params.pop("epochs", self._epochs))
        device = fit_params.pop("device", self._device)
        self._device = device

        features_df, history = build_lagged_yield_features(dataset, self._n_lags)
        self._history = history
        raw_df = data_to_pandas(dataset, data_cols=[KEY_LOC, KEY_YEAR, KEY_TARGET])
        self._global_mean = float(raw_df[KEY_TARGET].mean())

        if features_df.empty:
            self._logger.warning(
                "No (location, year) pair has >=%d prior training yields; "
                "LSTM predictions will fall back to the global mean.",
                self._n_lags,
            )
            return self, {}

        # yield_lag_1 is most-recent. LSTM expects chronological order
        # (oldest -> newest), so reverse the column order.
        lag_cols = [f"yield_lag_{k}" for k in range(1, self._n_lags + 1)]
        X_raw = features_df[lag_cols[::-1]].values.astype(np.float32)
        y_raw = features_df[KEY_TARGET].values.astype(np.float32)

        self._mean = float(y_raw.mean())
        std = float(y_raw.std())
        self._std = std if std > 0 else 1.0

        X_norm = (X_raw - self._mean) / self._std
        y_norm = (y_raw - self._mean) / self._std

        X_tensor = torch.from_numpy(X_norm).unsqueeze(-1)
        y_tensor = torch.from_numpy(y_norm)

        torch.manual_seed(42)
        self._net = _SimpleYieldLSTM(
            hidden_size=self._hidden_size, num_layers=self._num_layers
        ).to(device)
        opt = torch.optim.Adam(self._net.parameters(), lr=self._lr)
        loss_fn = nn.MSELoss()

        ds_t = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        loader = torch.utils.data.DataLoader(
            ds_t, batch_size=self._batch_size, shuffle=True
        )

        self._net.train()
        losses = []
        for _ in range(epochs):
            epoch_loss = 0.0
            for xb, yb in loader:
                xb = xb.to(device)
                yb = yb.to(device)
                opt.zero_grad()
                pred = self._net(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                opt.step()
                epoch_loss += loss.item() * xb.size(0)
            losses.append(epoch_loss / len(ds_t))

        return self, {"train_losses": losses}

    def predict_items(self, X: list, **predict_params) -> tuple:
        preds = np.zeros(len(X), dtype=np.float32)
        if self._net is None:
            preds[:] = self._global_mean
            return preds.astype(float), {}

        self._net.eval()
        with torch.no_grad():
            for i, item in enumerate(X):
                vec = _build_lag_vector(
                    item[KEY_LOC], item[KEY_YEAR], self._n_lags, self._history
                )
                if vec is None:
                    preds[i] = self._global_mean
                    continue
                seq = vec[::-1].astype(np.float32)
                seq_norm = (seq - self._mean) / self._std
                x = (
                    torch.from_numpy(seq_norm)
                    .unsqueeze(0)
                    .unsqueeze(-1)
                    .to(self._device)
                )
                out = self._net(x).cpu().numpy().reshape(-1)[0]
                preds[i] = out * self._std + self._mean
        return preds.astype(float), {}

    def save(self, model_name: str):
        with open(model_name, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, model_name: str):
        with open(model_name, "rb") as f:
            return pickle.load(f)
