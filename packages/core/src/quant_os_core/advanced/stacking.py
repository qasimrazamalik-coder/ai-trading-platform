"""Time-series stacking and forecast blending.

``purged_time_series_folds`` builds expanding-window folds: each test block is preceded by an
``embargo`` gap of dropped rows, so a training label that overlaps the test window (López de
Prado's purging idea) cannot leak into the fit. ``StackingRegressor`` collects out-of-fold base
predictions on those folds, fits a meta learner on them, then refits every base on all rows.
Outputs are forecasts and blend weights only; nothing here sizes, approves or sends orders.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import nnls

from quant_os_core.quant._validation import FloatArray, as_float_array

IntArray = np.ndarray[Any, np.dtype[np.intp]]
BlendMethod = Literal["nnls", "inverse_mse", "equal"]
MetaMethod = Literal["nnls", "ridge"]


@runtime_checkable
class Regressor(Protocol):
    """Anything with ``fit(X, y)`` and ``predict(X)``; scikit-learn regressors qualify."""

    def fit(self, x: Any, y: Any) -> Any: ...

    def predict(self, x: Any) -> Any: ...


ModelSpec = Regressor | Callable[[], Regressor]


def _as_design(x: ArrayLike, *, n_rows: int | None = None) -> FloatArray:
    matrix = np.asarray(x, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 1:
        raise ValueError("X must be a non-empty 1-D or 2-D array")
    if not np.isfinite(matrix).all():
        raise ValueError("X must contain only finite values")
    if n_rows is not None and matrix.shape[0] != n_rows:
        raise ValueError("X and y must have the same number of rows")
    return matrix.copy()


class RidgeRegressor:
    """Closed-form ridge regression; the intercept is not penalised."""

    def __init__(self, alpha: float = 1.0, fit_intercept: bool = True) -> None:
        value = float(alpha)
        if not np.isfinite(value) or value < 0.0:
            raise ValueError("alpha must be finite and >= 0")
        self.alpha = value
        self.fit_intercept = fit_intercept
        self.coef_: FloatArray | None = None
        self.intercept_: float = 0.0

    def fit(self, x: ArrayLike, y: ArrayLike) -> RidgeRegressor:
        """Fit coefficients; sets ``coef_`` and ``intercept_``."""
        target = as_float_array(y, name="y")
        design = _as_design(x, n_rows=target.size)
        x_mean = design.mean(axis=0) if self.fit_intercept else np.zeros(design.shape[1])
        y_mean = float(target.mean()) if self.fit_intercept else 0.0
        centred = design - x_mean
        gram = centred.T @ centred + self.alpha * np.eye(design.shape[1])
        coef = np.linalg.lstsq(gram, centred.T @ (target - y_mean), rcond=None)[0]
        self.coef_ = np.asarray(coef, dtype=np.float64)
        self.intercept_ = y_mean - float(x_mean @ self.coef_)
        return self

    def predict(self, x: ArrayLike) -> FloatArray:
        """Predicted value for each row of ``x``."""
        if self.coef_ is None:
            raise ValueError("model is not fitted; call fit first")
        design = _as_design(x)
        if design.shape[1] != self.coef_.size:
            raise ValueError(f"X must have {self.coef_.size} feature column(s)")
        result: FloatArray = design @ self.coef_ + self.intercept_
        return result


def purged_time_series_folds(
    n: int, n_folds: int = 5, embargo: int = 0
) -> list[tuple[IntArray, IntArray]]:
    """Expanding-window ``(train_idx, test_idx)`` folds with ``embargo`` rows dropped before test.

    Rows are split into ``n_folds + 1`` contiguous blocks; block ``k`` (k >= 1) is a test window
    and trains on rows ``[0, start_k - embargo)``. Train rows always precede the test window.
    """
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1")
    if embargo < 0:
        raise ValueError("embargo must be >= 0")
    if n < n_folds + 1:
        raise ValueError("n must be at least n_folds + 1")
    blocks = np.array_split(np.arange(n, dtype=np.intp), n_folds + 1)
    folds: list[tuple[IntArray, IntArray]] = []
    for block in blocks[1:]:
        train_end = int(block[0]) - embargo
        if train_end < 1:
            raise ValueError("embargo leaves an empty training window; reduce it")
        folds.append((np.arange(train_end, dtype=np.intp), block.copy()))
    return folds


def _as_predictions(predictions: ArrayLike, y: FloatArray) -> FloatArray:
    matrix = np.asarray(predictions, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if matrix.ndim != 2 or matrix.shape[1] < 1:
        raise ValueError("predictions must be a non-empty (n, k) array")
    if matrix.shape[0] != y.size:
        raise ValueError("predictions and y must have the same number of rows")
    if not np.isfinite(matrix).all():
        raise ValueError("predictions must contain only finite values")
    return matrix


def blend_weights(predictions: ArrayLike, y: ArrayLike, method: BlendMethod = "nnls") -> FloatArray:
    """Convex blend weights (non-negative, sum 1) for the ``k`` columns of ``predictions``."""
    target = as_float_array(y, name="y")
    matrix = _as_predictions(predictions, target)
    k = matrix.shape[1]
    if method == "equal":
        return np.full(k, 1.0 / k)
    if method == "inverse_mse":
        mse = np.mean((matrix - target[:, None]) ** 2, axis=0)
        perfect = mse == 0.0
        raw = perfect.astype(np.float64) if perfect.any() else 1.0 / mse
    elif method == "nnls":
        raw = np.asarray(nnls(matrix, target)[0], dtype=np.float64)
    else:
        raise ValueError("method must be 'nnls', 'inverse_mse' or 'equal'")
    total = float(raw.sum())
    if total <= 0.0:
        return np.full(k, 1.0 / k)
    result: FloatArray = raw / total
    return result


def _make(spec: ModelSpec) -> Regressor:
    # A class has fit/predict attributes too, so treat types as factories, not instances.
    if not isinstance(spec, type) and isinstance(spec, Regressor):
        return copy.deepcopy(spec)
    if callable(spec):
        model = spec()
        if not isinstance(model, Regressor):
            raise ValueError("model factory must return an object with fit and predict")
        return model
    raise ValueError("base models must be regressors or zero-argument factories")


def _predict(model: Regressor, x: FloatArray) -> FloatArray:
    return np.asarray(model.predict(x), dtype=np.float64).reshape(-1)


class StackingRegressor:
    """Stack base regressors with a meta learner trained on time-series out-of-fold forecasts."""

    def __init__(
        self,
        base_models: Sequence[ModelSpec],
        meta: MetaMethod = "nnls",
        n_folds: int = 5,
        embargo: int = 0,
        ridge_alpha: float = 1.0,
    ) -> None:
        if len(base_models) < 1:
            raise ValueError("base_models must not be empty")
        if meta not in ("nnls", "ridge"):
            raise ValueError("meta must be 'nnls' or 'ridge'")
        if n_folds < 1:
            raise ValueError("n_folds must be >= 1")
        if embargo < 0:
            raise ValueError("embargo must be >= 0")
        self.base_models = list(base_models)
        self.meta = meta
        self.n_folds = int(n_folds)
        self.embargo = int(embargo)
        self.ridge_alpha = float(ridge_alpha)
        self.weights_: FloatArray | None = None
        self.intercept_: float = 0.0
        self.oof_predictions_: FloatArray | None = None
        self.oof_index_: IntArray | None = None
        self.fitted_models_: list[Regressor] = []

    def fit(self, x: ArrayLike, y: ArrayLike) -> StackingRegressor:
        """Fit meta weights on out-of-fold predictions, then refit bases on all rows."""
        target = as_float_array(y, name="y")
        design = _as_design(x, n_rows=target.size)
        folds = purged_time_series_folds(target.size, self.n_folds, self.embargo)
        oof_index = np.concatenate([test for _, test in folds])
        oof = np.empty((oof_index.size, len(self.base_models)))
        row = 0
        for train, test in folds:
            for j, spec in enumerate(self.base_models):
                model = _make(spec)
                model.fit(design[train], target[train])
                oof[row : row + test.size, j] = _predict(model, design[test])
            row += test.size
        oof_target = target[oof_index]
        if self.meta == "nnls":
            self.weights_ = blend_weights(oof, oof_target, "nnls")
            self.intercept_ = 0.0
        else:
            meta_model = RidgeRegressor(self.ridge_alpha).fit(oof, oof_target)
            assert meta_model.coef_ is not None
            self.weights_ = meta_model.coef_
            self.intercept_ = meta_model.intercept_
        self.oof_predictions_ = oof
        self.oof_index_ = oof_index
        self.fitted_models_ = []
        for spec in self.base_models:
            model = _make(spec)
            model.fit(design, target)
            self.fitted_models_.append(model)
        return self

    def base_predictions(self, x: ArrayLike) -> FloatArray:
        """``(n, k)`` matrix of refitted base-model forecasts."""
        if self.weights_ is None:
            raise ValueError("model is not fitted; call fit first")
        design = _as_design(x)
        return np.column_stack([_predict(m, design) for m in self.fitted_models_])

    def predict(self, x: ArrayLike) -> FloatArray:
        """Stacked forecast for each row of ``x``."""
        base = self.base_predictions(x)
        assert self.weights_ is not None
        result: FloatArray = base @ self.weights_ + self.intercept_
        return result
