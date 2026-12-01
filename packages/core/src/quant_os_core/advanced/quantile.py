"""Linear quantile regression fitted by iteratively reweighted least squares (IRLS).

The pinball (check) loss ``rho_tau(r) = r (tau - 1[r < 0])`` equals ``w(r) r^2`` with
``w(r) = tau / |r|`` for ``r >= 0`` and ``(1 - tau) / |r|`` otherwise. IRLS starts at the OLS
solution and repeatedly solves the weighted least-squares problem with those weights, with
``|r|`` floored at ``epsilon`` so a residual near zero cannot produce an infinite weight. Each
step does not increase the smoothed check loss (a majorise-minimise argument), so the
coefficients converge to the epsilon-smoothed quantile fit; no linear programming is needed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike

from quant_os_core.quant._validation import FloatArray, as_float_array, require_positive


def _check_tau(tau: float) -> float:
    value = float(tau)
    if not np.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError("tau must be strictly between 0 and 1")
    return value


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


def pinball_loss(y: ArrayLike, pred: ArrayLike, tau: float) -> float:
    """Mean pinball (check) loss of predictions ``pred`` for quantile ``tau``."""
    tau = _check_tau(tau)
    target = as_float_array(y, name="y")
    forecast = as_float_array(pred, name="pred")
    if target.size != forecast.size:
        raise ValueError("y and pred must have equal length")
    residual = target - forecast
    return float(np.mean(np.maximum(tau * residual, (tau - 1.0) * residual)))


class QuantileRegression:
    """Linear model for the conditional ``tau`` quantile, fitted by IRLS."""

    def __init__(
        self,
        tau: float,
        fit_intercept: bool = True,
        max_iter: int = 1000,
        tol: float = 1e-8,
        epsilon: float = 1e-6,
    ) -> None:
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1")
        self.tau = _check_tau(tau)
        self.fit_intercept = fit_intercept
        self.max_iter = int(max_iter)
        self.tol = require_positive(tol, name="tol")
        self.epsilon = require_positive(epsilon, name="epsilon")
        self.coef_: FloatArray | None = None
        self.intercept_: float = 0.0
        self.n_iter_: int = 0
        self.converged_: bool = False

    def _augment(self, x: FloatArray) -> FloatArray:
        if self.fit_intercept:
            return np.column_stack([np.ones(x.shape[0]), x])
        return x

    def fit(self, x: ArrayLike, y: ArrayLike) -> QuantileRegression:
        """Fit coefficients; sets ``coef_``, ``intercept_``, ``n_iter_`` and ``converged_``."""
        target = as_float_array(y, name="y", min_size=2)
        design = self._augment(_as_design(x, n_rows=target.size))
        if design.shape[0] < design.shape[1]:
            raise ValueError("need at least as many observations as parameters")
        beta = np.linalg.lstsq(design, target, rcond=None)[0]
        self.converged_ = False
        for iteration in range(1, self.max_iter + 1):
            residual = target - design @ beta
            asym = np.where(residual >= 0.0, self.tau, 1.0 - self.tau)
            root_w = np.sqrt(asym / np.maximum(np.abs(residual), self.epsilon))
            updated = np.linalg.lstsq(design * root_w[:, None], target * root_w, rcond=None)[0]
            step = float(np.max(np.abs(updated - beta)))
            beta = updated
            self.n_iter_ = iteration
            if step <= self.tol * (1.0 + float(np.max(np.abs(beta)))):
                self.converged_ = True
                break
        if self.fit_intercept:
            self.intercept_ = float(beta[0])
            self.coef_ = np.asarray(beta[1:], dtype=np.float64)
        else:
            self.intercept_ = 0.0
            self.coef_ = np.asarray(beta, dtype=np.float64)
        return self

    def predict(self, x: ArrayLike) -> FloatArray:
        """Predicted ``tau`` quantile for each row of ``x``."""
        if self.coef_ is None:
            raise ValueError("model is not fitted; call fit first")
        design = _as_design(x)
        if design.shape[1] != self.coef_.size:
            raise ValueError(f"X must have {self.coef_.size} feature column(s)")
        result: FloatArray = design @ self.coef_ + self.intercept_
        return result


def fit_quantiles(
    x: ArrayLike,
    y: ArrayLike,
    taus: Sequence[float] = (0.05, 0.5, 0.95),
    *,
    fit_intercept: bool = True,
    max_iter: int = 1000,
    tol: float = 1e-8,
) -> dict[float, QuantileRegression]:
    """Fit one ``QuantileRegression`` per ``tau`` with shared settings."""
    if not taus:
        raise ValueError("taus must not be empty")
    models: dict[float, QuantileRegression] = {}
    for tau in taus:
        model = QuantileRegression(
            float(tau), fit_intercept=fit_intercept, max_iter=max_iter, tol=tol
        )
        models[model.tau] = model.fit(x, y)
    return models


def non_crossing(preds: Mapping[float, ArrayLike]) -> dict[float, FloatArray]:
    """Rearrange predictions so they are non-decreasing in tau at every row."""
    if not preds:
        raise ValueError("preds must not be empty")
    taus = sorted(_check_tau(t) for t in preds)
    by_tau = {_check_tau(t): as_float_array(v, name="preds") for t, v in preds.items()}
    if len({by_tau[t].size for t in taus}) != 1:
        raise ValueError("all prediction arrays must have equal length")
    stacked = np.sort(np.vstack([by_tau[t] for t in taus]), axis=0)
    return {tau: stacked[k].copy() for k, tau in enumerate(taus)}


def coverage(y: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> float:
    """Fraction of ``y`` inside the closed band ``[lower, upper]``."""
    target = as_float_array(y, name="y")
    low = as_float_array(lower, name="lower", allow_infinite=True)
    high = as_float_array(upper, name="upper", allow_infinite=True)
    if not target.size == low.size == high.size:
        raise ValueError("y, lower and upper must have equal length")
    return float(np.mean((target >= low) & (target <= high)))
