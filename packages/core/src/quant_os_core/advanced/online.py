"""Online learning: recursive least squares, expert aggregation and uncertainty sampling.

``RecursiveLeastSquares`` updates a linear model one observation at a time; a forgetting factor
below 1 discounts old data so the fit tracks drifting coefficients. ``ExponentiatedGradientExperts``
is Hedge over model forecasts (weights proportional to ``exp(-eta * cumulative loss)``) and
``FixedShareExperts`` (Herbster and Warmuth 1998) mixes a share back to uniform each step so it
can switch to a new best expert. ``uncertainty_sampling`` ranks candidates for active learning.
Outputs are forecasts, weights and indices only; nothing here sizes or sends orders.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from quant_os_core.quant._validation import FloatArray, as_float_array, require_positive

IntArray = np.ndarray[tuple[int], np.dtype[np.intp]]
LossName = Literal["squared", "absolute"]
SamplingMethod = Literal["std", "margin", "entropy"]


class RecursiveLeastSquares:
    """Exponentially weighted recursive least squares (no intercept; add a constant feature)."""

    def __init__(self, n_features: int, forgetting: float = 0.99, delta: float = 100.0) -> None:
        if n_features < 1:
            raise ValueError("n_features must be >= 1")
        lam = float(forgetting)
        if not np.isfinite(lam) or not 0.0 < lam <= 1.0:
            raise ValueError("forgetting must be in (0, 1]")
        self.n_features = int(n_features)
        self.forgetting = lam
        self.delta = require_positive(delta, name="delta")
        self._theta: FloatArray = np.zeros(self.n_features)
        self._p: FloatArray = np.eye(self.n_features) * self.delta
        self.n_updates: int = 0

    @property
    def coef_(self) -> FloatArray:
        """Current coefficient vector (a copy)."""
        return self._theta.copy()

    def _features(self, x: ArrayLike) -> FloatArray:
        vector = as_float_array(np.atleast_1d(np.asarray(x)), name="x")
        if vector.size != self.n_features:
            raise ValueError(f"x must have {self.n_features} feature(s)")
        return vector

    def predict(self, x: ArrayLike) -> float:
        """Forecast for feature vector ``x`` with the current coefficients."""
        return float(self._features(x) @ self._theta)

    def update(self, x: ArrayLike, y: float) -> float:
        """Absorb ``(x, y)``; returns the forecast made *before* the update (a true one-step)."""
        vector = self._features(x)
        target = float(y)
        if not np.isfinite(target):
            raise ValueError("y must be finite")
        prediction = float(vector @ self._theta)
        px = self._p @ vector
        gain = px / (self.forgetting + float(vector @ px))
        self._theta = self._theta + gain * (target - prediction)
        p_next = (self._p - np.outer(gain, px)) / self.forgetting
        self._p = 0.5 * (p_next + p_next.T)
        self.n_updates += 1
        return prediction


class ExponentiatedGradientExperts:
    """Hedge: multiplicative weights over experts from each expert's own loss."""

    def __init__(self, n_experts: int, eta: float = 0.5) -> None:
        if n_experts < 1:
            raise ValueError("n_experts must be >= 1")
        self.n_experts = int(n_experts)
        self.eta = require_positive(eta, name="eta")
        self._weights: FloatArray = np.full(self.n_experts, 1.0 / self.n_experts)

    @property
    def weights(self) -> FloatArray:
        """Current expert weights (non-negative, sum 1)."""
        return self._weights.copy()

    def _forecasts(self, expert_forecasts: ArrayLike) -> FloatArray:
        forecasts = as_float_array(expert_forecasts, name="expert_forecasts")
        if forecasts.size != self.n_experts:
            raise ValueError(f"expert_forecasts must have {self.n_experts} entries")
        return forecasts

    def predict(self, expert_forecasts: ArrayLike) -> float:
        """Weighted average of the experts' forecasts."""
        return float(self._weights @ self._forecasts(expert_forecasts))

    def _mix(self, weights: FloatArray) -> FloatArray:
        return weights

    def update(
        self, expert_forecasts: ArrayLike, actual: float, loss: LossName = "squared"
    ) -> FloatArray:
        """Down-weight each expert by ``exp(-eta * loss)``; returns the new weights."""
        forecasts = self._forecasts(expert_forecasts)
        target = float(actual)
        if not np.isfinite(target):
            raise ValueError("actual must be finite")
        error = forecasts - target
        if loss == "squared":
            losses = error**2
        elif loss == "absolute":
            losses = np.abs(error)
        else:
            raise ValueError("loss must be 'squared' or 'absolute'")
        # Work in log space and shift by the max so a huge loss cannot underflow every weight.
        log_w = np.log(np.maximum(self._weights, np.finfo(np.float64).tiny)) - self.eta * losses
        raw = np.exp(log_w - log_w.max())
        self._weights = self._mix(raw / raw.sum())
        return self.weights


class FixedShareExperts(ExponentiatedGradientExperts):
    """Hedge plus a fixed share ``alpha_share`` redistributed uniformly after every update."""

    def __init__(self, n_experts: int, eta: float = 0.5, alpha_share: float = 0.01) -> None:
        super().__init__(n_experts, eta)
        share = float(alpha_share)
        if not np.isfinite(share) or not 0.0 <= share <= 1.0:
            raise ValueError("alpha_share must be between 0 and 1")
        self.alpha_share = share

    def _mix(self, weights: FloatArray) -> FloatArray:
        result: FloatArray = (1.0 - self.alpha_share) * weights + self.alpha_share / weights.size
        return result


def _probabilities(values: ArrayLike) -> FloatArray:
    proba = np.asarray(values, dtype=np.float64)
    if proba.ndim == 1:
        proba = np.column_stack([1.0 - proba, proba])
    if proba.ndim != 2 or proba.shape[1] < 2:
        raise ValueError("probabilities must be 1-D (binary) or (n, n_classes >= 2)")
    if not np.isfinite(proba).all() or (proba < 0.0).any() or (proba > 1.0).any():
        raise ValueError("probabilities must lie in [0, 1]")
    if not np.allclose(proba.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("class probabilities must sum to 1 in every row")
    return proba


def uncertainty_sampling(
    candidates_std_or_proba: ArrayLike, k: int, method: SamplingMethod = "std"
) -> IntArray:
    """Indices of the ``k`` most uncertain candidates, most uncertain first.

    ``std``: largest predictive standard deviation. ``margin``: smallest gap between the top two
    class probabilities. ``entropy``: largest Shannon entropy of the class probabilities.
    Binary probabilities may be passed as a 1-D array of P(class 1).
    """
    if method == "std":
        stds = as_float_array(candidates_std_or_proba, name="candidates_std_or_proba")
        if (stds < 0.0).any():
            raise ValueError("standard deviations must be >= 0")
        uncertainty = stds
    elif method in ("margin", "entropy"):
        proba = _probabilities(candidates_std_or_proba)
        if method == "margin":
            top_two = np.sort(proba, axis=1)[:, -2:]
            uncertainty = -(top_two[:, 1] - top_two[:, 0])
        else:
            safe = np.where(proba > 0.0, proba, 1.0)
            uncertainty = -np.sum(proba * np.log(safe), axis=1)
    else:
        raise ValueError("method must be 'std', 'margin' or 'entropy'")
    if not 1 <= k <= uncertainty.size:
        raise ValueError(f"k must be between 1 and {uncertainty.size}")
    order: IntArray = np.argsort(-uncertainty, kind="stable")[:k].astype(np.intp)
    return order
