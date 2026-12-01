"""Conformal prediction intervals: split conformal, adaptive (ACI) and conformalized quantiles.

All three use the finite-sample conformal quantile: the ``ceil((n + 1)(1 - alpha))``-th smallest
of ``n`` calibration scores, or an infinite half-width when that rank exceeds ``n``. Under
exchangeability this gives coverage of at least ``1 - alpha``. ``AdaptiveConformal`` (Gibbs and
Candès 2021) drops that assumption for time series by steering its working level ``alpha_t``
after every miss or hit. Intervals are forecasts only; they never size or send orders.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np
from numpy.typing import ArrayLike

from quant_os_core.quant._validation import FloatArray, as_float_array, require_positive


def _check_alpha(alpha: float) -> float:
    value = float(alpha)
    if not np.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1")
    return value


def _conformal_quantile(scores: FloatArray, alpha: float) -> float:
    """Finite-sample ``1 - alpha`` conformal quantile; ``inf`` when there are too few scores."""
    n = scores.size
    if alpha >= 1.0:
        return 0.0
    if alpha <= 0.0 or n == 0:
        return math.inf
    rank = math.ceil((n + 1) * (1.0 - alpha))
    if rank > n:
        return math.inf
    return float(np.partition(scores, rank - 1)[rank - 1])


def split_conformal_interval(
    residuals_calibration: ArrayLike, predictions: ArrayLike, alpha: float = 0.1
) -> tuple[FloatArray, FloatArray]:
    """``(lower, upper)`` = predictions -/+ the conformal quantile of ``|residuals|``."""
    alpha = _check_alpha(alpha)
    scores = np.abs(as_float_array(residuals_calibration, name="residuals_calibration"))
    preds = as_float_array(np.atleast_1d(np.asarray(predictions)), name="predictions")
    half_width = _conformal_quantile(scores, alpha)
    return preds - half_width, preds + half_width


def conformalized_quantile_interval(
    lower_pred_cal: ArrayLike,
    upper_pred_cal: ArrayLike,
    y_cal: ArrayLike,
    lower_pred: ArrayLike,
    upper_pred: ArrayLike,
    alpha: float = 0.1,
) -> tuple[FloatArray, FloatArray]:
    """CQR (Romano et al. 2019): widen a quantile band by the conformal quantile of its misses.

    The score is ``max(lo - y, y - hi)``; a negative quantile narrows an over-wide band.
    """
    alpha = _check_alpha(alpha)
    lo_cal = as_float_array(lower_pred_cal, name="lower_pred_cal")
    hi_cal = as_float_array(upper_pred_cal, name="upper_pred_cal")
    target = as_float_array(y_cal, name="y_cal")
    if not lo_cal.size == hi_cal.size == target.size:
        raise ValueError("calibration arrays must have equal length")
    lo = as_float_array(np.atleast_1d(np.asarray(lower_pred)), name="lower_pred")
    hi = as_float_array(np.atleast_1d(np.asarray(upper_pred)), name="upper_pred")
    if lo.size != hi.size:
        raise ValueError("lower_pred and upper_pred must have equal length")
    scores = np.maximum(lo_cal - target, target - hi_cal)
    correction = _conformal_quantile(scores, alpha)
    return lo - correction, hi + correction


class AdaptiveConformal:
    """Adaptive Conformal Inference for a stream of point forecasts.

    ``alpha_t <- alpha_t + gamma * (alpha - miss_t)``: a miss widens the next interval and a hit
    narrows it, so long-run miss rate tracks ``alpha`` even under distribution shift. ``window``
    keeps only the most recent absolute residuals as calibration scores.
    """

    def __init__(self, alpha: float = 0.1, gamma: float = 0.005, window: int | None = None) -> None:
        self.alpha = _check_alpha(alpha)
        self.gamma = require_positive(gamma, name="gamma")
        if window is not None and window < 1:
            raise ValueError("window must be >= 1 or None")
        self.window = window
        self.alpha_t: float = self.alpha
        self._scores: deque[float] = deque(maxlen=window)
        self.n_updates: int = 0
        self.n_covered: int = 0

    @property
    def coverage(self) -> float:
        """Empirical coverage over all updates so far (NaN before the first update)."""
        if self.n_updates == 0:
            return math.nan
        return self.n_covered / self.n_updates

    def interval(self, prediction: float) -> tuple[float, float]:
        """Interval around ``prediction`` at the current working level ``alpha_t``."""
        centre = float(prediction)
        if not np.isfinite(centre):
            raise ValueError("prediction must be finite")
        scores = np.fromiter(self._scores, dtype=np.float64, count=len(self._scores))
        half_width = _conformal_quantile(scores, self.alpha_t)
        return centre - half_width, centre + half_width

    def update(self, prediction: float, actual: float) -> bool:
        """Score ``actual`` against the current interval, adapt ``alpha_t``; True if covered."""
        target = float(actual)
        if not np.isfinite(target):
            raise ValueError("actual must be finite")
        lower, upper = self.interval(prediction)
        covered = lower <= target <= upper
        self.alpha_t += self.gamma * (self.alpha - (0.0 if covered else 1.0))
        self._scores.append(abs(target - float(prediction)))
        self.n_updates += 1
        self.n_covered += int(covered)
        return covered
