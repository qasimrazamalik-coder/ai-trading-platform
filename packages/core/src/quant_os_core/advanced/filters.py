"""State-space filters: Kalman local level, Kalman dynamic regression, particle-filter SV.

Defaults:
- Local level starts from a diffuse prior centred on the first observation (variance 1e7 times
  the observation variance); the first observation is left out of the log-likelihood.
- Dynamic regression starts at intercept 0, beta 0 with a diffuse covariance (1e4 * I); the
  state random walk has covariance ``delta / (1 - delta) * I``.
- The particle filter is a bootstrap filter with systematic resampling at every step.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from quant_os_core.quant._validation import (
    FloatArray,
    as_float_array,
    paired_float_arrays,
    require_positive,
)

_DIFFUSE = 1e7
_REGRESSION_PRIOR_VAR = 1e4
_LOG_2PI = math.log(2.0 * math.pi)
_GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0

_Objective = Callable[[float], float]


@dataclass(frozen=True)
class KalmanResult:
    """Filtered state means and variances plus the Gaussian log-likelihood."""

    means: FloatArray
    variances: FloatArray
    log_likelihood: float


@dataclass(frozen=True)
class LocalLevelFit:
    """Maximum-likelihood variances for the local-level model and the filter run at them."""

    process_var: float
    obs_var: float
    result: KalmanResult


@dataclass(frozen=True)
class DynamicRegressionResult:
    """Time-varying intercept and beta, the one-step spread and its predicted std."""

    intercepts: FloatArray
    betas: FloatArray
    spread: FloatArray
    spread_std: FloatArray


@dataclass(frozen=True)
class ParticleFilterResult:
    """Filtered log-volatility mean, effective sample size per step and log-likelihood."""

    log_vol_mean: FloatArray
    effective_sample_size: FloatArray
    log_likelihood: float


@dataclass(frozen=True)
class _Pass:
    means: FloatArray
    variances: FloatArray
    innovations: FloatArray
    innovation_vars: FloatArray


class KalmanLocalLevel:
    """Random walk plus noise: ``level_t = level_{t-1} + w``, ``y_t = level_t + v``."""

    def __init__(self, process_var: float, obs_var: float) -> None:
        self.process_var = require_positive(process_var, name="process_var")
        self.obs_var = require_positive(obs_var, name="obs_var")

    def filter(self, values: ArrayLike) -> KalmanResult:
        x = as_float_array(values, min_size=2)
        run = _local_level_pass(x, self.process_var, self.obs_var)
        v, f = run.innovations[1:], run.innovation_vars[1:]
        log_lik = -0.5 * float(np.sum(_LOG_2PI + np.log(f) + v * v / f))
        return KalmanResult(run.means, run.variances, log_lik)


def fit_local_level(values: ArrayLike) -> LocalLevelFit:
    """Fit both variances by maximising the concentrated log-likelihood.

    The observation variance is concentrated out; the signal-to-noise ratio ``q = process/obs``
    is searched on a log grid over [1e-6, 1e3], then refined with golden-section search.
    """
    x = as_float_array(values, min_size=3)
    if float(np.ptp(x)) == 0.0:
        raise ValueError("values must not be constant")
    grid = np.linspace(math.log(1e-6), math.log(1e3), 28)
    scores = [_concentrated(x, g)[0] for g in grid]
    best = int(np.argmax(scores))
    lo = grid[max(best - 1, 0)]
    hi = grid[min(best + 1, grid.size - 1)]
    log_q = _golden_max(lambda g: _concentrated(x, g)[0], float(lo), float(hi))
    _, scale = _concentrated(x, log_q)
    model = KalmanLocalLevel(math.exp(log_q) * scale, scale)
    return LocalLevelFit(model.process_var, model.obs_var, model.filter(x))


def kalman_dynamic_regression(
    y: ArrayLike, x: ArrayLike, delta: float = 1e-4, obs_var: float = 1e-3
) -> DynamicRegressionResult:
    """Regress ``y_t = alpha_t + beta_t * x_t + e`` with random-walk coefficients."""
    xs, ys = paired_float_arrays(x, y, left_name="x", right_name="y")
    if not (np.isfinite(delta) and 0.0 < delta < 1.0):
        raise ValueError("delta must be strictly between 0 and 1")
    noise = require_positive(obs_var, name="obs_var")
    drift = delta / (1.0 - delta) * np.eye(2)
    theta = np.zeros(2)
    cov = _REGRESSION_PRIOR_VAR * np.eye(2)
    n = xs.size
    intercepts, betas = np.empty(n), np.empty(n)
    spread, spread_std = np.empty(n), np.empty(n)
    for t in range(n):
        cov = cov + drift
        h = np.array([1.0, xs[t]])
        f = float(h @ cov @ h) + noise
        e = ys[t] - float(h @ theta)
        gain = cov @ h / f
        theta = theta + gain * e
        cov = cov - np.outer(gain, h @ cov)
        intercepts[t], betas[t] = theta
        spread[t], spread_std[t] = e, math.sqrt(f)
    return DynamicRegressionResult(intercepts, betas, spread, spread_std)


def particle_filter_stochastic_vol(
    returns: ArrayLike,
    n_particles: int = 1000,
    mu: float = -1.0,
    phi: float = 0.95,
    sigma_eta: float = 0.2,
    seed: int = 0,
) -> ParticleFilterResult:
    """Bootstrap particle filter for the stochastic-volatility model.

    ``h_t = mu + phi (h_{t-1} - mu) + sigma_eta * eta_t`` and ``r_t = exp(h_t / 2) * eps_t``.
    """
    r = as_float_array(returns, name="returns", min_size=1)
    if n_particles < 2:
        raise ValueError("n_particles must be >= 2")
    if not (np.isfinite(phi) and abs(phi) < 1.0):
        raise ValueError("phi must satisfy |phi| < 1")
    if not np.isfinite(mu):
        raise ValueError("mu must be finite")
    sigma = require_positive(sigma_eta, name="sigma_eta")
    rng = np.random.default_rng(seed)
    h = mu + sigma / math.sqrt(1.0 - phi * phi) * rng.standard_normal(n_particles)
    means, ess = np.empty(r.size), np.empty(r.size)
    log_lik = 0.0
    for t in range(r.size):
        h = mu + phi * (h - mu) + sigma * rng.standard_normal(n_particles)
        log_w = -0.5 * (_LOG_2PI + h + r[t] * r[t] * np.exp(-h))
        peak = float(np.max(log_w))
        w = np.exp(log_w - peak)
        total = float(np.sum(w))
        log_lik += peak + math.log(total / n_particles)
        w /= total
        means[t] = float(w @ h)
        ess[t] = 1.0 / float(w @ w)
        h = h[_systematic_resample(w, rng)]
    return ParticleFilterResult(means, ess, log_lik)


def _local_level_pass(x: FloatArray, q: float, r: float) -> _Pass:
    n = x.size
    means, variances = np.empty(n), np.empty(n)
    innovations, innovation_vars = np.empty(n), np.empty(n)
    level, var = x[0], _DIFFUSE * r
    for t in range(n):
        if t > 0:
            var += q
        f = var + r
        v = x[t] - level
        gain = var / f
        level += gain * v
        var *= 1.0 - gain
        means[t], variances[t] = level, var
        innovations[t], innovation_vars[t] = v, f
    return _Pass(means, variances, innovations, innovation_vars)


def _concentrated(x: FloatArray, log_q: float) -> tuple[float, float]:
    run = _local_level_pass(x, math.exp(log_q), 1.0)
    v, f = run.innovations[1:], run.innovation_vars[1:]
    scale = max(float(np.mean(v * v / f)), 1e-300)
    log_lik = -0.5 * float(np.sum(_LOG_2PI + np.log(f * scale) + 1.0))
    return log_lik, scale


def _golden_max(fn: _Objective, lo: float, hi: float, iters: int = 60) -> float:
    a, b = lo, hi
    c, d = b - _GOLDEN * (b - a), a + _GOLDEN * (b - a)
    fc, fd = fn(c), fn(d)
    for _ in range(iters):
        if fc >= fd:
            b, d, fd = d, c, fc
            c = b - _GOLDEN * (b - a)
            fc = fn(c)
        else:
            a, c, fc = c, d, fd
            d = a + _GOLDEN * (b - a)
            fd = fn(d)
    return (a + b) / 2.0


def _systematic_resample(weights: FloatArray, rng: np.random.Generator) -> np.ndarray:
    n = weights.size
    positions = (rng.random() + np.arange(n)) / n
    idx = np.searchsorted(np.cumsum(weights), positions)
    return np.minimum(idx, n - 1)
