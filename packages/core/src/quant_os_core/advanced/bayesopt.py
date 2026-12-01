"""Gaussian-process Bayesian optimisation for tuning research hyperparameters.

Minimisation convention throughout: lower objective values are better. The optimiser only
proposes parameter values for backtests or model fits; it never sizes, approves or sends
orders. Pure NumPy, no SciPy dependency.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal, overload

import numpy as np
from numpy.typing import ArrayLike

from quant_os_core.quant._validation import FloatArray, require_positive

__all__ = [
    "BayesianOptimizer",
    "GaussianProcess",
    "OptimizationResult",
    "expected_improvement",
    "upper_confidence_bound",
]

Kernel = Literal["rbf", "matern52"]
Acquisition = Literal["ei", "ucb"]

_JITTER = 1e-10
_SQRT2 = math.sqrt(2.0)
_ERF = np.frompyfunc(math.erf, 1, 1)


def _norm_cdf(z: FloatArray) -> FloatArray:
    erf: FloatArray = np.asarray(_ERF(z / _SQRT2), dtype=np.float64)
    return 0.5 * (1.0 + erf)


def _norm_pdf(z: FloatArray) -> FloatArray:
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _as_matrix(values: ArrayLike, *, name: str) -> FloatArray:
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if x.ndim != 2 or x.shape[0] < 1:
        raise ValueError(f"{name} must be a non-empty 1-D or 2-D array")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} must contain only finite values")
    return x.copy()


class GaussianProcess:
    """Zero-mean GP regressor with an isotropic RBF or Matern-5/2 kernel.

    Targets are standardised before fitting; ``signal_var`` and ``noise_var`` are in those
    standardised units. Predictions are returned in the original units.
    """

    def __init__(
        self,
        kernel: Kernel = "rbf",
        length_scale: float = 1.0,
        signal_var: float = 1.0,
        noise_var: float = 1e-6,
    ) -> None:
        if kernel not in ("rbf", "matern52"):
            raise ValueError("kernel must be 'rbf' or 'matern52'")
        self.kernel: Kernel = kernel
        self.length_scale = require_positive(length_scale, name="length_scale")
        self.signal_var = require_positive(signal_var, name="signal_var")
        self.noise_var = require_positive(noise_var, name="noise_var")
        self._x: FloatArray | None = None
        self._y_mean = 0.0
        self._y_std = 1.0
        self._chol: FloatArray | None = None
        self._alpha: FloatArray | None = None
        self._y_norm: FloatArray | None = None

    def covariance(self, left: FloatArray, right: FloatArray) -> FloatArray:
        """Kernel matrix between two point sets."""
        sq = (
            np.sum(left**2, axis=1)[:, None]
            + np.sum(right**2, axis=1)[None, :]
            - 2.0 * left @ right.T
        )
        r = np.sqrt(np.maximum(sq, 0.0)) / self.length_scale
        if self.kernel == "rbf":
            return self.signal_var * np.exp(-0.5 * r * r)
        s5r = math.sqrt(5.0) * r
        return self.signal_var * (1.0 + s5r + 5.0 * r * r / 3.0) * np.exp(-s5r)

    def fit(self, x: ArrayLike, y: ArrayLike) -> GaussianProcess:
        xs = _as_matrix(x, name="X")
        ys = np.asarray(y, dtype=np.float64)
        if ys.ndim != 1 or ys.size != xs.shape[0]:
            raise ValueError("y must be 1-D with one value per row of X")
        if not np.isfinite(ys).all():
            raise ValueError("y must contain only finite values")
        mean = float(ys.mean())
        std = float(ys.std())
        self._y_mean = mean
        self._y_std = std if std > 0.0 else 1.0
        y_norm = (ys - mean) / self._y_std
        k = self.covariance(xs, xs) + (self.noise_var + _JITTER) * np.eye(xs.shape[0])
        chol = np.linalg.cholesky(k)
        self._alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, y_norm))
        self._chol = chol
        self._x = xs
        self._y_norm = y_norm
        return self

    def _fitted(self) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        if self._x is None or self._chol is None or self._alpha is None or self._y_norm is None:
            raise ValueError("GaussianProcess must be fitted first")
        return self._x, self._chol, self._alpha, self._y_norm

    def log_marginal_likelihood(self) -> float:
        """Log marginal likelihood of the standardised training targets."""
        _, chol, alpha, y_norm = self._fitted()
        n = y_norm.size
        return float(
            -0.5 * y_norm @ alpha - np.sum(np.log(np.diag(chol))) - 0.5 * n * math.log(2 * math.pi)
        )

    @overload
    def predict(
        self, x: ArrayLike, return_std: Literal[True] = ...
    ) -> tuple[FloatArray, FloatArray]: ...

    @overload
    def predict(self, x: ArrayLike, return_std: Literal[False]) -> FloatArray: ...

    def predict(
        self, x: ArrayLike, return_std: bool = True
    ) -> tuple[FloatArray, FloatArray] | FloatArray:
        """Posterior mean (and latent-function std) at new points, in original units."""
        train_x, chol, alpha, _ = self._fitted()
        xs = _as_matrix(x, name="X")
        if xs.shape[1] != train_x.shape[1]:
            raise ValueError("X has a different number of columns than the training data")
        k_star = self.covariance(train_x, xs)
        mu = k_star.T @ alpha * self._y_std + self._y_mean
        if not return_std:
            return mu
        v = np.linalg.solve(chol, k_star)
        var = np.maximum(self.signal_var - np.sum(v * v, axis=0), 0.0)
        return mu, np.sqrt(var) * self._y_std

    def optimize_hyperparameters(
        self,
        x: ArrayLike,
        y: ArrayLike,
        *,
        length_scales: Sequence[float] | None = None,
        signal_vars: Sequence[float] | None = None,
        noise_vars: Sequence[float] | None = None,
    ) -> GaussianProcess:
        """Pick kernel hyperparameters by log marginal likelihood over a log grid, then fit."""
        grid_l = list(length_scales) if length_scales is not None else np.logspace(-2, 1, 13)
        grid_s = list(signal_vars) if signal_vars is not None else np.logspace(-1, 1, 5)
        grid_n = list(noise_vars) if noise_vars is not None else [1e-6, 1e-4, 1e-2]
        if not len(grid_l) or not len(grid_s) or not len(grid_n):
            raise ValueError("hyperparameter grids must be non-empty")
        best: tuple[float, float, float, float] | None = None
        for ls in grid_l:
            for sv in grid_s:
                for nv in grid_n:
                    self.length_scale = require_positive(ls, name="length_scale")
                    self.signal_var = require_positive(sv, name="signal_var")
                    self.noise_var = require_positive(nv, name="noise_var")
                    try:
                        lml = self.fit(x, y).log_marginal_likelihood()
                    except np.linalg.LinAlgError:
                        continue
                    if math.isfinite(lml) and (best is None or lml > best[0]):
                        best = (lml, self.length_scale, self.signal_var, self.noise_var)
        if best is None:
            raise ValueError("no hyperparameter setting gave a valid fit")
        _, self.length_scale, self.signal_var, self.noise_var = best
        return self.fit(x, y)


def expected_improvement(
    mu: ArrayLike, sigma: ArrayLike, best: float, xi: float = 0.01
) -> FloatArray:
    """Expected improvement below ``best`` (minimisation: improvement = best - mu - xi).

    Points with ``sigma <= 0`` get 0, as there is no uncertainty left to exploit.
    """
    m = np.asarray(mu, dtype=np.float64)
    s = np.asarray(sigma, dtype=np.float64)
    if m.shape != s.shape:
        raise ValueError("mu and sigma must have the same shape")
    if (s < 0).any():
        raise ValueError("sigma must be >= 0")
    if not math.isfinite(float(best)) or not math.isfinite(float(xi)) or xi < 0:
        raise ValueError("best must be finite and xi finite and >= 0")
    positive = s > 0
    safe = np.where(positive, s, 1.0)
    improvement = float(best) - m - float(xi)
    z = improvement / safe
    ei = improvement * _norm_cdf(z) + safe * _norm_pdf(z)
    return np.where(positive, np.maximum(ei, 0.0), 0.0)


def upper_confidence_bound(mu: ArrayLike, sigma: ArrayLike, kappa: float = 2.0) -> FloatArray:
    """Optimistic score to maximise under minimisation: ``kappa * sigma - mu``."""
    m = np.asarray(mu, dtype=np.float64)
    s = np.asarray(sigma, dtype=np.float64)
    if m.shape != s.shape:
        raise ValueError("mu and sigma must have the same shape")
    if not math.isfinite(float(kappa)) or kappa < 0:
        raise ValueError("kappa must be finite and >= 0")
    return float(kappa) * s - m


@dataclass(frozen=True)
class OptimizationResult:
    """Best point found and every (x, y) evaluation in order."""

    x_best: FloatArray
    y_best: float
    history: list[tuple[FloatArray, float]] = field(default_factory=list)


class BayesianOptimizer:
    """Ask/tell GP optimiser over a box, minimising the objective.

    The first ``n_initial`` proposals come from a Latin hypercube. After that, each proposal
    maximises the acquisition over ``n_candidates`` points: uniform random draws plus
    Gaussian perturbations around the incumbent. ``integer_dims`` lists dimensions that are
    rounded to whole numbers.
    """

    def __init__(
        self,
        bounds: list[tuple[float, float]],
        seed: int = 0,
        n_initial: int = 5,
        acquisition: Acquisition = "ei",
        *,
        integer_dims: Sequence[int] = (),
        kernel: Kernel = "matern52",
        n_candidates: int = 2000,
        xi: float = 0.01,
        kappa: float = 2.0,
    ) -> None:
        if not bounds:
            raise ValueError("bounds must be non-empty")
        lows, highs = [], []
        for pair in bounds:
            if len(pair) != 2:
                raise ValueError("each bound must be a (low, high) pair")
            low, high = float(pair[0]), float(pair[1])
            if not (math.isfinite(low) and math.isfinite(high)) or low >= high:
                raise ValueError("each bound must be finite with low < high")
            lows.append(low)
            highs.append(high)
        self._low = np.array(lows, dtype=np.float64)
        self._high = np.array(highs, dtype=np.float64)
        self.dim = len(bounds)
        if acquisition not in ("ei", "ucb"):
            raise ValueError("acquisition must be 'ei' or 'ucb'")
        if isinstance(n_initial, bool) or not isinstance(n_initial, int) or n_initial < 1:
            raise ValueError("n_initial must be an integer >= 1")
        if isinstance(n_candidates, bool) or not isinstance(n_candidates, int) or n_candidates < 10:
            raise ValueError("n_candidates must be an integer >= 10")
        dims = sorted({int(d) for d in integer_dims})
        if any(d < 0 or d >= self.dim for d in dims):
            raise ValueError("integer_dims must index into bounds")
        self.acquisition: Acquisition = acquisition
        self.n_initial = n_initial
        self.n_candidates = n_candidates
        self.integer_dims = dims
        self.xi = float(xi)
        self.kappa = float(kappa)
        self._rng = np.random.default_rng(seed)
        self._gp = GaussianProcess(kernel=kernel)
        self._initial = self._latin_hypercube(n_initial)
        self._x: list[FloatArray] = []
        self._y: list[float] = []

    def _latin_hypercube(self, n: int) -> FloatArray:
        cells = np.stack([self._rng.permutation(n) for _ in range(self.dim)], axis=1)
        return (cells + self._rng.random((n, self.dim))) / n

    def _to_unit(self, x: FloatArray) -> FloatArray:
        return (x - self._low) / (self._high - self._low)

    def _from_unit(self, u: FloatArray) -> FloatArray:
        x = self._low + np.clip(u, 0.0, 1.0) * (self._high - self._low)
        if self.integer_dims:
            x[self.integer_dims] = np.round(x[self.integer_dims])
            x = np.clip(x, self._low, self._high)
        return x

    def ask(self) -> FloatArray:
        """Next point to evaluate, in original units."""
        n = len(self._y)
        if n < self.n_initial:
            return self._from_unit(self._initial[n])
        unit_x = np.stack([self._to_unit(x) for x in self._x])
        y = np.array(self._y, dtype=np.float64)
        self._gp.optimize_hyperparameters(
            unit_x, y, length_scales=np.logspace(-1.5, 0.5, 9).tolist(), signal_vars=[1.0]
        )
        n_local = self.n_candidates // 4
        incumbent = unit_x[int(np.argmin(y))]
        local = incumbent + self._rng.normal(0.0, 0.05, size=(n_local, self.dim))
        candidates = np.vstack(
            [self._rng.random((self.n_candidates - n_local, self.dim)), np.clip(local, 0.0, 1.0)]
        )
        mu, sigma = self._gp.predict(candidates)
        if self.acquisition == "ei":
            score = expected_improvement(mu, sigma, float(y.min()), self.xi)
        else:
            score = upper_confidence_bound(mu, sigma, self.kappa)
        return self._from_unit(candidates[int(np.argmax(score))])

    def tell(self, x: ArrayLike, y: float) -> None:
        """Record an evaluation of the objective at ``x``."""
        point = np.asarray(x, dtype=np.float64)
        if point.shape != (self.dim,) or not np.isfinite(point).all():
            raise ValueError(f"x must be a finite array of shape ({self.dim},)")
        if (point < self._low).any() or (point > self._high).any():
            raise ValueError("x must lie inside bounds")
        value = float(y)
        if not math.isfinite(value):
            raise ValueError("y must be finite")
        self._x.append(point.copy())
        self._y.append(value)

    @property
    def result(self) -> OptimizationResult:
        if not self._y:
            raise ValueError("no evaluations recorded yet")
        i = int(np.argmin(self._y))
        history = [(x.copy(), y) for x, y in zip(self._x, self._y, strict=True)]
        return OptimizationResult(x_best=self._x[i].copy(), y_best=self._y[i], history=history)

    def minimize(self, func: Callable[[FloatArray], float], n_iter: int) -> OptimizationResult:
        """Run ``n_iter`` ask/evaluate/tell rounds (initial design included)."""
        if isinstance(n_iter, bool) or not isinstance(n_iter, int) or n_iter < 1:
            raise ValueError("n_iter must be an integer >= 1")
        for _ in range(n_iter):
            x = self.ask()
            self.tell(x, float(func(x)))
        return self.result
