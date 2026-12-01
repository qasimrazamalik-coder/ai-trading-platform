"""Gaussian and Student-t copulas on pseudo-observations, with tail dependence.

Research-only dependence modelling. Margins are removed by ranking (pseudo-observations),
so the copulas describe joint co-movement, not the size of moves.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import lgamma, log, pi

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import kendalltau, norm, rankdata
from scipy.stats import t as student_t

from quant_os_core.quant._validation import FloatArray, paired_float_arrays, require_probability

_DEFAULT_NU_GRID: tuple[float, ...] = tuple(float(v) for v in range(2, 31))


def _as_matrix(data: ArrayLike, *, name: str, min_rows: int, min_cols: int) -> FloatArray:
    matrix = np.asarray(data, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional (n_obs, n_vars)")
    if matrix.shape[0] < min_rows:
        raise ValueError(f"{name} must contain at least {min_rows} rows")
    if matrix.shape[1] < min_cols:
        raise ValueError(f"{name} must contain at least {min_cols} columns")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must contain only finite values")
    return matrix.copy()


def _as_uniforms(u: ArrayLike, *, dim: int | None = None) -> FloatArray:
    matrix = _as_matrix(u, name="u", min_rows=2, min_cols=2)
    if ((matrix <= 0.0) | (matrix >= 1.0)).any():
        raise ValueError("u must lie strictly inside (0, 1); use pseudo_observations first")
    if dim is not None and matrix.shape[1] != dim:
        raise ValueError(f"u must have {dim} columns to match the fitted copula")
    return matrix


def _nearest_correlation(matrix: FloatArray) -> FloatArray:
    """Symmetrise, clip eigenvalues to stay positive definite and rescale to unit diagonal."""
    sym = (matrix + matrix.T) / 2.0
    values, vectors = np.linalg.eigh(sym)
    clipped = (vectors * np.maximum(values, 1e-6)) @ vectors.T
    scale = np.sqrt(np.diag(clipped))
    corr: FloatArray = clipped / np.outer(scale, scale)
    np.fill_diagonal(corr, 1.0)
    return corr


def _check_correlation(corr: FloatArray) -> FloatArray:
    if corr.ndim != 2 or corr.shape[0] != corr.shape[1] or corr.shape[0] < 2:
        raise ValueError("correlation must be a square matrix with at least 2 variables")
    if not np.allclose(corr, corr.T) or not np.allclose(np.diag(corr), 1.0):
        raise ValueError("correlation must be symmetric with a unit diagonal")
    if np.linalg.eigvalsh(corr).min() <= 0.0:
        raise ValueError("correlation must be positive definite")
    return corr


def pseudo_observations(data: ArrayLike) -> FloatArray:
    """Column-wise ranks scaled to (0, 1): rank / (n + 1), ties averaged."""
    matrix = _as_matrix(data, name="data", min_rows=2, min_cols=1)
    ranks = np.asarray(rankdata(matrix, axis=0), dtype=np.float64)
    result: FloatArray = ranks / (matrix.shape[0] + 1.0)
    return result


def _gaussian_log_density(z: FloatArray, corr: FloatArray) -> float:
    _, logdet = np.linalg.slogdet(corr)
    inv = np.linalg.inv(corr) - np.eye(corr.shape[0])
    quad = np.einsum("ij,jk,ik->i", z, inv, z)
    return float(-0.5 * z.shape[0] * logdet - 0.5 * quad.sum())


def _t_log_density(x: FloatArray, corr: FloatArray, nu: float) -> float:
    n, d = x.shape
    _, logdet = np.linalg.slogdet(corr)
    inv = np.linalg.inv(corr)
    quad = np.einsum("ij,jk,ik->i", x, inv, x)
    joint = (
        n * (lgamma((nu + d) / 2.0) - lgamma(nu / 2.0) - 0.5 * d * log(nu * pi) - 0.5 * logdet)
        - (nu + d) / 2.0 * np.log1p(quad / nu).sum()
    )
    margins = (
        n * d * (lgamma((nu + 1.0) / 2.0) - lgamma(nu / 2.0) - 0.5 * log(nu * pi))
        - (nu + 1.0) / 2.0 * np.log1p(x**2 / nu).sum()
    )
    return float(joint - margins)


@dataclass(frozen=True)
class GaussianCopula:
    """Gaussian copula with correlation matrix ``corr``."""

    corr: FloatArray

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "corr", _check_correlation(np.asarray(self.corr, dtype=np.float64))
        )

    @classmethod
    def fit(cls, u: ArrayLike) -> GaussianCopula:
        """Fit by the correlation of normal scores ``Phi^-1(u)``."""
        z = np.asarray(norm.ppf(_as_uniforms(u)), dtype=np.float64)
        return cls(_nearest_correlation(np.corrcoef(z, rowvar=False)))

    @property
    def dim(self) -> int:
        return int(self.corr.shape[0])

    def sample(self, n: int, seed: int = 0) -> FloatArray:
        """Draw ``n`` uniform vectors from the copula."""
        if n < 1:
            raise ValueError("n must be >= 1")
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((n, self.dim)) @ np.linalg.cholesky(self.corr).T
        return np.asarray(norm.cdf(z), dtype=np.float64)

    def log_likelihood(self, u: ArrayLike) -> float:
        """Total copula log-density of the rows of ``u``."""
        z = np.asarray(norm.ppf(_as_uniforms(u, dim=self.dim)), dtype=np.float64)
        return _gaussian_log_density(z, self.corr)


@dataclass(frozen=True)
class StudentTCopula:
    """Student-t copula with correlation ``corr`` and degrees of freedom ``nu``."""

    corr: FloatArray
    nu: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "corr", _check_correlation(np.asarray(self.corr, dtype=np.float64))
        )
        if not np.isfinite(self.nu) or self.nu <= 0.0:
            raise ValueError("nu must be finite and > 0")

    @classmethod
    def fit(cls, u: ArrayLike, nu_grid: Sequence[float] = _DEFAULT_NU_GRID) -> StudentTCopula:
        """Correlation from Kendall's tau (``sin(pi tau / 2)``), nu by profile likelihood."""
        uniforms = _as_uniforms(u)
        grid = [float(v) for v in nu_grid]
        if not grid or any(not np.isfinite(v) or v <= 0.0 for v in grid):
            raise ValueError("nu_grid must be a non-empty sequence of positive values")
        d = uniforms.shape[1]
        tau = np.eye(d)
        for i in range(d):
            for j in range(i + 1, d):
                tau[i, j] = tau[j, i] = float(kendalltau(uniforms[:, i], uniforms[:, j])[0])
        corr = _nearest_correlation(np.sin(np.pi * tau / 2.0))
        best_nu, best_ll = grid[0], -np.inf
        for nu in grid:
            x = np.asarray(student_t.ppf(uniforms, nu), dtype=np.float64)
            ll = _t_log_density(x, corr, nu)
            if ll > best_ll:
                best_nu, best_ll = nu, ll
        return cls(corr, best_nu)

    @property
    def dim(self) -> int:
        return int(self.corr.shape[0])

    def sample(self, n: int, seed: int = 0) -> FloatArray:
        """Draw ``n`` uniform vectors: correlated normals over a shared chi-square mixer."""
        if n < 1:
            raise ValueError("n must be >= 1")
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((n, self.dim)) @ np.linalg.cholesky(self.corr).T
        w = rng.chisquare(self.nu, size=(n, 1)) / self.nu
        return np.asarray(student_t.cdf(z / np.sqrt(w), self.nu), dtype=np.float64)

    def log_likelihood(self, u: ArrayLike) -> float:
        """Total copula log-density of the rows of ``u``."""
        x = np.asarray(student_t.ppf(_as_uniforms(u, dim=self.dim), self.nu), dtype=np.float64)
        return _t_log_density(x, self.corr, self.nu)

    def tail_dependence(self, i: int = 0, j: int = 1) -> float:
        """Symmetric tail dependence of pair (i, j): ``2 t_{nu+1}(-sqrt((nu+1)(1-r)/(1+r)))``."""
        if not (0 <= i < self.dim and 0 <= j < self.dim) or i == j:
            raise ValueError("i and j must be distinct variable indices")
        rho = float(self.corr[i, j])
        arg = -np.sqrt((self.nu + 1.0) * (1.0 - rho) / (1.0 + rho))
        return float(2.0 * student_t.cdf(arg, self.nu + 1.0))


def empirical_tail_dependence(x: ArrayLike, y: ArrayLike, q: float = 0.05) -> tuple[float, float]:
    """Empirical (lower, upper) tail dependence at quantile ``q`` on pseudo-observations."""
    q = require_probability(q, name="q")
    if not 0.0 < q < 0.5:
        raise ValueError("q must be strictly between 0 and 0.5")
    left, right = paired_float_arrays(x, y, left_name="x", right_name="y", min_size=2)
    u = pseudo_observations(np.column_stack([left, right]))
    in_low = u[:, 0] <= q
    in_high = u[:, 0] > 1.0 - q
    if not in_low.any() or not in_high.any():
        raise ValueError("q is too small for the sample size")
    lower = float(np.mean(u[in_low, 1] <= q))
    upper = float(np.mean(u[in_high, 1] > 1.0 - q))
    return lower, upper
