"""Monte Carlo paths, stationary block bootstrap and drawdown distributions.

Research simulation only: prices, returns and drawdowns here are plain floats, not money.
Nothing in this module sizes or sends orders; ledger and order amounts stay ``Decimal``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from quant_os_core.quant._validation import FloatArray, as_float_array, require_positive


def _as_paths(values: ArrayLike, *, name: str) -> FloatArray:
    """Return a 2-D (n_paths, n_steps) array; a 1-D input is one path."""
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 1:
        raise ValueError(f"{name} must be a non-empty 1-D or 2-D array")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must contain only finite values")
    return matrix.copy()


def gbm_paths(
    s0: float,
    mu: float,
    sigma: float,
    n_steps: int,
    n_paths: int,
    dt: float = 1.0 / 252.0,
    seed: int = 0,
) -> FloatArray:
    """Geometric Brownian motion paths, shape ``(n_paths, n_steps + 1)``, column 0 is ``s0``."""
    s0 = require_positive(s0, name="s0")
    dt = require_positive(dt, name="dt")
    if not np.isfinite(mu):
        raise ValueError("mu must be finite")
    if not np.isfinite(sigma) or sigma < 0.0:
        raise ValueError("sigma must be finite and >= 0")
    if n_steps < 1 or n_paths < 1:
        raise ValueError("n_steps and n_paths must be >= 1")
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal((n_paths, n_steps))
    log_steps = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * shocks
    log_paths = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(log_steps, axis=1)], axis=1)
    result: FloatArray = s0 * np.exp(log_paths)
    return result


def stationary_block_bootstrap(
    returns: ArrayLike,
    n_paths: int,
    path_len: int | None = None,
    mean_block: float = 10.0,
    seed: int = 0,
) -> FloatArray:
    """Politis-Romano stationary bootstrap, shape ``(n_paths, path_len)``.

    Blocks start at uniform random indices and have geometric lengths with mean
    ``mean_block``; indices wrap around the end of the sample (circular).
    """
    sample = as_float_array(returns, name="returns", min_size=2)
    n = sample.size
    length = n if path_len is None else int(path_len)
    if n_paths < 1 or length < 1:
        raise ValueError("n_paths and path_len must be >= 1")
    mean_block = require_positive(mean_block, name="mean_block")
    if mean_block < 1.0:
        raise ValueError("mean_block must be >= 1")
    p_new = 1.0 / mean_block
    rng = np.random.default_rng(seed)
    idx = np.empty((n_paths, length), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, size=n_paths)
    restart = rng.random((n_paths, length)) < p_new
    fresh = rng.integers(0, n, size=(n_paths, length))
    for step in range(1, length):
        idx[:, step] = np.where(restart[:, step], fresh[:, step], (idx[:, step - 1] + 1) % n)
    result: FloatArray = sample[idx]
    return result


def max_drawdown_distribution(paths_or_returns: ArrayLike, from_returns: bool = True) -> FloatArray:
    """Maximum drawdown (fraction in [0, 1]) of each path.

    With ``from_returns`` the rows are simple returns compounded from 1.0 (each must be > -1);
    otherwise the rows are positive price or equity levels.
    """
    data = _as_paths(paths_or_returns, name="paths_or_returns")
    if from_returns:
        if (data <= -1.0).any():
            raise ValueError("returns must be > -1")
        equity = np.concatenate(
            [np.ones((data.shape[0], 1)), np.cumprod(1.0 + data, axis=1)], axis=1
        )
    else:
        if (data <= 0.0).any():
            raise ValueError("price paths must be > 0")
        equity = data
    peaks = np.maximum.accumulate(equity, axis=1)
    drawdowns = 1.0 - equity / peaks
    result: FloatArray = np.clip(drawdowns.max(axis=1), 0.0, 1.0)
    return result


def summarize_distribution(
    values: ArrayLike, quantiles: Sequence[float] = (0.05, 0.5, 0.95)
) -> dict[str, float]:
    """Mean, std, min, max and the requested quantiles (keys like ``"q0.05"``)."""
    data = as_float_array(values, name="values")
    summary = {
        "mean": float(np.mean(data)),
        "std": float(np.std(data, ddof=1)) if data.size > 1 else 0.0,
        "min": float(np.min(data)),
        "max": float(np.max(data)),
    }
    for q in quantiles:
        level = float(q)
        if not np.isfinite(level) or not 0.0 <= level <= 1.0:
            raise ValueError("quantiles must be between 0 and 1")
        summary[f"q{level:g}"] = float(np.quantile(data, level))
    return summary


def probability_of_loss(returns_paths: ArrayLike, horizon: int) -> float:
    """Share of paths whose compounded return over the first ``horizon`` steps is below zero."""
    data = _as_paths(returns_paths, name="returns_paths")
    if horizon < 1 or horizon > data.shape[1]:
        raise ValueError("horizon must be in [1, n_steps]")
    if (data <= -1.0).any():
        raise ValueError("returns must be > -1")
    growth = np.prod(1.0 + data[:, :horizon], axis=1)
    return float(np.mean(growth < 1.0))
