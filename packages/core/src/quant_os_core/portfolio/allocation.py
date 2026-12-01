"""Dynamic capital allocation across strategy sleeves (research weights only).

Every allocator here turns a ``(T, K)`` matrix of past sleeve returns (one column per
strategy) into a vector of target sleeve weights. The weights are proposals: they never size,
approve or send an order. Every order still passes the Shariah gate, the risk engine, the
edge-over-cost filter and the protections, and per-position caps live in the risk engine.

Weights are long-only and their sum (gross exposure) is at most ``1.0``; whatever is left over
is cash. Leverage stays 1.0 in halal and conventional mode, so a gross cap above 1.0 is refused
unless the caller passes ``allow_gross_above_one=True`` (research only). Weights are floats for
research; ``to_decimal_weights`` is the boundary that turns them into ``Decimal`` values that
never sum above 1.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import nnls

from quant_os_core.advanced.bandits import DiscountedThompsonGaussian, allocation_weights
from quant_os_core.portfolio.optimization import inverse_volatility_weights, risk_parity_weights
from quant_os_core.quant._validation import FloatArray, require_positive, require_probability
from quant_os_core.quant.performance import sharpe_ratio
from quant_os_core.quant.portfolio import covariance_matrix, nearest_psd
from quant_os_core.quant.returns import max_drawdown
from quant_os_core.regimes.base import RegimeEstimate

__all__ = [
    "AllocationResult",
    "Allocator",
    "DrawdownThrottle",
    "FractionalKelly",
    "InverseVolatility",
    "RegimeConditional",
    "RiskParity",
    "ThompsonAllocator",
    "VolatilityTarget",
    "compare_allocators",
    "no_trade_band",
    "rebalance_schedule",
    "shrunk_covariance",
    "to_decimal_weights",
    "turnover_limited",
    "walk_forward_allocation",
]

_TOL = 1e-9
_SPOT_MAX_GROSS = 1.0


@runtime_checkable
class Allocator(Protocol):
    """Anything with a ``name`` and ``weights(history) -> (K,) array``."""

    name: str

    def weights(self, history: ArrayLike) -> FloatArray: ...


def _history(history: ArrayLike, *, min_rows: int = 2) -> FloatArray:
    matrix = np.asarray(history, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] < 1:
        raise ValueError("history must be a 2-D array of shape (T, K) with K >= 1")
    if matrix.shape[0] < min_rows:
        raise ValueError(f"history must have at least {min_rows} rows")
    if not np.isfinite(matrix).all():
        raise ValueError("history must contain only finite values")
    return matrix


def _require_int(value: int, *, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _gross_cap(max_gross: float, allow_gross_above_one: bool) -> float:
    cap = require_positive(max_gross, name="max_gross")
    if cap > _SPOT_MAX_GROSS and not allow_gross_above_one:
        raise ValueError(
            "max_gross above 1.0 needs allow_gross_above_one=True "
            "(leverage stays 1.0 in halal and conventional mode)"
        )
    return cap


def _check_weights(
    weights: ArrayLike,
    *,
    n_assets: int | None,
    max_gross: float = _SPOT_MAX_GROSS,
    name: str = "weights",
) -> FloatArray:
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.size == 0 or (n_assets is not None and w.size != n_assets):
        expected = "a non-empty 1-D array" if n_assets is None else f"shape ({n_assets},)"
        raise ValueError(f"{name} must be {expected}")
    if not np.isfinite(w).all():
        raise ValueError(f"{name} must contain only finite values")
    w = np.where((w < 0.0) & (w > -_TOL), 0.0, w) + 0.0
    if np.any(w < 0.0):
        raise ValueError(f"{name} must be long-only (no negative weights)")
    if float(np.sum(w)) > max_gross + _TOL:
        raise ValueError(f"{name} sum to more than the gross cap {max_gross:g}")
    return np.asarray(w, dtype=np.float64)


def _cap(weights: FloatArray, max_gross: float) -> FloatArray:
    total = float(np.sum(weights))
    if total > max_gross:
        return weights * (max_gross / total)
    return weights


def _require_allocator(value: object, *, name: str) -> None:
    if not callable(getattr(value, "weights", None)):
        raise ValueError(f"{name} must be an allocator with a weights(history) method")


def shrunk_covariance(
    history: ArrayLike, shrinkage: float | None = None
) -> tuple[FloatArray, float]:
    """Covariance shrunk toward a scaled identity; returns ``(covariance, intensity)``.

    ``shrinkage=None`` uses the Ledoit-Wolf (2004) optimal intensity for the constant-variance
    target ``mean(var) * I``; a float in ``[0, 1]`` fixes it. The sample matrix uses ``1/T``.
    """
    h = _history(history)
    t, k = h.shape
    x = h - h.mean(axis=0)
    sample = x.T @ x / t
    target = np.eye(k) * (float(np.trace(sample)) / k)
    if shrinkage is None:
        d2 = float(np.sum((sample - target) ** 2))
        if d2 <= 0.0:
            delta = 1.0
        else:
            row_norms = np.sum(x * x, axis=1)
            b_bar2 = (float(np.sum(row_norms**2)) - t * float(np.sum(sample**2))) / t**2
            delta = min(max(b_bar2, 0.0), d2) / d2
    else:
        delta = require_probability(shrinkage, name="shrinkage")
    shrunk: FloatArray = (1.0 - delta) * sample + delta * target
    return shrunk, delta


class InverseVolatility:
    """Weights proportional to ``1 / sample volatility``, fully invested."""

    name = "inverse_volatility"

    def weights(self, history: ArrayLike) -> FloatArray:
        h = _history(history)
        return inverse_volatility_weights(covariance_matrix(h))


class RiskParity:
    """Equal risk contribution, delegated to ``optimization.risk_parity_weights``."""

    name = "risk_parity"

    def weights(self, history: ArrayLike) -> FloatArray:
        h = _history(history)
        return risk_parity_weights(covariance_matrix(h))


class FractionalKelly:
    """Long-only fractional Kelly on shrunk moments.

    Solves ``max w'mu - w' S w / 2`` subject to ``w >= 0`` exactly (non-negative least squares on
    the Cholesky factor), multiplies by ``fraction`` and scales down to ``max_gross`` if needed.
    A sleeve with negative expected return gets zero weight unless it hedges another sleeve.
    """

    def __init__(
        self,
        fraction: float = 0.25,
        shrinkage: float | None = None,
        *,
        max_gross: float = _SPOT_MAX_GROSS,
        allow_gross_above_one: bool = False,
    ) -> None:
        value = float(fraction)
        if not math.isfinite(value) or not 0.0 < value <= 1.0:
            raise ValueError("fraction must be in (0, 1]")
        if shrinkage is not None:
            require_probability(shrinkage, name="shrinkage")
        self.fraction = value
        self.shrinkage = shrinkage
        self.max_gross = _gross_cap(max_gross, allow_gross_above_one)
        self.name = f"kelly_{value:g}"

    def weights(self, history: ArrayLike) -> FloatArray:
        h = _history(history)
        mu = h.mean(axis=0)
        cov, _ = shrunk_covariance(h, self.shrinkage)
        lower = np.linalg.cholesky(nearest_psd(cov, floor=1e-12))
        full_kelly, _ = nnls(lower.T, np.linalg.solve(lower, mu))
        w = self.fraction * np.asarray(full_kelly, dtype=np.float64)
        return _cap(w, self.max_gross)


class VolatilityTarget:
    """Scale a base allocation so its predicted annual volatility equals ``target_vol``.

    Exposure is capped at ``max_gross``; the rest is cash. A zero-volatility base is returned
    unchanged (capped).
    """

    def __init__(
        self,
        target_vol: float,
        base_allocator: Allocator,
        max_gross: float = _SPOT_MAX_GROSS,
        *,
        periods_per_year: float = 252.0,
        allow_gross_above_one: bool = False,
    ) -> None:
        _require_allocator(base_allocator, name="base_allocator")
        self.target_vol = require_positive(target_vol, name="target_vol")
        self.base = base_allocator
        self.max_gross = _gross_cap(max_gross, allow_gross_above_one)
        self.periods_per_year = require_positive(periods_per_year, name="periods_per_year")
        self.name = f"vol_target_{self.target_vol:g}({base_allocator.name})"

    def weights(self, history: ArrayLike) -> FloatArray:
        h = _history(history)
        base = _check_weights(self.base.weights(h), n_assets=h.shape[1], max_gross=math.inf)
        variance = max(float(base @ covariance_matrix(h) @ base), 0.0)
        vol = math.sqrt(variance * self.periods_per_year)
        if vol <= 1e-15:
            return _cap(base, self.max_gross)
        return _cap(base * (self.target_vol / vol), self.max_gross)


class DrawdownThrottle:
    """Cut a base allocation linearly as the portfolio's own drawdown deepens.

    The drawdown is measured on the base weights applied to the history window (from its
    running peak to the last row). Exposure is ``1`` at no drawdown, falls linearly and reaches
    ``floor`` at ``max_drawdown`` or deeper; it never goes below ``floor``.
    """

    def __init__(self, base: Allocator, max_drawdown: float = 0.2, floor: float = 0.25) -> None:
        _require_allocator(base, name="base")
        limit = float(max_drawdown)
        if not math.isfinite(limit) or not 0.0 < limit <= 1.0:
            raise ValueError("max_drawdown must be in (0, 1]")
        self.base = base
        self.max_drawdown = limit
        self.floor = require_probability(floor, name="floor")
        self.name = f"dd_throttle({base.name})"

    def _base(self, h: FloatArray) -> FloatArray:
        return _check_weights(self.base.weights(h), n_assets=h.shape[1], max_gross=math.inf)

    def _multiplier(self, h: FloatArray, base: FloatArray) -> float:
        growth = np.maximum(1.0 + h @ base, 0.0)
        wealth = np.concatenate(([1.0], np.cumprod(growth)))
        drawdown = 1.0 - float(wealth[-1]) / float(np.max(wealth))
        depth = min(max(drawdown, 0.0) / self.max_drawdown, 1.0)
        return 1.0 - (1.0 - self.floor) * depth

    def exposure_multiplier(self, history: ArrayLike) -> float:
        """Fraction of the base allocation kept for this history (in ``[floor, 1]``)."""
        h = _history(history)
        return self._multiplier(h, self._base(h))

    def weights(self, history: ArrayLike) -> FloatArray:
        h = _history(history)
        base = self._base(h)
        return base * self._multiplier(h, base)


class ThompsonAllocator:
    """Weights from the probability that each sleeve has the best mean return.

    Feeds every past return into ``advanced.bandits.DiscountedThompsonGaussian`` (prior mean 0,
    prior and noise variance equal to the average sleeve variance), discounting old evidence
    by ``gamma`` per period, then reads ``allocation_weights``. Each sleeve gets at least
    ``min_weight``; the weights sum to 1.
    """

    name = "thompson"

    def __init__(
        self,
        *,
        gamma: float = 0.97,
        min_weight: float = 0.0,
        n_draws: int = 2000,
        seed: int = 0,
    ) -> None:
        value = float(gamma)
        if not math.isfinite(value) or not 0.0 < value <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        self.gamma = value
        self.min_weight = require_probability(min_weight, name="min_weight")
        self.n_draws = _require_int(n_draws, name="n_draws", minimum=1)
        self.seed = seed

    def weights(self, history: ArrayLike) -> FloatArray:
        h = _history(history)
        k = h.shape[1]
        if k * self.min_weight > 1.0 + _TOL:
            raise ValueError("min_weight times the number of sleeves must not exceed 1")
        noise_var = max(float(np.mean(np.var(h, axis=0, ddof=1))), 1e-18)
        # All arms decay on every update, so gamma ** (1 / k) gives gamma per period.
        bandit = DiscountedThompsonGaussian(
            k,
            self.seed,
            gamma=self.gamma ** (1.0 / k),
            prior_mean=0.0,
            prior_var=noise_var,
            noise_var=noise_var,
        )
        for row in h:
            for arm in range(k):
                bandit.update(arm, float(row[arm]))
        best = allocation_weights(bandit, n_draws=self.n_draws, seed=self.seed)
        result: FloatArray = self.min_weight + (1.0 - k * self.min_weight) * best
        return result


class RegimeConditional:
    """Pick an allocator by the regime ``regime_fn(history)`` reports.

    ``regime_fn`` may return any hashable label or a ``regimes.RegimeEstimate`` (its ``label``
    is used). An unmapped regime uses ``default`` or raises ``ValueError``.
    """

    def __init__(
        self,
        mapping: Mapping[Hashable, Allocator],
        regime_fn: Callable[[FloatArray], Hashable],
        *,
        default: Allocator | None = None,
    ) -> None:
        if not mapping:
            raise ValueError("mapping must not be empty")
        for allocator in mapping.values():
            _require_allocator(allocator, name="mapping value")
        if default is not None:
            _require_allocator(default, name="default")
        self.mapping = dict(mapping)
        self.regime_fn = regime_fn
        self.default = default
        self.name = "regime(" + ",".join(a.name for a in self.mapping.values()) + ")"

    def regime(self, history: ArrayLike) -> Hashable:
        """Regime label for this history."""
        label = self.regime_fn(_history(history))
        if isinstance(label, RegimeEstimate):
            return label.label
        return label

    def weights(self, history: ArrayLike) -> FloatArray:
        h = _history(history)
        label = self.regime(h)
        allocator = self.mapping.get(label, self.default)
        if allocator is None:
            raise ValueError(f"no allocator for regime {label!r} and no default")
        return allocator.weights(h)


def rebalance_schedule(n_periods: int, rebalance_every: int, start: int = 0) -> tuple[int, ...]:
    """Row indices ``start, start + every, ...`` below ``n_periods``."""
    n = _require_int(n_periods, name="n_periods", minimum=1)
    every = _require_int(rebalance_every, name="rebalance_every", minimum=1)
    first = _require_int(start, name="start", minimum=0)
    if first >= n:
        raise ValueError("start must be below n_periods")
    return tuple(range(first, n, every))


def _pair(prev: ArrayLike, target: ArrayLike) -> tuple[FloatArray, FloatArray]:
    p = _check_weights(prev, n_assets=None, max_gross=math.inf, name="prev")
    t = _check_weights(target, n_assets=p.size, max_gross=math.inf, name="target")
    return p, t


def turnover_limited(prev: ArrayLike, target: ArrayLike, max_turnover: float) -> FloatArray:
    """Move from ``prev`` toward ``target`` spending at most ``max_turnover`` of L1 turnover.

    If the full move fits the budget the target is returned; otherwise the result is on the
    straight line between them with turnover exactly ``max_turnover``.
    """
    p, t = _pair(prev, target)
    budget = float(max_turnover)
    if not math.isfinite(budget) or budget < 0.0:
        raise ValueError("max_turnover must be finite and >= 0")
    step = t - p
    needed = float(np.sum(np.abs(step)))
    if needed <= budget:
        return t
    result: FloatArray = p + step * (budget / needed)
    return result


def no_trade_band(prev: ArrayLike, target: ArrayLike, band: float) -> FloatArray:
    """Keep each previous weight whose target is within ``band`` of it; trade the rest.

    If mixing kept and traded weights would push gross exposure above both ``sum(prev)`` and
    ``sum(target)``, the full target is returned instead, so the band never adds exposure.
    """
    p, t = _pair(prev, target)
    width = float(band)
    if not math.isfinite(width) or width < 0.0:
        raise ValueError("band must be finite and >= 0")
    mixed = np.where(np.abs(t - p) <= width, p, t)
    if float(np.sum(mixed)) > max(float(np.sum(p)), float(np.sum(t))) + _TOL:
        return t
    return np.asarray(mixed, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class AllocationResult:
    """Out-of-sample walk-forward result; row ``i`` is period ``start + i`` of the input."""

    name: str
    start: int
    weights: FloatArray
    returns: FloatArray
    gross_returns: FloatArray
    turnover: FloatArray
    rebalance_indices: tuple[int, ...]
    sharpe: float
    max_drawdown: float

    @property
    def total_turnover(self) -> float:
        return float(np.sum(self.turnover))


def _sharpe(returns: FloatArray, periods_per_year: float) -> float:
    if float(np.std(returns, ddof=1)) <= 1e-15:
        return 0.0
    return sharpe_ratio(returns, periods_per_year=periods_per_year)


def walk_forward_allocation(
    returns: ArrayLike,
    allocator: Allocator,
    lookback: int,
    rebalance_every: int = 21,
    cost_bps: float = 0.0,
    *,
    periods_per_year: float = 252.0,
    max_turnover: float | None = None,
    band: float | None = None,
    max_gross: float = _SPOT_MAX_GROSS,
    allow_gross_above_one: bool = False,
) -> AllocationResult:
    """Strictly causal walk-forward backtest of an allocator.

    At each rebalance row ``t`` the allocator sees only rows ``t - lookback .. t - 1``. The
    book starts in cash. Optional ``band`` then ``max_turnover`` limit the trade. The cost of a
    rebalance is ``turnover * cost_bps / 10_000``, taken from that period's return. Between
    rebalances weights drift with returns (cash earns zero).
    """
    r = _history(returns)
    _require_allocator(allocator, name="allocator")
    t_total, k = r.shape
    window = _require_int(lookback, name="lookback", minimum=2)
    if t_total < window + 2:
        raise ValueError("returns must have at least lookback + 2 rows")
    every = _require_int(rebalance_every, name="rebalance_every", minimum=1)
    cost = float(cost_bps)
    if not math.isfinite(cost) or cost < 0.0:
        raise ValueError("cost_bps must be finite and >= 0")
    periods = require_positive(periods_per_year, name="periods_per_year")
    cap = _gross_cap(max_gross, allow_gross_above_one)
    schedule = rebalance_schedule(t_total, every, start=window)
    due = set(schedule)

    n_out = t_total - window
    held = np.zeros((n_out, k), dtype=np.float64)
    gross = np.zeros(n_out, dtype=np.float64)
    net = np.zeros(n_out, dtype=np.float64)
    traded = np.zeros(n_out, dtype=np.float64)
    current = np.zeros(k, dtype=np.float64)
    for i, t in enumerate(range(window, t_total)):
        if t in due:
            target = _check_weights(allocator.weights(r[t - window : t]), n_assets=k, max_gross=cap)
            if band is not None:
                target = no_trade_band(current, target, band)
            if max_turnover is not None:
                target = turnover_limited(current, target, max_turnover)
            traded[i] = float(np.sum(np.abs(target - current)))
            current = target
        held[i] = current
        gross[i] = float(current @ r[t])
        net[i] = gross[i] - traded[i] * cost / 10_000.0
        growth = 1.0 + gross[i]
        current = current * (1.0 + r[t]) / growth if growth > 0.0 else np.zeros(k)

    return AllocationResult(
        name=allocator.name,
        start=window,
        weights=held,
        returns=net,
        gross_returns=gross,
        turnover=traded,
        rebalance_indices=schedule,
        sharpe=_sharpe(net, periods),
        max_drawdown=max_drawdown(np.maximum(net, -1.0)),
    )


def compare_allocators(
    returns: ArrayLike,
    allocators: Sequence[Allocator],
    lookback: int,
    rebalance_every: int = 21,
    cost_bps: float = 0.0,
    *,
    periods_per_year: float = 252.0,
    max_turnover: float | None = None,
    band: float | None = None,
) -> list[AllocationResult]:
    """Walk every allocator forward on the same data; best Sharpe first."""
    if not allocators:
        raise ValueError("allocators must not be empty")
    results = [
        walk_forward_allocation(
            returns,
            allocator,
            lookback,
            rebalance_every,
            cost_bps,
            periods_per_year=periods_per_year,
            max_turnover=max_turnover,
            band=band,
        )
        for allocator in allocators
    ]
    return sorted(results, key=lambda result: result.sharpe, reverse=True)


def to_decimal_weights(weights: ArrayLike, places: int = 6) -> tuple[Decimal, ...]:
    """Boundary helper: float research weights to ``Decimal``, rounded down, sum <= 1.

    Each weight is truncated toward zero at ``places`` decimals. If float noise still leaves
    the total above 1, the excess is taken from the largest weight.
    """
    digits = _require_int(places, name="places", minimum=0)
    if digits > 12:
        raise ValueError("places must be <= 12")
    w = _check_weights(weights, n_assets=None, max_gross=_SPOT_MAX_GROSS)
    quantum = Decimal(1).scaleb(-digits)
    out = [Decimal(repr(float(x))).quantize(quantum, rounding=ROUND_DOWN) for x in w]
    excess = sum(out, Decimal(0)) - Decimal(1)
    if excess > 0:
        largest = max(range(len(out)), key=out.__getitem__)
        out[largest] -= excess
    return tuple(out)
