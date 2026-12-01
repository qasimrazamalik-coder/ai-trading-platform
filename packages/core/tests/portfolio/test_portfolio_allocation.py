from __future__ import annotations

from decimal import Decimal

import numpy as np
import pytest

from quant_os_core.portfolio.allocation import (
    AllocationResult,
    Allocator,
    DrawdownThrottle,
    FractionalKelly,
    InverseVolatility,
    RegimeConditional,
    RiskParity,
    ThompsonAllocator,
    VolatilityTarget,
    compare_allocators,
    no_trade_band,
    rebalance_schedule,
    shrunk_covariance,
    to_decimal_weights,
    turnover_limited,
    walk_forward_allocation,
)
from quant_os_core.quant.portfolio import risk_contribution_percentages
from quant_os_core.regimes.base import RegimeEstimate


class _Fixed:
    """Allocator stub that always returns the same weights."""

    def __init__(self, weights: list[float], name: str = "fixed") -> None:
        self._w = np.asarray(weights, dtype=np.float64)
        self.name = name

    def weights(self, history: object) -> np.ndarray:
        return self._w.copy()


def _exact(
    t: int,
    covariance: np.ndarray,
    means: list[float] | None = None,
    *,
    seed: int = 0,
    ddof: int = 1,
) -> np.ndarray:
    """Returns whose sample mean and covariance (with ``ddof``) match exactly."""
    cov = np.atleast_2d(np.asarray(covariance, dtype=np.float64))
    k = cov.shape[0]
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((t, k))
    z -= z.mean(axis=0)
    sample = np.atleast_2d(np.cov(z, rowvar=False, ddof=ddof))
    z = z @ np.linalg.inv(np.linalg.cholesky(sample)).T
    z = z @ np.linalg.cholesky(cov).T
    return z + (np.zeros(k) if means is None else np.asarray(means))


def _random(t: int = 300, k: int = 3, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0004, 0.01, size=(t, k)) * np.linspace(1.0, 2.0, k)


# --- allocators -------------------------------------------------------------------------


def test_allocators_satisfy_protocol() -> None:
    assert isinstance(InverseVolatility(), Allocator)
    assert isinstance(ThompsonAllocator(), Allocator)


def test_inverse_volatility_vol_ratio_one_to_two() -> None:
    history = _exact(250, np.diag([0.01**2, 0.02**2]))
    weights = InverseVolatility().weights(history)
    assert weights == pytest.approx([2 / 3, 1 / 3], abs=1e-9)


def test_risk_parity_equalises_risk_contributions() -> None:
    cov = np.array([[0.04, 0.006, 0.002], [0.006, 0.09, 0.009], [0.002, 0.009, 0.0225]])
    history = _exact(400, cov)
    weights = RiskParity().weights(history)
    assert weights.sum() == pytest.approx(1.0)
    contributions = risk_contribution_percentages(weights, cov)
    assert np.max(np.abs(contributions - 1 / 3)) < 1e-6


def test_kelly_long_only_capped_and_zero_for_negative_mean() -> None:
    vol = 0.01
    history = _exact(1000, np.diag([vol**2] * 3), [0.001, 0.0005, -0.001], seed=2)
    weights = FractionalKelly(0.25).weights(history)
    assert np.all(weights >= 0.0)
    assert weights[2] == 0.0
    assert weights.sum() == pytest.approx(1.0)  # 0.25 * full Kelly is far above 1: capped
    assert weights[0] > weights[1] > 0.0


def test_kelly_uncapped_matches_fraction_times_mean_over_variance() -> None:
    var = 0.01**2
    means = [2e-5, 1e-5, -3e-5]
    history = _exact(500, np.diag([var] * 3), means, seed=3, ddof=0)
    weights = FractionalKelly(0.25, shrinkage=0.0).weights(history)
    expected = [0.25 * means[0] / var, 0.25 * means[1] / var, 0.0]
    assert weights == pytest.approx(expected, rel=1e-8, abs=1e-12)
    assert weights.sum() < 1.0


def test_kelly_name_and_gross_opt_in() -> None:
    assert FractionalKelly(0.5).name == "kelly_0.5"
    history = _exact(500, np.diag([0.01**2] * 2), [0.002, 0.002], seed=4)
    levered = FractionalKelly(0.5, max_gross=1.5, allow_gross_above_one=True).weights(history)
    assert levered.sum() == pytest.approx(1.5)


def test_kelly_errors() -> None:
    with pytest.raises(ValueError, match="fraction"):
        FractionalKelly(0.0)
    with pytest.raises(ValueError, match="shrinkage"):
        FractionalKelly(0.25, shrinkage=1.5)
    with pytest.raises(ValueError, match="allow_gross_above_one"):
        FractionalKelly(0.25, max_gross=2.0)
    with pytest.raises(ValueError, match="max_gross"):
        FractionalKelly(0.25, max_gross=0.0)


def test_shrunk_covariance_intensity() -> None:
    history = _random(200, 3, seed=5)
    cov, delta = shrunk_covariance(history)
    assert 0.0 < delta < 1.0
    assert np.allclose(cov, cov.T)
    _, fixed = shrunk_covariance(history, 0.3)
    assert fixed == 0.3
    flat_cov, full = shrunk_covariance(np.zeros((20, 2)))
    assert full == 1.0
    assert np.all(flat_cov == 0.0)
    with pytest.raises(ValueError, match="shrinkage"):
        shrunk_covariance(history, -0.1)


def test_vol_target_scales_twenty_pct_sleeve_to_half_exposure() -> None:
    daily = 0.20 / np.sqrt(252.0)
    history = _exact(300, np.array([[daily**2]]), seed=6)
    allocator = VolatilityTarget(0.10, InverseVolatility())
    weights = allocator.weights(history)
    assert weights == pytest.approx([0.5], rel=1e-9)
    assert allocator.name == "vol_target_0.1(inverse_volatility)"
    capped = VolatilityTarget(0.40, InverseVolatility()).weights(history)
    assert capped == pytest.approx([1.0])
    levered = VolatilityTarget(
        0.40, InverseVolatility(), max_gross=2.0, allow_gross_above_one=True
    ).weights(history)
    assert levered == pytest.approx([2.0], rel=1e-9)


def test_vol_target_zero_volatility_base_is_cash() -> None:
    history = _random(50, 2)
    weights = VolatilityTarget(0.1, _Fixed([0.0, 0.0])).weights(history)
    assert weights.tolist() == [0.0, 0.0]


def test_vol_target_errors() -> None:
    with pytest.raises(ValueError, match="allocator"):
        VolatilityTarget(0.1, object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="target_vol"):
        VolatilityTarget(0.0, InverseVolatility())
    with pytest.raises(ValueError, match="allow_gross_above_one"):
        VolatilityTarget(0.1, InverseVolatility(), max_gross=1.5)
    with pytest.raises(ValueError, match="long-only"):
        VolatilityTarget(0.1, _Fixed([-0.5, 1.0])).weights(_random(50, 2))
    with pytest.raises(ValueError, match="shape"):
        VolatilityTarget(0.1, _Fixed([1.0])).weights(_random(50, 2))


def test_drawdown_throttle_cuts_after_loss_streak_and_respects_floor() -> None:
    rising = np.full((50, 1), 0.001)
    throttle = DrawdownThrottle(_Fixed([1.0]), max_drawdown=0.2, floor=0.25)
    assert throttle.exposure_multiplier(rising) == 1.0
    assert throttle.weights(rising) == pytest.approx([1.0])

    streak = np.vstack([rising, np.full((10, 1), -0.02)])
    drawdown = 1.0 - 0.98**10
    expected = 1.0 - 0.75 * drawdown / 0.2
    assert throttle.exposure_multiplier(streak) == pytest.approx(expected)
    assert throttle.weights(streak) == pytest.approx([expected])
    assert 0.25 < expected < 1.0

    crash = np.vstack([rising, np.full((30, 1), -0.02)])
    assert throttle.exposure_multiplier(crash) == pytest.approx(0.25)
    wipeout = np.vstack([rising, [[-1.5]]])
    assert throttle.weights(wipeout) == pytest.approx([0.25])
    assert throttle.name == "dd_throttle(fixed)"


def test_drawdown_throttle_errors() -> None:
    with pytest.raises(ValueError, match="base"):
        DrawdownThrottle(object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_drawdown"):
        DrawdownThrottle(_Fixed([1.0]), max_drawdown=0.0)
    with pytest.raises(ValueError, match="max_drawdown"):
        DrawdownThrottle(_Fixed([1.0]), max_drawdown=1.5)
    with pytest.raises(ValueError, match="floor"):
        DrawdownThrottle(_Fixed([1.0]), floor=1.5)


def test_thompson_puts_most_weight_on_best_mean() -> None:
    history = _exact(500, np.diag([0.01**2] * 3), [0.0, 0.002, 0.001], seed=7)
    weights = ThompsonAllocator(gamma=1.0).weights(history)
    assert int(np.argmax(weights)) == 1
    assert weights.sum() == pytest.approx(1.0)

    floored = ThompsonAllocator(min_weight=0.1, seed=3).weights(history)
    assert np.all(floored >= 0.1 - 1e-12)
    assert floored.sum() == pytest.approx(1.0)
    assert int(np.argmax(floored)) == 1


def test_thompson_is_seed_deterministic() -> None:
    history = _random(120, 3, seed=8)
    first = ThompsonAllocator(seed=11).weights(history)
    second = ThompsonAllocator(seed=11).weights(history)
    assert np.array_equal(first, second)


def test_thompson_errors() -> None:
    with pytest.raises(ValueError, match="gamma"):
        ThompsonAllocator(gamma=0.0)
    with pytest.raises(ValueError, match="gamma"):
        ThompsonAllocator(gamma=1.5)
    with pytest.raises(ValueError, match="min_weight"):
        ThompsonAllocator(min_weight=1.5)
    with pytest.raises(ValueError, match="n_draws"):
        ThompsonAllocator(n_draws=0)
    with pytest.raises(ValueError, match="number of sleeves"):
        ThompsonAllocator(min_weight=0.5).weights(_random(50, 3))


def _vol_regime(history: np.ndarray) -> str:
    return "stressed" if float(np.std(history)) > 0.015 else "calm"


def test_regime_conditional_routes_by_regime() -> None:
    calm, stressed = _Fixed([1.0, 0.0], "a"), _Fixed([0.0, 1.0], "b")
    allocator = RegimeConditional({"calm": calm, "stressed": stressed}, _vol_regime)
    rng = np.random.default_rng(9)
    quiet = rng.normal(0.0, 0.005, size=(60, 2))
    loud = rng.normal(0.0, 0.05, size=(60, 2))
    assert allocator.regime(quiet) == "calm"
    assert allocator.weights(quiet).tolist() == [1.0, 0.0]
    assert allocator.weights(loud).tolist() == [0.0, 1.0]
    assert allocator.name == "regime(a,b)"


def test_regime_conditional_accepts_regime_estimate_and_default() -> None:
    estimate = RegimeEstimate("trend_up", 0.9, 1.0)
    fallback = _Fixed([0.5, 0.5], "fallback")
    allocator = RegimeConditional(
        {"trend_up": _Fixed([1.0, 0.0])}, lambda h: estimate, default=fallback
    )
    history = _random(30, 2)
    assert allocator.regime(history) == "trend_up"
    assert allocator.weights(history).tolist() == [1.0, 0.0]
    unmapped = RegimeConditional({"x": _Fixed([1.0, 0.0])}, lambda h: "y", default=fallback)
    assert unmapped.weights(history).tolist() == [0.5, 0.5]


def test_regime_conditional_errors() -> None:
    with pytest.raises(ValueError, match="mapping must not be empty"):
        RegimeConditional({}, _vol_regime)
    with pytest.raises(ValueError, match="mapping value"):
        RegimeConditional({"calm": object()}, _vol_regime)  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="default"):
        RegimeConditional({"calm": _Fixed([1.0])}, _vol_regime, default=object())  # type: ignore[arg-type]
    allocator = RegimeConditional({"x": _Fixed([1.0, 0.0])}, lambda h: "y")
    with pytest.raises(ValueError, match="no allocator for regime"):
        allocator.weights(_random(30, 2))


def test_history_validation() -> None:
    with pytest.raises(ValueError, match="2-D"):
        InverseVolatility().weights([0.01, 0.02, 0.03])
    with pytest.raises(ValueError, match="at least 2 rows"):
        InverseVolatility().weights([[0.01, 0.02]])
    with pytest.raises(ValueError, match="finite"):
        InverseVolatility().weights([[0.01, np.nan], [0.02, 0.01]])


# --- rebalancing helpers ----------------------------------------------------------------


def test_rebalance_schedule() -> None:
    assert rebalance_schedule(10, 3) == (0, 3, 6, 9)
    assert rebalance_schedule(10, 3, start=2) == (2, 5, 8)
    with pytest.raises(ValueError, match="n_periods"):
        rebalance_schedule(0, 1)
    with pytest.raises(ValueError, match="n_periods"):
        rebalance_schedule(True, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rebalance_every"):
        rebalance_schedule(10, 0)
    with pytest.raises(ValueError, match="start"):
        rebalance_schedule(10, 1, start=-1)
    with pytest.raises(ValueError, match="start must be below"):
        rebalance_schedule(10, 1, start=10)


def test_turnover_limited_respects_budget_exactly() -> None:
    prev = np.array([0.5, 0.5, 0.0])
    target = np.array([0.0, 0.2, 0.8])
    moved = turnover_limited(prev, target, 0.4)
    assert float(np.sum(np.abs(moved - prev))) == pytest.approx(0.4, abs=1e-12)
    assert np.all(moved >= 0.0)
    assert moved.sum() <= 1.0 + 1e-12
    assert turnover_limited(prev, target, 2.0).tolist() == target.tolist()
    assert turnover_limited(prev, target, 0.0).tolist() == prev.tolist()


def test_no_trade_band_keeps_previous_inside_band() -> None:
    prev = np.array([0.3, 0.3, 0.4])
    target = np.array([0.32, 0.2, 0.48])
    assert no_trade_band(prev, target, 0.05) == pytest.approx([0.3, 0.2, 0.48])
    assert no_trade_band(prev, target, 0.5).tolist() == prev.tolist()
    # Mixing would reach 1.05 gross: fall back to the full target.
    fallback = no_trade_band([0.55, 0.45, 0.0], [0.5, 0.0, 0.5], 0.05)
    assert fallback.tolist() == [0.5, 0.0, 0.5]


def test_rebalancing_helper_errors() -> None:
    with pytest.raises(ValueError, match="max_turnover"):
        turnover_limited([0.5, 0.5], [1.0, 0.0], -0.1)
    with pytest.raises(ValueError, match="band"):
        no_trade_band([0.5, 0.5], [1.0, 0.0], float("nan"))
    with pytest.raises(ValueError, match="target must be shape"):
        turnover_limited([0.5, 0.5], [1.0], 0.1)
    with pytest.raises(ValueError, match="prev must be a non-empty"):
        turnover_limited([], [1.0], 0.1)
    with pytest.raises(ValueError, match="prev must be long-only"):
        turnover_limited([-0.5, 0.5], [1.0, 0.0], 0.1)
    with pytest.raises(ValueError, match="finite"):
        no_trade_band([np.inf, 0.5], [1.0, 0.0], 0.1)


# --- walk-forward -----------------------------------------------------------------------


def test_walk_forward_is_causal() -> None:
    returns = _random(300, 3, seed=10)
    base = walk_forward_allocation(returns, InverseVolatility(), lookback=60, rebalance_every=20)
    changed = returns.copy()
    changed[200:] = np.random.default_rng(99).normal(0.0, 0.05, size=(100, 3))
    other = walk_forward_allocation(changed, InverseVolatility(), lookback=60, rebalance_every=20)
    cut = 200 - base.start  # rows up to t = 200 use data through t - 1 only
    assert np.array_equal(base.weights[: cut + 1], other.weights[: cut + 1])
    assert np.array_equal(base.returns[:cut], other.returns[:cut])
    assert not np.array_equal(base.weights, other.weights)
    assert base.rebalance_indices == tuple(range(60, 300, 20))
    assert base.weights.shape == (240, 3)
    assert isinstance(base, AllocationResult)


def test_walk_forward_costs_reduce_returns_by_turnover_times_bps() -> None:
    returns = _random(260, 3, seed=11)
    free = walk_forward_allocation(returns, RiskParity(), 60, 20, cost_bps=0.0)
    costly = walk_forward_allocation(returns, RiskParity(), 60, 20, cost_bps=25.0)
    assert np.allclose(free.returns - costly.returns, costly.turnover * 25.0 / 10_000.0)
    assert np.array_equal(free.gross_returns, costly.gross_returns)
    assert costly.turnover[0] == pytest.approx(1.0)  # starts in cash, buys a full book
    assert costly.total_turnover == pytest.approx(float(np.sum(costly.turnover)))
    assert costly.sharpe < free.sharpe
    assert costly.max_drawdown <= 0.0


def test_walk_forward_turnover_cap_and_band() -> None:
    returns = _random(260, 3, seed=12)
    capped = walk_forward_allocation(
        returns, ThompsonAllocator(seed=1), 60, 10, max_turnover=0.1, band=0.01
    )
    assert np.all(capped.turnover <= 0.1 + 1e-12)
    assert np.all(capped.weights.sum(axis=1) <= 1.0 + 1e-12)


def test_walk_forward_all_cash_and_wipeout() -> None:
    returns = _random(80, 2, seed=13)
    cash = walk_forward_allocation(returns, _Fixed([0.0, 0.0]), 20, 5)
    assert cash.sharpe == 0.0
    assert cash.max_drawdown == 0.0
    wipe = np.full((10, 1), 0.01)
    wipe[6, 0] = -1.0
    result = walk_forward_allocation(wipe, _Fixed([1.0]), 3, 100)
    assert result.weights[3, 0] == pytest.approx(1.0, rel=0.1)  # t = 6, the -100% period
    assert result.weights[4, 0] == 0.0  # wiped out: nothing left to drift
    assert result.max_drawdown == pytest.approx(-1.0)


def test_walk_forward_errors() -> None:
    returns = _random(100, 2, seed=14)
    with pytest.raises(ValueError, match="allocator"):
        walk_forward_allocation(returns, object(), 20)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="lookback"):
        walk_forward_allocation(returns, InverseVolatility(), 1)
    with pytest.raises(ValueError, match="lookback \\+ 2"):
        walk_forward_allocation(returns, InverseVolatility(), 99)
    with pytest.raises(ValueError, match="rebalance_every"):
        walk_forward_allocation(returns, InverseVolatility(), 20, 0)
    with pytest.raises(ValueError, match="cost_bps"):
        walk_forward_allocation(returns, InverseVolatility(), 20, 5, cost_bps=-1.0)
    with pytest.raises(ValueError, match="periods_per_year"):
        walk_forward_allocation(returns, InverseVolatility(), 20, periods_per_year=0.0)
    with pytest.raises(ValueError, match="allow_gross_above_one"):
        walk_forward_allocation(returns, InverseVolatility(), 20, max_gross=2.0)
    with pytest.raises(ValueError, match="gross cap"):
        walk_forward_allocation(returns, _Fixed([0.8, 0.8]), 20)
    with pytest.raises(ValueError, match="shape"):
        walk_forward_allocation(returns, _Fixed([1.0]), 20)


def test_walk_forward_gross_opt_in() -> None:
    returns = _random(60, 2, seed=15)
    result = walk_forward_allocation(
        returns, _Fixed([0.8, 0.8]), 20, 100, max_gross=1.6, allow_gross_above_one=True
    )
    assert result.weights[0].sum() == pytest.approx(1.6)


def test_compare_allocators_sorted_by_sharpe() -> None:
    rng = np.random.default_rng(16)
    returns = np.column_stack(
        [rng.normal(0.002, 0.01, 400), rng.normal(-0.002, 0.01, 400), rng.normal(0, 0.01, 400)]
    )
    results = compare_allocators(
        returns,
        [_Fixed([0.0, 1.0, 0.0], "loser"), _Fixed([1.0, 0.0, 0.0], "winner"), RiskParity()],
        lookback=60,
        rebalance_every=21,
        cost_bps=5.0,
    )
    sharpes = [r.sharpe for r in results]
    assert sharpes == sorted(sharpes, reverse=True)
    assert results[0].name == "winner"
    assert results[-1].name == "loser"
    with pytest.raises(ValueError, match="allocators"):
        compare_allocators(returns, [], lookback=60)


# --- Decimal boundary -------------------------------------------------------------------


def test_to_decimal_weights_rounds_down_and_sums_at_most_one() -> None:
    out = to_decimal_weights([2 / 3, 1 / 3])
    assert out == (Decimal("0.666666"), Decimal("0.333333"))
    assert sum(out) <= Decimal(1)
    assert to_decimal_weights([0.1234567], places=2) == (Decimal("0.12"),)
    assert to_decimal_weights([-0.0, 1.0], places=0) == (Decimal("0"), Decimal("1"))
    nudged = to_decimal_weights([0.5 + 4e-10, 0.5 + 4e-10], places=12)
    assert sum(nudged) == Decimal(1)
    assert all(isinstance(w, Decimal) for w in nudged)


def test_to_decimal_weights_errors() -> None:
    with pytest.raises(ValueError, match="places"):
        to_decimal_weights([0.5], places=-1)
    with pytest.raises(ValueError, match="places must be <= 12"):
        to_decimal_weights([0.5], places=13)
    with pytest.raises(ValueError, match="gross cap"):
        to_decimal_weights([0.6, 0.6])
    with pytest.raises(ValueError, match="long-only"):
        to_decimal_weights([-0.1, 0.5])
