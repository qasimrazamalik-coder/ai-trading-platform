from __future__ import annotations

import numpy as np
import pytest

from quant_os_core.advanced.montecarlo import (
    gbm_paths,
    max_drawdown_distribution,
    probability_of_loss,
    stationary_block_bootstrap,
    summarize_distribution,
)


def test_gbm_shape_start_and_log_terminal_mean() -> None:
    mu, sigma, n_steps, dt = 0.08, 0.2, 252, 1.0 / 252.0
    paths = gbm_paths(100.0, mu, sigma, n_steps, 20000, dt=dt, seed=1)
    assert paths.shape == (20000, n_steps + 1)
    assert (paths[:, 0] == 100.0).all()
    assert (paths > 0).all()
    horizon = n_steps * dt
    log_terminal = np.log(paths[:, -1])
    expected = np.log(100.0) + (mu - 0.5 * sigma**2) * horizon
    stderr = sigma * np.sqrt(horizon) / np.sqrt(20000)
    assert abs(log_terminal.mean() - expected) < 4 * stderr
    assert log_terminal.std() == pytest.approx(sigma * np.sqrt(horizon), rel=0.03)


def test_gbm_zero_vol_is_deterministic_and_seeded() -> None:
    flat = gbm_paths(10.0, 0.1, 0.0, 5, 3, dt=1.0)
    np.testing.assert_allclose(flat[0], 10.0 * np.exp(0.1 * np.arange(6)))
    np.testing.assert_array_equal(
        gbm_paths(1.0, 0.0, 0.3, 10, 4, seed=9), gbm_paths(1.0, 0.0, 0.3, 10, 4, seed=9)
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"s0": 0.0},
        {"dt": -1.0},
        {"mu": float("nan")},
        {"sigma": -0.1},
        {"n_steps": 0},
        {"n_paths": 0},
    ],
)
def test_gbm_errors(kwargs: dict[str, float]) -> None:
    base: dict[str, float] = {"s0": 1.0, "mu": 0.0, "sigma": 0.2, "n_steps": 5, "n_paths": 2}
    base.update(kwargs)
    with pytest.raises(ValueError):
        gbm_paths(**base)  # type: ignore[arg-type]


def test_block_bootstrap_preserves_length_and_mean() -> None:
    rng = np.random.default_rng(0)
    returns = 0.001 + 0.01 * rng.standard_normal(500)
    boot = stationary_block_bootstrap(returns, n_paths=2000, mean_block=10, seed=3)
    assert boot.shape == (2000, 500)
    assert boot.mean() == pytest.approx(returns.mean(), abs=1e-4)
    assert set(np.unique(boot)).issubset(set(returns))


def test_block_bootstrap_keeps_blocks_contiguous() -> None:
    returns = np.arange(100.0)
    boot = stationary_block_bootstrap(returns, n_paths=50, path_len=300, mean_block=20, seed=1)
    assert boot.shape == (50, 300)
    steps = (np.diff(boot, axis=1) % 100) == 1
    # Continuation probability is 1 - 1/20; a fresh draw can also land on the next index.
    assert steps.mean() == pytest.approx(0.95, abs=0.02)
    iid = stationary_block_bootstrap(returns, n_paths=50, path_len=300, mean_block=1, seed=1)
    assert ((np.diff(iid, axis=1) % 100) == 1).mean() < 0.05


@pytest.mark.parametrize(
    "kwargs",
    [{"n_paths": 0}, {"path_len": 0}, {"mean_block": 0.5}, {"mean_block": -1.0}],
)
def test_block_bootstrap_errors(kwargs: dict[str, float]) -> None:
    base: dict[str, float] = {"n_paths": 2}
    base.update(kwargs)
    with pytest.raises(ValueError):
        stationary_block_bootstrap([0.1, 0.2, 0.3], **base)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        stationary_block_bootstrap([0.1], n_paths=1)


def test_max_drawdown_known_values() -> None:
    dd = max_drawdown_distribution([[0.1, -0.5, 0.2], [0.1, 0.1, 0.1]])
    np.testing.assert_allclose(dd, [0.5, 0.0])
    single = max_drawdown_distribution([100.0, 120.0, 90.0, 130.0], from_returns=False)
    np.testing.assert_allclose(single, [0.25])


def test_max_drawdown_in_unit_interval_on_simulations() -> None:
    paths = gbm_paths(1.0, 0.0, 0.5, 252, 500, seed=2)
    dd_prices = max_drawdown_distribution(paths, from_returns=False)
    returns = np.diff(paths, axis=1) / paths[:, :-1]
    dd_returns = max_drawdown_distribution(returns)
    assert ((dd_prices >= 0) & (dd_prices <= 1)).all()
    np.testing.assert_allclose(dd_prices, dd_returns, atol=1e-10)


def test_max_drawdown_errors() -> None:
    with pytest.raises(ValueError, match="> -1"):
        max_drawdown_distribution([0.1, -1.0])
    with pytest.raises(ValueError, match="> 0"):
        max_drawdown_distribution([1.0, 0.0], from_returns=False)
    with pytest.raises(ValueError, match="finite"):
        max_drawdown_distribution([0.1, np.nan])
    with pytest.raises(ValueError, match="1-D or 2-D"):
        max_drawdown_distribution(np.ones((2, 2, 2)))


def test_summarize_distribution() -> None:
    summary = summarize_distribution(np.arange(101.0))
    assert summary["mean"] == pytest.approx(50.0)
    assert summary["min"] == 0.0 and summary["max"] == 100.0
    assert summary["q0.05"] == pytest.approx(5.0)
    assert summary["q0.5"] == pytest.approx(50.0)
    assert summary["q0.95"] == pytest.approx(95.0)
    assert summarize_distribution([3.0], quantiles=())["std"] == 0.0
    with pytest.raises(ValueError, match="quantiles"):
        summarize_distribution([1.0, 2.0], quantiles=(1.5,))


def test_probability_of_loss() -> None:
    paths = [[0.1, -0.2], [-0.05, 0.1], [0.01, 0.01]]
    assert probability_of_loss(paths, horizon=1) == pytest.approx(1.0 / 3.0)
    assert probability_of_loss(paths, horizon=2) == pytest.approx(1.0 / 3.0)
    rng = np.random.default_rng(0)
    drift_free = 0.01 * rng.standard_normal((4000, 50))
    assert probability_of_loss(drift_free, 50) == pytest.approx(0.5, abs=0.05)


def test_probability_of_loss_errors() -> None:
    with pytest.raises(ValueError, match="horizon"):
        probability_of_loss([[0.1, 0.2]], horizon=3)
    with pytest.raises(ValueError, match="horizon"):
        probability_of_loss([[0.1, 0.2]], horizon=0)
    with pytest.raises(ValueError, match="> -1"):
        probability_of_loss([[-1.5, 0.2]], horizon=1)
