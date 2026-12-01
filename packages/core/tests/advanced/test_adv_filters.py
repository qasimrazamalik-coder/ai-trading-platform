from __future__ import annotations

import numpy as np
import pytest

from quant_os_core.advanced.filters import (
    KalmanLocalLevel,
    fit_local_level,
    kalman_dynamic_regression,
    particle_filter_stochastic_vol,
)


def _random_walk_plus_noise(
    n: int = 1000, q: float = 0.1, r: float = 1.0, seed: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    level = np.cumsum(rng.normal(0.0, np.sqrt(q), n))
    return level, level + rng.normal(0.0, np.sqrt(r), n)


def test_local_level_tracks_better_than_raw() -> None:
    level, y = _random_walk_plus_noise()
    result = KalmanLocalLevel(0.1, 1.0).filter(y)
    assert result.means.shape == y.shape
    assert np.all(result.variances > 0)
    assert np.mean((result.means - level) ** 2) < 0.5 * np.mean((y - level) ** 2)
    assert np.isfinite(result.log_likelihood)


def test_local_level_true_params_beat_wrong_params() -> None:
    _, y = _random_walk_plus_noise()
    good = KalmanLocalLevel(0.1, 1.0).filter(y).log_likelihood
    bad = KalmanLocalLevel(10.0, 0.01).filter(y).log_likelihood
    assert good > bad


def test_fit_local_level_recovers_variance_ratio() -> None:
    level, y = _random_walk_plus_noise()
    fit = fit_local_level(y)
    ratio = fit.process_var / fit.obs_var
    assert 0.03 < ratio < 0.3
    assert 0.6 < fit.obs_var < 1.5
    assert fit.result.log_likelihood >= KalmanLocalLevel(0.1, 1.0).filter(y).log_likelihood - 1e-6
    assert np.mean((fit.result.means - level) ** 2) < np.mean((y - level) ** 2)


def test_fit_local_level_near_grid_edge() -> None:
    # Pure white noise pushes the ratio towards the lower grid edge.
    y = np.random.default_rng(9).standard_normal(300)
    fit = fit_local_level(y)
    assert fit.process_var / fit.obs_var < 1e-2


@pytest.mark.parametrize(("q", "r"), [(0.0, 1.0), (1.0, -1.0), (float("nan"), 1.0)])
def test_local_level_rejects_bad_variances(q: float, r: float) -> None:
    with pytest.raises(ValueError):
        KalmanLocalLevel(q, r)


def test_local_level_rejects_bad_values() -> None:
    with pytest.raises(ValueError):
        KalmanLocalLevel(1.0, 1.0).filter([1.0])
    with pytest.raises(ValueError, match="constant"):
        fit_local_level([2.0, 2.0, 2.0, 2.0])
    with pytest.raises(ValueError):
        fit_local_level([1.0, 2.0])


def test_dynamic_regression_recovers_switching_beta() -> None:
    rng = np.random.default_rng(4)
    n = 600
    x = 50.0 + np.cumsum(rng.normal(0.0, 1.0, n))
    beta = np.where(np.arange(n) < 300, 1.0, 2.0)
    y = 0.5 + beta * x + rng.normal(0.0, 0.05, n)
    result = kalman_dynamic_regression(y, x, delta=1e-4, obs_var=0.05**2)
    assert result.betas[200:300].mean() == pytest.approx(1.0, abs=0.05)
    assert result.betas[500:].mean() == pytest.approx(2.0, abs=0.05)
    assert result.spread.shape == result.spread_std.shape == (n,)
    assert np.all(result.spread_std > 0)
    assert result.intercepts.shape == (n,)


@pytest.mark.parametrize("delta", [0.0, 1.0, -0.1, float("nan")])
def test_dynamic_regression_rejects_bad_delta(delta: float) -> None:
    with pytest.raises(ValueError, match="delta"):
        kalman_dynamic_regression([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], delta=delta)


def test_dynamic_regression_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="obs_var"):
        kalman_dynamic_regression([1.0, 2.0], [1.0, 2.0], obs_var=0.0)
    with pytest.raises(ValueError, match="equal length"):
        kalman_dynamic_regression([1.0, 2.0, 3.0], [1.0, 2.0])


def _simulate_sv(
    n: int = 1500, mu: float = -1.0, phi: float = 0.95, sigma: float = 0.2, seed: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    h = np.empty(n)
    h[0] = mu
    for t in range(1, n):
        h[t] = mu + phi * (h[t - 1] - mu) + sigma * rng.standard_normal()
    return h, np.exp(h / 2.0) * rng.standard_normal(n)


def test_particle_filter_tracks_log_vol() -> None:
    h, returns = _simulate_sv()
    result = particle_filter_stochastic_vol(returns, n_particles=1000, seed=0)
    assert np.corrcoef(result.log_vol_mean, h)[0, 1] > 0.5
    assert np.all(result.effective_sample_size >= 1.0)
    assert np.all(result.effective_sample_size <= 1000.0 + 1e-9)
    assert np.isfinite(result.log_likelihood)


def test_particle_filter_is_seeded() -> None:
    _, returns = _simulate_sv(n=100)
    a = particle_filter_stochastic_vol(returns, n_particles=200, seed=7)
    b = particle_filter_stochastic_vol(returns, n_particles=200, seed=7)
    np.testing.assert_array_equal(a.log_vol_mean, b.log_vol_mean)
    assert a.log_likelihood == b.log_likelihood


def test_particle_filter_prefers_true_params() -> None:
    _, returns = _simulate_sv(n=800)
    true = particle_filter_stochastic_vol(returns, n_particles=500).log_likelihood
    wrong = particle_filter_stochastic_vol(returns, n_particles=500, mu=3.0).log_likelihood
    assert true > wrong


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_particles": 1},
        {"phi": 1.0},
        {"phi": float("nan")},
        {"mu": float("inf")},
        {"sigma_eta": 0.0},
    ],
)
def test_particle_filter_rejects_bad_params(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        particle_filter_stochastic_vol([0.01, -0.02, 0.03], **kwargs)  # type: ignore[arg-type]


def test_particle_filter_rejects_bad_returns() -> None:
    with pytest.raises(ValueError):
        particle_filter_stochastic_vol([])
    with pytest.raises(ValueError):
        particle_filter_stochastic_vol([0.1, float("nan")])
