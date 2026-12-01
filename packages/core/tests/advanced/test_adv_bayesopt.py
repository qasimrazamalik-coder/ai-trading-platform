from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from quant_os_core.advanced.bayesopt import (
    BayesianOptimizer,
    GaussianProcess,
    expected_improvement,
    upper_confidence_bound,
)

BRANIN_MIN = 0.397887


def _branin(x: np.ndarray) -> float:
    b, c, t = 5.1 / (4 * math.pi**2), 5 / math.pi, 1 / (8 * math.pi)
    return float((x[1] - b * x[0] ** 2 + c * x[0] - 6) ** 2 + 10 * (1 - t) * math.cos(x[0]) + 10)


@pytest.mark.parametrize("kernel", ["rbf", "matern52"])
def test_gp_interpolates_training_points(kernel: Any) -> None:
    x = np.linspace(0.0, 1.0, 8)
    y = np.sin(6.0 * x)
    gp = GaussianProcess(kernel=kernel, length_scale=0.3).fit(x, y)
    mu, std = gp.predict(x)
    np.testing.assert_allclose(mu, y, atol=1e-3)
    assert np.all(std < 1e-2)
    _, far_std = gp.predict(np.array([3.0]))
    assert far_std[0] > 0.5
    mean_only = gp.predict(x, return_std=False)
    np.testing.assert_allclose(mean_only, mu)


def test_gp_hyperparameter_search_fits_smooth_function() -> None:
    rng = np.random.default_rng(0)
    x = rng.random((25, 2))
    y = np.sin(3.0 * x[:, 0]) + x[:, 1] ** 2
    gp = GaussianProcess().optimize_hyperparameters(x, y)
    assert 0.1 <= gp.length_scale <= 10.0
    assert math.isfinite(gp.log_marginal_likelihood())
    mu, _ = gp.predict(x)
    np.testing.assert_allclose(mu, y, atol=0.05)


def test_gp_constant_targets_and_errors() -> None:
    gp = GaussianProcess().fit([[0.0], [1.0]], [2.0, 2.0])
    mu, _ = gp.predict([[0.5]])
    assert mu[0] == pytest.approx(2.0)
    with pytest.raises(ValueError):
        GaussianProcess(kernel="cubic")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        GaussianProcess(length_scale=0.0)
    with pytest.raises(ValueError):
        GaussianProcess().predict([[0.0]])
    with pytest.raises(ValueError):
        GaussianProcess().log_marginal_likelihood()
    with pytest.raises(ValueError):
        GaussianProcess().fit([[0.0], [1.0]], [1.0])
    with pytest.raises(ValueError):
        GaussianProcess().fit([[0.0], [1.0]], [1.0, float("nan")])
    with pytest.raises(ValueError):
        GaussianProcess().fit(np.zeros((2, 2, 2)), [1.0, 2.0])
    with pytest.raises(ValueError):
        GaussianProcess().fit([[float("inf")]], [1.0])
    with pytest.raises(ValueError):
        gp.predict([[0.0, 1.0]])
    with pytest.raises(ValueError):
        GaussianProcess().optimize_hyperparameters([[0.0], [1.0]], [0.0, 1.0], noise_vars=[])


def test_gp_hyperparameter_search_skips_singular_fits() -> None:
    x = np.zeros((3, 1))
    y = np.array([0.0, 1.0, 2.0])
    gp = GaussianProcess().optimize_hyperparameters(
        x, y, length_scales=[1.0], signal_vars=[1e12], noise_vars=[1e-300, 1e4]
    )
    assert gp.noise_var == pytest.approx(1e4)
    with pytest.raises(ValueError):
        GaussianProcess().optimize_hyperparameters(
            x, y, length_scales=[1.0], signal_vars=[1e12], noise_vars=[1e-300]
        )


def test_expected_improvement() -> None:
    ei = expected_improvement([1.0, 1.0, 0.0], [0.0, 0.5, 0.0], best=0.5)
    assert ei[0] == 0.0
    assert ei[1] > 0.0
    assert ei[2] == 0.0
    better = expected_improvement([0.0], [1.0], best=0.5)
    worse = expected_improvement([1.0], [1.0], best=0.5)
    assert better[0] > worse[0] > 0.0
    with pytest.raises(ValueError):
        expected_improvement([0.0], [0.0, 1.0], best=0.0)
    with pytest.raises(ValueError):
        expected_improvement([0.0], [-1.0], best=0.0)
    with pytest.raises(ValueError):
        expected_improvement([0.0], [1.0], best=float("nan"))


def test_upper_confidence_bound() -> None:
    score = upper_confidence_bound([1.0, 0.0], [1.0, 0.0], kappa=2.0)
    np.testing.assert_allclose(score, [1.0, 0.0])
    with pytest.raises(ValueError):
        upper_confidence_bound([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        upper_confidence_bound([1.0], [1.0], kappa=-1.0)


def test_optimizer_finds_quadratic_minimum() -> None:
    opt = BayesianOptimizer([(-5.0, 5.0), (-5.0, 5.0)], seed=0)
    result = opt.minimize(lambda x: float((x[0] - 1.0) ** 2 + (x[1] + 2.0) ** 2), 40)
    assert np.linalg.norm(result.x_best - np.array([1.0, -2.0])) < 0.1
    assert len(result.history) == 40
    assert result.y_best == min(y for _, y in result.history)


def test_optimizer_finds_branin_minimum() -> None:
    opt = BayesianOptimizer([(-5.0, 10.0), (0.0, 15.0)], seed=0)
    result = opt.minimize(_branin, 60)
    assert result.y_best - BRANIN_MIN < 0.5


def test_optimizer_ucb_and_integer_dims() -> None:
    opt = BayesianOptimizer(
        [(0.0, 20.0), (-1.0, 1.0)], seed=1, n_initial=4, acquisition="ucb", integer_dims=[0]
    )
    result = opt.minimize(lambda x: float((x[0] - 7.0) ** 2 + x[1] ** 2), 25)
    for x, _ in result.history:
        assert x[0] == round(x[0])
    assert result.x_best[0] == pytest.approx(7.0, abs=1.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bounds": []},
        {"bounds": [(0.0, 1.0, 2.0)]},
        {"bounds": [(1.0, 0.0)]},
        {"bounds": [(0.0, 1.0)], "acquisition": "pi"},
        {"bounds": [(0.0, 1.0)], "n_initial": 0},
        {"bounds": [(0.0, 1.0)], "n_candidates": 5},
        {"bounds": [(0.0, 1.0)], "integer_dims": [3]},
    ],
)
def test_optimizer_invalid_construction(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        BayesianOptimizer(**kwargs)


def test_optimizer_ask_tell_and_errors() -> None:
    opt = BayesianOptimizer([(0.0, 1.0)], seed=0, n_initial=2)
    with pytest.raises(ValueError):
        _ = opt.result
    x = opt.ask()
    assert x.shape == (1,)
    opt.tell(x, 1.0)
    with pytest.raises(ValueError):
        opt.tell([2.0], 1.0)
    with pytest.raises(ValueError):
        opt.tell([0.5, 0.5], 1.0)
    with pytest.raises(ValueError):
        opt.tell([0.5], float("nan"))
    with pytest.raises(ValueError):
        opt.minimize(lambda v: 0.0, 0)
