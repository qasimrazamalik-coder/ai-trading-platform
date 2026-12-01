from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from quant_os_core.advanced.bandits import (
    UCB1,
    DiscountedThompsonGaussian,
    LinUCB,
    ThompsonBeta,
    ThompsonGaussian,
    allocation_weights,
)

WIN_RATES = [0.1, 0.2, 0.3, 0.4, 0.6]
MEANS = [0.0, 0.1, 0.2, 0.3, 0.6]


def _run_bernoulli(bandit: UCB1 | ThompsonBeta, rounds: int = 3000) -> np.ndarray:
    rng = np.random.default_rng(7)
    pulls = np.zeros(5)
    for _ in range(rounds):
        arm = bandit.select()
        pulls[arm] += 1
        bandit.update(arm, float(rng.random() < WIN_RATES[arm]))
    return pulls / rounds


def test_ucb1_finds_best_arm() -> None:
    bandit = UCB1(5)
    share = _run_bernoulli(bandit)
    assert share[4] > 0.6
    assert int(np.argmax(bandit.values)) == 4
    assert bandit.counts.sum() == 3000


def test_ucb1_tries_every_arm_first() -> None:
    bandit = UCB1(3)
    order = []
    for _ in range(3):
        arm = bandit.select()
        order.append(arm)
        bandit.update(arm, 0.0)
    assert order == [0, 1, 2]
    np.testing.assert_allclose(bandit.values, 0.0)


def test_thompson_beta_finds_best_arm() -> None:
    bandit = ThompsonBeta(5, seed=1)
    share = _run_bernoulli(bandit)
    assert share[4] > 0.6
    assert int(np.argmax(bandit.means)) == 4


def test_thompson_gaussian_finds_best_arm() -> None:
    bandit = ThompsonGaussian(5, seed=1, noise_var=0.25)
    rng = np.random.default_rng(7)
    pulls = np.zeros(5)
    for _ in range(3000):
        arm = bandit.select()
        pulls[arm] += 1
        bandit.update(arm, rng.normal(MEANS[arm], 0.5))
    assert pulls[4] / 3000 > 0.6
    assert bandit.means[4] == pytest.approx(0.6, abs=0.05)


def test_discounted_thompson_switches_after_regime_change() -> None:
    bandit = DiscountedThompsonGaussian(3, seed=0, gamma=0.95, noise_var=0.25)
    rng = np.random.default_rng(3)
    before, after = [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]
    early, late = np.zeros(3), np.zeros(3)
    for t in range(1000):
        means = before if t < 500 else after
        arm = bandit.select()
        bandit.update(arm, rng.normal(means[arm], 0.5))
        if 300 <= t < 500:
            early[arm] += 1
        if t >= 800:
            late[arm] += 1
    assert early[0] / 200 > 0.8
    assert late[2] / 200 > 0.8
    assert bandit.counts.sum() < 1.0 / (1.0 - 0.95) + 1e-9


def test_linucb_learns_linear_payoff() -> None:
    rng = np.random.default_rng(0)
    theta = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    bandit = LinUCB(3, 3, alpha=0.5)
    correct = 0
    for t in range(2000):
        x = rng.random(3)
        arm = bandit.select(x)
        bandit.update(arm, x, float(theta[arm] @ x) + rng.normal(0.0, 0.1))
        if t >= 1500:
            correct += int(arm == int(np.argmax(theta @ x)))
    assert correct / 500 > 0.9
    np.testing.assert_allclose(bandit.coefficients, theta, atol=0.1)
    assert bandit.scores(np.ones(3)).shape == (3,)


def test_allocation_weights_favour_best_arm() -> None:
    bandit = ThompsonBeta(3, seed=0)
    for _ in range(50):
        bandit.update(0, 0.0)
        bandit.update(1, 1.0)
        bandit.update(2, 0.0)
    weights = allocation_weights(bandit, n_draws=500, seed=1)
    assert weights.sum() == pytest.approx(1.0)
    assert weights[1] > 0.99
    fresh = allocation_weights(ThompsonGaussian(4, seed=0), n_draws=4000, seed=2)
    np.testing.assert_allclose(fresh, 0.25, atol=0.05)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: UCB1(0),
        lambda: UCB1(True),
        lambda: UCB1(2, exploration=0.0),
        lambda: ThompsonBeta(2, prior_alpha=-1.0),
        lambda: ThompsonGaussian(2, prior_mean=float("nan")),
        lambda: ThompsonGaussian(2, noise_var=0.0),
        lambda: DiscountedThompsonGaussian(2, gamma=0.0),
        lambda: DiscountedThompsonGaussian(2, gamma=1.5),
        lambda: LinUCB(2, 0),
        lambda: LinUCB(2, 2, alpha=-1.0),
    ],
)
def test_invalid_construction(factory: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        factory()


def test_invalid_updates() -> None:
    ucb = UCB1(2)
    with pytest.raises(ValueError):
        ucb.update(2, 1.0)
    with pytest.raises(ValueError):
        ucb.update(1.5, 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ucb.update(0, float("inf"))
    with pytest.raises(ValueError):
        ThompsonBeta(2).update(0, 1.5)
    with pytest.raises(ValueError):
        DiscountedThompsonGaussian(2).update(-1, 0.0)
    lin = LinUCB(2, 2)
    with pytest.raises(ValueError):
        lin.select([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        lin.update(0, [1.0, float("nan")], 1.0)
    ucb.update(np.int64(1), 1.0)  # type: ignore[arg-type]
    assert ucb.counts[1] == 1.0


def test_allocation_weights_errors() -> None:
    with pytest.raises(ValueError):
        allocation_weights(UCB1(2))
    with pytest.raises(ValueError):
        allocation_weights(ThompsonBeta(2), n_draws=0)
