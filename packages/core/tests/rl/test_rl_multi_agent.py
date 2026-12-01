import numpy as np
import pytest

from quant_os_core.rl.multi_agent import (
    ImpactMarket,
    IndependentLearners,
    TrainingHistory,
    crowding_report,
)

FLAT = np.full(11, 100.0)


def _run(market, orders, seed=0):
    obs, _ = market.reset(seed=seed)
    prices, rewards, infos = [market.price], [], []
    done = False
    t = 0
    while not done:
        obs, r, terminated, done, info = market.step(orders(t, obs))
        assert terminated is False
        prices.append(info["price"])
        rewards.append(r)
        infos.append(info)
        t += 1
    return np.array(prices), np.array(rewards), infos


# ---------------------------------------------------------------- market


def test_zero_orders_track_fundamental_without_noise():
    path = 100.0 + np.sin(np.arange(21) / 3.0)
    market = ImpactMarket(2, path, noise=0.0)
    prices, rewards, _ = _run(market, lambda t, o: [0.0, 0.0])
    np.testing.assert_allclose(prices, path)
    np.testing.assert_allclose(rewards, 0.0)


def test_zero_orders_give_fundamental_plus_noise():
    path = np.linspace(100.0, 110.0, 4001)
    market = ImpactMarket(1, path, noise=0.5, seed=1)
    prices, _, _ = _run(market, lambda t, o: [0.0], seed=1)
    residual = prices - path
    assert abs(residual.mean()) < 0.05
    assert residual.std() == pytest.approx(0.5, rel=0.05)


def test_buying_pushes_price_up_by_impact_times_quantity():
    market = ImpactMarket(2, FLAT, impact=0.01, noise=0.0, temporary_impact=0.0)
    market.reset()
    _, _, _, _, info = market.step([3.0, 1.0])
    assert info["net_flow"] == 4.0
    assert info["price"] == pytest.approx(100.0 + 0.01 * 4.0)
    assert info["fill_price"] == pytest.approx(100.0 + 0.01 * 4.0)
    _, _, _, _, info = market.step([0.0, -2.0])  # selling pushes it back down
    assert info["price"] == pytest.approx(100.0 + 0.01 * 2.0)


def test_single_step_reward_is_the_temporary_cost():
    market = ImpactMarket(1, FLAT, impact=0.01, noise=0.0, temporary_impact=0.05)
    market.reset()
    _, r, _, _, _ = market.step([2.0])
    # Fill at the post-impact price, which is also the next mark: only the quadratic cost remains.
    assert r[0] == pytest.approx(-0.05 * 4.0)


def test_rewards_sum_to_wealth_change():
    path = np.linspace(100.0, 103.0, 16)
    market = ImpactMarket(3, path, impact=0.02, noise=0.3, seed=2, max_position=4.0)
    rng = np.random.default_rng(0)
    _, rewards, _ = _run(market, lambda t, o: rng.normal(0, 2, 3), seed=2)
    np.testing.assert_allclose(rewards.sum(axis=0), market.wealth(), atol=1e-9)
    # Hand check of the mark-to-market identity on a deterministic two-step path.
    m = ImpactMarket(2, [10.0, 11.0, 12.0], impact=0.0, temporary_impact=0.0)
    m.reset()
    _, r1, _, _, _ = m.step([1.0, -1.0])
    _, r2, _, truncated, _ = m.step([0.0, 0.0])
    np.testing.assert_allclose(r1, [1.0, -1.0])
    np.testing.assert_allclose(r2, [1.0, -1.0])
    assert truncated


def test_positions_are_capped():
    market = ImpactMarket(2, FLAT, max_position=3.0)
    market.reset()
    _, _, _, _, info = market.step([5.0, -1.0])
    np.testing.assert_allclose(info["executed"], [3.0, -1.0])
    np.testing.assert_allclose(market.positions, [3.0, -1.0])
    obs, _, _, _, info = market.step([1.0, -10.0])
    np.testing.assert_allclose(info["executed"], [0.0, -2.0])
    np.testing.assert_allclose(market.positions, [3.0, -3.0])
    assert obs[0][2] == 3.0 and obs[1][2] == -3.0


def test_observation_layout_and_episode_end():
    market = ImpactMarket(2, [5.0, 6.0, 7.0])
    obs, info = market.reset()
    assert info == {"t": 0, "price": 5.0}
    assert len(obs) == 2
    np.testing.assert_allclose(obs[0], [5.0, 5.0, 0.0, 0.0])
    obs, _, _, truncated, _ = market.step([0.0, 0.0])
    assert not truncated
    np.testing.assert_allclose(obs[1], [6.0, 6.0, 0.0, 0.5])
    market.step([0.0, 0.0])
    with pytest.raises(RuntimeError, match="reset"):
        market.step([0.0, 0.0])


def test_market_is_deterministic_with_a_seed():
    a = ImpactMarket(1, FLAT, noise=1.0)
    b = ImpactMarket(1, FLAT, noise=1.0)
    pa, _, _ = _run(a, lambda t, o: [1.0], seed=9)
    pb, _, _ = _run(b, lambda t, o: [1.0], seed=9)
    np.testing.assert_array_equal(pa, pb)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_agents": 0},
        {"fundamental": [1.0]},
        {"fundamental": [[1.0, 2.0]]},
        {"fundamental": [1.0, np.nan]},
        {"impact": -1.0},
        {"noise": -1.0},
        {"temporary_impact": -1.0},
        {"max_position": 0.0},
    ],
)
def test_market_rejects_bad_params(kwargs):
    params = {"n_agents": 2, "fundamental": FLAT} | kwargs
    with pytest.raises(ValueError):
        ImpactMarket(**params)


def test_step_rejects_bad_actions():
    market = ImpactMarket(2, FLAT)
    market.reset()
    with pytest.raises(ValueError):
        market.step([1.0])
    with pytest.raises(ValueError):
        market.step([1.0, np.inf])


# ---------------------------------------------------------------- learners


def _rising_market(seed=0):
    # Fundamental drifts up: holding a long position pays, so learners should learn to buy.
    path = 100.0 + 0.2 * np.arange(21)
    return ImpactMarket(3, path, impact=1e-3, noise=0.05, max_position=5.0, seed=seed)


def test_learners_beat_random_actions_and_learn_to_buy():
    market = _rising_market()
    learners = IndependentLearners(3, seed=0)
    history = learners.train(market, 200)
    assert history.episode_rewards.shape == (200, 3)
    assert history.orders.shape == (200, 20, 3)
    assert history.epsilons[0] == 1.0 and history.epsilons[-1] == pytest.approx(0.05)
    greedy = learners.evaluate(market, 10).mean()
    rng = np.random.default_rng(1)
    random_total = []
    for e in range(10):
        _, rewards, _ = _run(market, lambda t, o: rng.choice([-1.0, 0.0, 1.0], 3), seed=10_000 + e)
        random_total.append(rewards.sum(axis=0).mean())
    assert greedy > np.mean(random_total) + 5.0
    assert history.episode_rewards[-20:].mean() > history.episode_rewards[:20].mean()
    obs, _ = market.reset(seed=0)
    assert all(order > 0 for order in learners.act(obs, market.max_position))


def test_training_is_deterministic():
    a = IndependentLearners(3, seed=4).train(_rising_market(), 15, seed=3)
    b = IndependentLearners(3, seed=4).train(_rising_market(), 15, seed=3)
    np.testing.assert_array_equal(a.orders, b.orders)
    np.testing.assert_array_equal(a.episode_rewards, b.episode_rewards)


def test_gap_state_buckets():
    learners = IndependentLearners(1, n_position_bins=4, gap_threshold=0.5)
    assert learners._state(np.array([100.0, 101.0, -10.0, 0.0]), 10.0) == (0, 2)
    assert learners._state(np.array([100.0, 99.0, 10.0, 0.0]), 10.0) == (3, 0)
    assert learners._state(np.array([100.0, 100.2, 0.0, 0.0]), 10.0) == (2, 1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_agents": 0},
        {"order_sizes": []},
        {"order_sizes": [[1.0]]},
        {"order_sizes": [np.nan]},
        {"alpha": 0.0},
        {"alpha": 1.5},
        {"gamma": 1.0},
        {"gamma": -0.1},
        {"epsilon_start": 1.5},
        {"epsilon_end": -0.1},
        {"n_position_bins": 0},
        {"gap_threshold": -1.0},
    ],
)
def test_learners_reject_bad_params(kwargs):
    params = {"n_agents": 2} | kwargs
    with pytest.raises(ValueError):
        IndependentLearners(**params)


def test_train_and_evaluate_validate_inputs():
    learners = IndependentLearners(2)
    with pytest.raises(ValueError, match="episodes"):
        learners.train(_rising_market(), 0)
    with pytest.raises(ValueError, match="n_agents"):
        learners.train(_rising_market(), 1)
    with pytest.raises(ValueError, match="n_agents"):
        learners.evaluate(_rising_market(), 1)


# ---------------------------------------------------------------- crowding


def test_crowding_report_from_history():
    history = IndependentLearners(3, seed=0).train(_rising_market(), 30)
    report = crowding_report(history)
    corr = report["correlation_matrix"]
    assert corr.shape == (3, 3)
    assert (corr >= -1.0).all() and (corr <= 1.0).all()
    np.testing.assert_allclose(np.diag(corr), 1.0)
    assert -1.0 <= report["mean_pairwise_correlation"] <= 1.0
    assert report["per_episode_correlation"].shape == (30,)
    assert (
        (report["per_episode_correlation"] >= -1) & (report["per_episode_correlation"] <= 1)
    ).all()
    assert 0.0 <= report["herding_index"] <= 1.0
    assert isinstance(history, TrainingHistory)


def test_crowding_extremes():
    t = np.array([1.0, -1.0, 2.0, 0.0, 1.0])
    herd = crowding_report(np.column_stack([t, 2 * t, t]))
    assert herd["mean_pairwise_correlation"] == pytest.approx(1.0)
    assert herd["herding_index"] == pytest.approx(1.0)
    opposed = crowding_report(np.column_stack([t, -t]))
    assert opposed["mean_pairwise_correlation"] == pytest.approx(-1.0)
    assert opposed["herding_index"] == pytest.approx(0.0)
    idle = crowding_report(np.column_stack([t, np.zeros(5)]))
    np.testing.assert_allclose(idle["correlation_matrix"], np.eye(2))
    silent = crowding_report(np.zeros((4, 2)))
    assert silent["herding_index"] == 0.0
    assert silent["mean_pairwise_correlation"] == 0.0


@pytest.mark.parametrize(
    "orders",
    [
        np.zeros(5),
        np.zeros((5, 1)),
        np.zeros((1, 3)),
        np.zeros((2, 2, 2, 2)),
        [[1.0, np.nan], [0, 1]],
    ],
)
def test_crowding_rejects_bad_orders(orders):
    with pytest.raises(ValueError):
        crowding_report(orders)
