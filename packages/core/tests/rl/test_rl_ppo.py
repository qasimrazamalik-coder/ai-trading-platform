import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from quant_os_core.rl.env import EnvConfig, PortfolioEnv, rollout  # noqa: E402
from quant_os_core.rl.ppo import (  # noqa: E402
    GaussianActorCritic,
    LagrangianPPOAgent,
    PPOAgent,
    PPOConfig,
    compute_gae,
)


@pytest.fixture(autouse=True)
def _single_thread():
    # Tiny models: one intra-op thread is faster and avoids oversubscribing shared CI cores.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _trend_returns(t: int = 80) -> np.ndarray:
    r = np.zeros((t, 2))
    r[:, 0] = 0.01  # asset 0 always rises 1%
    r[:, 1] = -0.01  # asset 1 always falls 1%
    return r


def _env(returns: np.ndarray | None = None, **kw) -> PortfolioEnv:
    cfg = {"window": 2, "episode_length": 16, **kw}
    return PortfolioEnv(_trend_returns() if returns is None else returns, config=EnvConfig(**cfg))


def _cfg(**kw) -> PPOConfig:
    base = {"rollout_steps": 128, "epochs": 4, "minibatch": 64, "lr": 3e-3, "hidden": (32,)}
    return PPOConfig(**{**base, **kw})


def _evaluate(agent: PPOAgent) -> tuple[float, float]:
    """Deterministic episode from a fixed start: mean held weight on asset 0, final value."""

    env = _env(random_start=False)
    obs, _ = env.reset()
    weights = []
    while True:
        obs, _, terminated, truncated, info = env.step(agent.policy(obs))
        weights.append(env.weights[0])
        if terminated or truncated:
            return float(np.mean(weights)), float(info["value"])


# ---------------------------------------------------------------- GAE


def test_gae_matches_hand_computation_across_a_done() -> None:
    gamma, lam = 0.9, 0.8
    rewards = [1.0, 2.0, 3.0]
    values = [0.5, 1.0, 1.5]
    dones = [0.0, 1.0, 0.0]  # the episode ends after step 1; step 2 starts a new one
    last = 2.0
    # Backward by hand:
    d2 = 3.0 + 0.9 * 2.0 - 1.5  # 3.3
    a2 = d2
    d1 = 2.0 - 1.0  # done: no bootstrap
    a1 = d1  # and no carry from a2
    d0 = 1.0 + 0.9 * 1.0 - 0.5  # 1.4
    a0 = d0 + 0.9 * 0.8 * a1  # 2.12
    adv, ret = compute_gae(rewards, values, dones, last, gamma, lam)
    assert adv == pytest.approx([a0, a1, a2])
    assert ret == pytest.approx(np.array([a0, a1, a2]) + values)


def test_gae_is_columnwise_for_several_envs() -> None:
    rng = np.random.default_rng(0)
    r, v = rng.normal(size=(5, 2)), rng.normal(size=(5, 2))
    d = np.array([[0, 0], [1, 0], [0, 0], [0, 1], [0, 0]], dtype=float)
    last = np.array([0.3, -0.2])
    adv, ret = compute_gae(r, v, d, last, 0.99, 0.95)
    for j in range(2):
        a_j, r_j = compute_gae(r[:, j], v[:, j], d[:, j], last[j], 0.99, 0.95)
        assert adv[:, j] == pytest.approx(a_j) and ret[:, j] == pytest.approx(r_j)


def test_gae_with_lambda_one_is_discounted_return_minus_value() -> None:
    adv, ret = compute_gae([1.0, 1.0], [0.0, 0.0], [0.0, 0.0], 0.0, 0.5, 1.0)
    assert ret == pytest.approx([1.5, 1.0]) and adv == pytest.approx([1.5, 1.0])


@pytest.mark.parametrize(
    ("args", "match"),
    [
        (([1.0], [1.0], [0.0], 0.0, 1.5, 0.9), "gamma and lam"),
        (([1.0], [1.0], [0.0], 0.0, 0.9, -0.1), "gamma and lam"),
        (([1.0, 2.0], [1.0], [0.0], 0.0, 0.9, 0.9), "share"),
        (([[[1.0]]], [[[1.0]]], [[[0.0]]], 0.0, 0.9, 0.9), "share"),
        (([1.0], [1.0], [0.0], [0.0, 1.0], 0.9, 0.9), "last_value"),
    ],
)
def test_gae_rejects_bad_inputs(args, match) -> None:
    with pytest.raises(ValueError, match=match):
        compute_gae(*args)


# ---------------------------------------------------------------- actor-critic


def test_actor_critic_shapes_and_log_prob_consistency() -> None:
    torch.manual_seed(0)
    net = GaussianActorCritic(obs_dim=7, action_dim=3, hidden=(16, 16))
    obs = torch.randn(5, 7)
    gen = torch.Generator().manual_seed(1)
    action, logp, value = net.act(obs, generator=gen)
    assert action.shape == (5, 3) and logp.shape == (5,) and value.shape == (5,)
    logp2, entropy, value2 = net.evaluate(obs, action)
    assert torch.allclose(logp, logp2) and torch.allclose(value, value2)
    # Diagonal Gaussian log-density by hand.
    mean, std = net.actor(obs), net.log_std.exp()
    manual = -0.5 * ((action - mean) / std) ** 2 - torch.log(std) - 0.5 * math.log(2 * math.pi)
    assert torch.allclose(logp, manual.sum(-1), atol=1e-5)
    expected_entropy = (0.5 + 0.5 * math.log(2 * math.pi) + net.log_std).sum()
    assert torch.allclose(entropy, expected_entropy.expand(5))
    # A single observation works too, and the deterministic action is the mean.
    det, det_logp, det_value = net.act(obs[0], deterministic=True)
    assert det.shape == (3,) and det_logp.shape == () and det_value.shape == ()
    assert torch.allclose(det, net.actor(obs[0]))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"obs_dim": 0, "action_dim": 2}, "obs_dim and action_dim"),
        ({"obs_dim": 3, "action_dim": 2, "hidden": ()}, "hidden"),
        ({"obs_dim": 3, "action_dim": 2, "hidden": (8, 0)}, "hidden"),
    ],
)
def test_actor_critic_rejects_bad_params(kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        GaussianActorCritic(**kwargs)


def test_actor_critic_rejects_bad_shapes() -> None:
    net = GaussianActorCritic(4, 2, (8,))
    with pytest.raises(ValueError, match="obs must be shaped"):
        net.value(torch.zeros(3, 5))
    with pytest.raises(ValueError, match="obs must be shaped"):
        net.act(torch.zeros(1, 1, 4))
    with pytest.raises(ValueError, match="actions must match"):
        net.evaluate(torch.zeros(3, 4), torch.zeros(3, 3))


# ---------------------------------------------------------------- config and agent validation


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"rollout_steps": 0}, ">= 1"),
        ({"epochs": 0}, ">= 1"),
        ({"minibatch": 0}, ">= 1"),
        ({"n_envs": 0}, ">= 1"),
        ({"gamma": 1.1}, "gamma and gae_lambda"),
        ({"gae_lambda": -0.1}, "gamma and gae_lambda"),
        ({"clip": 0.0}, "> 0"),
        ({"lr": 0.0}, "> 0"),
        ({"max_grad_norm": 0.0}, "> 0"),
        ({"entropy_coef": -1.0}, ">= 0"),
        ({"value_coef": -1.0}, ">= 0"),
        ({"hidden": ()}, "hidden"),
        ({"hidden": (0,)}, "hidden"),
    ],
)
def test_config_rejects_bad_params(kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        PPOConfig(**kwargs)


def test_agent_rejects_bad_dims_envs_and_budget() -> None:
    with pytest.raises(ValueError, match="obs_dim and action_dim"):
        PPOAgent(0, 3)
    env = _env()
    agent = PPOAgent(env.obs_dim, env.action_dim, _cfg(rollout_steps=8))
    with pytest.raises(ValueError, match="expected 1 envs"):
        agent.collect([env, _env()])
    other = PortfolioEnv(_trend_returns(), config=EnvConfig(window=3))
    with pytest.raises(ValueError, match="do not match"):
        agent.collect([other])
    with pytest.raises(ValueError, match="total_steps"):
        agent.train([env], 0)
    empty = agent.collect([env])
    empty.rewards = np.zeros((0, 1))
    with pytest.raises(ValueError, match="empty"):
        agent.update(empty)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"cost_limit": -1.0}, "cost_limit"),
        ({"lagrangian_lr": 0.0}, "lagrangian_lr"),
        ({"initial_multiplier": -0.5}, "initial_multiplier"),
    ],
)
def test_lagrangian_rejects_bad_params(kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        LagrangianPPOAgent(4, 3, **kwargs)


# ---------------------------------------------------------------- rollouts and updates


def test_collect_buffer_shapes_autoreset_and_truncation_bootstrap() -> None:
    env = _env(episode_length=5)
    agent = PPOAgent(env.obs_dim, env.action_dim, _cfg(rollout_steps=12))
    buf = agent.collect([env])
    assert buf.obs.shape == (12, 1, env.obs_dim) and buf.actions.shape == (12, 1, 3)
    assert buf.size == 12 and buf.dones[:, 0].tolist() == [0, 0, 0, 0, 1] * 2 + [0, 0]
    assert len(buf.episode_returns) == 2 and len(buf.episode_final_values) == 2
    # Truncation bootstrap: the stored reward exceeds the raw log return by gamma * V(s_T).
    raw_first = buf.episode_returns[0]
    assert buf.rewards[:5, 0].sum() != pytest.approx(raw_first)
    assert np.isfinite(buf.advantages).all() and np.isfinite(buf.returns).all()
    # Unconstrained agent: cost critic fields are zero, raw costs are still recorded.
    assert not buf.cost_values.any() and (buf.raw_costs >= 0).all()
    # The env state carries over between rollouts (no reset on the second call).
    buf2 = agent.collect([env])
    assert buf2.dones[:, 0].tolist()[:3] == [0, 0, 1]


def test_update_returns_finite_stats_and_bounded_clip_fraction() -> None:
    env = _env()
    agent = PPOAgent(env.obs_dim, env.action_dim, _cfg(rollout_steps=64, minibatch=1000))
    stats = agent.update(agent.collect([env]))  # minibatch capped at the batch size
    for key in ("loss", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"):
        assert math.isfinite(stats[key]), key
    assert 0.0 <= stats["clip_fraction"] <= 1.0
    assert stats["approx_kl"] >= -1e-6
    assert set(agent.state_dict()) == {"model", "extra"}


def test_single_transition_update_is_finite() -> None:
    env = _env()
    agent = PPOAgent(env.obs_dim, env.action_dim, _cfg(rollout_steps=1, epochs=1))
    stats = agent.update(agent.collect([env]))
    assert all(math.isfinite(v) for v in stats.values())


def test_ppo_learns_to_hold_the_rising_asset() -> None:
    env = _env()
    agent = PPOAgent(env.obs_dim, env.action_dim, _cfg(seed=0))
    history = agent.train([env], total_steps=2048)
    assert len(history) == 16 and history[-1]["steps"] == 2048
    assert history[-1]["mean_episode_return"] > history[0]["mean_episode_return"]
    weight0, final_value = _evaluate(agent)
    equal_weight = rollout(_env(random_start=False), lambda obs: np.zeros(3))["final_value"]
    assert weight0 > 0.7
    assert final_value > equal_weight
    # The deterministic policy plugs straight into rl.env.rollout.
    result = rollout(_env(random_start=False), agent.policy)
    assert result["final_value"] == pytest.approx(final_value)


def test_two_synchronous_envs_learn_too() -> None:
    envs = [_env(), _env()]
    agent = PPOAgent(envs[0].obs_dim, envs[0].action_dim, _cfg(rollout_steps=64, n_envs=2))
    buf = agent.collect(envs)
    assert buf.obs.shape == (64, 2, envs[0].obs_dim) and buf.size == 128
    # One batched forward pass per step, but each env draws its own exploration noise.
    assert not np.allclose(buf.actions[:, 0], buf.actions[:, 1])
    assert buf.dones.sum(axis=0).tolist() == [4.0, 4.0]  # 64 steps / 16-step episodes
    history = agent.train(envs, total_steps=2048 - 128)
    assert all(math.isfinite(h["approx_kl"]) for h in history)
    weight0, _ = _evaluate(agent)
    assert weight0 > 0.7


def test_same_seed_is_deterministic() -> None:
    def run(seed: int) -> tuple[list[float], np.ndarray]:
        env = _env()
        agent = PPOAgent(env.obs_dim, env.action_dim, _cfg(rollout_steps=32, seed=seed))
        hist = agent.train([env], total_steps=64)
        return [h["loss"] for h in hist], agent.policy(env.reset(seed=0)[0])

    losses_a, action_a = run(3)
    losses_b, action_b = run(3)
    losses_c, _ = run(4)
    assert losses_a == losses_b and np.array_equal(action_a, action_b)
    assert losses_a != losses_c


# ---------------------------------------------------------------- PPO-Lagrangian


def _falling_env() -> PortfolioEnv:
    # Every asset falls every step, and the first rebalance pays costs: drawdown always grows.
    return PortfolioEnv(np.full((60, 2), -0.01), config=EnvConfig(window=2, episode_length=8))


def test_lagrange_multiplier_rises_when_cost_exceeds_limit() -> None:
    env = _falling_env()
    agent = LagrangianPPOAgent(
        env.obs_dim, env.action_dim, _cfg(rollout_steps=64), cost_limit=0.0, lagrangian_lr=1.0
    )
    assert agent.lagrange_multiplier == 0.0
    history = agent.train([env], total_steps=256)
    multipliers = [h["lagrange_multiplier"] for h in history]
    assert all(b > a for a, b in zip([0.0, *multipliers], multipliers, strict=False))
    assert all(h["average_episode_cost"] > 0 for h in history)
    assert agent.cost_log == [h["average_episode_cost"] for h in history]
    assert all(math.isfinite(h["cost_value_loss"]) for h in history)
    buf = agent.collect([env])
    assert buf.cost_values.any()  # the cost critic is in use


def test_lagrange_multiplier_stays_zero_with_a_generous_limit() -> None:
    env = _falling_env()
    agent = LagrangianPPOAgent(
        env.obs_dim, env.action_dim, _cfg(rollout_steps=64), cost_limit=100.0, lagrangian_lr=1.0
    )
    history = agent.train([env], total_steps=256)
    assert all(h["lagrange_multiplier"] == 0.0 for h in history)
    assert agent.lagrange_multiplier == 0.0


def test_average_cost_falls_back_to_rollout_sum_without_finished_episodes() -> None:
    env = PortfolioEnv(np.full((60, 2), -0.01), config=EnvConfig(window=2, episode_length=50))
    agent = LagrangianPPOAgent(
        env.obs_dim, env.action_dim, _cfg(rollout_steps=10), cost_limit=0.0, lagrangian_lr=0.5
    )
    buf = agent.collect([env])
    assert buf.episode_costs == []
    expected = float(buf.raw_costs.sum())
    assert agent.average_episode_cost(buf) == pytest.approx(expected)
    stats = agent.update(buf)
    assert stats["lagrange_multiplier"] == pytest.approx(0.5 * expected)


def test_penalised_advantage_is_normalised_by_one_plus_lambda() -> None:
    agent = LagrangianPPOAgent(4, 3, _cfg(), initial_multiplier=3.0)
    adv = torch.tensor([1.0, 2.0, 3.0])
    cadv = torch.tensor([3.0, 1.0, 2.0])
    out = agent._policy_advantages(adv, cadv)
    z = lambda x: (x - x.mean()) / (x.std() + 1e-8)  # noqa: E731
    assert torch.allclose(out, (z(adv) - 3.0 * z(cadv)) / 4.0)
