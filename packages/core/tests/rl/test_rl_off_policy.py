import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from quant_os_core.rl.env import EnvConfig, PortfolioEnv, rollout  # noqa: E402
from quant_os_core.rl.off_policy import (  # noqa: E402
    ReplayBuffer,
    SACAgent,
    SACConfig,
    TD3Agent,
    TD3Config,
    polyak_update,
    squashed_gaussian_log_prob,
)


@pytest.fixture(autouse=True)
def _single_thread():
    # Tiny networks: one intra-op thread is faster and avoids oversubscribing shared CI cores.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _trend_env(episode_length=10):
    r = np.zeros((40, 2))
    r[:, 0] = 0.01  # asset 0 rises 1% every step
    r[:, 1] = -0.01  # asset 1 falls 1% every step
    cfg = EnvConfig(window=2, episode_length=episode_length, cost_bps=10.0)
    return PortfolioEnv(r, config=cfg)


FAST = {"hidden": (32, 32), "reward_scale": 100.0, "actor_lr": 1e-3, "critic_lr": 1e-3}
FAST.update(tau=0.01, gamma=0.9)


def _batch(obs_dim=4, action_dim=2, n=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        "obs": torch.randn(n, obs_dim, generator=g),
        "action": torch.rand(n, action_dim, generator=g) * 2 - 1,
        "reward": torch.randn(n, generator=g),
        "next_obs": torch.randn(n, obs_dim, generator=g),
        "done": torch.zeros(n),
    }


def _flat(module):
    return torch.cat([p.detach().reshape(-1).clone() for p in module.parameters()])


class _TerminatingEnv:
    """Three-step episodes that end in a true termination."""

    obs_dim = 2
    action_dim = 1

    def __init__(self):
        self._t = 0

    def reset(self, seed=None):
        self._t = 0
        return np.zeros(2), {}

    def step(self, action):
        self._t += 1
        return np.full(2, float(self._t)), 1.0, self._t >= 3, False, {}


# ---------------------------------------------------------------- replay buffer


def test_replay_buffer_wraps_and_samples_shapes():
    buf = ReplayBuffer(obs_dim=3, action_dim=2, capacity=4, seed=0)
    for i in range(6):
        buf.add(np.full(3, i), np.full(2, i), float(i), np.full(3, i + 1), done=i == 5)
    assert len(buf) == 4
    # Slots 0 and 1 were overwritten by transitions 4 and 5.
    assert list(buf.rewards) == [4.0, 5.0, 2.0, 3.0]
    assert list(buf.dones) == [0.0, 1.0, 0.0, 0.0]
    batch = buf.sample(7)
    assert batch["obs"].shape == (7, 3) and batch["next_obs"].shape == (7, 3)
    assert batch["action"].shape == (7, 2)
    assert batch["reward"].shape == (7,) and batch["done"].shape == (7,)
    assert all(t.dtype == torch.float32 for t in batch.values())
    assert set(batch["reward"].tolist()) <= {2.0, 3.0, 4.0, 5.0}


def test_replay_buffer_errors():
    with pytest.raises(ValueError, match="capacity"):
        ReplayBuffer(3, 2, 0)
    buf = ReplayBuffer(3, 2, 4)
    with pytest.raises(ValueError, match="empty"):
        buf.sample(1)
    with pytest.raises(ValueError, match="obs and next_obs"):
        buf.add(np.zeros(2), np.zeros(2), 0.0, np.zeros(3), False)
    with pytest.raises(ValueError, match="action"):
        buf.add(np.zeros(3), np.zeros(3), 0.0, np.zeros(3), False)
    buf.add(np.zeros(3), np.zeros(2), 0.0, np.zeros(3), False)
    with pytest.raises(ValueError, match="batch"):
        buf.sample(0)


# ---------------------------------------------------------------- math helpers


def test_squashed_log_prob_matches_numeric_change_of_variables():
    scale = 3.0
    mean = torch.tensor([0.3, -1.2], dtype=torch.float64)
    log_std = torch.tensor([-0.4, 0.5], dtype=torch.float64)
    u = torch.tensor([0.8, -2.5], dtype=torch.float64)
    got = squashed_gaussian_log_prob(u, mean, log_std, scale)
    # Independent check: log N(u) minus log |da/du| with a central finite difference.
    h = 1e-6
    dadu = (scale * torch.tanh(u + h) - scale * torch.tanh(u - h)) / (2 * h)
    normal = torch.distributions.Normal(mean, log_std.exp()).log_prob(u)
    expected = (normal - torch.log(dadu)).sum()
    assert float(got) == pytest.approx(float(expected), abs=1e-6)
    # Stable for large |u| where 1 - tanh(u)^2 underflows.
    far = squashed_gaussian_log_prob(torch.tensor([30.0]), torch.zeros(1), torch.zeros(1), scale)
    assert math.isfinite(float(far))


def test_sac_sample_log_prob_is_density_of_returned_action():
    agent = SACAgent(4, 2, SACConfig(hidden=(8,), seed=3))
    obs = torch.randn(5, 4)
    gen_state = agent._gen.get_state()
    action, logp = agent.sample(obs)
    assert action.shape == (5, 2) and logp.shape == (5,)
    assert action.abs().max() < 3.0
    agent._gen.set_state(gen_state)
    mean, log_std = agent.actor(obs)
    u = mean + log_std.exp() * torch.randn(5, 2, generator=agent._gen)
    assert torch.allclose(action, 3.0 * torch.tanh(u))
    assert torch.allclose(logp, squashed_gaussian_log_prob(u, mean, log_std, 3.0))


def test_polyak_update_moves_by_tau():
    src, tgt = torch.nn.Linear(3, 2), torch.nn.Linear(3, 2)
    before, online = _flat(tgt), _flat(src)
    polyak_update(tgt, src, 0.25)
    assert torch.allclose(_flat(tgt), 0.75 * before + 0.25 * online)


# ---------------------------------------------------------------- SAC


def test_sac_update_moves_targets_by_tau_and_alpha():
    cfg = SACConfig(hidden=(16,), tau=0.1, seed=1)
    agent = SACAgent(4, 2, cfg)
    assert agent.target_entropy == -2.0
    t1, t2 = _flat(agent.q1_target), _flat(agent.q2_target)
    log = agent.update(_batch())
    assert torch.allclose(_flat(agent.q1_target), 0.9 * t1 + 0.1 * _flat(agent.q1), atol=1e-6)
    assert torch.allclose(_flat(agent.q2_target), 0.9 * t2 + 0.1 * _flat(agent.q2), atol=1e-6)
    assert set(log) == {"critic_loss", "actor_loss", "alpha_loss", "alpha", "entropy"}
    assert log["alpha"] != pytest.approx(0.2, abs=1e-9)
    assert all(math.isfinite(v) for v in log.values())
    assert not any(p.requires_grad for p in agent.q1_target.parameters())


def test_sac_target_entropy_override():
    agent = SACAgent(4, 2, SACConfig(hidden=(8,), target_entropy=-0.5))
    assert agent.target_entropy == -0.5


def test_sac_learns_to_hold_the_rising_asset():
    env = _trend_env()
    agent = SACAgent(env.obs_dim, env.action_dim, SACConfig(seed=0, **FAST))
    logs = agent.train(env, total_steps=600, start_steps=100, batch_size=64)
    alphas = [log["alpha"] for log in logs]
    assert all(a > 0 for a in alphas)
    assert alphas[-1] != pytest.approx(0.2, rel=0.05)  # entropy tuning moved alpha
    assert len(agent.episode_returns) == 60

    eval_env = _trend_env()
    obs, _ = eval_env.reset(seed=1)
    weights = []
    for _ in range(10):
        action = agent.policy(obs)
        weights.append(eval_env.action_to_weights(action)[0])
        obs, *_ = eval_env.step(action)
    assert np.mean(weights) > 0.7
    learned = rollout(_trend_env(), agent.policy, seed=1)["final_value"]
    equal = rollout(_trend_env(), lambda _obs: np.zeros(3), seed=1)["final_value"]
    assert learned > equal


def test_sac_act_shapes_and_determinism():
    agent = SACAgent(4, 2, SACConfig(hidden=(8,), seed=0))
    obs = np.ones(4)
    det = agent.act(obs, deterministic=True)
    assert det.shape == (2,) and det.dtype == np.float64
    assert np.allclose(det, agent.policy(obs))
    noisy = agent.act(obs)
    assert noisy.shape == (2,) and np.abs(noisy).max() < 3.0
    assert not np.allclose(noisy, det)
    with pytest.raises(ValueError, match="obs must be 4"):
        agent.act(np.ones(3))
    with pytest.raises(ValueError, match="obs must be 4"):
        agent.act(np.array([1.0, np.nan, 0.0, 0.0]))


def test_same_seed_same_training():
    def run(seed):
        env = _trend_env()
        agent = SACAgent(env.obs_dim, env.action_dim, SACConfig(hidden=(8,), seed=seed))
        logs = agent.train(env, total_steps=60, start_steps=20, batch_size=16)
        return _flat(agent.actor), logs[-1]

    a, log_a = run(5)
    b, log_b = run(5)
    c, _ = run(6)
    assert torch.equal(a, b) and log_a == log_b
    assert not torch.equal(a, c)


# ---------------------------------------------------------------- TD3


def test_td3_learns_to_hold_the_rising_asset():
    env = _trend_env()
    agent = TD3Agent(env.obs_dim, env.action_dim, TD3Config(seed=0, **FAST))
    agent.train(env, total_steps=600, start_steps=100, batch_size=64)
    eval_env = _trend_env()
    obs, _ = eval_env.reset(seed=1)
    weights = []
    for _ in range(10):
        action = agent.policy(obs)
        weights.append(eval_env.action_to_weights(action)[0])
        obs, *_ = eval_env.step(action)
    assert np.mean(weights) > 0.7
    learned = rollout(_trend_env(), agent.policy, seed=1)["final_value"]
    equal = rollout(_trend_env(), lambda _obs: np.zeros(3), seed=1)["final_value"]
    assert learned > equal


def test_td3_delays_actor_and_target_updates():
    agent = TD3Agent(4, 2, TD3Config(hidden=(16,), policy_delay=3, tau=0.2, seed=2))
    flags = []
    for i in range(6):
        actor_before, target_before = _flat(agent.actor), _flat(agent.actor_target)
        q_target_before = _flat(agent.q1_target)
        log = agent.update(_batch(seed=i))
        flags.append(log["actor_updated"])
        actor_moved = not torch.equal(actor_before, _flat(agent.actor))
        target_moved = not torch.equal(target_before, _flat(agent.actor_target))
        assert actor_moved == target_moved == (log["actor_updated"] == 1.0)
        if log["actor_updated"]:
            assert "actor_loss" in log
            expected = 0.8 * target_before + 0.2 * _flat(agent.actor)
            assert torch.allclose(_flat(agent.actor_target), expected, atol=1e-6)
            expected_q = 0.8 * q_target_before + 0.2 * _flat(agent.q1)
            assert torch.allclose(_flat(agent.q1_target), expected_q, atol=1e-6)
        else:
            assert "actor_loss" not in log
            assert torch.equal(q_target_before, _flat(agent.q1_target))
    assert flags == [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    assert agent.critic_updates == 6


def test_td3_act_noise_and_bounds():
    agent = TD3Agent(4, 2, TD3Config(hidden=(8,), exploration_noise=5.0, seed=0))
    obs = np.ones(4)
    det = agent.act(obs, deterministic=True)
    assert np.allclose(det, agent.policy(obs)) and np.abs(det).max() < 3.0
    noisy = agent.act(obs)
    assert not np.allclose(noisy, det) and np.abs(noisy).max() <= 3.0
    quiet = TD3Agent(4, 2, TD3Config(hidden=(8,), exploration_noise=0.0))
    assert np.allclose(quiet.act(obs), quiet.act(obs, deterministic=True))


# ---------------------------------------------------------------- training loop


def test_truncation_is_not_done_but_termination_is():
    env = _trend_env(episode_length=5)
    agent = TD3Agent(env.obs_dim, env.action_dim, TD3Config(hidden=(8,)))
    logs = agent.train(env, total_steps=30, start_steps=30, batch_size=8)
    assert len(agent.episode_returns) == 6  # every episode ended by truncation
    assert len(agent.buffer) == 30 and agent.buffer.dones.sum() == 0.0
    assert len(logs) == 23  # updates start once 8 transitions are stored

    term = _TerminatingEnv()
    sac = SACAgent(2, 1, SACConfig(hidden=(8,)))
    sac.train(term, total_steps=9, start_steps=3, update_every=3, batch_size=3)
    assert list(sac.buffer.dones[:9]) == [0.0, 0.0, 1.0] * 3
    assert sac.episode_returns == [3.0, 3.0, 3.0]


def test_train_errors():
    env = _trend_env()
    agent = SACAgent(env.obs_dim, env.action_dim, SACConfig(hidden=(8,)))
    for kwargs in (
        {"total_steps": 0},
        {"total_steps": 5, "update_every": 0},
        {"total_steps": 5, "batch_size": 0},
        {"total_steps": 5, "start_steps": -1},
    ):
        with pytest.raises(ValueError, match="total_steps"):
            agent.train(env, **kwargs)
    with pytest.raises(ValueError, match="do not match"):
        SACAgent(3, 3, SACConfig(hidden=(8,))).train(env, total_steps=5)


# ---------------------------------------------------------------- validation


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"hidden": ()}, "hidden"),
        ({"hidden": (8, 0)}, "hidden"),
        ({"gamma": 1.0}, "gamma"),
        ({"gamma": -0.1}, "gamma"),
        ({"tau": 0.0}, "tau"),
        ({"tau": 1.5}, "tau"),
        ({"actor_lr": 0.0}, "learning rates"),
        ({"critic_lr": -1.0}, "learning rates"),
        ({"buffer_size": 0}, "buffer_size"),
        ({"action_scale": 0.0}, "action_scale"),
        ({"reward_scale": 0.0}, "reward_scale"),
    ],
)
@pytest.mark.parametrize("config_cls", [SACConfig, TD3Config])
def test_shared_config_errors(config_cls, kwargs, match):
    with pytest.raises(ValueError, match=match):
        config_cls(**kwargs)


@pytest.mark.parametrize(
    ("config_cls", "kwargs", "match"),
    [
        (SACConfig, {"alpha_lr": 0.0}, "alpha_lr"),
        (SACConfig, {"init_alpha": 0.0}, "init_alpha"),
        (TD3Config, {"policy_delay": 0}, "policy_delay"),
        (TD3Config, {"policy_noise": -0.1}, "policy_noise"),
        (TD3Config, {"noise_clip": -0.1}, "policy_noise"),
        (TD3Config, {"exploration_noise": -0.1}, "policy_noise"),
    ],
)
def test_agent_specific_config_errors(config_cls, kwargs, match):
    with pytest.raises(ValueError, match=match):
        config_cls(**kwargs)


@pytest.mark.parametrize("agent_cls", [SACAgent, TD3Agent])
def test_agent_dimension_errors(agent_cls):
    with pytest.raises(ValueError, match="obs_dim and action_dim"):
        agent_cls(0, 2)
    with pytest.raises(ValueError, match="obs_dim and action_dim"):
        agent_cls(4, 0)


def test_default_configs_build():
    sac, td3 = SACAgent(4, 2), TD3Agent(4, 2)
    assert sac.config == SACConfig() and td3.config == TD3Config()
    assert sac.alpha == pytest.approx(0.2) and sac.scale == td3.scale == 3.0
