from __future__ import annotations

import numpy as np
import pytest

from quant_os_core.rl.env import EnvConfig, PortfolioEnv, rollout


def _returns(t: int = 60, n: int = 2) -> np.ndarray:
    r = np.zeros((t, n))
    r[:, 0] = 0.01  # asset 0 always rises 1%
    r[:, 1] = -0.01  # asset 1 always falls 1%
    return r


def test_shapes_and_cash_start() -> None:
    env = PortfolioEnv(_returns(), config=EnvConfig(window=5, random_start=False))
    obs, info = env.reset(seed=0)
    assert env.action_dim == 3 and env.obs_dim == 5 * 2 + 3
    assert obs.shape == (env.obs_dim,) and info["t"] == 4
    assert np.allclose(env.weights, [0, 0, 1])


def test_all_in_on_the_winner_compounds_minus_costs() -> None:
    cfg = EnvConfig(window=2, cost_bps=10.0, random_start=False, episode_length=3)
    env = PortfolioEnv(_returns(), config=cfg)
    env.reset()
    action = np.array([50.0, -50.0, -50.0])  # softmax ~ all in asset 0
    _, r1, _, _, info1 = env.step(action)
    assert info1["turnover"] == pytest.approx(2.0, abs=1e-6)
    assert r1 == pytest.approx(np.log(1.01 * (1 - 0.002)), abs=1e-6)
    _, r2, _, _, info2 = env.step(action)
    assert info2["turnover"] == pytest.approx(0.0, abs=1e-6)  # drift keeps it 100% asset 0
    assert r2 == pytest.approx(np.log(1.01), abs=1e-6)
    _, _, terminated, truncated, _ = env.step(action)
    assert truncated and not terminated
    with pytest.raises(RuntimeError, match="episode is over"):
        env.step(action)


def test_drawdown_cost_counts_only_new_drawdown() -> None:
    env = PortfolioEnv(_returns(), config=EnvConfig(window=2, cost_bps=0.0, random_start=False))
    env.reset()
    loser = np.array([-50.0, 50.0, -50.0])
    _, _, _, _, a = env.step(loser)
    _, _, _, _, b = env.step(loser)
    assert a["cost"] == pytest.approx(0.01, abs=1e-6)
    assert b["drawdown"] > a["drawdown"] and b["cost"] > 0
    _, _, _, _, c = env.step(np.array([50.0, -50.0, -50.0]))
    assert c["cost"] == 0.0  # recovering does not add constraint cost


def test_short_mode_caps_gross_leverage_and_profits_from_the_loser() -> None:
    cfg = EnvConfig(window=2, cost_bps=0.0, allow_short=True, max_leverage=2.0, random_start=False)
    env = PortfolioEnv(_returns(), config=cfg)
    w = env.action_to_weights([10.0, -10.0, 0.0])
    assert np.abs(w[:-1]).sum() == pytest.approx(2.0)
    assert w.sum() == pytest.approx(1.0)
    env.reset()
    _, reward, _, _, _ = env.step([10.0, -10.0, 0.0])
    assert reward == pytest.approx(np.log(1.02), abs=1e-6)
    small = env.action_to_weights([0.1, -0.1, 0.0])
    assert np.abs(small[:-1]).sum() < 2.0
    assert env.value == pytest.approx(1.02)
    tight = PortfolioEnv(_returns(), config=EnvConfig(window=2, allow_short=True, max_leverage=1.5))
    capped = tight.action_to_weights([10.0, -10.0, 0.0])
    assert np.abs(capped[:-1]).sum() == pytest.approx(1.5)


def test_random_start_respects_episode_length_and_seed() -> None:
    cfg = EnvConfig(window=3, episode_length=10, random_start=True)
    env = PortfolioEnv(_returns(100), config=cfg)
    starts = {env.reset(seed=s)[1]["t"] for s in range(20)}
    assert len(starts) > 1 and all(2 <= s <= 99 - 10 for s in starts)
    assert env.reset(seed=3)[1]["t"] == env.reset(seed=3)[1]["t"]


def test_rollout_and_differential_sharpe() -> None:
    rng = np.random.default_rng(0)
    r = 0.01 * rng.standard_normal((80, 3))
    cfg = EnvConfig(window=4, reward="differential_sharpe", random_start=False)
    env = PortfolioEnv(r, features=np.abs(r), config=cfg)
    out = rollout(env, lambda obs: np.zeros(env.action_dim), seed=0)
    assert out["rewards"].shape == (80 - 4,)
    assert np.isfinite(out["rewards"]).all()
    capped = rollout(env, lambda obs: np.zeros(env.action_dim), max_steps=5)
    assert capped["rewards"].shape == (5,)


def test_wipeout_terminates() -> None:
    r = np.full((10, 1), -0.999)
    env = PortfolioEnv(r, config=EnvConfig(window=1, random_start=False, cost_bps=0.0))
    env.reset()
    done = False
    for _ in range(5):
        _, _, done, _, info = env.step([50.0, -50.0])
        if done:
            break
    assert done and info["value"] <= 1e-6


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window": 0},
        {"cost_bps": -1.0},
        {"episode_length": 0},
        {"max_leverage": 5.0},
        {"max_leverage": 2.0},
        {"sharpe_eta": 0.0},
    ],
)
def test_config_validation(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        EnvConfig(**kwargs)  # type: ignore[arg-type]


def test_input_validation() -> None:
    with pytest.raises(ValueError, match="2-D"):
        PortfolioEnv(np.zeros(10))
    with pytest.raises(ValueError, match="> -1"):
        PortfolioEnv(np.full((10, 1), -1.0))
    with pytest.raises(ValueError, match="features must be 2-D"):
        PortfolioEnv(np.zeros((10, 1)), features=np.zeros((9, 1)))
    with pytest.raises(ValueError, match="features must be finite"):
        PortfolioEnv(np.zeros((10, 1)), features=np.full((10, 1), np.nan))
    with pytest.raises(ValueError, match="more rows"):
        PortfolioEnv(np.zeros((3, 1)), config=EnvConfig(window=3))
    env = PortfolioEnv(np.zeros((10, 1)), config=EnvConfig(window=2))
    with pytest.raises(ValueError, match="action must be"):
        env.action_to_weights([1.0])
