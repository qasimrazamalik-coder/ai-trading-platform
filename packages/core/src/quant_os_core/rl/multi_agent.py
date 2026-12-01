"""Multi-agent market simulation for research on crowding and price impact (numpy only).

* ``ImpactMarket``: ``n_agents`` trade one asset. Each step every agent submits a signed order
  quantity (clipped so its position stays within ``max_position``). The net order flow ``Q``
  moves the price by linear permanent impact ``impact * Q`` (Kyle, 1985); the price is
  ``fundamental[t] + cumulative impact + noise[t]``, with i.i.d. Gaussian noise around the
  fundamental-value path. Orders fill at the post-impact price ``p_t + impact * Q_t`` and pay a
  quadratic temporary-impact cost ``temporary_impact * q ** 2``. Each agent's reward is the
  change in its mark-to-market wealth (cash plus position times price), so the rewards of an
  agent sum to its final wealth change.
* ``IndependentLearners``: one tabular epsilon-greedy Q-learner per agent (independent
  learning: each treats the others as part of the environment). Actions are discretised
  order sizes; the state is the agent's position bucket and the sign of the fundamental gap.
* ``crowding_report``: how correlated the agents' trades become (pairwise correlation of
  executed orders, its evolution over episodes, and a herding index).

Gym-style multi-agent API: ``reset(seed) -> (obs_list, info)`` and
``step(actions) -> (obs_list, rewards, terminated, truncated, info)``. Observation per agent:
``[price, fundamental, position, time_fraction]``. Research only: nothing here sends orders.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

__all__ = ["ImpactMarket", "IndependentLearners", "TrainingHistory", "crowding_report"]


class ImpactMarket:
    """Linear-impact market with ``n_agents`` traders over a fundamental-value path."""

    def __init__(
        self,
        n_agents: int,
        fundamental: npt.ArrayLike,
        impact: float = 1e-3,
        noise: float = 0.0,
        seed: int | None = None,
        max_position: float = 10.0,
        temporary_impact: float = 1e-3,
    ) -> None:
        if n_agents < 1:
            raise ValueError("n_agents must be >= 1")
        path = np.asarray(fundamental, dtype=np.float64)
        if path.ndim != 1 or path.shape[0] < 2 or not np.isfinite(path).all():
            raise ValueError("fundamental must be a finite 1-D path with at least 2 points")
        if impact < 0 or noise < 0 or temporary_impact < 0:
            raise ValueError("impact, noise and temporary_impact must be >= 0")
        if not max_position > 0:
            raise ValueError("max_position must be > 0")
        self.n_agents = n_agents
        self.fundamental = path
        self.impact = impact
        self.noise = noise
        self.max_position = max_position
        self.temporary_impact = temporary_impact
        self.horizon = path.shape[0] - 1
        self._rng = np.random.default_rng(seed)
        self._t = 0
        self._cum_impact = 0.0
        self._price = float(path[0])
        self._positions = np.zeros(n_agents)
        self._cash = np.zeros(n_agents)

    @property
    def price(self) -> float:
        return self._price

    @property
    def positions(self) -> FloatArray:
        return self._positions.copy()

    def wealth(self) -> FloatArray:
        """Mark-to-market wealth per agent (starts at 0)."""
        out: FloatArray = self._cash + self._positions * self._price
        return out

    def _noise(self) -> float:
        return float(self._rng.normal(0.0, self.noise)) if self.noise > 0 else 0.0

    def _obs(self) -> list[FloatArray]:
        frac = self._t / self.horizon
        f = float(self.fundamental[self._t])
        return [np.array([self._price, f, x, frac]) for x in self._positions]

    def reset(self, seed: int | None = None) -> tuple[list[FloatArray], dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._t = 0
        self._cum_impact = 0.0
        self._price = float(self.fundamental[0]) + self._noise()
        self._positions = np.zeros(self.n_agents)
        self._cash = np.zeros(self.n_agents)
        return self._obs(), {"t": 0, "price": self._price}

    def step(
        self, actions: Sequence[float] | npt.ArrayLike
    ) -> tuple[list[FloatArray], FloatArray, bool, bool, dict[str, Any]]:
        if self._t >= self.horizon:
            raise RuntimeError("episode is over; call reset()")
        q = np.asarray(actions, dtype=np.float64).reshape(-1)
        if q.shape != (self.n_agents,) or not np.isfinite(q).all():
            raise ValueError(f"actions must be {self.n_agents} finite order quantities")
        target = np.clip(self._positions + q, -self.max_position, self.max_position)
        executed = target - self._positions
        net = float(executed.sum())
        wealth_before = self.wealth()
        fill = self._price + self.impact * net
        self._cash -= executed * fill + self.temporary_impact * executed**2
        self._positions = target
        self._cum_impact += self.impact * net
        self._t += 1
        self._price = float(self.fundamental[self._t]) + self._cum_impact + self._noise()
        rewards: FloatArray = self.wealth() - wealth_before
        truncated = self._t >= self.horizon
        info = {
            "t": self._t,
            "price": self._price,
            "fundamental": float(self.fundamental[self._t]),
            "net_flow": net,
            "executed": executed,
            "fill_price": fill,
        }
        return self._obs(), rewards, False, truncated, info


@dataclass(frozen=True, slots=True)
class TrainingHistory:
    """``episode_rewards``: ``(episodes, n_agents)`` totals; ``orders``: executed orders
    ``(episodes, steps, n_agents)``; ``epsilons``: exploration rate per episode."""

    episode_rewards: FloatArray
    orders: FloatArray
    epsilons: FloatArray


class IndependentLearners:
    """Independent tabular Q-learners, one per agent, with discretised order sizes."""

    def __init__(
        self,
        n_agents: int,
        order_sizes: Sequence[float] = (-1.0, 0.0, 1.0),
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        n_position_bins: int = 5,
        gap_threshold: float = 0.0,
        seed: int | None = None,
    ) -> None:
        sizes = np.asarray(order_sizes, dtype=np.float64)
        if n_agents < 1:
            raise ValueError("n_agents must be >= 1")
        if sizes.ndim != 1 or sizes.size == 0 or not np.isfinite(sizes).all():
            raise ValueError("order_sizes must be a non-empty list of finite numbers")
        if not 0 < alpha <= 1 or not 0 <= gamma < 1:
            raise ValueError("alpha must be in (0, 1] and gamma in [0, 1)")
        if not (0 <= epsilon_end <= 1 and 0 <= epsilon_start <= 1):
            raise ValueError("epsilons must be in [0, 1]")
        if n_position_bins < 1 or gap_threshold < 0:
            raise ValueError("n_position_bins must be >= 1 and gap_threshold >= 0")
        self.n_agents = n_agents
        self.order_sizes = sizes
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.n_position_bins = n_position_bins
        self.gap_threshold = gap_threshold
        self._rng = np.random.default_rng(seed)
        self.q = np.zeros((n_agents, n_position_bins, 3, sizes.size))

    def _state(self, obs: FloatArray, max_position: float) -> tuple[int, int]:
        price, fundamental, position = float(obs[0]), float(obs[1]), float(obs[2])
        frac = (position + max_position) / (2.0 * max_position)
        pos_bin = min(int(frac * self.n_position_bins), self.n_position_bins - 1)
        gap = fundamental - price
        gap_bin = 0 if gap < -self.gap_threshold else (2 if gap > self.gap_threshold else 1)
        return pos_bin, gap_bin

    def _choose(self, states: list[tuple[int, int]], epsilon: float) -> npt.NDArray[np.int64]:
        picks = np.empty(self.n_agents, dtype=np.int64)
        for i, (p, g) in enumerate(states):
            if self._rng.random() < epsilon:
                picks[i] = self._rng.integers(self.order_sizes.size)
            else:
                values = self.q[i, p, g]
                best = np.flatnonzero(values == values.max())
                picks[i] = self._rng.choice(best)
        return picks

    def _check(self, market: ImpactMarket, episodes: int) -> None:
        if episodes < 1:
            raise ValueError("episodes must be >= 1")
        if market.n_agents != self.n_agents:
            raise ValueError("market and learners disagree on n_agents")

    def act(self, obs_list: Sequence[FloatArray], max_position: float) -> list[float]:
        """Greedy orders for each agent (ties broken at random)."""
        states = [self._state(o, max_position) for o in obs_list]
        return [float(self.order_sizes[a]) for a in self._choose(states, 0.0)]

    def train(self, market: ImpactMarket, episodes: int, seed: int = 0) -> TrainingHistory:
        """Q-learning for ``episodes`` episodes; market episode ``e`` is reset with ``seed + e``."""
        self._check(market, episodes)
        steps = market.horizon
        rewards = np.zeros((episodes, self.n_agents))
        orders = np.zeros((episodes, steps, self.n_agents))
        eps = np.linspace(self.epsilon_start, self.epsilon_end, episodes)
        cap = market.max_position
        for e in range(episodes):
            obs, _ = market.reset(seed=seed + e)
            states = [self._state(o, cap) for o in obs]
            for t in range(steps):
                picks = self._choose(states, float(eps[e]))
                obs, r, _, done, info = market.step(self.order_sizes[picks])
                nxt = [self._state(o, cap) for o in obs]
                for i in range(self.n_agents):
                    (p, g), (p2, g2), a = states[i], nxt[i], picks[i]
                    future = 0.0 if done else self.gamma * float(self.q[i, p2, g2].max())
                    self.q[i, p, g, a] += self.alpha * (r[i] + future - self.q[i, p, g, a])
                states = nxt
                rewards[e] += r
                orders[e, t] = info["executed"]
        return TrainingHistory(rewards, orders, eps)

    def evaluate(self, market: ImpactMarket, episodes: int, seed: int = 10_000) -> FloatArray:
        """Total greedy reward per episode and agent, ``(episodes, n_agents)``; no learning."""
        self._check(market, episodes)
        out = np.zeros((episodes, self.n_agents))
        for e in range(episodes):
            obs, _ = market.reset(seed=seed + e)
            done = False
            while not done:
                obs, r, _, done, _ = market.step(self.act(obs, market.max_position))
                out[e] += r
        return out


def _correlation(x: FloatArray) -> FloatArray:
    """Pairwise correlation of the columns of ``(steps, n)``; 0 where a column is constant."""
    centred = x - x.mean(0)
    norm = np.sqrt((centred**2).sum(0))
    safe = np.where(norm > 1e-12, norm, 1.0)
    corr = (centred.T @ centred) / np.outer(safe, safe)
    flat = norm <= 1e-12
    corr[flat, :] = 0.0
    corr[:, flat] = 0.0
    np.fill_diagonal(corr, 1.0)
    out: FloatArray = np.clip(corr, -1.0, 1.0)
    return out


def _mean_off_diagonal(corr: FloatArray) -> float:
    n = corr.shape[0]
    return float((corr.sum() - np.trace(corr)) / (n * (n - 1)))


def crowding_report(history: TrainingHistory | npt.ArrayLike) -> dict[str, Any]:
    """Measure how correlated the agents' trades are (crowding / herding).

    ``history`` is a ``TrainingHistory`` or executed orders shaped ``(steps, n_agents)`` or
    ``(episodes, steps, n_agents)``. Returns:

    * ``correlation_matrix``: pairwise correlation of the orders over all steps (pairs with an
      agent that never changes its order count as 0);
    * ``mean_pairwise_correlation``: its off-diagonal mean;
    * ``per_episode_correlation``: the same mean per episode (does crowding grow with learning?);
    * ``herding_index``: mean over steps with any trade of ``|sum of trade signs| / traders``,
      1 when every trader moves the same way, near 0 when buys and sells balance.
    """
    raw = history.orders if isinstance(history, TrainingHistory) else history
    orders = np.asarray(raw, dtype=np.float64)
    if orders.ndim == 2:
        orders = orders[None]
    if orders.ndim != 3 or orders.shape[2] < 2 or orders.shape[1] < 2:
        raise ValueError("orders must be (steps, n_agents) or (episodes, steps, n_agents)")
    if not np.isfinite(orders).all():
        raise ValueError("orders must be finite")
    flat = orders.reshape(-1, orders.shape[2])
    corr = _correlation(flat)
    per_episode = np.array([_mean_off_diagonal(_correlation(ep)) for ep in orders])
    signs = np.sign(flat)
    traders = np.abs(signs).sum(1)
    active = traders > 0
    herding = (
        float((np.abs(signs.sum(1))[active] / traders[active]).mean()) if active.any() else 0.0
    )
    return {
        "correlation_matrix": corr,
        "mean_pairwise_correlation": _mean_off_diagonal(corr),
        "per_episode_correlation": per_episode,
        "herding_index": herding,
    }
