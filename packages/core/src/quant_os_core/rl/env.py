"""A gym-style portfolio environment over historical returns (no gymnasium dependency).

API, as in Gymnasium: ``reset(seed=None) -> (obs, info)`` and
``step(action) -> (obs, reward, terminated, truncated, info)``.

* Observation: the last ``window`` rows of ``features`` (flattened) followed by the current
  portfolio weights (one per asset, then cash). Shape ``(window * n_features + n_assets + 1,)``.
* Action: a vector of ``n_assets + 1`` raw scores (assets then cash). The env maps it to
  target weights: softmax for a long-only portfolio (default, halal-compatible: no shorts, no
  leverage); for ``allow_short=True`` it maps scores through tanh and scales so that gross
  exposure is at most ``max_leverage`` (unrestricted research mode only).
* Reward: log growth of portfolio value net of proportional costs on turnover. Optional
  ``reward="differential_sharpe"`` uses Moody & Saffell's differential Sharpe ratio.
* ``info["cost"]``: the per-step constraint cost for constrained RL, the increase in drawdown
  this step (0 when equity is at a high). ``info["drawdown"]`` is the current drawdown.

Time is strictly forward: the action chosen after observing rows ``t-window+1 .. t`` earns the
asset returns of row ``t+1``. Research only: nothing here sends an order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
Reward = Literal["log_return", "differential_sharpe"]


@dataclass(frozen=True, slots=True)
class EnvConfig:
    window: int = 10
    cost_bps: float = 10.0
    episode_length: int | None = None  # None: run to the end of the data
    random_start: bool = True
    allow_short: bool = False
    max_leverage: float = 1.0
    reward: Reward = "log_return"
    sharpe_eta: float = 0.01

    def __post_init__(self) -> None:
        if self.window < 1:
            raise ValueError("window must be >= 1")
        if self.cost_bps < 0:
            raise ValueError("cost_bps must be >= 0")
        if self.episode_length is not None and self.episode_length < 1:
            raise ValueError("episode_length must be >= 1")
        if not 1.0 <= self.max_leverage <= 4.0:
            raise ValueError("max_leverage must be in [1, 4] (GUARDRAILS hard cap)")
        if self.max_leverage > 1.0 and not self.allow_short:
            raise ValueError("leverage above 1 needs allow_short (unrestricted mode)")
        if not 0.0 < self.sharpe_eta < 1.0:
            raise ValueError("sharpe_eta must be in (0, 1)")


class PortfolioEnv:
    """Allocate across ``n_assets`` plus cash, one step per row of ``returns``."""

    def __init__(
        self,
        returns: npt.ArrayLike,
        features: npt.ArrayLike | None = None,
        config: EnvConfig | None = None,
    ) -> None:
        self.config = config or EnvConfig()
        r = np.asarray(returns, dtype=np.float64)
        if r.ndim != 2 or r.shape[1] < 1:
            raise ValueError("returns must be a 2-D (T, n_assets) array")
        if not np.isfinite(r).all() or (r <= -1.0).any():
            raise ValueError("returns must be finite and > -1")
        f = r if features is None else np.asarray(features, dtype=np.float64)
        if f.ndim != 2 or f.shape[0] != r.shape[0]:
            raise ValueError("features must be 2-D with one row per return row")
        if not np.isfinite(f).all():
            raise ValueError("features must be finite")
        if r.shape[0] < self.config.window + 1:
            raise ValueError("need more rows than the window")
        self.returns, self.features = r, f
        self.n_assets = r.shape[1]
        self.action_dim = self.n_assets + 1
        self.obs_dim = self.config.window * f.shape[1] + self.action_dim
        self._rng = np.random.default_rng()
        self._t = self.config.window - 1
        self._end = r.shape[0] - 1
        self._weights = self._cash_only()
        self._value = 1.0
        self._peak = 1.0
        self._drawdown = 0.0
        self._stop = self._end
        self._a = 0.0
        self._b = 0.0
        self._steps = 0

    # ------------------------------------------------------------------ helpers

    def _cash_only(self) -> FloatArray:
        w = np.zeros(self.action_dim)
        w[-1] = 1.0
        return w

    def _obs(self) -> FloatArray:
        lo = self._t - self.config.window + 1
        window = self.features[lo : self._t + 1].reshape(-1)
        return np.concatenate([window, self._weights]).astype(np.float64)

    def action_to_weights(self, action: npt.ArrayLike) -> FloatArray:
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape != (self.action_dim,) or not np.isfinite(a).all():
            raise ValueError(f"action must be {self.action_dim} finite numbers")
        if not self.config.allow_short:
            z = np.exp(a - a.max())
            soft: FloatArray = z / z.sum()
            return soft
        w = np.tanh(a)
        risky = w[:-1]
        gross = np.abs(risky).sum()
        if gross > self.config.max_leverage:
            risky = risky * (self.config.max_leverage / gross)
        cash = 1.0 - risky.sum()  # negative cash = borrowing, capped by the gross limit
        return np.concatenate([risky, [cash]])

    @property
    def value(self) -> float:
        return self._value

    @property
    def weights(self) -> FloatArray:
        return self._weights.copy()

    # ------------------------------------------------------------------ gym API

    def reset(self, seed: int | None = None) -> tuple[FloatArray, dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        first = self.config.window - 1
        last_start = self._end - 1
        length = self.config.episode_length
        if self.config.random_start and length is not None and last_start - length + 1 > first:
            first = int(self._rng.integers(first, last_start - length + 2))
        self._t = first
        stop = self._end if length is None else min(self._end, first + length)
        self._stop = stop
        self._weights = self._cash_only()
        self._value = self._peak = 1.0
        self._drawdown = 0.0
        self._a = self._b = 0.0
        self._steps = 0
        return self._obs(), {"t": self._t}

    def step(self, action: npt.ArrayLike) -> tuple[FloatArray, float, bool, bool, dict[str, Any]]:
        if self._t >= self._stop:
            raise RuntimeError("episode is over; call reset()")
        target = self.action_to_weights(action)
        turnover = float(np.abs(target - self._weights).sum())
        cost = turnover * self.config.cost_bps / 10_000.0
        next_r = self.returns[self._t + 1]
        gross = 1.0 + float(target[:-1] @ next_r)  # cash earns 0
        growth = max(gross * (1.0 - cost), 1e-12)
        self._value *= growth
        # Weights drift with prices until the next rebalance.
        held = target.copy()
        held[:-1] *= 1.0 + next_r
        total = held.sum()
        self._weights = held / total if abs(total) > 1e-12 else self._cash_only()
        old_dd = self._drawdown
        self._peak = max(self._peak, self._value)
        drawdown = 1.0 - self._value / self._peak
        self._drawdown = drawdown
        log_ret = float(np.log(growth))
        reward = log_ret if self.config.reward == "log_return" else self._dsr(log_ret)
        self._t += 1
        self._steps += 1
        terminated = self._value <= 1e-6
        truncated = self._t >= self._stop and not terminated
        info = {
            "t": self._t,
            "value": self._value,
            "turnover": turnover,
            "transaction_cost": cost,
            "log_return": log_ret,
            "drawdown": drawdown,
            "cost": max(0.0, drawdown - old_dd),
        }
        return self._obs(), reward, terminated, truncated, info

    def _dsr(self, r: float) -> float:
        """Differential Sharpe ratio (Moody & Saffell 2001)."""
        eta = self.config.sharpe_eta
        da, db = r - self._a, r * r - self._b
        denom = (self._b - self._a**2) ** 1.5
        value = 0.0 if denom <= 1e-12 else (self._b * da - 0.5 * self._a * db) / denom
        self._a += eta * da
        self._b += eta * db
        return float(value)


def rollout(
    env: PortfolioEnv, policy: Any, *, seed: int | None = None, max_steps: int | None = None
) -> dict[str, Any]:
    """Run one episode with ``policy(obs) -> action``; returns rewards, values and costs."""
    obs, _ = env.reset(seed=seed)
    rewards: list[float] = []
    values: list[float] = []
    costs: list[float] = []
    while True:
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        rewards.append(reward)
        values.append(info["value"])
        costs.append(info["cost"])
        if terminated or truncated or (max_steps is not None and len(rewards) >= max_steps):
            break
    return {
        "rewards": np.asarray(rewards),
        "values": np.asarray(values),
        "costs": np.asarray(costs),
        "final_value": values[-1],
    }
