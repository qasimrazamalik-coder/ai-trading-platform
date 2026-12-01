"""Proximal Policy Optimisation agents for ``rl.env.PortfolioEnv`` (research only).

* ``PPOAgent``: PPO with the clipped surrogate objective (Schulman et al., 2017),
  generalised advantage estimation (Schulman et al., 2016), a value loss, an entropy bonus,
  advantage normalisation and gradient-norm clipping. The policy is a diagonal Gaussian over
  the env's unbounded raw scores (no tanh squashing: the env maps any real vector to weights)
  with a learned, state-independent log standard deviation.
* ``LagrangianPPOAgent``: constrained RL with PPO-Lagrangian (Ray, Achiam and Amodei, 2019).
  A second critic learns the expected discounted cost from ``info["cost"]`` (the per-step
  drawdown increase). The policy maximises ``(A_r - lambda * A_c) / (1 + lambda)`` and the
  multiplier follows projected dual ascent ``lambda <- max(0, lambda + lr * (J_c - d))``, so
  it rises while the average episode cost ``J_c`` exceeds the limit ``d`` and decays to 0
  otherwise.

Rollouts are synchronous and data-parallel ("distributed RL" in its simplest, reproducible
form): ``collect`` steps a list of ``n_envs`` independent environments in lock-step with one
batched forward pass of the shared policy per step, so a batch holds ``rollout_steps * n_envs``
transitions from decorrelated episodes. Finished environments are reset automatically.
A truncated episode (a time limit, not a real end) is bootstrapped by adding
``gamma * V(final_obs)`` to its last reward (and ``gamma * V_c(final_obs)`` to its last cost).

Reimplemented from the papers; no code is copied from any RL library. Research only: an
agent proposes target weights inside the simulator and nothing here sizes or sends an order.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from quant_os_core.rl.env import PortfolioEnv

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - optional dependency
    raise RuntimeError(
        "PyTorch is required for quant_os_core.rl.ppo; install quant-os[dl]"
    ) from exc

__all__ = [
    "GaussianActorCritic",
    "LagrangianPPOAgent",
    "PPOAgent",
    "PPOConfig",
    "RolloutBuffer",
    "compute_gae",
]

FloatArray = npt.NDArray[np.float64]
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


@dataclass(frozen=True, slots=True)
class PPOConfig:
    """PPO hyper-parameters. ``rollout_steps`` is per environment; the batch holds
    ``rollout_steps * n_envs`` transitions and each update runs ``epochs`` passes over it in
    shuffled minibatches of ``minibatch`` transitions (capped at the batch size)."""

    rollout_steps: int = 128
    epochs: int = 4
    minibatch: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    lr: float = 3e-4
    entropy_coef: float = 0.0
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: tuple[int, ...] = (64, 64)
    seed: int = 0
    n_envs: int = 1

    def __post_init__(self) -> None:
        if min(self.rollout_steps, self.epochs, self.minibatch, self.n_envs) < 1:
            raise ValueError("rollout_steps, epochs, minibatch and n_envs must be >= 1")
        if not 0.0 <= self.gamma <= 1.0 or not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("gamma and gae_lambda must lie in [0, 1]")
        if self.clip <= 0 or self.lr <= 0 or self.max_grad_norm <= 0:
            raise ValueError("clip, lr and max_grad_norm must be > 0")
        if self.entropy_coef < 0 or self.value_coef < 0:
            raise ValueError("entropy_coef and value_coef must be >= 0")
        if len(self.hidden) == 0 or min(self.hidden) < 1:
            raise ValueError("hidden must be a non-empty sequence of widths >= 1")


def _mlp(size_in: int, hidden: Sequence[int], size_out: int, out_gain: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    size = size_in
    for width in hidden:
        linear = nn.Linear(size, width)
        nn.init.orthogonal_(linear.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(linear.bias)
        layers += [linear, nn.Tanh()]
        size = width
    head = nn.Linear(size, size_out)
    nn.init.orthogonal_(head.weight, gain=out_gain)
    nn.init.zeros_(head.bias)
    layers.append(head)
    return nn.Sequential(*layers)


class GaussianActorCritic(nn.Module):
    """Separate tanh MLPs for the policy mean and the state value, plus a learned log-std.

    The action distribution is ``N(mu(obs), diag(exp(log_std))^2)`` over the env's raw
    scores; ``log_prob`` and ``entropy`` are summed over action dimensions. Inputs may be a
    single observation ``(obs_dim,)`` or a batch ``(batch, obs_dim)``.
    """

    def __init__(self, obs_dim: int, action_dim: int, hidden: Sequence[int] = (64, 64)) -> None:
        super().__init__()
        if obs_dim < 1 or action_dim < 1:
            raise ValueError("obs_dim and action_dim must be >= 1")
        if len(hidden) == 0 or min(hidden) < 1:
            raise ValueError("hidden must be a non-empty sequence of widths >= 1")
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.actor = _mlp(obs_dim, hidden, action_dim, out_gain=0.01)
        self.critic = _mlp(obs_dim, hidden, 1, out_gain=1.0)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def _check(self, obs: torch.Tensor) -> None:
        if obs.dim() not in (1, 2) or obs.shape[-1] != self.obs_dim:
            raise ValueError(f"obs must be shaped (obs_dim,) or (batch, {self.obs_dim})")

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        self._check(obs)
        out: torch.Tensor = self.critic(obs).squeeze(-1)
        return out

    def mean(self, obs: torch.Tensor) -> torch.Tensor:
        """Policy mean, i.e. the deterministic action."""

        self._check(obs)
        out: torch.Tensor = self.actor(obs)
        return out

    def log_prob(self, mean: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Diagonal Gaussian log-density of ``actions`` around ``mean``, summed over dims."""

        z = (actions - mean) * torch.exp(-self.log_std)
        per_dim = -0.5 * z.pow(2) - self.log_std - _HALF_LOG_2PI
        return per_dim.sum(-1)

    def entropy(self) -> torch.Tensor:
        """Entropy of the (state-independent) action distribution, summed over dims."""

        return (0.5 + _HALF_LOG_2PI + self.log_std).sum()

    def act(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (or take the mean if ``deterministic``): ``(action, log_prob, value)``."""

        mean = self.mean(obs)
        if deterministic:
            action = mean
        else:
            noise = torch.randn(mean.shape, generator=generator, dtype=mean.dtype)
            action = mean + self.log_std.exp() * noise
        return action, self.log_prob(mean, action), self.value(obs)

    def evaluate(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Score stored actions under the current policy: ``(log_prob, entropy, value)``."""

        mean = self.mean(obs)
        if actions.shape != mean.shape:
            raise ValueError("actions must match the policy's action shape")
        entropy = self.entropy().expand(mean.shape[:-1])
        return self.log_prob(mean, actions), entropy, self.value(obs)


def compute_gae(
    rewards: npt.ArrayLike,
    values: npt.ArrayLike,
    dones: npt.ArrayLike,
    last_value: npt.ArrayLike,
    gamma: float,
    lam: float,
) -> tuple[FloatArray, FloatArray]:
    """Generalised advantage estimation over a time-major rollout.

    ``rewards``, ``values`` and ``dones`` are shaped ``(T,)`` or ``(T, n_envs)``; ``dones[t]``
    is true when the episode ended after step ``t`` (so step ``t + 1`` belongs to a new
    episode and nothing is bootstrapped across the boundary). ``last_value`` is the value of
    the observation after the final step, shaped like one row. With
    ``delta_t = r_t + gamma * (1 - d_t) * V_{t+1} - V_t``, the advantage is
    ``A_t = delta_t + gamma * lam * (1 - d_t) * A_{t+1}`` and the return target is
    ``A_t + V_t``.
    """

    if not 0.0 <= gamma <= 1.0 or not 0.0 <= lam <= 1.0:
        raise ValueError("gamma and lam must lie in [0, 1]")
    r = np.asarray(rewards, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    d = np.asarray(dones, dtype=np.float64)
    last = np.asarray(last_value, dtype=np.float64)
    if r.ndim not in (1, 2) or r.shape != v.shape or r.shape != d.shape:
        raise ValueError("rewards, values and dones must share a (T,) or (T, n_envs) shape")
    if last.shape != r.shape[1:]:
        raise ValueError("last_value must be shaped like one row of rewards")
    advantages = np.zeros_like(r)
    running = np.zeros_like(last)
    next_value = last
    for t in range(r.shape[0] - 1, -1, -1):
        alive = 1.0 - d[t]
        delta = r[t] + gamma * alive * next_value - v[t]
        running = delta + gamma * lam * alive * running
        advantages[t] = running
        next_value = v[t]
    return advantages, advantages + v


@dataclass(slots=True)
class RolloutBuffer:
    """One synchronous rollout, time-major ``(T, n_envs, ...)``.

    ``rewards`` and ``costs`` include the truncation bootstrap; the ``episode_*`` lists hold
    the raw totals of episodes that finished during the rollout. The cost fields are zeros
    for an unconstrained agent.
    """

    obs: FloatArray
    actions: FloatArray
    log_probs: FloatArray
    values: FloatArray
    rewards: FloatArray
    dones: FloatArray
    advantages: FloatArray
    returns: FloatArray
    costs: FloatArray
    cost_values: FloatArray
    cost_advantages: FloatArray
    cost_returns: FloatArray
    raw_costs: FloatArray
    episode_returns: list[float] = field(default_factory=list)
    episode_costs: list[float] = field(default_factory=list)
    episode_final_values: list[float] = field(default_factory=list)

    @property
    def size(self) -> int:
        return int(self.rewards.size)


@dataclass(slots=True)
class _EnvState:
    env_ids: tuple[int, ...]
    obs: list[FloatArray]
    ep_return: FloatArray
    ep_cost: FloatArray


def _normalise(x: torch.Tensor) -> torch.Tensor:
    if x.numel() < 2:
        return x - x.mean()
    return (x - x.mean()) / (x.std() + 1e-8)


class PPOAgent:
    """Clipped-surrogate PPO with GAE over synchronous vectorised rollouts."""

    def __init__(self, obs_dim: int, action_dim: int, config: PPOConfig | None = None) -> None:
        self.config = config or PPOConfig()
        if obs_dim < 1 or action_dim < 1:
            raise ValueError("obs_dim and action_dim must be >= 1")
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.config.seed)
            self.model = GaussianActorCritic(obs_dim, action_dim, self.config.hidden)
            self.extra = nn.ModuleList(self._build_extra())
        params = [*self.model.parameters(), *self.extra.parameters()]
        self.optimizer = torch.optim.Adam(params, lr=self.config.lr, eps=1e-5)
        self._generator = torch.Generator().manual_seed(self.config.seed)
        self._rng = np.random.default_rng(self.config.seed)
        self._state: _EnvState | None = None

    # ------------------------------------------------------------ hooks for subclasses

    def _build_extra(self) -> list[nn.Module]:
        return []

    def _cost_value(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.zeros(obs.shape[:-1])

    def _policy_advantages(
        self, advantages: torch.Tensor, cost_advantages: torch.Tensor
    ) -> torch.Tensor:
        return _normalise(advantages)

    def _extra_loss(
        self, obs: torch.Tensor, cost_returns: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        return torch.zeros(()), {}

    # ------------------------------------------------------------ acting

    def _tensor(self, obs: npt.ArrayLike) -> torch.Tensor:
        return torch.as_tensor(np.asarray(obs, dtype=np.float32))

    def policy(self, obs: npt.ArrayLike) -> FloatArray:
        """Deterministic action (the Gaussian mean) for one observation; for evaluation."""

        with torch.no_grad():
            action, _, _ = self.model.act(self._tensor(obs), deterministic=True)
        return action.numpy().astype(np.float64)

    def _check_envs(self, envs: Sequence[PortfolioEnv]) -> None:
        if len(envs) != self.config.n_envs:
            raise ValueError(f"expected {self.config.n_envs} envs, got {len(envs)}")
        for env in envs:
            if env.obs_dim != self.obs_dim or env.action_dim != self.action_dim:
                raise ValueError("env obs_dim / action_dim do not match the agent")

    def _ensure_state(self, envs: Sequence[PortfolioEnv]) -> _EnvState:
        ids = tuple(id(env) for env in envs)
        if self._state is None or self._state.env_ids != ids:
            obs = [env.reset(seed=self.config.seed + i)[0] for i, env in enumerate(envs)]
            n = len(envs)
            self._state = _EnvState(ids, obs, np.zeros(n), np.zeros(n))
        return self._state

    def collect(self, envs: Sequence[PortfolioEnv]) -> RolloutBuffer:
        """Step every env ``rollout_steps`` times in lock-step and compute advantages."""

        self._check_envs(envs)
        state = self._ensure_state(envs)
        steps, n, gamma = self.config.rollout_steps, len(envs), self.config.gamma
        obs_buf = np.zeros((steps, n, self.obs_dim))
        act_buf = np.zeros((steps, n, self.action_dim))
        logp_buf, val_buf, rew_buf, done_buf = (np.zeros((steps, n)) for _ in range(4))
        cost_buf, cval_buf, raw_cost_buf = (np.zeros((steps, n)) for _ in range(3))
        ep_returns: list[float] = []
        ep_costs: list[float] = []
        ep_values: list[float] = []
        for t in range(steps):
            obs_t = self._tensor(np.stack(state.obs))
            with torch.no_grad():
                action, logp, value = self.model.act(obs_t, generator=self._generator)
                cost_value = self._cost_value(obs_t)
            obs_buf[t] = obs_t.numpy()
            act_buf[t] = action.numpy()
            logp_buf[t] = logp.numpy()
            val_buf[t] = value.numpy()
            cval_buf[t] = cost_value.numpy()
            for i, env in enumerate(envs):
                next_obs, reward, terminated, truncated, info = env.step(act_buf[t, i])
                cost = float(info["cost"])
                state.ep_return[i] += reward
                state.ep_cost[i] += cost
                raw_cost_buf[t, i] = cost
                if truncated and not terminated:
                    final = self._tensor(next_obs)
                    with torch.no_grad():
                        reward += gamma * float(self.model.value(final))
                        cost += gamma * float(self._cost_value(final))
                rew_buf[t, i] = reward
                cost_buf[t, i] = cost
                if terminated or truncated:
                    done_buf[t, i] = 1.0
                    ep_returns.append(float(state.ep_return[i]))
                    ep_costs.append(float(state.ep_cost[i]))
                    ep_values.append(float(info["value"]))
                    state.ep_return[i] = state.ep_cost[i] = 0.0
                    next_obs, _ = env.reset()
                state.obs[i] = next_obs
        last_obs = self._tensor(np.stack(state.obs))
        with torch.no_grad():
            last_value = self.model.value(last_obs).numpy()
            last_cost_value = self._cost_value(last_obs).numpy()
        adv, ret = compute_gae(
            rew_buf, val_buf, done_buf, last_value, gamma, self.config.gae_lambda
        )
        cadv, cret = compute_gae(
            cost_buf, cval_buf, done_buf, last_cost_value, gamma, self.config.gae_lambda
        )
        return RolloutBuffer(
            obs=obs_buf,
            actions=act_buf,
            log_probs=logp_buf,
            values=val_buf,
            rewards=rew_buf,
            dones=done_buf,
            advantages=adv,
            returns=ret,
            costs=cost_buf,
            cost_values=cval_buf,
            cost_advantages=cadv,
            cost_returns=cret,
            raw_costs=raw_cost_buf,
            episode_returns=ep_returns,
            episode_costs=ep_costs,
            episode_final_values=ep_values,
        )

    # ------------------------------------------------------------ learning

    def update(self, buffer: RolloutBuffer) -> dict[str, float]:
        """Run ``epochs`` of minibatch PPO on one rollout; return mean diagnostics."""

        cfg = self.config
        n = buffer.size
        if n < 1:
            raise ValueError("buffer is empty")

        def flat(x: FloatArray, *tail: int) -> torch.Tensor:
            return torch.as_tensor(x.reshape(n, *tail), dtype=torch.float32)

        obs = flat(buffer.obs, self.obs_dim)
        actions = flat(buffer.actions, self.action_dim)
        old_logp = flat(buffer.log_probs)
        returns = flat(buffer.returns)
        cost_returns = flat(buffer.cost_returns)
        advantages = self._policy_advantages(flat(buffer.advantages), flat(buffer.cost_advantages))
        size = min(cfg.minibatch, n)
        totals: dict[str, float] = {}
        batches = 0
        for _ in range(cfg.epochs):
            order = self._rng.permutation(n)
            for start in range(0, n, size):
                idx = torch.as_tensor(order[start : start + size])
                logp, entropy, value = self.model.evaluate(obs[idx], actions[idx])
                log_ratio = logp - old_logp[idx]
                ratio = log_ratio.exp()
                adv = advantages[idx]
                surrogate = torch.min(
                    ratio * adv, ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * adv
                )
                policy_loss = -surrogate.mean()
                value_loss = 0.5 * (value - returns[idx]).pow(2).mean()
                entropy_mean = entropy.mean()
                extra_loss, extra_stats = self._extra_loss(obs[idx], cost_returns[idx])
                loss = (
                    policy_loss
                    + cfg.value_coef * (value_loss + extra_loss)
                    - cfg.entropy_coef * entropy_mean
                )
                self.optimizer.zero_grad()
                loss.backward()  # type: ignore[no-untyped-call]
                params = [*self.model.parameters(), *self.extra.parameters()]
                nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                self.optimizer.step()
                with torch.no_grad():
                    step_stats = {
                        "loss": float(loss),
                        "policy_loss": float(policy_loss),
                        "value_loss": float(value_loss),
                        "entropy": float(entropy_mean),
                        # Schulman's low-variance estimator of KL(old || new).
                        "approx_kl": float(((ratio - 1.0) - log_ratio).mean()),
                        "clip_fraction": float(((ratio - 1.0).abs() > cfg.clip).float().mean()),
                        **extra_stats,
                    }
                for key, val in step_stats.items():
                    totals[key] = totals.get(key, 0.0) + val
                batches += 1
        stats = {key: val / batches for key, val in totals.items()}
        stats["log_std"] = float(self.model.log_std.detach().mean())
        return stats

    def train(self, envs: Sequence[PortfolioEnv], total_steps: int) -> list[dict[str, float]]:
        """Alternate ``collect`` and ``update`` until ``total_steps`` transitions are seen.

        Each history entry is the update's diagnostics plus ``steps`` (cumulative),
        ``episodes`` and ``mean_episode_return`` (NaN when no episode finished).
        """

        if total_steps < 1:
            raise ValueError("total_steps must be >= 1")
        per_iter = self.config.rollout_steps * self.config.n_envs
        history: list[dict[str, float]] = []
        for it in range(math.ceil(total_steps / per_iter)):
            buffer = self.collect(envs)
            stats = self.update(buffer)
            stats["steps"] = float((it + 1) * per_iter)
            stats["episodes"] = float(len(buffer.episode_returns))
            stats["mean_episode_return"] = (
                float(np.mean(buffer.episode_returns)) if buffer.episode_returns else math.nan
            )
            history.append(stats)
        return history

    def state_dict(self) -> dict[str, Any]:
        """Network weights (policy, critic and any extra critics) for checkpointing."""

        return {"model": self.model.state_dict(), "extra": self.extra.state_dict()}


class LagrangianPPOAgent(PPOAgent):
    """PPO-Lagrangian: maximise reward subject to average episode cost <= ``cost_limit``.

    A cost critic ``V_c`` (same architecture as the value critic) is fitted to discounted
    ``info["cost"]`` returns. Before each policy update the multiplier takes one projected
    dual-ascent step ``lambda <- max(0, lambda + lagrangian_lr * (J_c - cost_limit))`` where
    ``J_c`` is the mean raw cost of the episodes that finished in the rollout (or, if none
    did, the mean per-env cost accumulated over the rollout). The policy then follows
    ``(A_r - lambda * A_c) / (1 + lambda)`` with both advantages standardised, which keeps the
    objective's scale bounded as ``lambda`` grows.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        config: PPOConfig | None = None,
        cost_limit: float = 0.05,
        lagrangian_lr: float = 0.05,
        initial_multiplier: float = 0.0,
    ) -> None:
        if cost_limit < 0:
            raise ValueError("cost_limit must be >= 0")
        if lagrangian_lr <= 0:
            raise ValueError("lagrangian_lr must be > 0")
        if initial_multiplier < 0:
            raise ValueError("initial_multiplier must be >= 0")
        self.cost_limit = cost_limit
        self.lagrangian_lr = lagrangian_lr
        self._multiplier = initial_multiplier
        self.cost_log: list[float] = []
        super().__init__(obs_dim, action_dim, config)

    @property
    def lagrange_multiplier(self) -> float:
        return self._multiplier

    def _build_extra(self) -> list[nn.Module]:
        return [_mlp(self.obs_dim, self.config.hidden, 1, out_gain=1.0)]

    def _cost_critic(self, obs: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.extra[0](obs).squeeze(-1)
        return out

    def _cost_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self._cost_critic(obs)

    def _policy_advantages(
        self, advantages: torch.Tensor, cost_advantages: torch.Tensor
    ) -> torch.Tensor:
        lam = self._multiplier
        return (_normalise(advantages) - lam * _normalise(cost_advantages)) / (1.0 + lam)

    def _extra_loss(
        self, obs: torch.Tensor, cost_returns: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        loss = 0.5 * (self._cost_critic(obs) - cost_returns).pow(2).mean()
        return loss, {"cost_value_loss": float(loss.detach())}

    @staticmethod
    def average_episode_cost(buffer: RolloutBuffer) -> float:
        if buffer.episode_costs:
            return float(np.mean(buffer.episode_costs))
        return float(buffer.raw_costs.sum(axis=0).mean())

    def update(self, buffer: RolloutBuffer) -> dict[str, float]:
        avg_cost = self.average_episode_cost(buffer)
        self._multiplier = max(
            0.0, self._multiplier + self.lagrangian_lr * (avg_cost - self.cost_limit)
        )
        self.cost_log.append(avg_cost)
        stats = super().update(buffer)
        stats["average_episode_cost"] = avg_cost
        stats["lagrange_multiplier"] = self._multiplier
        return stats
