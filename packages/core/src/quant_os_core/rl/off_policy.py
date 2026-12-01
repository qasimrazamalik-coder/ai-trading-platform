"""Off-policy actor-critic agents for ``PortfolioEnv``: SAC and TD3, plus a replay buffer.

* ``ReplayBuffer``: a fixed-capacity ring buffer of ``(obs, action, reward, next_obs, done)``
  transitions. ``done`` must be true only for a *true* termination (``terminated`` in the
  Gymnasium API, e.g. the portfolio is wiped out). A time-limit cut (``truncated``) is not a
  terminal state: the value of ``next_obs`` still matters, so the transition is stored with
  ``done=False`` and the critic keeps bootstrapping through it (Pardo et al., 2018).
* ``SACAgent`` (Haarnoja et al., 2018, "Soft Actor-Critic Algorithms and Applications", the
  v2 algorithm without a separate value network): a Gaussian actor whose sample ``u`` is
  squashed to ``a = action_scale * tanh(u)``, twin Q critics with Polyak-averaged targets,
  the clipped double-Q soft target ``r + gamma * (1 - done) * (min Q'(s', a') - alpha *
  log pi(a' | s'))`` and automatic entropy tuning of ``alpha`` toward a target entropy
  (default ``-action_dim``).
* ``TD3Agent`` (Fujimoto, van Hoof and Meger, 2018): a deterministic ``action_scale * tanh``
  actor, twin critics with the clipped double-Q target, target policy smoothing (clipped
  Gaussian noise on the target action), delayed actor and target updates (every
  ``policy_delay`` critic steps) and Gaussian exploration noise.

Actions are the env's raw scores (mapped to weights inside the env by a softmax), so the
actors emit bounded scores in ``[-action_scale, action_scale]``; the default ``3.0`` lets a
long-only policy put about 99% on one of three slots. Both agents expose
``act(obs, deterministic)``, ``update(batch) -> dict``, ``train(env, ...) -> list[dict]`` and a
deterministic ``policy(obs)`` usable with ``rl.env.rollout``.

Reimplemented from the papers. Research only: the agents learn target weights inside a
simulator; nothing here sizes or sends an order.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover - optional dependency
    raise RuntimeError(
        "PyTorch is required for quant_os_core.rl.off_policy; install quant-os[dl]"
    ) from exc

__all__ = [
    "ReplayBuffer",
    "SACAgent",
    "SACConfig",
    "TD3Agent",
    "TD3Config",
    "polyak_update",
    "squashed_gaussian_log_prob",
]

FloatArray = npt.NDArray[np.float64]
LOG_STD_MIN = -10.0
LOG_STD_MAX = 2.0


class Env(Protocol):
    """The slice of the ``PortfolioEnv`` API the agents use."""

    obs_dim: int
    action_dim: int

    def reset(self, seed: int | None = None) -> tuple[FloatArray, dict[str, Any]]: ...

    def step(
        self, action: npt.ArrayLike
    ) -> tuple[FloatArray, float, bool, bool, dict[str, Any]]: ...


# ---------------------------------------------------------------- replay buffer


class ReplayBuffer:
    """Ring buffer of transitions; the oldest is overwritten once ``capacity`` is reached.

    ``done`` marks a true termination only. Store a time-limit truncation with
    ``done=False`` so the critic still bootstraps from ``next_obs``.
    """

    def __init__(self, obs_dim: int, action_dim: int, capacity: int, seed: int | None = None):
        if min(obs_dim, action_dim, capacity) < 1:
            raise ValueError("obs_dim, action_dim and capacity must be >= 1")
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self._pos = 0
        self._size = 0
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        obs: npt.ArrayLike,
        action: npt.ArrayLike,
        reward: float,
        next_obs: npt.ArrayLike,
        done: bool,
    ) -> None:
        o = np.asarray(obs, dtype=np.float32).reshape(-1)
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        o2 = np.asarray(next_obs, dtype=np.float32).reshape(-1)
        if o.shape != (self.obs_dim,) or o2.shape != (self.obs_dim,):
            raise ValueError(f"obs and next_obs must have {self.obs_dim} values")
        if a.shape != (self.action_dim,):
            raise ValueError(f"action must have {self.action_dim} values")
        i = self._pos
        self.obs[i], self.actions[i], self.next_obs[i] = o, a, o2
        self.rewards[i] = float(reward)
        self.dones[i] = 1.0 if done else 0.0
        self._pos = (i + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch: int) -> dict[str, torch.Tensor]:
        """Uniform sample with replacement: ``obs``, ``action``, ``reward``, ``next_obs``, ``done``.

        ``reward`` and ``done`` are ``(batch,)``; the others ``(batch, dim)``; all float32.
        """

        if batch < 1:
            raise ValueError("batch must be >= 1")
        if self._size == 0:
            raise ValueError("cannot sample from an empty buffer")
        idx = self._rng.integers(0, self._size, size=batch)
        return {
            "obs": torch.from_numpy(self.obs[idx]),
            "action": torch.from_numpy(self.actions[idx]),
            "reward": torch.from_numpy(self.rewards[idx]),
            "next_obs": torch.from_numpy(self.next_obs[idx]),
            "done": torch.from_numpy(self.dones[idx]),
        }


# ---------------------------------------------------------------- shared pieces


def _mlp(size_in: int, hidden: Sequence[int], size_out: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    size = size_in
    for width in hidden:
        layers += [nn.Linear(size, width), nn.ReLU()]
        size = width
    layers.append(nn.Linear(size, size_out))
    return nn.Sequential(*layers)


class _Critic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden: Sequence[int]) -> None:
        super().__init__()
        self.net = _mlp(obs_dim + action_dim, hidden, 1)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(torch.cat([obs, action], dim=-1))
        return out.squeeze(-1)


@torch.no_grad()
def polyak_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    """``target <- (1 - tau) * target + tau * source``, parameter by parameter."""

    for t, s in zip(target.parameters(), source.parameters(), strict=True):
        t.mul_(1.0 - tau).add_(s, alpha=tau)


def squashed_gaussian_log_prob(
    pre_tanh: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor, scale: float
) -> torch.Tensor:
    """Log density of ``a = scale * tanh(u)`` with ``u ~ N(mean, exp(log_std)^2)``, summed.

    Change of variables: ``log p(a) = log N(u) - sum_i log(scale * (1 - tanh(u_i)^2))``,
    with ``log(1 - tanh(u)^2) = 2 * (log 2 - u - softplus(-2u))`` for numerical stability.
    """

    z = (pre_tanh - mean) * torch.exp(-log_std)
    normal = -0.5 * z.pow(2) - log_std - 0.5 * math.log(2.0 * math.pi)
    log_det = math.log(scale) + 2.0 * (math.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh))
    return (normal - log_det).sum(-1)


@dataclass(frozen=True, slots=True)
class _BaseConfig:
    hidden: tuple[int, ...] = (64, 64)
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    buffer_size: int = 100_000
    action_scale: float = 3.0
    reward_scale: float = 1.0
    seed: int = 0

    def _check(self) -> None:
        if len(self.hidden) == 0 or min(self.hidden) < 1:
            raise ValueError("hidden must be a non-empty tuple of widths >= 1")
        if not 0.0 <= self.gamma < 1.0:
            raise ValueError("gamma must be in [0, 1)")
        if not 0.0 < self.tau <= 1.0:
            raise ValueError("tau must be in (0, 1]")
        if self.actor_lr <= 0 or self.critic_lr <= 0:
            raise ValueError("learning rates must be > 0")
        if self.buffer_size < 1:
            raise ValueError("buffer_size must be >= 1")
        if self.action_scale <= 0:
            raise ValueError("action_scale must be > 0")
        if self.reward_scale <= 0:
            raise ValueError("reward_scale must be > 0")


@dataclass(frozen=True, slots=True)
class SACConfig(_BaseConfig):
    alpha_lr: float = 3e-4
    init_alpha: float = 0.2
    target_entropy: float | None = None  # None: -action_dim

    def __post_init__(self) -> None:
        self._check()
        if self.alpha_lr <= 0:
            raise ValueError("alpha_lr must be > 0")
        if self.init_alpha <= 0:
            raise ValueError("init_alpha must be > 0")


@dataclass(frozen=True, slots=True)
class TD3Config(_BaseConfig):
    policy_delay: int = 2
    policy_noise: float = 0.2  # target smoothing std, as a fraction of action_scale
    noise_clip: float = 0.5  # smoothing clip, as a fraction of action_scale
    exploration_noise: float = 0.1  # behaviour noise std, as a fraction of action_scale

    def __post_init__(self) -> None:
        self._check()
        if self.policy_delay < 1:
            raise ValueError("policy_delay must be >= 1")
        if min(self.policy_noise, self.noise_clip, self.exploration_noise) < 0:
            raise ValueError("policy_noise, noise_clip and exploration_noise must be >= 0")


class _OffPolicyAgent:
    """Shared plumbing: seeding, the replay buffer, ``act``/``policy`` and the training loop."""

    def __init__(self, obs_dim: int, action_dim: int, config: _BaseConfig) -> None:
        if obs_dim < 1 or action_dim < 1:
            raise ValueError("obs_dim and action_dim must be >= 1")
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.scale = config.action_scale
        self._base = config
        self._np_rng = np.random.default_rng(config.seed)
        self._gen = torch.Generator().manual_seed(config.seed)
        self.buffer = ReplayBuffer(obs_dim, action_dim, config.buffer_size, seed=config.seed)
        self.episode_returns: list[float] = []

    def _obs_tensor(self, obs: npt.ArrayLike) -> torch.Tensor:
        o = np.asarray(obs, dtype=np.float32).reshape(-1)
        if o.shape != (self.obs_dim,) or not np.isfinite(o).all():
            raise ValueError(f"obs must be {self.obs_dim} finite numbers")
        return torch.from_numpy(o).unsqueeze(0)

    def _randn(self, *shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=self._gen)

    def act(self, obs: npt.ArrayLike, deterministic: bool = False) -> FloatArray:
        raise NotImplementedError  # pragma: no cover - overridden

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        raise NotImplementedError  # pragma: no cover - overridden

    def policy(self, obs: npt.ArrayLike) -> FloatArray:
        """Deterministic action (raw env scores) for evaluation and ``rollout``."""

        return self.act(obs, deterministic=True)

    def train(
        self,
        env: Env,
        total_steps: int,
        start_steps: int = 1_000,
        update_every: int = 1,
        batch_size: int = 256,
    ) -> list[dict[str, float]]:
        """Collect ``total_steps`` env steps and learn; returns one log dict per update.

        The first ``start_steps`` actions are uniform in ``[-action_scale, action_scale]``.
        Every ``update_every`` steps (once the buffer holds ``batch_size`` transitions) the
        agent runs ``update_every`` gradient updates. Truncated episodes are stored with
        ``done=False``. Finished episode returns are appended to ``episode_returns``.
        """

        if total_steps < 1 or update_every < 1 or batch_size < 1 or start_steps < 0:
            raise ValueError(
                "total_steps, update_every and batch_size must be >= 1; start_steps >= 0"
            )
        if env.obs_dim != self.obs_dim or env.action_dim != self.action_dim:
            raise ValueError("env obs_dim/action_dim do not match the agent")
        logs: list[dict[str, float]] = []
        obs, _ = env.reset(seed=self._base.seed)
        episode_return = 0.0
        for step in range(total_steps):
            if step < start_steps:
                action = self._np_rng.uniform(-self.scale, self.scale, self.action_dim)
            else:
                action = self.act(obs, deterministic=False)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            self.buffer.add(obs, action, reward, next_obs, terminated)  # truncation != done
            episode_return += reward
            obs = next_obs
            if terminated or truncated:
                self.episode_returns.append(episode_return)
                episode_return = 0.0
                obs, _ = env.reset()
            if (step + 1) % update_every == 0 and len(self.buffer) >= batch_size:
                for _ in range(update_every):
                    logs.append(self.update(self.buffer.sample(batch_size)))
        return logs


def _optimize(optimizer: torch.optim.Optimizer, loss: torch.Tensor) -> None:
    optimizer.zero_grad()
    torch.autograd.backward(loss)
    optimizer.step()


def _frozen_copy(module: nn.Module) -> nn.Module:
    target = copy.deepcopy(module)
    for p in target.parameters():
        p.requires_grad_(False)
    return target


# ---------------------------------------------------------------- SAC


class _GaussianActor(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden: Sequence[int]) -> None:
        super().__init__()
        self.body = _mlp(obs_dim, hidden[:-1], hidden[-1])
        self.mean = nn.Linear(hidden[-1], action_dim)
        self.log_std = nn.Linear(hidden[-1], action_dim)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.relu(self.body(obs))
        log_std = self.log_std(h).clamp(LOG_STD_MIN, LOG_STD_MAX)
        mean: torch.Tensor = self.mean(h)
        return mean, log_std


class SACAgent(_OffPolicyAgent):
    """Soft Actor-Critic with a tanh-squashed Gaussian actor and automatic entropy tuning."""

    def __init__(self, obs_dim: int, action_dim: int, config: SACConfig | None = None) -> None:
        cfg = config or SACConfig()
        super().__init__(obs_dim, action_dim, cfg)
        self.config = cfg
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            self.actor = _GaussianActor(obs_dim, action_dim, cfg.hidden)
            self.q1 = _Critic(obs_dim, action_dim, cfg.hidden)
            self.q2 = _Critic(obs_dim, action_dim, cfg.hidden)
        self.q1_target = _frozen_copy(self.q1)
        self.q2_target = _frozen_copy(self.q2)
        self.log_alpha = torch.tensor(math.log(cfg.init_alpha), requires_grad=True)
        self.target_entropy = (
            -float(action_dim) if cfg.target_entropy is None else cfg.target_entropy
        )
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(
            [*self.q1.parameters(), *self.q2.parameters()], lr=cfg.critic_lr
        )
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.alpha_lr)

    @property
    def alpha(self) -> float:
        return float(self.log_alpha.detach().exp())

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reparameterised action ``scale * tanh(u)`` and its log-probability ``(batch,)``."""

        mean, log_std = self.actor(obs)
        u = mean + torch.exp(log_std) * self._randn(*mean.shape)
        return self.scale * torch.tanh(u), squashed_gaussian_log_prob(u, mean, log_std, self.scale)

    def act(self, obs: npt.ArrayLike, deterministic: bool = False) -> FloatArray:
        o = self._obs_tensor(obs)
        with torch.no_grad():
            if deterministic:
                mean, _ = self.actor(o)
                a = self.scale * torch.tanh(mean)
            else:
                a, _ = self.sample(o)
        return a.squeeze(0).numpy().astype(np.float64)

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        cfg = self.config
        obs, action, next_obs = batch["obs"], batch["action"], batch["next_obs"]
        reward = batch["reward"] * cfg.reward_scale
        alpha = self.log_alpha.detach().exp()
        with torch.no_grad():
            next_a, next_logp = self.sample(next_obs)
            q_next = torch.min(self.q1_target(next_obs, next_a), self.q2_target(next_obs, next_a))
            target = reward + cfg.gamma * (1.0 - batch["done"]) * (q_next - alpha * next_logp)
        critic_loss = F.mse_loss(self.q1(obs, action), target) + F.mse_loss(
            self.q2(obs, action), target
        )
        _optimize(self.critic_opt, critic_loss)

        new_a, logp = self.sample(obs)
        q_new = torch.min(self.q1(obs, new_a), self.q2(obs, new_a))
        actor_loss = (alpha * logp - q_new).mean()
        _optimize(self.actor_opt, actor_loss)

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        _optimize(self.alpha_opt, alpha_loss)

        polyak_update(self.q1_target, self.q1, cfg.tau)
        polyak_update(self.q2_target, self.q2, cfg.tau)
        return {
            "critic_loss": float(critic_loss.detach()),
            "actor_loss": float(actor_loss.detach()),
            "alpha_loss": float(alpha_loss.detach()),
            "alpha": self.alpha,
            "entropy": float(-logp.detach().mean()),
        }


# ---------------------------------------------------------------- TD3


class _DeterministicActor(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden: Sequence[int], scale: float):
        super().__init__()
        self.net = _mlp(obs_dim, hidden, action_dim)
        self.scale = scale

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.scale * torch.tanh(self.net(obs))


class TD3Agent(_OffPolicyAgent):
    """Twin Delayed DDPG: clipped double-Q, target policy smoothing, delayed actor updates."""

    def __init__(self, obs_dim: int, action_dim: int, config: TD3Config | None = None) -> None:
        cfg = config or TD3Config()
        super().__init__(obs_dim, action_dim, cfg)
        self.config = cfg
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            self.actor = _DeterministicActor(obs_dim, action_dim, cfg.hidden, cfg.action_scale)
            self.q1 = _Critic(obs_dim, action_dim, cfg.hidden)
            self.q2 = _Critic(obs_dim, action_dim, cfg.hidden)
        self.actor_target = _frozen_copy(self.actor)
        self.q1_target = _frozen_copy(self.q1)
        self.q2_target = _frozen_copy(self.q2)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(
            [*self.q1.parameters(), *self.q2.parameters()], lr=cfg.critic_lr
        )
        self.critic_updates = 0

    def act(self, obs: npt.ArrayLike, deterministic: bool = False) -> FloatArray:
        with torch.no_grad():
            a = self.actor(self._obs_tensor(obs)).squeeze(0)
            if not deterministic and self.config.exploration_noise > 0:
                noise = self._randn(self.action_dim) * self.config.exploration_noise * self.scale
                a = (a + noise).clamp(-self.scale, self.scale)
        out: FloatArray = a.numpy().astype(np.float64)
        return out

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        cfg = self.config
        obs, action, next_obs = batch["obs"], batch["action"], batch["next_obs"]
        reward = batch["reward"] * cfg.reward_scale
        with torch.no_grad():
            clip = cfg.noise_clip * self.scale
            noise = (self._randn(*action.shape) * cfg.policy_noise * self.scale).clamp(-clip, clip)
            next_a = (self.actor_target(next_obs) + noise).clamp(-self.scale, self.scale)
            q_next = torch.min(self.q1_target(next_obs, next_a), self.q2_target(next_obs, next_a))
            target = reward + cfg.gamma * (1.0 - batch["done"]) * q_next
        critic_loss = F.mse_loss(self.q1(obs, action), target) + F.mse_loss(
            self.q2(obs, action), target
        )
        _optimize(self.critic_opt, critic_loss)
        self.critic_updates += 1

        log = {"critic_loss": float(critic_loss.detach()), "actor_updated": 0.0}
        if self.critic_updates % cfg.policy_delay == 0:
            actor_loss = -self.q1(obs, self.actor(obs)).mean()
            _optimize(self.actor_opt, actor_loss)
            polyak_update(self.actor_target, self.actor, cfg.tau)
            polyak_update(self.q1_target, self.q1, cfg.tau)
            polyak_update(self.q2_target, self.q2, cfg.tau)
            log.update(actor_loss=float(actor_loss.detach()), actor_updated=1.0)
        return log
