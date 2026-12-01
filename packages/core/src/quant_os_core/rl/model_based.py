"""Model-based RL for portfolio research: a probabilistic dynamics ensemble and a CEM planner.

* ``DynamicsEnsemble`` (PETS, Chua et al., 2018): ``n_models`` small MLPs, each trained on its
  own bootstrap of the data, map the last ``window`` feature rows to a Gaussian over the next
  step's asset returns (mean and log-variance, the log-variance softly bounded by learned
  limits as in the paper). The spread of the member means is the epistemic (model)
  uncertainty, the average member variance the aleatoric (data) noise.
* ``CEMPlanner``: model-predictive control with the cross-entropy method. It samples raw-score
  action sequences over ``horizon`` steps, maps each step to long-only weights with a softmax
  (as ``PortfolioEnv`` does by default), scores each sequence by trajectory sampling through
  the ensemble (TS-1: every particle follows one bootstrap member for the whole horizon) and
  refits a diagonal Gaussian to the elites. Only the first action is returned (receding
  horizon); the rest of the plan warm-starts the next call.

Score of a sequence: mean over particles of the summed portfolio return, minus
``risk_aversion`` times its variance over particles, minus proportional turnover cost. The
planner ignores intra-horizon weight drift, and unless ``roll_features=True`` (features are the
returns themselves) it holds the feature window fixed over the horizon.

Data are used strictly forward in time: the window ending at row ``t`` is paired with the
returns of row ``t + 1``, exactly as in ``rl.env``. Reimplemented from the paper. Research
only: nothing here sizes or sends orders.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Protocol

import numpy as np
import numpy.typing as npt

from quant_os_core.rl.env import PortfolioEnv

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover - optional dependency
    raise RuntimeError(
        "PyTorch is required for quant_os_core.rl.model_based; install quant-os[dl]"
    ) from exc

FloatArray = npt.NDArray[np.float64]

__all__ = ["CEMPlanner", "DynamicsEnsemble", "ReturnModel"]


class ReturnModel(Protocol):
    """What ``CEMPlanner`` needs from a model (``DynamicsEnsemble`` or a test stub)."""

    n_models: int
    n_assets: int
    window: int
    feature_dim: int

    def sample_members(self, windows: FloatArray) -> tuple[FloatArray, FloatArray]:
        """``(batch, window, feature_dim)`` -> per-member ``(means, variances)``, each
        shaped ``(n_models, batch, n_assets)`` in return units."""
        ...


# ---------------------------------------------------------------- ensemble network


class _EnsembleLinear(nn.Module):
    """``n_models`` independent linear layers applied as one batched matmul."""

    def __init__(self, n_models: int, size_in: int, size_out: int) -> None:
        super().__init__()
        bound = 1.0 / math.sqrt(size_in)
        self.weight = nn.Parameter(torch.empty(n_models, size_in, size_out).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(n_models, 1, size_out).uniform_(-bound, bound))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (n_models, batch, size_in)
        return torch.baddbmm(self.bias, x, self.weight)


class _EnsembleNet(nn.Module):
    def __init__(self, n_models: int, size_in: int, hidden: int, n_out: int) -> None:
        super().__init__()
        self.n_out = n_out
        self.l1 = _EnsembleLinear(n_models, size_in, hidden)
        self.l2 = _EnsembleLinear(n_models, hidden, hidden)
        self.head = _EnsembleLinear(n_models, hidden, 2 * n_out)
        self.max_logvar = nn.Parameter(torch.full((n_models, 1, n_out), 0.5))
        self.min_logvar = nn.Parameter(torch.full((n_models, 1, n_out), -10.0))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.l2(F.silu(self.l1(x))))
        out = self.head(h)
        mean, logvar = out[..., : self.n_out], out[..., self.n_out :]
        # Soft bounds keep the variance away from collapse and blow-up (PETS appendix).
        logvar = self.max_logvar - F.softplus(self.max_logvar - logvar)
        logvar = self.min_logvar + F.softplus(logvar - self.min_logvar)
        return mean, logvar


def _as_matrix(name: str, values: npt.ArrayLike) -> FloatArray:
    m = np.asarray(values, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] == 0 or m.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D array")
    if not np.isfinite(m).all():
        raise ValueError(f"{name} must be finite")
    return m


class DynamicsEnsemble:
    """Bootstrap ensemble of Gaussian MLPs predicting next-step returns from a feature window."""

    def __init__(
        self,
        feature_dim: int,
        n_assets: int,
        window: int,
        n_models: int = 5,
        hidden: int = 64,
    ) -> None:
        if min(feature_dim, n_assets, window, n_models, hidden) < 1:
            raise ValueError("feature_dim, n_assets, window, n_models and hidden must be >= 1")
        self.feature_dim = feature_dim
        self.n_assets = n_assets
        self.window = window
        self.n_models = n_models
        self.hidden = hidden
        self.net = _EnsembleNet(n_models, window * feature_dim, hidden, n_assets)
        self._x_mean = np.zeros(window * feature_dim)
        self._x_std = np.ones(window * feature_dim)
        self._y_mean = np.zeros(n_assets)
        self._y_std = np.ones(n_assets)
        self.fitted = False

    def _windows(self, features: FloatArray) -> FloatArray:
        """Row ``i``: features ``i .. i + window - 1`` flattened (target: returns[i + window])."""
        n = features.shape[0] - self.window
        idx = np.arange(self.window)[None, :] + np.arange(n)[:, None]
        windows: FloatArray = features[idx].reshape(n, -1)
        return windows

    def fit(
        self,
        features: npt.ArrayLike,
        returns: npt.ArrayLike,
        epochs: int = 50,
        lr: float = 1e-3,
        seed: int = 0,
        batch_size: int = 64,
    ) -> list[float]:
        """Train every member on its own bootstrap; returns the mean NLL per epoch.

        ``features`` is ``(T, feature_dim)`` and ``returns`` ``(T, n_assets)`` with matching
        rows. The window ending at row ``t`` is paired with ``returns[t + 1]`` only, so no
        sample sees the period it predicts. Every call re-initialises the members from
        ``seed`` and trains from scratch, so results are reproducible.
        """
        f = _as_matrix("features", features)
        r = _as_matrix("returns", returns)
        if f.shape[1] != self.feature_dim or r.shape[1] != self.n_assets:
            raise ValueError("features/returns columns do not match feature_dim/n_assets")
        if f.shape[0] != r.shape[0]:
            raise ValueError("features and returns need the same number of rows")
        if f.shape[0] < self.window + 2:
            raise ValueError("need at least window + 2 rows to form two samples")
        if epochs < 1 or batch_size < 1 or not lr > 0:
            raise ValueError("epochs and batch_size must be >= 1 and lr > 0")

        x = self._windows(f)
        y = r[self.window :]
        self._x_mean, self._x_std = x.mean(0), x.std(0)
        self._x_std = np.where(self._x_std < 1e-12, 1.0, self._x_std)
        self._y_mean, self._y_std = y.mean(0), y.std(0)
        self._y_std = np.where(self._y_std < 1e-12, 1.0, self._y_std)
        xt = torch.as_tensor((x - self._x_mean) / self._x_std, dtype=torch.float32)
        yt = torch.as_tensor((y - self._y_mean) / self._y_std, dtype=torch.float32)

        torch.manual_seed(seed)
        self.net = _EnsembleNet(
            self.n_models, self.window * self.feature_dim, self.hidden, self.n_assets
        )
        rng = np.random.default_rng(seed)
        n, m = xt.shape[0], self.n_models
        boot = rng.integers(0, n, size=(m, n))  # one bootstrap sample per member
        optimiser = torch.optim.Adam(self.net.parameters(), lr=lr)
        history: list[float] = []
        self.net.train()
        for _ in range(epochs):
            order = np.take_along_axis(boot, rng.permuted(np.tile(np.arange(n), (m, 1)), axis=1), 1)
            total, batches = 0.0, 0
            for start in range(0, n, batch_size):
                idx = torch.as_tensor(order[:, start : start + batch_size])
                xb, yb = xt[idx], yt[idx]  # (m, b, ·)
                mean, logvar = self.net(xb)
                nll = 0.5 * (logvar + (yb - mean) ** 2 * torch.exp(-logvar)).mean()
                bound = 0.01 * (self.net.max_logvar.sum() - self.net.min_logvar.sum())
                loss = nll + bound
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                total += float(nll.detach())
                batches += 1
            history.append(total / batches)
        self.net.eval()
        self.fitted = True
        return history

    def sample_members(self, windows: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Per-member means and variances in return units, ``(n_models, batch, n_assets)``."""
        if not self.fitted:
            raise RuntimeError("call fit() before predicting")
        w = np.asarray(windows, dtype=np.float64)
        if w.ndim != 3 or w.shape[1:] != (self.window, self.feature_dim):
            raise ValueError(f"windows must be shaped (batch, {self.window}, {self.feature_dim})")
        if not np.isfinite(w).all():
            raise ValueError("windows must be finite")
        flat = (w.reshape(w.shape[0], -1) - self._x_mean) / self._x_std
        xt = torch.as_tensor(flat, dtype=torch.float32).unsqueeze(0).expand(self.n_models, -1, -1)
        with torch.no_grad():
            mean, logvar = self.net(xt)
        means = mean.double().numpy() * self._y_std + self._y_mean
        variances = np.exp(logvar.double().numpy()) * self._y_std**2
        return means, variances

    def predict(self, feature_window: npt.ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]:
        """``(mean, epistemic_var, aleatoric_var)`` of the next-step returns.

        ``feature_window`` is ``(window, feature_dim)`` (outputs ``(n_assets,)``) or a batch
        ``(batch, window, feature_dim)`` (outputs ``(batch, n_assets)``).
        """
        w = np.asarray(feature_window, dtype=np.float64)
        single = w.ndim == 2
        means, variances = self.sample_members(w[None] if single else w)
        mean = means.mean(0)
        epistemic = means.var(0)
        aleatoric = variances.mean(0)
        if single:
            return mean[0], epistemic[0], aleatoric[0]
        return mean, epistemic, aleatoric


# ---------------------------------------------------------------- CEM planner


def _softmax(a: FloatArray) -> FloatArray:
    z = np.exp(a - a.max(axis=-1, keepdims=True))
    out: FloatArray = z / z.sum(axis=-1, keepdims=True)
    return out


class CEMPlanner:
    """Cross-entropy-method MPC over raw-score action sequences (long-only softmax weights)."""

    def __init__(
        self,
        ensemble: ReturnModel,
        n_assets: int,
        horizon: int = 3,
        population: int = 200,
        elites: int = 20,
        iterations: int = 4,
        cost_bps: float = 10.0,
        risk_aversion: float = 1.0,
        seed: int | None = None,
        n_particles: int = 8,
        init_std: float = 1.0,
        min_std: float = 0.05,
        roll_features: bool = False,
    ) -> None:
        if n_assets < 1 or n_assets != ensemble.n_assets:
            raise ValueError("n_assets must be >= 1 and match the ensemble")
        if horizon < 1 or iterations < 1 or n_particles < 1:
            raise ValueError("horizon, iterations and n_particles must be >= 1")
        if population < 2 or not 1 <= elites <= population:
            raise ValueError("population must be >= 2 and elites in [1, population]")
        if cost_bps < 0 or risk_aversion < 0:
            raise ValueError("cost_bps and risk_aversion must be >= 0")
        if not init_std > 0 or min_std < 0:
            raise ValueError("init_std must be > 0 and min_std >= 0")
        if roll_features and ensemble.feature_dim != n_assets:
            raise ValueError("roll_features needs features that are the asset returns")
        self.model = ensemble
        self.n_assets = n_assets
        self.action_dim = n_assets + 1
        self.horizon = horizon
        self.population = population
        self.elites = elites
        self.iterations = iterations
        self.cost = cost_bps / 10_000.0
        self.risk_aversion = risk_aversion
        self.n_particles = n_particles
        self.init_std = init_std
        self.min_std = min_std
        self.roll_features = roll_features
        self._rng = np.random.default_rng(seed)
        self._warm: FloatArray | None = None
        self.last_mean: FloatArray | None = None
        self.last_elites: FloatArray | None = None
        self.last_scores: FloatArray | None = None

    def reset(self) -> None:
        """Forget the warm start (call between episodes)."""
        self._warm = None

    def _score(
        self, actions: FloatArray, feature_window: FloatArray, current: FloatArray
    ) -> FloatArray:
        k, p, h_len = actions.shape[0], self.n_particles, self.horizon
        weights = _softmax(actions)  # (k, h, d)
        previous = np.concatenate(
            [np.broadcast_to(current, (k, 1, self.action_dim)), weights[:, :-1]], 1
        )
        turnover_cost = self.cost * np.abs(weights - previous).sum(axis=(1, 2))
        windows = np.broadcast_to(feature_window, (k * p, *feature_window.shape)).copy()
        member = self._rng.integers(0, self.model.n_models, size=k * p)  # TS-1
        rows = np.arange(k * p)
        portfolio = np.zeros((k * p, h_len))
        for h in range(h_len):
            means, variances = self.model.sample_members(windows)
            mu, var = means[member, rows], variances[member, rows]
            r = mu + np.sqrt(var) * self._rng.standard_normal(mu.shape)
            risky = np.repeat(weights[:, h, :-1], p, axis=0)
            portfolio[:, h] = (risky * r).sum(axis=1)
            if self.roll_features:
                windows = np.concatenate([windows[:, 1:], r[:, None, :]], axis=1)
        total = portfolio.sum(axis=1).reshape(k, p)
        score: FloatArray = total.mean(1) - self.risk_aversion * total.var(1) - turnover_cost
        return score

    def plan(self, feature_window: npt.ArrayLike, current_weights: npt.ArrayLike) -> FloatArray:
        """Raw-score action (``n_assets + 1``, cash last) for the next step only."""
        fw = np.asarray(feature_window, dtype=np.float64)
        if fw.shape != (self.model.window, self.model.feature_dim) or not np.isfinite(fw).all():
            raise ValueError(
                f"feature_window must be finite, shaped ({self.model.window}, "
                f"{self.model.feature_dim})"
            )
        cw = np.asarray(current_weights, dtype=np.float64).reshape(-1)
        if cw.shape != (self.action_dim,) or not np.isfinite(cw).all():
            raise ValueError(f"current_weights must be {self.action_dim} finite numbers")
        shape = (self.horizon, self.action_dim)
        mean = np.zeros(shape) if self._warm is None else self._warm
        std = np.full(shape, self.init_std)
        elite_actions = np.empty((self.elites, *shape))
        scores = np.empty(self.population)
        for _ in range(self.iterations):
            samples = mean + std * self._rng.standard_normal((self.population, *shape))
            scores = self._score(samples, fw, cw)
            elite_actions = samples[np.argsort(scores)[-self.elites :]]
            mean = elite_actions.mean(0)
            std = np.maximum(elite_actions.std(0), self.min_std)
        self.last_mean, self.last_elites, self.last_scores = mean, elite_actions, scores
        self._warm = np.concatenate([mean[1:], np.zeros((1, self.action_dim))])
        action: FloatArray = mean[0].copy()
        return action

    def policy_for(self, env: PortfolioEnv) -> Callable[[FloatArray], FloatArray]:
        """A ``policy(obs) -> action`` for ``rl.env.rollout``.

        Depends on the ``PortfolioEnv`` observation layout: the first ``window * n_features``
        entries are the feature window flattened row by row (oldest row first), followed by
        the ``n_assets + 1`` current weights (cash last). If that layout changes, this must too.
        """
        if (
            env.config.window != self.model.window
            or env.features.shape[1] != self.model.feature_dim
            or env.n_assets != self.n_assets
        ):
            raise ValueError("env window/features/assets do not match the planner's model")
        if env.config.allow_short:
            raise ValueError("the planner maps actions with a softmax; use a long-only env")
        cut = self.model.window * self.model.feature_dim
        obs_dim = env.obs_dim
        self.reset()

        def policy(obs: FloatArray) -> FloatArray:
            o = np.asarray(obs, dtype=np.float64).reshape(-1)
            if o.shape != (obs_dim,):
                raise ValueError(f"observation must have {obs_dim} entries")
            window = o[:cut].reshape(self.model.window, self.model.feature_dim)
            return self.plan(window, o[cut:])

        return policy
