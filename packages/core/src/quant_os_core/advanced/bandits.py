"""Multi-armed bandits for choosing among strategies or models online.

These tools only rank arms or return allocation weights (for example research budget or
paper-capital sleeve weights in a champion-challenger setup). They never size, approve or
send orders: every downstream order still passes the Shariah gate and the risk engine.
"""

from __future__ import annotations

import math
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike

from quant_os_core.quant._validation import FloatArray, require_positive

__all__ = [
    "UCB1",
    "DiscountedThompsonGaussian",
    "LinUCB",
    "ThompsonBeta",
    "ThompsonGaussian",
    "allocation_weights",
]


def _require_arms(n_arms: int) -> int:
    if isinstance(n_arms, bool) or not isinstance(n_arms, int) or n_arms < 1:
        raise ValueError("n_arms must be an integer >= 1")
    return n_arms


def _require_reward(reward: float) -> float:
    parsed = float(reward)
    if not math.isfinite(parsed):
        raise ValueError("reward must be finite")
    return parsed


class _Bandit:
    """Shared arm bookkeeping."""

    def __init__(self, n_arms: int) -> None:
        self.n_arms = _require_arms(n_arms)
        self._counts = np.zeros(self.n_arms, dtype=np.float64)

    def _check_arm(self, arm: int) -> int:
        if isinstance(arm, bool) or not isinstance(arm, (int, np.integer)):
            raise ValueError("arm must be an integer")
        index = int(arm)
        if not 0 <= index < self.n_arms:
            raise ValueError(f"arm must be in [0, {self.n_arms - 1}]")
        return index

    @property
    def counts(self) -> FloatArray:
        """Number of pulls per arm (discounted for non-stationary bandits)."""
        return self._counts.copy()


class UCB1(_Bandit):
    """UCB1 (Auer et al. 2002): mean reward plus sqrt(c * ln t / n) exploration bonus."""

    def __init__(self, n_arms: int, *, exploration: float = 2.0) -> None:
        super().__init__(n_arms)
        self.exploration = require_positive(exploration, name="exploration")
        self._sums = np.zeros(self.n_arms, dtype=np.float64)

    @property
    def values(self) -> FloatArray:
        """Empirical mean reward per arm (0 for untried arms)."""
        return np.divide(
            self._sums, self._counts, out=np.zeros_like(self._sums), where=self._counts > 0
        )

    def select(self) -> int:
        untried = np.flatnonzero(self._counts == 0)
        if untried.size:
            return int(untried[0])
        total = float(self._counts.sum())
        bonus = np.sqrt(self.exploration * math.log(total) / self._counts)
        return int(np.argmax(self.values + bonus))

    def update(self, arm: int, reward: float) -> None:
        index = self._check_arm(arm)
        self._counts[index] += 1.0
        self._sums[index] += _require_reward(reward)


@runtime_checkable
class _PosteriorSampler(Protocol):
    n_arms: int

    def posterior_samples(self, n_draws: int, rng: np.random.Generator) -> FloatArray: ...


class ThompsonBeta(_Bandit):
    """Beta-Bernoulli Thompson sampling for win/loss (or [0, 1]) rewards."""

    def __init__(
        self, n_arms: int, seed: int = 0, *, prior_alpha: float = 1.0, prior_beta: float = 1.0
    ) -> None:
        super().__init__(n_arms)
        a = require_positive(prior_alpha, name="prior_alpha")
        b = require_positive(prior_beta, name="prior_beta")
        self._alpha = np.full(self.n_arms, a, dtype=np.float64)
        self._beta = np.full(self.n_arms, b, dtype=np.float64)
        self._rng = np.random.default_rng(seed)

    @property
    def means(self) -> FloatArray:
        """Posterior mean win rate per arm."""
        return self._alpha / (self._alpha + self._beta)

    def posterior_samples(self, n_draws: int, rng: np.random.Generator) -> FloatArray:
        return rng.beta(self._alpha, self._beta, size=(n_draws, self.n_arms))

    def select(self) -> int:
        return int(np.argmax(self.posterior_samples(1, self._rng)[0]))

    def update(self, arm: int, reward: float) -> None:
        index = self._check_arm(arm)
        value = _require_reward(reward)
        if not 0.0 <= value <= 1.0:
            raise ValueError("ThompsonBeta reward must be in [0, 1]")
        self._counts[index] += 1.0
        self._alpha[index] += value
        self._beta[index] += 1.0 - value


class ThompsonGaussian(_Bandit):
    """Normal-Normal Thompson sampling for real-valued rewards with known noise variance."""

    def __init__(
        self,
        n_arms: int,
        seed: int = 0,
        *,
        prior_mean: float = 0.0,
        prior_var: float = 1.0,
        noise_var: float = 1.0,
    ) -> None:
        super().__init__(n_arms)
        mean = float(prior_mean)
        if not math.isfinite(mean):
            raise ValueError("prior_mean must be finite")
        self.prior_mean = mean
        self.prior_var = require_positive(prior_var, name="prior_var")
        self.noise_var = require_positive(noise_var, name="noise_var")
        self._sums = np.zeros(self.n_arms, dtype=np.float64)
        self._rng = np.random.default_rng(seed)

    def _posterior(self) -> tuple[FloatArray, FloatArray]:
        precision = 1.0 / self.prior_var + self._counts / self.noise_var
        mean = (self.prior_mean / self.prior_var + self._sums / self.noise_var) / precision
        return mean, 1.0 / precision

    @property
    def means(self) -> FloatArray:
        """Posterior mean reward per arm."""
        return self._posterior()[0]

    def posterior_samples(self, n_draws: int, rng: np.random.Generator) -> FloatArray:
        mean, var = self._posterior()
        return rng.normal(mean, np.sqrt(var), size=(n_draws, self.n_arms))

    def select(self) -> int:
        return int(np.argmax(self.posterior_samples(1, self._rng)[0]))

    def update(self, arm: int, reward: float) -> None:
        index = self._check_arm(arm)
        self._counts[index] += 1.0
        self._sums[index] += _require_reward(reward)


class DiscountedThompsonGaussian(ThompsonGaussian):
    """Gaussian Thompson sampling that forgets old evidence by factor ``gamma`` per update.

    All arms' sufficient statistics shrink each step, so arms not pulled recently regain
    posterior uncertainty and are re-explored after a regime change. The effective memory is
    about ``1 / (1 - gamma)`` updates.
    """

    def __init__(
        self,
        n_arms: int,
        seed: int = 0,
        *,
        gamma: float = 0.95,
        prior_mean: float = 0.0,
        prior_var: float = 1.0,
        noise_var: float = 1.0,
    ) -> None:
        super().__init__(
            n_arms, seed, prior_mean=prior_mean, prior_var=prior_var, noise_var=noise_var
        )
        parsed = float(gamma)
        if not math.isfinite(parsed) or not 0.0 < parsed <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        self.gamma = parsed

    def update(self, arm: int, reward: float) -> None:
        index = self._check_arm(arm)
        value = _require_reward(reward)
        self._counts *= self.gamma
        self._sums *= self.gamma
        self._counts[index] += 1.0
        self._sums[index] += value


class LinUCB(_Bandit):
    """Disjoint LinUCB (Li et al. 2010): per-arm ridge regression plus confidence bonus."""

    def __init__(self, n_arms: int, n_features: int, alpha: float = 1.0) -> None:
        super().__init__(n_arms)
        if isinstance(n_features, bool) or not isinstance(n_features, int) or n_features < 1:
            raise ValueError("n_features must be an integer >= 1")
        self.n_features = n_features
        self.alpha = require_positive(alpha, name="alpha")
        self._a = np.stack([np.eye(n_features, dtype=np.float64)] * self.n_arms)
        self._b = np.zeros((self.n_arms, n_features), dtype=np.float64)

    def _context(self, context: ArrayLike) -> FloatArray:
        x = np.asarray(context, dtype=np.float64)
        if x.shape != (self.n_features,):
            raise ValueError(f"context must have shape ({self.n_features},)")
        if not np.isfinite(x).all():
            raise ValueError("context must contain only finite values")
        return x

    @property
    def coefficients(self) -> FloatArray:
        """Ridge estimate of each arm's payoff coefficients, shape (n_arms, n_features)."""
        return np.stack([np.linalg.solve(self._a[i], self._b[i]) for i in range(self.n_arms)])

    def scores(self, context: ArrayLike) -> FloatArray:
        """Upper confidence score of each arm for this context."""
        x = self._context(context)
        out = np.empty(self.n_arms, dtype=np.float64)
        for i in range(self.n_arms):
            a_inv_x = np.linalg.solve(self._a[i], x)
            theta = np.linalg.solve(self._a[i], self._b[i])
            out[i] = float(theta @ x) + self.alpha * math.sqrt(max(float(x @ a_inv_x), 0.0))
        return out

    def select(self, context: ArrayLike) -> int:
        return int(np.argmax(self.scores(context)))

    def update(self, arm: int, context: ArrayLike, reward: float) -> None:
        index = self._check_arm(arm)
        x = self._context(context)
        value = _require_reward(reward)
        self._counts[index] += 1.0
        self._a[index] += np.outer(x, x)
        self._b[index] += value * x


def allocation_weights(bandit: object, n_draws: int = 1000, seed: int = 0) -> FloatArray:
    """Probability that each arm is best, estimated from posterior draws.

    Works with the Thompson bandits. The result is a ranking or weight vector that sums to 1;
    it is not an order and carries no sizing authority.
    """
    if not isinstance(bandit, _PosteriorSampler):
        raise ValueError("allocation_weights needs a Thompson-sampling bandit")
    if isinstance(n_draws, bool) or not isinstance(n_draws, int) or n_draws < 1:
        raise ValueError("n_draws must be an integer >= 1")
    rng = np.random.default_rng(seed)
    draws = bandit.posterior_samples(n_draws, rng)
    winners = np.argmax(draws, axis=1)
    counts = np.bincount(winners, minlength=bandit.n_arms).astype(np.float64)
    return counts / float(n_draws)
