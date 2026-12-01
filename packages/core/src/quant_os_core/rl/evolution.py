"""Gradient-free policy search: OpenAI evolution strategies and a genetic algorithm.

Both optimisers work on a policy stored as one flat ``float64`` parameter vector, so they need
nothing but numpy (no PyTorch):

* ``LinearPolicy`` maps an observation to action scores with ``W @ obs + b``; ``MLPPolicy``
  adds tanh hidden layers. Both expose ``get_flat`` / ``set_flat`` and ``__call__(obs)``, which
  is the ``policy(obs) -> action`` contract of ``rl.env.rollout``.
* ``EvolutionStrategy`` (Salimans, Ho, Chen, Sidor and Sutskever, 2017, "Evolution Strategies
  as a Scalable Alternative to Reinforcement Learning"). Each generation draws ``population``
  Gaussian perturbations ``eps_i``, scores ``theta + sigma * eps_i`` and moves ``theta`` along
  the search-gradient estimate ``g = sum_i F_i eps_i / (population * sigma)``. Antithetic
  (mirrored) sampling pairs every ``eps`` with ``-eps`` to cut the variance of ``g``; rank
  shaping replaces raw fitness by centred ranks in ``[-0.5, 0.5]`` so the step size does not
  depend on the reward scale and outliers cannot dominate. Optional L2 ``weight_decay``.
* ``GeneticAlgorithm`` (neuro-evolution of the weights, in the spirit of Such et al., 2017
  "Deep Neuroevolution"): elitism keeps the best ``elite_frac`` unchanged, the rest of the next
  generation is bred by tournament selection, optional uniform crossover and Gaussian mutation.

Fitness for ``train`` is the mean episode return (sum of rewards) of ``rl.env.rollout`` over
``episodes_per_eval`` episodes. Every candidate of one generation sees the same episode seeds
(common random numbers), so the ranking compares policies, not luck.

Parallel evaluation: ``n_workers > 1`` scores candidates in a
``concurrent.futures.ThreadPoolExecutor``. All random numbers are drawn in the calling thread
and results are collected in submission order, so parallel and serial runs give identical
results. Threads only speed things up when the fitness function releases the GIL (large numpy
or torch kernels, I/O); the small pure-Python ``PortfolioEnv`` loop mostly holds it, so expect
little gain there. Each evaluation in ``train`` builds its own env and policy copy, so nothing
is shared between threads.

Research only: a learned policy is a set of target weights inside a simulator. Nothing here
sizes or sends an order.
"""

from __future__ import annotations

import copy
import itertools
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Literal, Protocol

import numpy as np
import numpy.typing as npt

from quant_os_core.rl.env import PortfolioEnv, rollout

FloatArray = npt.NDArray[np.float64]
FitnessFn = Callable[[FloatArray], float]
Crossover = Literal["uniform", "none"]

__all__ = [
    "EvolutionStrategy",
    "FlatPolicy",
    "GeneticAlgorithm",
    "LinearPolicy",
    "MLPPolicy",
    "centered_ranks",
    "episode_fitness",
]


class FlatPolicy(Protocol):
    """A policy whose parameters can be read and written as one flat vector."""

    n_params: int

    def __call__(self, obs: npt.ArrayLike) -> FloatArray: ...

    def get_flat(self) -> FloatArray: ...

    def set_flat(self, params: npt.ArrayLike) -> None: ...


# ---------------------------------------------------------------- policies


class _LayeredPolicy:
    """Dense layers stored in one flat vector; tanh between layers, linear output."""

    def __init__(self, sizes: Sequence[int], seed: int | None) -> None:
        if len(sizes) < 2 or min(sizes) < 1:
            raise ValueError("obs_dim, action_dim and every hidden width must be >= 1")
        self.obs_dim = int(sizes[0])
        self.action_dim = int(sizes[-1])
        self._shapes = [(int(b), int(a)) for a, b in itertools.pairwise(sizes)]
        self.n_params = sum(rows * cols + rows for rows, cols in self._shapes)
        rng = np.random.default_rng(seed)
        parts: list[FloatArray] = []
        last = len(self._shapes) - 1
        for i, (rows, cols) in enumerate(self._shapes):
            # Hidden layers: scaled Gaussian init. Output layer: zeros, so an untrained policy
            # emits equal scores (equal weights after the env's softmax).
            scale = 0.0 if i == last else 1.0 / np.sqrt(cols)
            parts.append(rng.normal(0.0, 1.0, rows * cols) * scale)
            parts.append(np.zeros(rows))
        self._params: FloatArray = np.concatenate(parts).astype(np.float64)

    def get_flat(self) -> FloatArray:
        return self._params.copy()

    def set_flat(self, params: npt.ArrayLike) -> None:
        p = np.asarray(params, dtype=np.float64).reshape(-1)
        if p.shape != (self.n_params,):
            raise ValueError(f"expected {self.n_params} parameters, got {p.size}")
        if not np.isfinite(p).all():
            raise ValueError("parameters must be finite")
        self._params = p.copy()

    def __call__(self, obs: npt.ArrayLike) -> FloatArray:
        h = np.asarray(obs, dtype=np.float64).reshape(-1)
        if h.shape != (self.obs_dim,):
            raise ValueError(f"observation must have {self.obs_dim} entries, got {h.size}")
        offset = 0
        last = len(self._shapes) - 1
        for i, (rows, cols) in enumerate(self._shapes):
            w = self._params[offset : offset + rows * cols].reshape(rows, cols)
            offset += rows * cols
            b = self._params[offset : offset + rows]
            offset += rows
            h = w @ h + b
            if i != last:
                h = np.tanh(h)
        return h


class LinearPolicy(_LayeredPolicy):
    """``action = W @ obs + b`` with ``W`` of shape ``(action_dim, obs_dim)``; starts at zero."""

    def __init__(self, obs_dim: int, action_dim: int, seed: int | None = 0) -> None:
        super().__init__((obs_dim, action_dim), seed)


class MLPPolicy(_LayeredPolicy):
    """Tanh MLP with hidden widths ``hidden`` and a zero-initialised linear output layer."""

    def __init__(
        self, obs_dim: int, action_dim: int, hidden: Sequence[int] = (16,), seed: int | None = 0
    ) -> None:
        if len(hidden) == 0:
            raise ValueError("hidden needs at least one width (use LinearPolicy for none)")
        super().__init__((obs_dim, *hidden, action_dim), seed)


# ---------------------------------------------------------------- shared helpers


def centered_ranks(values: npt.ArrayLike) -> FloatArray:
    """Map values to ranks scaled into ``[-0.5, 0.5]`` (ties broken by position)."""

    v = np.asarray(values, dtype=np.float64).reshape(-1)
    if v.size < 2:
        return np.zeros(v.size)
    ranks = np.empty(v.size)
    ranks[np.argsort(v, kind="stable")] = np.arange(v.size)
    out: FloatArray = ranks / (v.size - 1) - 0.5
    return out


def episode_fitness(
    policy: FlatPolicy,
    env_factory: Callable[[], PortfolioEnv],
    seeds: Sequence[int],
) -> float:
    """Mean episode return (sum of rewards) of ``policy`` over one episode per seed."""

    env = env_factory()
    totals = [float(np.sum(rollout(env, policy, seed=int(s))["rewards"])) for s in seeds]
    return float(np.mean(totals))


def _evaluate(fitness_fn: FitnessFn, candidates: FloatArray, n_workers: int) -> FloatArray:
    if n_workers == 1:
        scores = [float(fitness_fn(c)) for c in candidates]
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            scores = [float(s) for s in pool.map(fitness_fn, list(candidates))]
    out = np.asarray(scores, dtype=np.float64)
    out[~np.isfinite(out)] = -np.inf  # a broken candidate ranks last instead of crashing
    return out


def _env_fitness(
    template: FlatPolicy, env_factory: Callable[[], PortfolioEnv], seeds: Sequence[int]
) -> FitnessFn:
    def fitness(params: FloatArray) -> float:
        candidate = copy.deepcopy(template)  # one private copy per call: thread-safe
        candidate.set_flat(params)
        return episode_fitness(candidate, env_factory, seeds)

    return fitness


def _check_train_args(generations: int, episodes_per_eval: int) -> None:
    if generations < 1 or episodes_per_eval < 1:
        raise ValueError("generations and episodes_per_eval must be >= 1")


# ---------------------------------------------------------------- evolution strategies


class EvolutionStrategy:
    """OpenAI-ES: Gaussian perturbations, rank-shaped fitness, plain gradient ascent.

    ``step(fitness_fn)`` runs one generation, where ``fitness_fn(params) -> float`` scores a
    flat parameter vector (higher is better), updates ``policy`` in place and returns stats.
    """

    def __init__(
        self,
        policy: FlatPolicy,
        sigma: float = 0.1,
        lr: float = 0.05,
        population: int = 20,
        antithetic: bool = True,
        rank_shaping: bool = True,
        seed: int | None = 0,
        weight_decay: float = 0.0,
        n_workers: int = 1,
    ) -> None:
        if sigma <= 0 or lr <= 0:
            raise ValueError("sigma and lr must be > 0")
        if population < 2:
            raise ValueError("population must be >= 2")
        if antithetic and population % 2:
            raise ValueError("antithetic sampling needs an even population")
        if weight_decay < 0:
            raise ValueError("weight_decay must be >= 0")
        if n_workers < 1:
            raise ValueError("n_workers must be >= 1")
        self.policy = policy
        self.sigma = sigma
        self.lr = lr
        self.population = population
        self.antithetic = antithetic
        self.rank_shaping = rank_shaping
        self.weight_decay = weight_decay
        self.n_workers = n_workers
        self.theta = policy.get_flat()
        self.rng = np.random.default_rng(seed)
        self.generation = 0

    def sample_noise(self) -> FloatArray:
        """Draw ``(population, n_params)`` standard-normal perturbations.

        With antithetic sampling row ``i + population // 2`` is ``-row i``.
        """

        n = self.theta.size
        if self.antithetic:
            half = self.rng.standard_normal((self.population // 2, n))
            return np.concatenate([half, -half])
        noise: FloatArray = self.rng.standard_normal((self.population, n))
        return noise

    def step(self, fitness_fn: FitnessFn) -> dict[str, float]:
        noise = self.sample_noise()
        candidates = self.theta + self.sigma * noise
        fitness = _evaluate(fitness_fn, candidates, self.n_workers)
        finite = fitness[np.isfinite(fitness)]
        if self.rank_shaping:
            shaped = centered_ranks(fitness)
        else:
            shaped = np.where(np.isfinite(fitness), fitness, np.min(finite, initial=0.0))
            shaped = shaped - shaped.mean()
        grad = shaped @ noise / (self.population * self.sigma)
        self.theta = self.theta + self.lr * (grad - self.weight_decay * self.theta)
        self.policy.set_flat(self.theta)
        self.generation += 1
        return {
            "generation": float(self.generation),
            "mean_fitness": float(finite.mean()) if finite.size else float("-inf"),
            "max_fitness": float(fitness.max()),
            "min_fitness": float(fitness.min()),
            "grad_norm": float(np.linalg.norm(grad)),
        }

    def train(
        self,
        env_factory: Callable[[], PortfolioEnv],
        generations: int = 50,
        episodes_per_eval: int = 1,
    ) -> list[dict[str, float]]:
        """Run ``generations`` steps with fitness = mean episode return; returns the stats."""

        _check_train_args(generations, episodes_per_eval)
        history: list[dict[str, float]] = []
        for _ in range(generations):
            seeds = [int(s) for s in self.rng.integers(0, 2**31 - 1, episodes_per_eval)]
            history.append(self.step(_env_fitness(self.policy, env_factory, seeds)))
        return history


# ---------------------------------------------------------------- genetic algorithm


class GeneticAlgorithm:
    """Neuro-evolution of a flat weight vector: elitism, tournaments, crossover, mutation.

    The first population is the policy's current weights plus ``population - 1`` mutants of
    it. ``step(fitness_fn)`` scores the population, writes the best individual seen so far
    into ``policy`` and breeds the next population: the top ``ceil(elite_frac * population)``
    are copied unchanged, each other child takes a tournament winner (``tournament_size``
    entrants drawn with replacement), mixes it gene by gene with a second winner when
    ``crossover="uniform"``, and adds ``N(0, mutation_std^2)`` noise.
    """

    def __init__(
        self,
        policy: FlatPolicy,
        population: int = 32,
        elite_frac: float = 0.1,
        mutation_std: float = 0.05,
        crossover: Crossover = "uniform",
        seed: int | None = 0,
        tournament_size: int = 3,
        n_workers: int = 1,
    ) -> None:
        if population < 2:
            raise ValueError("population must be >= 2")
        if not 0.0 < elite_frac < 1.0:
            raise ValueError("elite_frac must be in (0, 1)")
        if mutation_std <= 0:
            raise ValueError("mutation_std must be > 0")
        if crossover not in ("uniform", "none"):
            raise ValueError("crossover must be 'uniform' or 'none'")
        if tournament_size < 1:
            raise ValueError("tournament_size must be >= 1")
        if n_workers < 1:
            raise ValueError("n_workers must be >= 1")
        self.policy = policy
        self.population_size = population
        self.n_elite = min(population - 1, max(1, int(np.ceil(elite_frac * population))))
        self.mutation_std = mutation_std
        self.crossover: Crossover = crossover
        self.tournament_size = tournament_size
        self.n_workers = n_workers
        self.rng = np.random.default_rng(seed)
        base = policy.get_flat()
        mutants = base + mutation_std * self.rng.standard_normal((population - 1, base.size))
        self.population: FloatArray = np.vstack([base, mutants])
        self.best_params: FloatArray = base.copy()
        self.best_fitness = float("-inf")
        self.generation = 0

    def _tournament(self, fitness: FloatArray) -> int:
        entrants = self.rng.integers(0, fitness.size, self.tournament_size)
        return int(entrants[np.argmax(fitness[entrants])])

    def step(self, fitness_fn: FitnessFn) -> dict[str, float]:
        fitness = _evaluate(fitness_fn, self.population, self.n_workers)
        order = np.argsort(-fitness, kind="stable")
        if fitness[order[0]] > self.best_fitness:
            self.best_fitness = float(fitness[order[0]])
            self.best_params = self.population[order[0]].copy()
        self.policy.set_flat(self.best_params)
        children = [self.population[i].copy() for i in order[: self.n_elite]]
        while len(children) < self.population_size:
            child = self.population[self._tournament(fitness)].copy()
            if self.crossover == "uniform":
                other = self.population[self._tournament(fitness)]
                mask = self.rng.random(child.size) < 0.5
                child[mask] = other[mask]
            child += self.mutation_std * self.rng.standard_normal(child.size)
            children.append(child)
        self.population = np.vstack(children)
        self.generation += 1
        finite = fitness[np.isfinite(fitness)]
        return {
            "generation": float(self.generation),
            "mean_fitness": float(finite.mean()) if finite.size else float("-inf"),
            "max_fitness": float(fitness.max()),
            "best_fitness": self.best_fitness,
        }

    def train(
        self,
        env_factory: Callable[[], PortfolioEnv],
        generations: int = 50,
        episodes_per_eval: int = 1,
    ) -> list[dict[str, float]]:
        """Run ``generations`` steps with fitness = mean episode return; returns the stats."""

        _check_train_args(generations, episodes_per_eval)
        history: list[dict[str, float]] = []
        for _ in range(generations):
            seeds = [int(s) for s in self.rng.integers(0, 2**31 - 1, episodes_per_eval)]
            history.append(self.step(_env_fitness(self.policy, env_factory, seeds)))
        return history
