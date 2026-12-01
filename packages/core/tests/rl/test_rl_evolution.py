import numpy as np
import pytest

from quant_os_core.rl.env import EnvConfig, PortfolioEnv, rollout
from quant_os_core.rl.evolution import (
    EvolutionStrategy,
    GeneticAlgorithm,
    LinearPolicy,
    MLPPolicy,
    centered_ranks,
    episode_fitness,
)


def _rising_env() -> PortfolioEnv:
    r = np.zeros((40, 2))
    r[:, 0] = 0.01  # asset 0 rises steadily, asset 1 is flat
    return PortfolioEnv(r, config=EnvConfig(window=2, random_start=False))


def _weights(env: PortfolioEnv, policy: LinearPolicy) -> np.ndarray:
    obs, _ = env.reset()
    return env.action_to_weights(policy(obs))


def _quadratic(target: np.ndarray):
    def fitness(params: np.ndarray) -> float:
        return -float(np.sum((params - target) ** 2))

    return fitness


# ---------------------------------------------------------------- policies


def test_linear_policy_flat_round_trip_and_action() -> None:
    p = LinearPolicy(3, 2)
    assert p.n_params == 3 * 2 + 2
    assert np.array_equal(p(np.ones(3)), np.zeros(2))  # zero init: equal scores
    flat = np.arange(8, dtype=float)
    p.set_flat(flat)
    assert np.array_equal(p.get_flat(), flat)
    w, b = flat[:6].reshape(2, 3), flat[6:]
    obs = np.array([1.0, -2.0, 0.5])
    assert np.allclose(p(obs), w @ obs + b)
    out = p.get_flat()
    out[0] = 99.0  # get_flat returns a copy
    assert p.get_flat()[0] == 0.0


def test_mlp_policy_shapes_and_determinism() -> None:
    a = MLPPolicy(4, 3, hidden=(5, 6), seed=1)
    b = MLPPolicy(4, 3, hidden=(5, 6), seed=1)
    assert a.n_params == (4 * 5 + 5) + (5 * 6 + 6) + (6 * 3 + 3)
    assert np.array_equal(a.get_flat(), b.get_flat())
    assert np.array_equal(a(np.ones(4)), np.zeros(3))  # zero output layer
    a.set_flat(np.random.default_rng(0).normal(size=a.n_params))
    assert a(np.ones(4)).shape == (3,)


def test_policy_value_errors() -> None:
    with pytest.raises(ValueError, match=">= 1"):
        LinearPolicy(0, 2)
    with pytest.raises(ValueError, match="hidden"):
        MLPPolicy(2, 2, hidden=())
    p = LinearPolicy(2, 2)
    with pytest.raises(ValueError, match="expected 6"):
        p.set_flat(np.zeros(5))
    with pytest.raises(ValueError, match="finite"):
        p.set_flat(np.full(6, np.nan))
    with pytest.raises(ValueError, match="observation"):
        p(np.zeros(3))


def test_centered_ranks() -> None:
    assert np.allclose(centered_ranks([3.0, 1.0, 2.0]), [0.5, -0.5, 0.0])
    assert np.array_equal(centered_ranks([7.0]), [0.0])


def test_episode_fitness_is_mean_return() -> None:
    p = LinearPolicy(_rising_env().obs_dim, 3)
    expected = float(np.sum(rollout(_rising_env(), p, seed=0)["rewards"]))
    assert episode_fitness(p, _rising_env, [0, 1]) == pytest.approx(expected)


# ---------------------------------------------------------------- evolution strategies


def test_es_learns_to_hold_the_rising_asset() -> None:
    env = _rising_env()
    policy = LinearPolicy(env.obs_dim, env.action_dim)
    before = episode_fitness(policy, _rising_env, [0])
    es = EvolutionStrategy(policy, sigma=0.1, lr=0.1, population=10, seed=0)
    history = es.train(_rising_env, generations=20, episodes_per_eval=1)
    assert len(history) == 20 and history[-1]["generation"] == 20
    assert history[-1]["mean_fitness"] > history[0]["mean_fitness"]
    assert episode_fitness(policy, _rising_env, [0]) > before
    assert _weights(env, policy)[0] > 0.7
    assert np.array_equal(policy.get_flat(), es.theta)


def test_es_parallel_matches_serial() -> None:
    def run(workers: int) -> tuple[np.ndarray, list[dict[str, float]]]:
        env = _rising_env()
        policy = LinearPolicy(env.obs_dim, env.action_dim)
        es = EvolutionStrategy(policy, population=6, seed=3, n_workers=workers)
        return policy.get_flat(), es.train(_rising_env, generations=3, episodes_per_eval=2)

    serial_params, serial_hist = run(1)
    es_params = run(1)[0]
    parallel_params, parallel_hist = run(3)
    assert np.array_equal(serial_params, es_params)
    assert np.array_equal(serial_params, parallel_params)
    assert serial_hist == parallel_hist


def test_antithetic_noise_is_mirrored() -> None:
    es = EvolutionStrategy(LinearPolicy(3, 2), population=6, seed=0)
    noise = es.sample_noise()
    assert noise.shape == (6, 8)
    assert np.array_equal(noise[3:], -noise[:3])
    plain = EvolutionStrategy(LinearPolicy(3, 2), population=5, antithetic=False, seed=0)
    raw = plain.sample_noise()
    assert raw.shape == (5, 8) and not np.allclose(raw[:2], -raw[2:4])


def test_es_without_rank_shaping_and_with_bad_candidates() -> None:
    target = np.linspace(-1.0, 1.0, 8)
    es = EvolutionStrategy(
        LinearPolicy(3, 2),
        sigma=0.2,
        lr=0.05,
        population=8,
        rank_shaping=False,
        seed=1,
        weight_decay=0.01,
    )
    start = _quadratic(target)(es.theta)
    for _ in range(40):
        es.step(_quadratic(target))
    assert _quadratic(target)(es.theta) > start

    calls = {"n": 0}

    def flaky(params: np.ndarray) -> float:
        calls["n"] += 1
        return float("nan") if calls["n"] % 2 else -float(np.sum(params**2))

    for shaping in (True, False):
        stats = EvolutionStrategy(
            LinearPolicy(3, 2), population=4, rank_shaping=shaping, seed=0
        ).step(flaky)
        assert stats["min_fitness"] == float("-inf") and np.isfinite(stats["mean_fitness"])
    all_bad = EvolutionStrategy(LinearPolicy(3, 2), population=4, seed=0)
    stats = all_bad.step(lambda _p: float("nan"))
    assert stats["mean_fitness"] == float("-inf")
    assert np.isfinite(all_bad.theta).all()


def test_es_value_errors() -> None:
    p = LinearPolicy(2, 2)
    with pytest.raises(ValueError, match="sigma and lr"):
        EvolutionStrategy(p, sigma=0.0)
    with pytest.raises(ValueError, match="sigma and lr"):
        EvolutionStrategy(p, lr=-1.0)
    with pytest.raises(ValueError, match="population"):
        EvolutionStrategy(p, population=1)
    with pytest.raises(ValueError, match="even"):
        EvolutionStrategy(p, population=5)
    with pytest.raises(ValueError, match="weight_decay"):
        EvolutionStrategy(p, weight_decay=-0.1)
    with pytest.raises(ValueError, match="n_workers"):
        EvolutionStrategy(p, n_workers=0)
    with pytest.raises(ValueError, match="generations"):
        EvolutionStrategy(p).train(_rising_env, generations=0)
    with pytest.raises(ValueError, match="episodes_per_eval"):
        EvolutionStrategy(p).train(_rising_env, episodes_per_eval=0)


# ---------------------------------------------------------------- genetic algorithm


@pytest.mark.parametrize("crossover", ["uniform", "none"])
def test_ga_keeps_elite_and_improves_on_quadratic(crossover: str) -> None:
    policy = LinearPolicy(3, 2)
    target = np.linspace(-1.0, 1.0, policy.n_params)
    fitness = _quadratic(target)
    ga = GeneticAlgorithm(
        policy, population=20, elite_frac=0.1, mutation_std=0.1, crossover=crossover, seed=0
    )
    assert np.array_equal(ga.population[0], policy.get_flat())  # starts from the policy
    first = ga.step(fitness)
    best_so_far = first["best_fitness"]
    for _ in range(30):
        elite = ga.best_params.copy()
        assert any(np.array_equal(elite, row) for row in ga.population)  # elite carried over
        stats = ga.step(fitness)
        assert stats["best_fitness"] >= best_so_far
        best_so_far = stats["best_fitness"]
    assert best_so_far > first["max_fitness"] + 0.5
    assert np.array_equal(policy.get_flat(), ga.best_params)
    assert fitness(policy.get_flat()) == pytest.approx(best_so_far)


def test_ga_train_on_env_parallel_matches_serial() -> None:
    def run(workers: int) -> tuple[np.ndarray, list[dict[str, float]]]:
        env = _rising_env()
        policy = LinearPolicy(env.obs_dim, env.action_dim)
        ga = GeneticAlgorithm(policy, population=6, mutation_std=0.5, seed=2, n_workers=workers)
        return policy.get_flat(), ga.train(_rising_env, generations=4)

    serial_params, serial_hist = run(1)
    parallel_params, parallel_hist = run(2)
    assert np.array_equal(serial_params, parallel_params)
    assert serial_hist == parallel_hist
    assert serial_hist[-1]["best_fitness"] >= serial_hist[0]["best_fitness"]

    nan_ga = GeneticAlgorithm(LinearPolicy(2, 2), population=3, seed=0)
    assert nan_ga.step(lambda _p: float("nan"))["mean_fitness"] == float("-inf")


def test_ga_value_errors() -> None:
    p = LinearPolicy(2, 2)
    with pytest.raises(ValueError, match="population"):
        GeneticAlgorithm(p, population=1)
    with pytest.raises(ValueError, match="elite_frac"):
        GeneticAlgorithm(p, elite_frac=1.0)
    with pytest.raises(ValueError, match="mutation_std"):
        GeneticAlgorithm(p, mutation_std=0.0)
    with pytest.raises(ValueError, match="crossover"):
        GeneticAlgorithm(p, crossover="blend")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tournament_size"):
        GeneticAlgorithm(p, tournament_size=0)
    with pytest.raises(ValueError, match="n_workers"):
        GeneticAlgorithm(p, n_workers=0)
    with pytest.raises(ValueError, match="generations"):
        GeneticAlgorithm(p).train(_rising_env, generations=0)
