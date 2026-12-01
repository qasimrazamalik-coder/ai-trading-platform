from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from quant_os_core.advanced.symbolic import (
    BINARY_OPS,
    UNARY_OPS,
    Binary,
    Const,
    Expr,
    SymbolicRegressor,
    Unary,
    Var,
    expression_fingerprint,
)

X0, X1 = Var(0), Var(1)


def _data(n: int = 100, d: int = 2, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-2.0, 2.0, (n, d))


def test_nodes_evaluate_depth_size_and_str() -> None:
    expr = Binary("add", Unary("square", X0), Binary("mul", Const(0.5), Var(1, "mom")))
    x = np.array([[1.0, 2.0], [3.0, -4.0]])
    np.testing.assert_allclose(expr.evaluate(x), [2.0, 7.0])
    assert expr.depth == 3
    assert expr.size == 6
    assert str(expr) == "(square(x0) + (0.5 * mom))"
    assert Const(2.0) == Const(2.0)
    assert hash(Unary("neg", X0)) == hash(Unary("neg", Var(0)))
    np.testing.assert_allclose(Const(3.0).evaluate(x), [3.0, 3.0])


def test_protected_ops_stay_finite_on_adversarial_input() -> None:
    x = np.array([[0.0, 0.0], [1e-12, -1e-12], [1e300, -1e300], [-1e300, 1e-300], [5.0, 0.0]])
    leaves: list[Expr] = [X0, X1, Const(0.0)]
    for op in UNARY_OPS:
        for leaf in leaves:
            out = Unary(op, leaf).evaluate(x)
            assert np.isfinite(out).all() and np.abs(out).max() <= 1e12
    for op in BINARY_OPS:
        for a in leaves:
            for b in leaves:
                out = Binary(op, a, b).evaluate(x)
                assert np.isfinite(out).all() and np.abs(out).max() <= 1e12
    deep: Any = X0
    for _ in range(6):
        deep = Binary("mul", Unary("square", deep), Binary("div", deep, X1))
    assert np.isfinite(deep.evaluate(x)).all()
    np.testing.assert_allclose(Binary("div", X0, X1).evaluate(x)[[0, 1, 4]], 1.0)
    np.testing.assert_allclose(Unary("log", X0).evaluate(x)[:2], 0.0)
    assert Unary("sqrt", Const(-4.0)).evaluate(x)[0] == pytest.approx(2.0)


def test_node_errors() -> None:
    with pytest.raises(ValueError):
        Const(float("nan"))
    with pytest.raises(ValueError):
        Var(-1)
    with pytest.raises(ValueError):
        Var(True)
    with pytest.raises(ValueError):
        Unary("exp", X0)
    with pytest.raises(ValueError):
        Binary("pow", X0, X1)
    with pytest.raises(ValueError):
        Var(2).evaluate(np.zeros((3, 2)))
    with pytest.raises(ValueError):
        X0.evaluate(np.zeros(3))
    with pytest.raises(ValueError):
        X0.evaluate([[float("inf")]])


def test_fingerprint_is_stable_and_canonical() -> None:
    a = Binary("add", X0, X1)
    assert expression_fingerprint(a) == expression_fingerprint(Binary("add", X1, X0))
    assert expression_fingerprint(Binary("mul", X1, X0)) == expression_fingerprint(
        Binary("mul", X0, X1)
    )
    assert expression_fingerprint(Binary("sub", X0, X1)) != expression_fingerprint(
        Binary("sub", X1, X0)
    )
    assert expression_fingerprint(Const(0.1)) != expression_fingerprint(Const(0.1000001))
    assert len(expression_fingerprint(a)) == 16
    assert expression_fingerprint(a) == expression_fingerprint(Binary("add", Var(0), Var(1)))


def test_recovers_square_plus_linear() -> None:
    x = _data()
    y = x[:, 0] ** 2 + x[:, 1]
    model = SymbolicRegressor(population_size=200, generations=15, seed=0, early_stop=0.02)
    model.fit(x, y)
    held_out = _data(200, seed=1)
    truth = held_out[:, 0] ** 2 + held_out[:, 1]
    pred = model.predict(held_out)
    r2 = 1.0 - np.sum((pred - truth) ** 2) / np.sum((truth - truth.mean()) ** 2)
    assert r2 > 0.99
    assert model.best_fitness_ <= 0.02
    assert len(model.history_) < 15


@pytest.mark.parametrize("fitness", ["pearson", "spearman"])
def test_recovers_product_with_correlation_fitness(fitness: Any) -> None:
    x = _data(120, d=3, seed=2)
    y = 3.0 * x[:, 0] * x[:, 1] - 1.0
    model = SymbolicRegressor(
        population_size=120, generations=8, fitness=fitness, seed=0, parsimony=0.0
    ).fit(x, y)
    corr = np.corrcoef(model.predict(x), y)[0, 1]
    assert abs(corr) > 0.99
    assert model.best_fitness_ == pytest.approx(1.0 - abs(corr), abs=0.02)


def test_depth_limit_and_history_monotone() -> None:
    x = _data(60, d=3, seed=3)
    y = np.sin(x[:, 0]) * x[:, 1] + x[:, 2] ** 3
    model = SymbolicRegressor(
        population_size=80,
        generations=6,
        max_depth=3,
        p_crossover=0.4,
        p_subtree_mutation=0.2,
        p_point_mutation=0.2,
        p_hoist=0.1,
        seed=4,
    ).fit(x, y)
    assert model.best_.depth <= 3
    for expr, _ in model.hall_of_fame(1000):
        assert expr.depth <= 3
    assert all(b <= a for a, b in zip(model.history_, model.history_[1:], strict=False))
    assert len(model.history_) == 6


def test_same_seed_same_formula_and_feature_names() -> None:
    x = _data(80, seed=5)
    y = x[:, 0] * 2.0 - x[:, 1]

    def run(seed: int) -> SymbolicRegressor:
        return SymbolicRegressor(
            population_size=60, generations=5, seed=seed, feature_names=["ret", "vol"]
        ).fit(x, y)

    first, second = run(7), run(7)
    assert str(first.best_) == str(second.best_)
    assert first.history_ == second.history_
    assert "x0" not in str(first.best_) and "x1" not in str(first.best_)
    refit = first.fit(x, y)
    assert str(refit.best_) == str(second.best_)


def test_hall_of_fame_distinct_and_sorted() -> None:
    x = _data(60, seed=6)
    y = x[:, 0] + x[:, 1] ** 2
    model = SymbolicRegressor(population_size=80, generations=5, seed=1).fit(x, y)
    hof = model.hall_of_fame(15)
    assert 1 < len(hof) <= 15
    keys = [expression_fingerprint(expr) for expr, _ in hof]
    assert len(set(keys)) == len(keys)
    fits = [fit for _, fit in hof]
    assert fits == sorted(fits)
    assert fits[0] == pytest.approx(model.best_fitness_)
    assert all(np.isfinite(fits))


def test_constant_formulas_get_worst_fitness() -> None:
    x = _data(30, d=1, seed=7)
    y = 2.0 * x[:, 0]
    model = SymbolicRegressor(
        population_size=20, generations=1, max_depth=1, function_set=["add"], seed=0
    ).fit(x, y)
    assert isinstance(model.best_, Var)
    for expr, _ in model.hall_of_fame(50):
        assert not isinstance(expr, Const)
    flat = SymbolicRegressor(
        population_size=10, generations=2, function_set=["sub"], max_depth=2, seed=0
    )
    flat.fit(x, y)
    for expr, fit in flat.hall_of_fame(50):
        assert np.isfinite(fit)
        assert np.ptp(expr.evaluate(x)) > 0.0


def test_reproduction_only_keeps_population() -> None:
    x = _data(40, seed=8)
    y = x[:, 0] - x[:, 1]
    model = SymbolicRegressor(
        population_size=30,
        generations=3,
        p_crossover=0.0,
        p_subtree_mutation=0.0,
        p_point_mutation=0.0,
        p_hoist=0.0,
        seed=2,
    ).fit(x, y)
    assert model.history_[0] >= model.history_[-1]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"population_size": 1},
        {"population_size": True},
        {"generations": 0},
        {"tournament_size": 0},
        {"population_size": 5, "tournament_size": 6},
        {"max_depth": 0},
        {"parsimony": -0.1},
        {"parsimony": float("nan")},
        {"p_crossover": 1.5},
        {"p_hoist": -0.1},
        {"p_crossover": 0.8, "p_subtree_mutation": 0.3},
        {"fitness": "mae"},
        {"early_stop": float("inf")},
        {"function_set": []},
        {"function_set": ["add", "exp"]},
    ],
)
def test_invalid_construction(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        SymbolicRegressor(**kwargs)


def test_fit_predict_errors() -> None:
    model = SymbolicRegressor(population_size=10, generations=1)
    with pytest.raises(ValueError):
        _ = model.best_
    with pytest.raises(ValueError):
        _ = model.best_fitness_
    with pytest.raises(ValueError):
        model.predict(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        model.hall_of_fame()
    x = _data(10)
    with pytest.raises(ValueError):
        model.fit(x, np.zeros(9))
    with pytest.raises(ValueError):
        model.fit(x[:1], np.zeros(1))
    with pytest.raises(ValueError):
        model.fit(x, np.full(10, np.nan))
    with pytest.raises(ValueError):
        model.fit(np.zeros(10), np.zeros(10))
    with pytest.raises(ValueError):
        SymbolicRegressor(fitness="pearson").fit(x, np.ones(10))
    with pytest.raises(ValueError):
        SymbolicRegressor(feature_names=["a"]).fit(x, x[:, 0])
    model.fit(x, x[:, 0] + x[:, 1])
    with pytest.raises(ValueError):
        model.predict(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        model.hall_of_fame(0)
