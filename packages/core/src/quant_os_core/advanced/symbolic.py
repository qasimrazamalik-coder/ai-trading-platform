"""Genetic-programming symbolic regression for discovering formulaic alpha candidates.

Formulas are immutable expression trees built from protected operators, so evaluating any
formula on finite input never yields NaN or inf: every node output is clipped to +/-1e12.
Fitness is a loss (lower is better) plus a parsimony penalty on tree size. The search only
proposes research formulas; it never sizes, approves or sends orders. Pure NumPy.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
from numpy.typing import ArrayLike

from quant_os_core.quant._validation import FloatArray

__all__ = [
    "BINARY_OPS",
    "UNARY_OPS",
    "Binary",
    "Const",
    "Expr",
    "SymbolicRegressor",
    "Unary",
    "Var",
    "expression_fingerprint",
]

Fitness = Literal["mse", "pearson", "spearman"]

_CLIP = 1e12
_EPS = 1e-9
_TERMINAL_PROB = 0.3
_VAR_PROB = 0.8
_FUNCTION_PICK_PROB = 0.9


def _clip(values: FloatArray) -> FloatArray:
    clean = np.nan_to_num(values, nan=0.0, posinf=_CLIP, neginf=-_CLIP)
    out: FloatArray = np.clip(clean, -_CLIP, _CLIP)
    return out


def _protected_div(left: FloatArray, right: FloatArray) -> FloatArray:
    small = np.abs(right) < _EPS
    return np.where(small, 1.0, left / np.where(small, 1.0, right))


def _protected_log(x: FloatArray) -> FloatArray:
    ax = np.abs(x)
    small = ax < _EPS
    return np.where(small, 0.0, np.log(np.where(small, 1.0, ax)))


UNARY_OPS: dict[str, Callable[[FloatArray], FloatArray]] = {
    "neg": np.negative,
    "abs": np.abs,
    "log": _protected_log,
    "sqrt": lambda x: np.sqrt(np.abs(x)),
    "tanh": np.tanh,
    "square": np.square,
}

BINARY_OPS: dict[str, Callable[[FloatArray, FloatArray], FloatArray]] = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": _protected_div,
}

_SYMBOLS = {"add": "+", "sub": "-", "mul": "*", "div": "/"}


def _as_matrix(values: ArrayLike, *, name: str = "X") -> FloatArray:
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError(f"{name} must be a non-empty 2-D array (n_samples, n_features)")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} must contain only finite values")
    return x


class _ExprMethods:
    """Shared public methods of every expression node."""

    __slots__ = ()

    def evaluate(self, X: ArrayLike) -> FloatArray:
        """Formula value per row of ``X`` (n_samples, n_features); always finite."""
        x = _as_matrix(X)
        expr = cast("Expr", self)
        if _max_index(expr) >= x.shape[1]:
            raise ValueError("expression references a feature index beyond X's columns")
        with np.errstate(all="ignore"):
            return _evaluate(expr, x)

    @property
    def depth(self) -> int:
        """Longest root-to-leaf path, counting nodes (a terminal has depth 1)."""
        return _depth(cast("Expr", self))

    @property
    def size(self) -> int:
        """Number of nodes in the tree."""
        return _size(cast("Expr", self))

    def __str__(self) -> str:
        return _format(cast("Expr", self), canonical=False)


@dataclass(frozen=True, slots=True)
class Const(_ExprMethods):
    """Finite constant leaf."""

    value: float

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.value)):
            raise ValueError("Const value must be finite")


@dataclass(frozen=True, slots=True)
class Var(_ExprMethods):
    """Feature leaf: column ``index`` of X, shown as ``name`` (or ``x<index>``)."""

    index: int
    name: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.index, bool) or not isinstance(self.index, int) or self.index < 0:
            raise ValueError("Var index must be an integer >= 0")


@dataclass(frozen=True, slots=True)
class Unary(_ExprMethods):
    """One-argument operator node; ``op`` is a key of ``UNARY_OPS``."""

    op: str
    child: Expr

    def __post_init__(self) -> None:
        if self.op not in UNARY_OPS:
            raise ValueError(f"unknown unary op {self.op!r}")


@dataclass(frozen=True, slots=True)
class Binary(_ExprMethods):
    """Two-argument operator node; ``op`` is a key of ``BINARY_OPS``."""

    op: str
    left: Expr
    right: Expr

    def __post_init__(self) -> None:
        if self.op not in BINARY_OPS:
            raise ValueError(f"unknown binary op {self.op!r}")


Expr = Const | Var | Unary | Binary


def _evaluate(expr: Expr, x: FloatArray) -> FloatArray:
    if isinstance(expr, Const):
        return np.full(x.shape[0], float(expr.value))
    if isinstance(expr, Var):
        return _clip(x[:, expr.index])
    if isinstance(expr, Unary):
        return _clip(UNARY_OPS[expr.op](_evaluate(expr.child, x)))
    return _clip(BINARY_OPS[expr.op](_evaluate(expr.left, x), _evaluate(expr.right, x)))


def _children(expr: Expr) -> tuple[Expr, ...]:
    if isinstance(expr, Unary):
        return (expr.child,)
    if isinstance(expr, Binary):
        return (expr.left, expr.right)
    return ()


def _depth(expr: Expr) -> int:
    return 1 + max((_depth(c) for c in _children(expr)), default=0)


def _size(expr: Expr) -> int:
    return 1 + sum(_size(c) for c in _children(expr))


def _max_index(expr: Expr) -> int:
    own = expr.index if isinstance(expr, Var) else -1
    return max([own, *(_max_index(c) for c in _children(expr))])


def _format(expr: Expr, *, canonical: bool) -> str:
    if isinstance(expr, Const):
        return repr(float(expr.value)) if canonical else f"{expr.value:.6g}"
    if isinstance(expr, Var):
        return expr.name or f"x{expr.index}"
    if isinstance(expr, Unary):
        return f"{expr.op}({_format(expr.child, canonical=canonical)})"
    left = _format(expr.left, canonical=canonical)
    right = _format(expr.right, canonical=canonical)
    if canonical and expr.op in ("add", "mul") and right < left:
        left, right = right, left
    return f"({left} {_SYMBOLS[expr.op]} {right})"


def expression_fingerprint(expr: Expr) -> str:
    """Stable 16-hex-digit hash of the canonical formula string.

    The canonical string uses full-precision constants and orders the operands of the
    commutative ``add`` and ``mul``, so ``x0 + x1`` and ``x1 + x0`` share a fingerprint.
    """
    canonical = _format(expr, canonical=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


Path = tuple[int, ...]


def _subtrees(expr: Expr, path: Path = ()) -> list[tuple[Path, Expr]]:
    out: list[tuple[Path, Expr]] = [(path, expr)]
    for i, child in enumerate(_children(expr)):
        out.extend(_subtrees(child, (*path, i)))
    return out


def _get(expr: Expr, path: Path) -> Expr:
    for step in path:
        expr = _children(expr)[step]
    return expr


def _replace(expr: Expr, path: Path, new: Expr) -> Expr:
    if not path:
        return new
    head, rest = path[0], path[1:]
    if isinstance(expr, Unary):
        return Unary(expr.op, _replace(expr.child, rest, new))
    assert isinstance(expr, Binary)
    if head == 0:
        return Binary(expr.op, _replace(expr.left, rest, new), expr.right)
    return Binary(expr.op, expr.left, _replace(expr.right, rest, new))


def _has_var(expr: Expr) -> bool:
    return isinstance(expr, Var) or any(_has_var(c) for c in _children(expr))


def _rank(values: FloatArray) -> FloatArray:
    """Average ranks (0-based), ties sharing the mean of their positions."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    upper = np.cumsum(counts) - 1.0
    ranks: FloatArray = (upper - (counts - 1) / 2.0)[inverse]
    return ranks


def _abs_corr(left: FloatArray, right: FloatArray) -> float:
    lc = left - left.mean()
    rc = right - right.mean()
    denom = math.sqrt(float(np.sum(lc * lc)) * float(np.sum(rc * rc)))
    return min(abs(float(np.sum(lc * rc)) / denom), 1.0)


def _check_int(value: int, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


class SymbolicRegressor:
    """Evolve a formula ``f(X) ~ y`` by genetic programming.

    Ramped half-and-half initialisation, tournament selection, subtree crossover, subtree /
    point / hoist mutation, and elitism (the best formula always survives). Each individual
    is scored as ``loss + parsimony * size`` and lower is better everywhere (``best_fitness_``,
    ``history_``, ``hall_of_fame``):

    - ``"mse"``: mean squared error.
    - ``"pearson"`` / ``"spearman"``: ``1 - |correlation|`` (rank correlation for spearman),
      so a perfect positive or negative relation scores 0; useful when only the ordering or
      direction of a signal matters, not its scale.

    Formulas with no feature or a numerically constant output get ``inf``. ``early_stop``
    halts once the best fitness is at or below that value. ``function_set`` restricts the
    operators (default: all of ``BINARY_OPS`` and ``UNARY_OPS``).
    """

    def __init__(
        self,
        population_size: int = 500,
        generations: int = 30,
        tournament_size: int = 7,
        max_depth: int = 6,
        parsimony: float = 0.001,
        p_crossover: float = 0.7,
        p_subtree_mutation: float = 0.1,
        p_point_mutation: float = 0.1,
        p_hoist: float = 0.05,
        fitness: Fitness = "mse",
        seed: int = 0,
        feature_names: Sequence[str] | None = None,
        early_stop: float | None = None,
        *,
        function_set: Sequence[str] | None = None,
    ) -> None:
        self.population_size = _check_int(population_size, "population_size", 2)
        self.generations = _check_int(generations, "generations", 1)
        self.tournament_size = _check_int(tournament_size, "tournament_size", 1)
        if tournament_size > population_size:
            raise ValueError("tournament_size must not exceed population_size")
        self.max_depth = _check_int(max_depth, "max_depth", 1)
        if not math.isfinite(float(parsimony)) or parsimony < 0:
            raise ValueError("parsimony must be finite and >= 0")
        probs = (p_crossover, p_subtree_mutation, p_point_mutation, p_hoist)
        if any(not math.isfinite(float(p)) or p < 0 or p > 1 for p in probs):
            raise ValueError("operator probabilities must lie in [0, 1]")
        if sum(probs) > 1.0 + 1e-12:
            raise ValueError("operator probabilities must sum to at most 1")
        if fitness not in ("mse", "pearson", "spearman"):
            raise ValueError("fitness must be 'mse', 'pearson' or 'spearman'")
        if early_stop is not None and not math.isfinite(float(early_stop)):
            raise ValueError("early_stop must be finite or None")
        functions = (
            list(BINARY_OPS) + list(UNARY_OPS) if function_set is None else list(function_set)
        )
        if not functions or any(f not in BINARY_OPS and f not in UNARY_OPS for f in functions):
            raise ValueError("function_set must be a non-empty subset of the known operators")
        self.parsimony = float(parsimony)
        self.p_crossover, self.p_subtree_mutation, self.p_point_mutation, self.p_hoist = (
            float(p) for p in probs
        )
        self.fitness: Fitness = fitness
        self.seed = seed
        self.feature_names = None if feature_names is None else list(feature_names)
        self.early_stop = None if early_stop is None else float(early_stop)
        self._unary = [f for f in functions if f in UNARY_OPS]
        self._binary = [f for f in functions if f in BINARY_OPS]
        self._rng = np.random.default_rng(seed)
        self._n_features = 0
        self._best: Expr | None = None
        self._best_fitness = math.inf
        self._hof: dict[str, tuple[Expr, float]] = {}
        self.history_: list[float] = []

    # -- random trees ------------------------------------------------------------------

    def _terminal(self) -> Expr:
        if self._rng.random() < _VAR_PROB:
            i = int(self._rng.integers(self._n_features))
            name = self.feature_names[i] if self.feature_names is not None else ""
            return Var(i, name)
        return Const(round(float(self._rng.uniform(-1.0, 1.0)), 3))

    def _random_tree(self, depth: int, *, full: bool) -> Expr:
        if depth <= 1 or (not full and self._rng.random() < _TERMINAL_PROB):
            return self._terminal()
        n_ops = len(self._unary) + len(self._binary)
        k = int(self._rng.integers(n_ops))
        if k < len(self._unary):
            return Unary(self._unary[k], self._random_tree(depth - 1, full=full))
        op = self._binary[k - len(self._unary)]
        left = self._random_tree(depth - 1, full=full)
        return Binary(op, left, self._random_tree(depth - 1, full=full))

    def _initial_population(self) -> list[Expr]:
        low = min(2, self.max_depth)
        span = self.max_depth - low + 1
        return [
            self._random_tree(low + (i // 2) % span, full=i % 2 == 0)
            for i in range(self.population_size)
        ]

    # -- genetic operators -------------------------------------------------------------

    def _pick(self, expr: Expr) -> Path:
        subs = _subtrees(expr)
        functions = [p for p, node in subs if isinstance(node, Unary | Binary)]
        if functions and self._rng.random() < _FUNCTION_PICK_PROB:
            return functions[int(self._rng.integers(len(functions)))]
        return subs[int(self._rng.integers(len(subs)))][0]

    def _crossover(self, parent: Expr, donor: Expr) -> Expr:
        child = _replace(parent, self._pick(parent), _get(donor, self._pick(donor)))
        return child if _depth(child) <= self.max_depth else parent

    def _subtree_mutation(self, parent: Expr) -> Expr:
        path = self._pick(parent)
        room = self.max_depth - len(path)
        new = self._random_tree(int(self._rng.integers(1, room + 1)), full=False)
        return _replace(parent, path, new)

    def _point_mutation(self, parent: Expr) -> Expr:
        subs = _subtrees(parent)
        path, node = subs[int(self._rng.integers(len(subs)))]
        new: Expr
        if isinstance(node, Unary):
            new = Unary(self._unary[int(self._rng.integers(len(self._unary)))], node.child)
        elif isinstance(node, Binary):
            op = self._binary[int(self._rng.integers(len(self._binary)))]
            new = Binary(op, node.left, node.right)
        else:
            new = self._terminal()
        return _replace(parent, path, new)

    def _hoist(self, parent: Expr) -> Expr:
        path = self._pick(parent)
        sub = _get(parent, path)
        return _replace(parent, path, _get(sub, self._pick(sub)))

    def _tournament(self, fits: FloatArray) -> int:
        entrants = self._rng.integers(0, fits.size, size=self.tournament_size)
        return int(entrants[int(np.argmin(fits[entrants]))])

    def _offspring(self, population: list[Expr], fits: FloatArray) -> Expr:
        parent = population[self._tournament(fits)]
        r = self._rng.random()
        edge = self.p_crossover
        if r < edge:
            return self._crossover(parent, population[self._tournament(fits)])
        edge += self.p_subtree_mutation
        if r < edge:
            return self._subtree_mutation(parent)
        edge += self.p_point_mutation
        if r < edge:
            return self._point_mutation(parent)
        edge += self.p_hoist
        if r < edge:
            return self._hoist(parent)
        return parent

    # -- fitness -----------------------------------------------------------------------

    def _score(self, expr: Expr, x: FloatArray, y: FloatArray, y_rank: FloatArray) -> float:
        if not _has_var(expr):
            return math.inf
        with np.errstate(all="ignore"):
            pred = _evaluate(expr, x)
        if float(np.ptp(pred)) < 1e-12:
            return math.inf
        if self.fitness == "mse":
            loss = float(np.mean((pred - y) ** 2))
        elif self.fitness == "pearson":
            loss = 1.0 - _abs_corr(pred, y)
        else:
            loss = 1.0 - _abs_corr(_rank(pred), y_rank)
        return loss + self.parsimony * _size(expr)

    # -- public API --------------------------------------------------------------------

    def fit(self, X: ArrayLike, y: ArrayLike) -> SymbolicRegressor:
        """Evolve formulas on ``X`` (n_samples, n_features) against target ``y``."""
        x = _as_matrix(X)
        target = np.asarray(y, dtype=np.float64)
        if target.ndim != 1 or target.size != x.shape[0]:
            raise ValueError("y must be 1-D with one value per row of X")
        if target.size < 2 or not np.isfinite(target).all():
            raise ValueError("y must hold at least 2 finite values")
        if self.fitness != "mse" and float(np.ptp(target)) == 0.0:
            raise ValueError("correlation fitness needs a non-constant y")
        if self.feature_names is not None and len(self.feature_names) != x.shape[1]:
            raise ValueError("feature_names must have one name per column of X")
        self._rng = np.random.default_rng(self.seed)
        self._n_features = x.shape[1]
        self._hof = {}
        self.history_ = []
        y_rank = _rank(target)
        cache: dict[Expr, float] = {}

        def score_all(population: list[Expr]) -> FloatArray:
            out = np.empty(len(population))
            for i, expr in enumerate(population):
                if expr not in cache:
                    cache[expr] = self._score(expr, x, target, y_rank)
                out[i] = cache[expr]
            return out

        population = self._initial_population()
        fits = score_all(population)
        for generation in range(self.generations):
            for expr, fit in zip(population, fits, strict=True):
                key = expression_fingerprint(expr)
                if math.isfinite(fit) and (key not in self._hof or fit < self._hof[key][1]):
                    self._hof[key] = (expr, float(fit))
            best = int(np.argmin(fits))
            self._best, self._best_fitness = population[best], float(fits[best])
            self.history_.append(self._best_fitness)
            done = self.early_stop is not None and self._best_fitness <= self.early_stop
            if done or generation == self.generations - 1:
                break
            elite = population[best]
            population = [elite] + [
                self._offspring(population, fits) for _ in range(self.population_size - 1)
            ]
            fits = score_all(population)
        return self

    def _fitted(self) -> Expr:
        if self._best is None:
            raise ValueError("SymbolicRegressor must be fitted first")
        return self._best

    @property
    def best_(self) -> Expr:
        """Best formula found (lowest penalised fitness)."""
        return self._fitted()

    @property
    def best_fitness_(self) -> float:
        """Penalised fitness of ``best_`` (lower is better)."""
        self._fitted()
        return self._best_fitness

    def predict(self, X: ArrayLike) -> FloatArray:
        """Evaluate ``best_`` on new rows."""
        best = self._fitted()
        x = _as_matrix(X)
        if x.shape[1] != self._n_features:
            raise ValueError("X has a different number of columns than the training data")
        return best.evaluate(x)

    def hall_of_fame(self, k: int = 10) -> list[tuple[Expr, float]]:
        """Up to ``k`` distinct formulas (by fingerprint) seen during the run, best first."""
        self._fitted()
        _check_int(k, "k", 1)
        ranked = sorted(self._hof.values(), key=lambda item: (item[1], _size(item[0])))
        return ranked[:k]
