"""Neural architecture search for small MLP forecasters: aging evolution and random search.

* ``SearchSpace`` lists the choices: number of hidden layers, widths, activation, dropout and
  learning rate. ``sample(rng)`` draws an ``Architecture`` uniformly; ``mutate(arch, rng)``
  changes exactly one decision (add or drop a layer, resize one layer, or swap the
  activation, dropout or learning rate) and always returns a different architecture when the
  space allows one.
* ``build_mlp_forecaster(arch, input_size, lookback)`` builds the module. It follows the
  forecaster contract of ``forecasting.deep_forecast``: ``forward(x)`` maps
  ``(batch, lookback, input_size)`` to a ``(batch,)`` one-step forecast, so
  ``architecture_spec(arch)`` plugs the winner into ``ModelSpec`` / ``train_deep``.
* ``evolutionary_nas`` is regularised ("aging") evolution (Real, Aggarwal, Huang and Le, 2019,
  "Regularized Evolution for Image Classifier Architecture Search"): seed a queue of
  ``population`` random architectures; then for each of ``generations`` cycles draw
  ``sample_size`` members at random, mutate the best of them, train and score the child, push
  it onto the queue and drop the oldest member (not the worst). Aging favours architectures
  that keep scoring well when retrained, rather than one lucky run.
* ``random_search_nas`` is the baseline the paper (and Li and Talwalkar, 2019) insist on.

Every candidate is trained briefly (``epochs`` passes of Adam on MSE) and scored on the
validation MSE only. The search never sees a test set: keep one aside and score the final
architecture on it once. ``max_params`` caps the parameter count of every candidate.

Research only: nothing here sizes or sends orders.
"""

from __future__ import annotations

import itertools
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - optional dependency
    raise RuntimeError(
        "PyTorch is required for quant_os_core.rl.nas; install quant-os[dl]"
    ) from exc

from quant_os_core.forecasting.deep_forecast import ModelSpec

__all__ = [
    "ACTIVATIONS",
    "Architecture",
    "MLPForecaster",
    "NASRecord",
    "NASResult",
    "SearchSpace",
    "architecture_spec",
    "build_mlp_forecaster",
    "evaluate_architecture",
    "evolutionary_nas",
    "parameter_count",
    "random_search_nas",
]

ACTIVATIONS: dict[str, type[Any]] = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
}
_MAX_TRIES = 200


@dataclass(frozen=True, slots=True)
class Architecture:
    widths: tuple[int, ...]  # hidden widths, one per layer (may be empty: a linear model)
    activation: str = "relu"
    dropout: float = 0.0
    learning_rate: float = 3e-3

    @property
    def depth(self) -> int:
        return len(self.widths)


@dataclass(frozen=True, slots=True)
class SearchSpace:
    layer_counts: tuple[int, ...] = (1, 2, 3)
    widths: tuple[int, ...] = (8, 16, 32, 64)
    activations: tuple[str, ...] = ("relu", "tanh", "gelu")
    dropouts: tuple[float, ...] = (0.0, 0.1, 0.2)
    learning_rates: tuple[float, ...] = (1e-3, 3e-3, 1e-2)

    def __post_init__(self) -> None:
        options = (
            self.layer_counts,
            self.widths,
            self.activations,
            self.dropouts,
            self.learning_rates,
        )
        if any(len(o) == 0 for o in options):
            raise ValueError("every search-space dimension needs at least one option")
        if min(self.layer_counts) < 0 or min(self.widths) < 1:
            raise ValueError("layer counts must be >= 0 and widths >= 1")
        if any(a not in ACTIVATIONS for a in self.activations):
            raise ValueError(f"activations must be among {sorted(ACTIVATIONS)}")
        if any(not 0.0 <= d < 1.0 for d in self.dropouts):
            raise ValueError("dropouts must be in [0, 1)")
        if any(lr <= 0 for lr in self.learning_rates):
            raise ValueError("learning rates must be > 0")

    def contains(self, arch: Architecture) -> bool:
        return (
            arch.depth in self.layer_counts
            and all(w in self.widths for w in arch.widths)
            and arch.activation in self.activations
            and arch.dropout in self.dropouts
            and arch.learning_rate in self.learning_rates
        )

    def sample(self, rng: np.random.Generator) -> Architecture:
        depth = int(rng.choice(self.layer_counts))
        return Architecture(
            widths=tuple(int(rng.choice(self.widths)) for _ in range(depth)),
            activation=str(rng.choice(self.activations)),
            dropout=float(rng.choice(self.dropouts)),
            learning_rate=float(rng.choice(self.learning_rates)),
        )

    def _moves(self, arch: Architecture) -> list[str]:
        moves: list[str] = []
        if any(c > arch.depth for c in self.layer_counts):
            moves.append("add")
        if any(c < arch.depth for c in self.layer_counts):
            moves.append("drop")
        if arch.depth and len(self.widths) > 1:
            moves.append("width")
        if len(self.activations) > 1:
            moves.append("activation")
        if len(self.dropouts) > 1:
            moves.append("dropout")
        if len(self.learning_rates) > 1:
            moves.append("learning_rate")
        return moves

    def mutate(self, arch: Architecture, rng: np.random.Generator) -> Architecture:
        """Change one decision of ``arch``; returns ``arch`` itself only if nothing can move."""

        if not self.contains(arch):
            raise ValueError("architecture is not in this search space")
        moves = self._moves(arch)
        if not moves:
            return arch
        move = str(rng.choice(moves))
        widths = list(arch.widths)
        if move == "add":
            target = int(rng.choice([c for c in self.layer_counts if c > arch.depth]))
            while len(widths) < target:
                widths.insert(int(rng.integers(0, len(widths) + 1)), int(rng.choice(self.widths)))
            return Architecture(tuple(widths), arch.activation, arch.dropout, arch.learning_rate)
        if move == "drop":
            target = int(rng.choice([c for c in self.layer_counts if c < arch.depth]))
            while len(widths) > target:
                widths.pop(int(rng.integers(0, len(widths))))
            return Architecture(tuple(widths), arch.activation, arch.dropout, arch.learning_rate)
        if move == "width":
            i = int(rng.integers(0, len(widths)))
            widths[i] = int(rng.choice([w for w in self.widths if w != widths[i]]))
            return Architecture(tuple(widths), arch.activation, arch.dropout, arch.learning_rate)
        if move == "activation":
            act = str(rng.choice([a for a in self.activations if a != arch.activation]))
            return Architecture(arch.widths, act, arch.dropout, arch.learning_rate)
        if move == "dropout":
            drop = float(rng.choice([d for d in self.dropouts if d != arch.dropout]))
            return Architecture(arch.widths, arch.activation, drop, arch.learning_rate)
        lr = float(rng.choice([r for r in self.learning_rates if r != arch.learning_rate]))
        return Architecture(arch.widths, arch.activation, arch.dropout, lr)


def parameter_count(arch: Architecture, input_size: int, lookback: int) -> int:
    """Trainable parameters of ``build_mlp_forecaster(arch, input_size, lookback)``."""

    sizes = [input_size * lookback, *arch.widths, 1]
    return sum(a * b + b for a, b in itertools.pairwise(sizes))


class MLPForecaster(nn.Module):
    """Flatten the window, apply ``Linear -> activation -> Dropout`` per hidden layer, then
    a linear head to one value."""

    def __init__(self, arch: Architecture, input_size: int, lookback: int) -> None:
        super().__init__()
        if input_size < 1 or lookback < 1:
            raise ValueError("input_size and lookback must be >= 1")
        if arch.activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation {arch.activation!r}")
        if min(arch.widths, default=1) < 1 or not 0.0 <= arch.dropout < 1.0:
            raise ValueError("widths must be >= 1 and dropout in [0, 1)")
        self.input_size = input_size
        self.lookback = lookback
        self.arch = arch
        layers: list[nn.Module] = []
        size = input_size * lookback
        for width in arch.widths:
            layers += [nn.Linear(size, width), ACTIVATIONS[arch.activation]()]
            if arch.dropout > 0:
                layers.append(nn.Dropout(arch.dropout))
            size = width
        layers.append(nn.Linear(size, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or x.shape[1] != self.lookback or x.shape[2] != self.input_size:
            raise ValueError(
                f"expected input shaped (batch, {self.lookback}, {self.input_size}), "
                f"got {tuple(x.shape)}"
            )
        return self.net(x.flatten(1)).squeeze(-1)


def build_mlp_forecaster(arch: Architecture, input_size: int, lookback: int) -> nn.Module:
    return MLPForecaster(arch, input_size, lookback)


def architecture_spec(arch: Architecture, name: str | None = None) -> ModelSpec:
    """Wrap ``arch`` as a ``ModelSpec`` for ``forecasting.deep_forecast.train_deep``."""

    label = name or f"MLP-{'x'.join(map(str, arch.widths)) or 'linear'}-{arch.activation}"
    return ModelSpec(label, lambda c, lookback: MLPForecaster(arch, c, lookback))


# ---------------------------------------------------------------- training and scoring


@dataclass(frozen=True, slots=True)
class NASRecord:
    step: int  # evaluation order, 0-based
    arch: Architecture
    val_mse: float
    n_params: int


@dataclass(frozen=True, slots=True)
class NASResult:
    best: Architecture
    best_val_mse: float
    history: tuple[NASRecord, ...] = field(default_factory=tuple)


def _as_data(x: npt.ArrayLike, y: npt.ArrayLike, name: str) -> tuple[torch.Tensor, torch.Tensor]:
    xa = np.asarray(x, dtype=np.float32)
    ya = np.asarray(y, dtype=np.float32).reshape(-1)
    if xa.ndim != 3 or xa.shape[0] == 0:
        raise ValueError(f"x_{name} must be a non-empty (n, lookback, input_size) array")
    if ya.shape[0] != xa.shape[0]:
        raise ValueError(f"y_{name} must have one target per window of x_{name}")
    if not (np.isfinite(xa).all() and np.isfinite(ya).all()):
        raise ValueError(f"x_{name} and y_{name} must be finite")
    return torch.from_numpy(xa), torch.from_numpy(ya)


def _train_score(
    arch: Architecture,
    data: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    epochs: int,
    batch_size: int,
    seed: int,
) -> tuple[nn.Module, float]:
    x_tr, y_tr, x_va, y_va = data
    torch.manual_seed(seed)
    model = MLPForecaster(arch, x_tr.shape[2], x_tr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=arch.learning_rate)
    gen = torch.Generator().manual_seed(seed)
    loss_fn = nn.MSELoss()
    for _ in range(epochs):
        model.train()
        order = torch.randperm(x_tr.shape[0], generator=gen)
        for start in range(0, x_tr.shape[0], batch_size):
            idx = order[start : start + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(x_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        mse = float(loss_fn(model(x_va), y_va))
    return model, mse if np.isfinite(mse) else float("inf")


def _check_search(
    epochs: int, batch_size: int, max_params: int | None, x_train: Any, x_val: Any
) -> tuple[int, int]:
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be >= 1")
    if max_params is not None and max_params < 1:
        raise ValueError("max_params must be >= 1")
    if x_train.shape[1:] != x_val.shape[1:]:
        raise ValueError("train and validation windows must have the same shape")
    return int(x_train.shape[2]), int(x_train.shape[1])


def evaluate_architecture(
    arch: Architecture,
    x_train: npt.ArrayLike,
    y_train: npt.ArrayLike,
    x_val: npt.ArrayLike,
    y_val: npt.ArrayLike,
    *,
    epochs: int = 5,
    batch_size: int = 64,
    seed: int = 0,
) -> tuple[nn.Module, float]:
    """Train ``arch`` briefly on the training windows; return ``(model, validation MSE)``."""

    x_tr, y_tr = _as_data(x_train, y_train, "train")
    x_va, y_va = _as_data(x_val, y_val, "val")
    _check_search(epochs, batch_size, None, x_tr, x_va)
    return _train_score(arch, (x_tr, y_tr, x_va, y_va), epochs, batch_size, seed)


class _Search:
    """Shared bookkeeping: budget-respecting sampling, scoring and history."""

    def __init__(
        self,
        space: SearchSpace,
        data: tuple[npt.ArrayLike, npt.ArrayLike, npt.ArrayLike, npt.ArrayLike],
        epochs: int,
        batch_size: int,
        max_params: int | None,
        seed: int,
    ) -> None:
        x_tr, y_tr = _as_data(data[0], data[1], "train")
        x_va, y_va = _as_data(data[2], data[3], "val")
        self.input_size, self.lookback = _check_search(epochs, batch_size, max_params, x_tr, x_va)
        self.space = space
        self.data = (x_tr, y_tr, x_va, y_va)
        self.epochs = epochs
        self.batch_size = batch_size
        self.max_params = max_params
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.history: list[NASRecord] = []

    def fits(self, arch: Architecture) -> bool:
        n = parameter_count(arch, self.input_size, self.lookback)
        return self.max_params is None or n <= self.max_params

    def sample(self) -> Architecture:
        for _ in range(_MAX_TRIES):
            arch = self.space.sample(self.rng)
            if self.fits(arch):
                return arch
        raise ValueError("could not sample an architecture within max_params; raise the budget")

    def mutate(self, arch: Architecture) -> Architecture:
        for _ in range(_MAX_TRIES):
            child = self.space.mutate(arch, self.rng)
            if self.fits(child):
                return child
        return self.sample()  # pragma: no cover - every mutation broke the budget

    def score(self, arch: Architecture) -> NASRecord:
        step = len(self.history)
        _, mse = _train_score(arch, self.data, self.epochs, self.batch_size, self.seed + step)
        record = NASRecord(step, arch, mse, parameter_count(arch, self.input_size, self.lookback))
        self.history.append(record)
        return record

    def result(self) -> NASResult:
        best = min(self.history, key=lambda r: (r.val_mse, r.step))
        return NASResult(best.arch, best.val_mse, tuple(self.history))


def evolutionary_nas(
    space: SearchSpace,
    x_train: npt.ArrayLike,
    y_train: npt.ArrayLike,
    x_val: npt.ArrayLike,
    y_val: npt.ArrayLike,
    population: int = 8,
    generations: int = 16,
    epochs: int = 5,
    seed: int = 0,
    *,
    sample_size: int = 3,
    batch_size: int = 64,
    max_params: int | None = None,
) -> NASResult:
    """Regularised (aging) evolution: ``population + generations`` trained candidates."""

    if population < 2 or generations < 0:
        raise ValueError("population must be >= 2 and generations >= 0")
    if not 1 <= sample_size <= population:
        raise ValueError("sample_size must be in [1, population]")
    search = _Search(space, (x_train, y_train, x_val, y_val), epochs, batch_size, max_params, seed)
    queue: deque[NASRecord] = deque()
    while len(queue) < population:
        queue.append(search.score(search.sample()))
    for _ in range(generations):
        picks = search.rng.choice(len(queue), size=sample_size, replace=False)
        parent = min((queue[int(i)] for i in picks), key=lambda r: (r.val_mse, r.step))
        queue.append(search.score(search.mutate(parent.arch)))
        queue.popleft()  # age out the oldest, whatever its score
    return search.result()


def random_search_nas(
    space: SearchSpace,
    x_train: npt.ArrayLike,
    y_train: npt.ArrayLike,
    x_val: npt.ArrayLike,
    y_val: npt.ArrayLike,
    n_samples: int = 16,
    epochs: int = 5,
    seed: int = 0,
    *,
    batch_size: int = 64,
    max_params: int | None = None,
) -> NASResult:
    """Baseline: train ``n_samples`` independently sampled architectures, keep the best."""

    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    search = _Search(space, (x_train, y_train, x_val, y_val), epochs, batch_size, max_params, seed)
    for _ in range(n_samples):
        search.score(search.sample())
    return search.result()
