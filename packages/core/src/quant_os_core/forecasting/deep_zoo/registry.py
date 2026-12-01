"""One place to list every deep-zoo forecaster as a ``ModelSpec`` for the walk-forward harness.

``zoo_specs()`` returns builders for every single-series model that follows the contract
``forward(x: (B, lookback, C)) -> (B,)``, so ``deep_forecast.walk_forward_deep`` and
``compare_forecasters`` can judge them against the naive, AR, EWMA and GARCH baselines.
Panel models (graph, 3-D CNN) and DeepLOB take other input shapes and are not listed.

``train_nll`` trains a probabilistic model on its own proper loss (``model.nll``), because the
standard harness fits the mean with MSE only.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import torch

from quant_os_core.forecasting.deep_forecast import ModelSpec
from quant_os_core.forecasting.deep_zoo.attention import (
    TemporalFusionTransformer,
    TimeMixer,
    TimesNet,
)
from quant_os_core.forecasting.deep_zoo.mlp import (
    KANForecaster,
    MixtureOfExperts,
    MultiTaskForecaster,
    NHiTS,
)
from quant_os_core.forecasting.deep_zoo.probabilistic import (
    BayesianMLPForecaster,
    DeepAR,
    DiffusionForecaster,
    MCDropoutForecaster,
    NeuralODEForecaster,
)
from quant_os_core.forecasting.deep_zoo.structured import CNN1DForecaster, CNN2DForecaster

_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec("TFT", lambda c, lookback: TemporalFusionTransformer(c, lookback)),
    ModelSpec("TimesNet", lambda c, lookback: TimesNet(c, lookback)),
    ModelSpec("TimeMixer", lambda c, lookback: TimeMixer(c, lookback)),
    ModelSpec("N-HiTS", lambda c, lookback: NHiTS(c, lookback)),
    ModelSpec("KAN", lambda c, lookback: KANForecaster(c, lookback)),
    ModelSpec("MoE", lambda c, lookback: MixtureOfExperts(c, lookback)),
    ModelSpec("MultiTask", lambda c, lookback: MultiTaskForecaster(c, lookback)),
    ModelSpec("DeepAR", lambda c, lookback: DeepAR(c, lookback)),
    ModelSpec("BayesMLP", lambda c, lookback: BayesianMLPForecaster(c, lookback)),
    ModelSpec("MCDropout", lambda c, lookback: MCDropoutForecaster(c, lookback)),
    ModelSpec("Diffusion", lambda c, lookback: DiffusionForecaster(c, lookback)),
    ModelSpec("NeuralODE", lambda c, lookback: NeuralODEForecaster(c, lookback)),
    ModelSpec("CNN1D", lambda c, lookback: CNN1DForecaster(c, lookback)),
    ModelSpec("CNN2D-GAF", lambda c, lookback: CNN2DForecaster(c, lookback)),
)


def zoo_specs(names: Sequence[str] | None = None) -> tuple[ModelSpec, ...]:
    """All single-series zoo specs, or the named subset (in the order given)."""
    if names is None:
        return _SPECS
    by_name = {spec.name: spec for spec in _SPECS}
    unknown = [n for n in names if n not in by_name]
    if unknown:
        raise ValueError(f"unknown zoo models: {unknown}; known: {sorted(by_name)}")
    return tuple(by_name[n] for n in names)


def train_nll(
    model: torch.nn.Module,
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    *,
    epochs: int = 50,
    lr: float = 3e-3,
    batch_size: int = 128,
    seed: int = 0,
) -> list[float]:
    """Fit a model that defines ``nll(x, y)`` on that loss; returns the mean loss per epoch.

    Inputs should already be scaled on training rows only (as ``train_deep`` does).
    """
    nll = getattr(model, "nll", None)
    if not callable(nll):
        raise ValueError("model has no nll(x, y) method; use deep_forecast.train_deep")
    if epochs < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("epochs and batch_size must be >= 1 and lr > 0")
    features = torch.as_tensor(np.asarray(x, dtype=np.float32))
    labels = torch.as_tensor(np.asarray(y, dtype=np.float32))
    if features.ndim != 3 or labels.shape != (features.shape[0],):
        raise ValueError("x must be [n, lookback, channels] and y must have n values")
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history: list[float] = []
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(features.shape[0], generator=order)
        total, batches = 0.0, 0
        for start in range(0, features.shape[0], batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            loss = nll(features[idx], labels[idx])
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
            batches += 1
        history.append(total / batches)
    model.eval()
    return history
