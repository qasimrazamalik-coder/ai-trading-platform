"""MLP-family forecasters for the deep zoo: N-HiTS, KAN, mixture of experts and multi-task.

Every forecaster follows the zoo contract so it plugs into ``ModelSpec`` / ``train_deep``:
the constructor takes ``(input_size, lookback, ...)`` and ``forward(x)`` maps a float tensor
shaped ``(batch, lookback, input_size)`` to a ``(batch,)`` one-step point forecast. Defaults
are small (CPU, well under 50k parameters at ``input_size=2, lookback=20``).

* ``NHiTS`` (Challu et al., 2023): stacks of MLP blocks. Each stack max-pools the input at its
  own rate, the MLP emits backcast and forecast coefficients at a reduced time resolution, and
  linear interpolation lifts them back to full resolution. Blocks are doubly residual: the
  backcast is subtracted from the running input, the forecasts are summed.
* ``KANLayer`` / ``KANForecaster`` (Liu et al., 2024): Kolmogorov-Arnold layers, where every
  edge carries its own learnable univariate function. We use the Gaussian radial-basis
  variant ("FastKAN", Li 2024) instead of B-splines: on a fixed grid, a sum of Gaussian bumps
  approximates a third-order B-spline basis closely, and it is cheaper and simpler to
  differentiate. Each edge is ``w_b * silu(x) + sum_g c_g * exp(-((u - g) / h) ** 2)``, where
  ``u`` is the layer-normalised input.
* ``MixtureOfExperts``: a GRU encoder, small MLP experts and a softmax gate with noisy top-k
  routing (Shazeer et al., 2017). After each forward ``aux_loss`` holds the load-balancing
  loss (squared coefficient of variation of expert importance and load) and ``last_gate`` the
  ``(batch, n_experts)`` routing weights.
* ``MultiTaskForecaster`` with ``UncertaintyWeightedLoss`` (Kendall, Gal and Cipolla, 2018):
  a shared GRU trunk with K heads; task 0 is the contract forecast. The loss learns one
  log-variance per task so noisier tasks get a smaller weight.

All four are reimplemented from the papers. Research only: nothing here sizes or sends orders.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover - optional dependency
    raise RuntimeError(
        "PyTorch is required for quant_os_core.forecasting.deep_zoo.mlp; install quant-os[dl]"
    ) from exc

__all__ = [
    "KANForecaster",
    "KANLayer",
    "MixtureOfExperts",
    "MultiTaskForecaster",
    "NHiTS",
    "UncertaintyWeightedLoss",
]


def _check_window(x: torch.Tensor, lookback: int, input_size: int) -> None:
    if x.dim() != 3 or x.shape[1] != lookback or x.shape[2] != input_size:
        raise ValueError(
            f"expected input shaped (batch, {lookback}, {input_size}), got {tuple(x.shape)}"
        )


def _mlp(size_in: int, hidden: int, layers: int) -> nn.Sequential:
    stack: list[nn.Module] = []
    size = size_in
    for _ in range(layers):
        stack += [nn.Linear(size, hidden), nn.ReLU()]
        size = hidden
    return nn.Sequential(*stack)


# ---------------------------------------------------------------- N-HiTS


def _interpolate(coefficients: torch.Tensor, size: int) -> torch.Tensor:
    """Linearly interpolate ``(batch, channels, n)`` coefficients to ``(batch, channels, size)``.

    With a single coefficient the result is that value held constant over ``size`` steps.
    """

    if coefficients.shape[-1] == size:
        return coefficients
    return F.interpolate(coefficients, size=size, mode="linear", align_corners=True)


class _NHiTSBlock(nn.Module):
    def __init__(
        self,
        input_size: int,
        lookback: int,
        horizon: int,
        pool_kernel: int,
        downsample: int,
        hidden: int,
        layers: int,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.lookback = lookback
        self.horizon = horizon
        self.pool = nn.MaxPool1d(pool_kernel, stride=pool_kernel, ceil_mode=True)
        pooled = math.ceil(lookback / pool_kernel) * input_size
        self.n_back = max(1, math.ceil(lookback / downsample))
        self.n_fore = max(1, math.ceil(horizon / downsample))
        self.body = _mlp(pooled, hidden, layers)
        self.backcast = nn.Linear(hidden, input_size * self.n_back)
        self.forecast = nn.Linear(hidden, self.n_fore)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (batch, channels, lookback)
        batch = x.shape[0]
        h: torch.Tensor = self.body(self.pool(x).flatten(1))
        theta_b = self.backcast(h).view(batch, self.input_size, self.n_back)
        theta_f = self.forecast(h).view(batch, 1, self.n_fore)
        back = _interpolate(theta_b, self.lookback)
        fore = _interpolate(theta_f, self.horizon).squeeze(1)
        return back, fore


class NHiTS(nn.Module):
    """N-HiTS: multi-rate pooling, coefficient interpolation and doubly residual stacks.

    Stack ``s`` max-pools the window with kernel ``pool_kernels[s]`` and predicts
    ``ceil(horizon / downsample[s])`` forecast coefficients (and
    ``ceil(lookback / downsample[s])`` backcast coefficients per channel), which linear
    interpolation spreads over the full horizon (lookback). Coarse stacks therefore model
    slow components and fine stacks the rest.

    One-step degeneration: with ``horizon=1`` every stack emits a single forecast coefficient,
    so the hierarchical interpolation is the identity and each block's forecast head is a
    plain linear projection. The multi-rate pooling and the interpolated backcasts still
    differ per stack. Set ``horizon > 1`` to train the full hierarchy; ``forward`` returns
    step 1 of ``forecast_horizon``.
    """

    def __init__(
        self,
        input_size: int,
        lookback: int,
        horizon: int = 1,
        pool_kernels: Sequence[int] = (4, 2, 1),
        downsample: Sequence[int] = (4, 2, 1),
        blocks_per_stack: int = 1,
        hidden: int = 32,
        layers: int = 2,
    ) -> None:
        super().__init__()
        if min(input_size, lookback, horizon, blocks_per_stack, hidden, layers) < 1:
            raise ValueError(
                "input_size, lookback, horizon, blocks_per_stack, hidden and layers must be >= 1"
            )
        if len(pool_kernels) == 0 or len(pool_kernels) != len(downsample):
            raise ValueError("pool_kernels and downsample must be non-empty and the same length")
        if min(*pool_kernels, *downsample) < 1 or max(pool_kernels) > lookback:
            raise ValueError("pool kernels must lie in [1, lookback] and downsample rates >= 1")
        self.input_size = input_size
        self.lookback = lookback
        self.horizon = horizon
        self.blocks = nn.ModuleList(
            _NHiTSBlock(input_size, lookback, horizon, kernel, rate, hidden, layers)
            for kernel, rate in zip(pool_kernels, downsample, strict=True)
            for _ in range(blocks_per_stack)
        )

    def forecast_horizon(self, x: torch.Tensor) -> torch.Tensor:
        """Forecast all ``horizon`` steps: ``(batch, horizon)``."""

        _check_window(x, self.lookback, self.input_size)
        residual = x.transpose(1, 2)
        total = torch.zeros(x.shape[0], self.horizon, dtype=x.dtype, device=x.device)
        for block in self.blocks:
            back, fore = block(residual)
            residual = residual - back
            total = total + fore
        return total

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forecast_horizon(x)[:, 0]


# ---------------------------------------------------------------- KAN


class KANLayer(nn.Module):
    """Kolmogorov-Arnold layer with Gaussian RBF edge functions (FastKAN variant).

    ``out_j = bias_j + sum_i [ w_b[j, i] * silu(x_i) + sum_g c[j, i, g] * phi_g(u_i) ]`` with
    ``phi_g(u) = exp(-((u - g) / h) ** 2)`` on ``grid_size`` fixed centres spanning
    ``grid_range`` and ``h`` the centre spacing. ``u`` is the layer-normalised input when
    ``layer_norm`` is true (which needs at least two input features), else ``x`` itself; the
    SiLU base term always sees the raw input.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 8,
        grid_range: tuple[float, float] = (-2.0, 2.0),
        layer_norm: bool = True,
    ) -> None:
        super().__init__()
        if in_features < 1 or out_features < 1:
            raise ValueError("in_features and out_features must be >= 1")
        if grid_size < 2:
            raise ValueError("grid_size must be >= 2")
        low, high = grid_range
        if not low < high:
            raise ValueError("grid_range must be (low, high) with low < high")
        if layer_norm and in_features < 2:
            raise ValueError("layer_norm needs in_features >= 2 (one feature normalises to 0)")
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("grid", torch.linspace(low, high, grid_size))
        self.inv_width = (grid_size - 1) / (high - low)
        self.norm: nn.Module = nn.LayerNorm(in_features) if layer_norm else nn.Identity()
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(torch.empty(out_features, in_features, grid_size))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.normal_(self.spline_weight, std=0.1)

    def basis(self, x: torch.Tensor) -> torch.Tensor:
        """Gaussian basis of the normalised input: ``(..., in_features, grid_size)``."""

        u: torch.Tensor = self.norm(x)
        grid = self.get_buffer("grid")
        return torch.exp(-(((u.unsqueeze(-1) - grid) * self.inv_width) ** 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spline = torch.einsum("...ig,oig->...o", self.basis(x), self.spline_weight)
        base = F.linear(F.silu(x), self.base_weight)
        return base + spline + self.bias

    def regularization_loss(self) -> torch.Tensor:
        """L1 norm (mean absolute value) of the spline coefficients, for sparsity."""

        return self.spline_weight.abs().mean()


class KANForecaster(nn.Module):
    """Flatten the window, apply KAN layers (widths ``hidden``), emit one scalar."""

    def __init__(
        self,
        input_size: int,
        lookback: int,
        hidden: Sequence[int] = (16,),
        grid_size: int = 8,
        grid_range: tuple[float, float] = (-2.0, 2.0),
    ) -> None:
        super().__init__()
        if input_size < 1 or lookback < 1 or any(width < 1 for width in hidden):
            raise ValueError("input_size, lookback and every hidden width must be >= 1")
        self.input_size = input_size
        self.lookback = lookback
        widths = [input_size * lookback, *hidden, 1]
        self.layers = nn.ModuleList(
            KANLayer(a, b, grid_size, grid_range, layer_norm=a >= 2)
            for a, b in itertools.pairwise(widths)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_window(x, self.lookback, self.input_size)
        h = x.flatten(1)
        for layer in self.layers:
            h = layer(h)
        return h.squeeze(-1)

    def regularization_loss(self) -> torch.Tensor:
        """Sum of the layers' L1 spline penalties; add ``lambda * this`` to the loss."""

        total = torch.zeros(())
        for layer in self.layers:
            assert isinstance(layer, KANLayer)
            total = total + layer.regularization_loss()
        return total


# ---------------------------------------------------------------- mixture of experts


def _cv_squared(values: torch.Tensor) -> torch.Tensor:
    """Squared coefficient of variation; 0 for equal values (and for a single value)."""

    if values.numel() < 2:
        return torch.zeros((), dtype=values.dtype)
    return values.var(unbiased=False) / (values.mean() ** 2 + 1e-10)


class MixtureOfExperts(nn.Module):
    """GRU encoder, ``n_experts`` MLP experts and a noisy top-k softmax gate.

    Gate (Shazeer et al., 2017): ``H = h W_g + eps * softplus(h W_n)`` with ``eps ~ N(0, 1)``
    in training mode only; all but the ``top_k`` largest logits are set to ``-inf`` before
    the softmax, so each row routes to exactly ``top_k`` experts and its weights sum to 1.

    ``aux_loss`` = ``importance_weight * CV^2(importance) + load_weight * CV^2(load)``, where
    importance is the batch sum of gate weights per expert and load the expected number of
    rows routed to each expert. In noisy training the load uses the paper's smooth estimator
    (probability, under the noise, that the expert stays in the top k); otherwise it is the
    hard count. Both terms are 0 for a perfectly balanced gate. Add ``aux_loss`` to the
    training loss after each forward.
    """

    def __init__(
        self,
        input_size: int,
        lookback: int,
        hidden: int = 32,
        n_experts: int = 4,
        top_k: int = 2,
        expert_hidden: int = 16,
        noisy: bool = True,
        importance_weight: float = 0.01,
        load_weight: float = 0.01,
    ) -> None:
        super().__init__()
        if min(input_size, lookback, hidden, n_experts, expert_hidden) < 1:
            raise ValueError(
                "input_size, lookback, hidden, n_experts and expert_hidden must be >= 1"
            )
        if not 1 <= top_k <= n_experts:
            raise ValueError("top_k must lie in [1, n_experts]")
        if importance_weight < 0 or load_weight < 0:
            raise ValueError("importance_weight and load_weight must be >= 0")
        self.input_size = input_size
        self.lookback = lookback
        self.n_experts = n_experts
        self.top_k = top_k
        self.noisy = noisy
        self.importance_weight = importance_weight
        self.load_weight = load_weight
        self.encoder = nn.GRU(input_size, hidden, batch_first=True)
        self.gate = nn.Linear(hidden, n_experts, bias=False)
        self.noise = nn.Linear(hidden, n_experts, bias=False)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden, expert_hidden), nn.ReLU(), nn.Linear(expert_hidden, 1))
            for _ in range(n_experts)
        )
        self.aux_loss: torch.Tensor = torch.zeros(())
        self.last_gate: torch.Tensor = torch.zeros(0, n_experts)

    def _route(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        clean = self.gate(h)
        if self.noisy and self.training:
            noise_std = F.softplus(self.noise(h)) + 1e-2
            logits = clean + torch.randn_like(clean) * noise_std
        else:
            noise_std = None
            logits = clean
        top_values, top_index = logits.topk(self.top_k, dim=1)
        masked = torch.full_like(logits, float("-inf")).scatter(1, top_index, top_values)
        gates = torch.softmax(masked, dim=1)
        if noise_std is not None and self.top_k < self.n_experts:
            # Smooth load: P(expert i stays in the top k when only its own noise is redrawn).
            kplus = logits.topk(self.top_k + 1, dim=1).values
            in_threshold = kplus[:, self.top_k : self.top_k + 1]
            out_threshold = kplus[:, self.top_k - 1 : self.top_k]
            is_in = logits > in_threshold
            threshold = torch.where(is_in, in_threshold, out_threshold)
            z = (clean - threshold) / noise_std
            load = (0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))).sum(0)  # standard normal CDF
        else:
            load = (gates > 0).to(gates.dtype).sum(0)
        return gates, load

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_window(x, self.lookback, self.input_size)
        _, last = self.encoder(x)
        h = last[-1]
        gates, load = self._route(h)
        outputs = torch.cat([expert(h) for expert in self.experts], dim=1)
        importance = gates.sum(0)
        self.aux_loss = self.importance_weight * _cv_squared(
            importance
        ) + self.load_weight * _cv_squared(load)
        self.last_gate = gates.detach()
        return (gates * outputs).sum(1)


# ---------------------------------------------------------------- multi-task


class MultiTaskForecaster(nn.Module):
    """Shared GRU trunk with ``n_tasks`` linear heads; ``forward`` returns task 0."""

    def __init__(self, input_size: int, lookback: int, n_tasks: int = 2, hidden: int = 32) -> None:
        super().__init__()
        if min(input_size, lookback, n_tasks, hidden) < 1:
            raise ValueError("input_size, lookback, n_tasks and hidden must be >= 1")
        self.input_size = input_size
        self.lookback = lookback
        self.n_tasks = n_tasks
        self.trunk = nn.GRU(input_size, hidden, batch_first=True)
        self.heads = nn.Linear(hidden, n_tasks)  # one output column per task head

    def forward_all(self, x: torch.Tensor) -> torch.Tensor:
        """Every task's forecast: ``(batch, n_tasks)``."""

        _check_window(x, self.lookback, self.input_size)
        _, last = self.trunk(x)
        out: torch.Tensor = self.heads(last[-1])
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_all(x)[:, 0]


class UncertaintyWeightedLoss(nn.Module):
    """Combine per-task losses with learned homoscedastic uncertainty (Kendall et al., 2018).

    With ``s_i = log sigma_i^2`` learnable, the total is ``sum_i exp(-s_i) * L_i + s_i``
    (the regression form with the constant factor 1/2 dropped). For a fixed loss ``L_i`` the
    optimum is ``s_i = log L_i``, so noisier tasks end up with a smaller weight
    ``exp(-s_i)``.
    """

    def __init__(self, n_tasks: int) -> None:
        super().__init__()
        if n_tasks < 1:
            raise ValueError("n_tasks must be >= 1")
        self.n_tasks = n_tasks
        self.log_vars = nn.Parameter(torch.zeros(n_tasks))

    @property
    def weights(self) -> torch.Tensor:
        """Current task weights ``exp(-s_i)``, detached."""

        return torch.exp(-self.log_vars.detach())

    def forward(self, losses: torch.Tensor) -> torch.Tensor:
        if losses.shape != (self.n_tasks,):
            raise ValueError(f"expected {self.n_tasks} per-task losses, got {tuple(losses.shape)}")
        return (torch.exp(-self.log_vars) * losses + self.log_vars).sum()
