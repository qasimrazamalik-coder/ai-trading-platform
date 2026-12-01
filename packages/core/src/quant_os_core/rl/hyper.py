"""Hypernetwork forecaster: a context vector writes the weights of a small forecasting MLP.

Ha, Dai and Le (2017), "HyperNetworks": one network (the hypernetwork) emits the weights of
another (the target network). Here the target is a one-hidden-layer MLP over the flattened
window, ``y = w2 . relu(W1 x + b1) + b2``, and the hypernetwork is an MLP from a context
vector ``c`` (for example a regime embedding or a one-hot regime label) to all of
``(W1, b1, w2, b2)``. Each sample therefore gets its own forecaster, and models for different
regimes share statistical strength through the hypernetwork instead of being fitted apart.

Weight generation follows the paper's advice to start near a sensible static network: the
hypernetwork's last layer starts with small weights, and its bias (initialised like a normal
``nn.Linear`` target) acts as the shared base weights. Early in training the model is
therefore an ordinary MLP, and the context learns to modulate it.

Two calling conventions:

* ``forward(x, context)`` with ``x`` shaped ``(batch, lookback, input_size)`` and ``context``
  shaped ``(batch, context_dim)``; returns ``(batch,)``.
* With ``context_from_window=True`` the context is a learned summary of the window itself
  (``tanh`` of a linear map of the flattened window, ``context_dim`` wide), so ``forward(x)``
  follows the plain forecaster contract of ``forecasting.deep_forecast`` and plugs into
  ``ModelSpec``. The window then decides which forecaster to apply to itself: a soft,
  learned regime switch. Passing an explicit context in this mode is an error.

Reimplemented from the paper. Research only: nothing here sizes or sends orders.
"""

from __future__ import annotations

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover - optional dependency
    raise RuntimeError(
        "PyTorch is required for quant_os_core.rl.hyper; install quant-os[dl]"
    ) from exc

__all__ = ["HyperNetworkForecaster"]


class HyperNetworkForecaster(nn.Module):
    def __init__(
        self,
        input_size: int,
        lookback: int,
        context_dim: int,
        hidden: int = 16,
        hyper_hidden: int = 32,
        context_from_window: bool = False,
        init_scale: float = 0.01,
    ) -> None:
        super().__init__()
        if min(input_size, lookback, context_dim, hidden, hyper_hidden) < 1:
            raise ValueError(
                "input_size, lookback, context_dim, hidden and hyper_hidden must be >= 1"
            )
        if init_scale < 0:
            raise ValueError("init_scale must be >= 0")
        self.input_size = input_size
        self.lookback = lookback
        self.context_dim = context_dim
        self.hidden = hidden
        self.context_from_window = context_from_window
        self.window_size = input_size * lookback
        d, h = self.window_size, hidden
        self._sizes = (h * d, h, h, 1)  # W1, b1, w2, b2
        self.n_target = sum(self._sizes)
        self.summary: nn.Module | None = nn.Linear(d, context_dim) if context_from_window else None
        self.body = nn.Sequential(nn.Linear(context_dim, hyper_hidden), nn.ReLU())
        self.head = nn.Linear(hyper_hidden, self.n_target)
        with torch.no_grad():
            self.head.weight.mul_(init_scale)
            base_w1 = nn.Linear(d, h)
            base_w2 = nn.Linear(h, 1)
            self.head.bias.copy_(
                torch.cat(
                    [
                        base_w1.weight.flatten(),
                        base_w1.bias,
                        base_w2.weight.flatten(),
                        base_w2.bias,
                    ]
                )
            )

    def _check_window(self, x: torch.Tensor) -> None:
        if x.dim() != 3 or x.shape[1] != self.lookback or x.shape[2] != self.input_size:
            raise ValueError(
                f"expected input shaped (batch, {self.lookback}, {self.input_size}), "
                f"got {tuple(x.shape)}"
            )

    def generate_weights(
        self, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Target weights for each context row: ``W1 (B, hidden, window)``, ``b1 (B, hidden)``,
        ``w2 (B, hidden)``, ``b2 (B,)``."""

        if context.dim() != 2 or context.shape[1] != self.context_dim:
            raise ValueError(
                f"context must be shaped (batch, {self.context_dim}), got {tuple(context.shape)}"
            )
        flat = self.head(self.body(context))
        w1, b1, w2, b2 = torch.split(flat, list(self._sizes), dim=1)
        batch = context.shape[0]
        return w1.view(batch, self.hidden, self.window_size), b1, w2, b2.squeeze(1)

    def window_context(self, x: torch.Tensor) -> torch.Tensor:
        """The learned window summary used as context when ``context_from_window`` is set."""

        if self.summary is None:
            raise ValueError("window_context needs context_from_window=True")
        self._check_window(x)
        return torch.tanh(self.summary(x.flatten(1)))

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        self._check_window(x)
        if self.context_from_window:
            if context is not None:
                raise ValueError("context_from_window=True derives the context; pass x only")
            context = self.window_context(x)
        elif context is None:
            raise ValueError("a context tensor is required (or set context_from_window=True)")
        if context.shape[0] != x.shape[0]:
            raise ValueError("x and context must have the same batch size")
        w1, b1, w2, b2 = self.generate_weights(context)
        hidden = F.relu(torch.bmm(w1, x.flatten(1).unsqueeze(-1)).squeeze(-1) + b1)
        return (w2 * hidden).sum(1) + b2
