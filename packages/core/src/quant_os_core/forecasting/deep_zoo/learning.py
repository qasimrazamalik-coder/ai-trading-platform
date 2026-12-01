"""Deep-zoo learning utilities: self-supervised pretraining, transfer and continual learning.

Windows are float tensors shaped ``(batch, lookback, channels)``; targets are ``(batch,)``.

Self-supervised pretraining (no labels needed):

* ``masked_reconstruction_pretrain``: hide a random subset of time steps, ask the encoder plus a
  linear decoder to rebuild them, and score only the hidden steps. The idea of masked modelling
  for time series follows PatchTST (Nie et al., 2023) and SimMTM (Dong et al., 2023), simplified
  to per-step masking.
* ``contrastive_pretrain``: two random views of every window (jitter, scaling, random
  crop-and-resize) must map close together and away from the other windows in the batch, with
  the NT-Xent / InfoNCE loss of SimCLR (Chen et al., 2020). The augmentations are inspired by
  TS2Vec (Yue et al., 2022) but the objective is the plain instance-level one.

Transfer learning: ``FineTuneForecaster`` puts a linear head on a (pretrained) ``WindowEncoder``,
optionally frozen, and ``unfreeze`` opens the last layers for full fine-tuning.

Continual learning, so a model trained on a new regime does not forget the old one:

* ``ElasticWeightConsolidation`` (Kirkpatrick et al., 2017): a quadratic penalty that anchors
  each weight to its value after the old task, weighted by the diagonal Fisher information.
  Several consolidations accumulate their Fisher terms (the "online" variant) and re-anchor to
  the latest weights.
* ``ExperienceReplayBuffer``: a fixed-size reservoir sample (Vitter's algorithm R) of past
  examples, mixed into every new batch.
* ``train_continual`` trains on a sequence of tasks and records the error on every task after
  each one, the matrix used to measure backward transfer (Lopez-Paz and Ranzato, 2017).

Research only: nothing here sends or sizes an order.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - optional dependency
    raise RuntimeError(
        "PyTorch is required for quant_os_core.forecasting.deep_zoo.learning; install quant-os[dl]"
    ) from exc

LossFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
ContinualMethod = Literal["naive", "ewc", "replay"]
CONTINUAL_METHODS: tuple[str, ...] = ("naive", "ewc", "replay")


# ---------------------------------------------------------------- checks


def _check_windows(x: torch.Tensor, name: str = "windows") -> None:
    if x.dim() != 3 or x.shape[0] < 1 or x.shape[1] < 1 or x.shape[2] < 1:
        raise ValueError(f"{name} must be a non-empty (batch, lookback, channels) tensor")


def _check_xy(x: torch.Tensor, y: torch.Tensor) -> None:
    _check_windows(x, "x")
    if y.dim() != 1 or y.shape[0] != x.shape[0]:
        raise ValueError("y must be a 1-D tensor with one target per window")


def _check_training(epochs: int, lr: float, batch_size: int) -> None:
    if epochs < 1 or lr <= 0 or batch_size < 1:
        raise ValueError("epochs and batch_size must be >= 1 and lr must be positive")


def _batches(n: int, batch_size: int, generator: torch.Generator) -> Iterator[torch.Tensor]:
    order = torch.randperm(n, generator=generator)
    yield from torch.split(order, batch_size)


# ---------------------------------------------------------------- encoder


class _CausalConv(nn.Module):
    """Left-padded dilated convolution with a residual path: step t only sees steps <= t."""

    def __init__(self, ch_in: int, ch_out: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(ch_in, ch_out, kernel_size, dilation=dilation)
        self.skip: nn.Module = nn.Conv1d(ch_in, ch_out, 1) if ch_in != ch_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv: torch.Tensor = self.conv(nn.functional.pad(x, (self.pad, 0)))
        skip: torch.Tensor = self.skip(x)
        return torch.relu(conv) + skip


class WindowEncoder(nn.Module):
    """Causal dilated-convolution encoder.

    ``forward(x)`` gives per-step representations ``(B, L, d_model)``; ``embed(x)`` gives the
    pooled window embedding ``(B, d_model)``, taken at the last step (which, being causal, has
    seen the whole receptive field and keeps the phase information a forecaster needs).
    """

    def __init__(
        self,
        input_size: int,
        lookback: int,
        d_model: int = 32,
        levels: int = 3,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        if input_size < 1 or lookback < 1 or d_model < 1 or levels < 1 or kernel_size < 2:
            raise ValueError(
                "input_size, lookback, d_model and levels must be >= 1 and kernel_size >= 2"
            )
        self.input_size = input_size
        self.lookback = lookback
        self.d_model = d_model
        self.blocks = nn.ModuleList(
            _CausalConv(input_size if i == 0 else d_model, d_model, kernel_size, 2**i)
            for i in range(levels)
        )
        self.proj = nn.Linear(d_model, d_model)

    def layers(self) -> list[nn.Module]:
        """Parameterised layers from input to output (used by ``FineTuneForecaster.unfreeze``)."""
        return [*self.blocks, self.proj]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or x.shape[-1] != self.input_size:
            raise ValueError(f"expected (batch, lookback, {self.input_size}) windows")
        h = x.transpose(1, 2)
        for block in self.blocks:
            h = block(h)
        out: torch.Tensor = self.proj(h.transpose(1, 2))
        return out

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)[:, -1, :]


def _check_encoder_windows(encoder: WindowEncoder, windows: torch.Tensor) -> None:
    _check_windows(windows)
    if windows.shape[1] != encoder.lookback or windows.shape[2] != encoder.input_size:
        raise ValueError(
            f"windows must be (batch, {encoder.lookback}, {encoder.input_size}) for this encoder"
        )


# ---------------------------------------------------------------- self-supervised pretraining


@dataclass(frozen=True, slots=True)
class PretrainReport:
    losses: list[float]  # mean loss per epoch

    @property
    def final_loss(self) -> float:
        return self.losses[-1]


def _time_mask(batch: int, length: int, ratio: float, generator: torch.Generator) -> torch.Tensor:
    mask = torch.rand(batch, length, generator=generator) < ratio
    forced = torch.randint(0, length, (batch,), generator=generator)
    mask[torch.arange(batch), forced] = True  # every window hides at least one step
    return mask


def masked_reconstruction_pretrain(
    encoder: WindowEncoder,
    windows: torch.Tensor,
    mask_ratio: float = 0.25,
    epochs: int = 20,
    lr: float = 1e-2,
    batch_size: int = 64,
    seed: int = 0,
) -> PretrainReport:
    """Train ``encoder`` to rebuild randomly hidden (zeroed) time steps; MSE on hidden steps only.

    The encoder is updated in place; the linear decoder is thrown away afterwards.
    """
    _check_encoder_windows(encoder, windows)
    if not 0.0 < mask_ratio < 1.0:
        raise ValueError("mask_ratio must be in (0, 1)")
    _check_training(epochs, lr, batch_size)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    decoder = nn.Linear(encoder.d_model, encoder.input_size)
    params = [*encoder.parameters(), *decoder.parameters()]
    optimizer = torch.optim.Adam(params, lr=lr)
    encoder.train()
    losses: list[float] = []
    for _ in range(epochs):
        total, count = 0.0, 0
        for idx in _batches(windows.shape[0], batch_size, generator):
            batch = windows[idx]
            mask = _time_mask(batch.shape[0], batch.shape[1], mask_ratio, generator)
            corrupted = batch.masked_fill(mask.unsqueeze(-1), 0.0)
            recon = decoder(encoder(corrupted))
            loss = ((recon - batch) ** 2)[mask].mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            hidden = int(mask.sum())
            total += float(loss.detach()) * hidden
            count += hidden
        losses.append(total / count)
    encoder.eval()
    return PretrainReport(losses)


def augment(
    windows: torch.Tensor,
    generator: torch.Generator,
    jitter: float = 0.03,
    scale: float = 0.1,
    min_crop: float = 0.7,
) -> torch.Tensor:
    """One random view per window: random crop resized back to full length, scaling, jitter.

    ``jitter`` is the noise standard deviation as a fraction of each window's per-channel
    standard deviation; ``scale`` is the standard deviation of the per-channel multiplier;
    ``min_crop`` is the shortest crop as a fraction of the window length.
    """
    _check_windows(windows)
    if jitter < 0 or scale < 0 or not 0.0 < min_crop <= 1.0:
        raise ValueError("jitter and scale must be >= 0 and min_crop must be in (0, 1]")
    batch, length, channels = windows.shape
    # crop-resize: sample a crop per window, then linearly interpolate it back to `length`
    min_len = max(1.0, min_crop * length)
    crop_len = min_len + (length - min_len) * torch.rand(batch, 1, generator=generator)
    start = (length - crop_len) * torch.rand(batch, 1, generator=generator)
    grid = torch.linspace(0.0, 1.0, length).unsqueeze(0)
    pos = (start + grid * (crop_len - 1.0)).clamp(0.0, length - 1.0)
    lo = pos.floor().long()
    hi = (lo + 1).clamp(max=length - 1)
    weight = (pos - lo.to(pos.dtype)).unsqueeze(-1)
    lo_vals = windows.gather(1, lo.unsqueeze(-1).expand(-1, -1, channels))
    hi_vals = windows.gather(1, hi.unsqueeze(-1).expand(-1, -1, channels))
    view = lo_vals * (1.0 - weight) + hi_vals * weight
    # scaling and jitter
    factor = 1.0 + scale * torch.randn(batch, 1, channels, generator=generator)
    view = view * factor
    spread = view.std(dim=1, keepdim=True, unbiased=False)
    noise = torch.randn(view.shape, generator=generator)
    return view + jitter * spread * noise


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """NT-Xent: row i of ``z1`` and row i of ``z2`` are positives; all other rows are negatives."""
    if z1.dim() != 2 or z1.shape != z2.shape or z1.shape[0] < 2:
        raise ValueError("z1 and z2 must be matching (batch >= 2, dim) tensors")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    n = z1.shape[0]
    z = nn.functional.normalize(torch.cat([z1, z2]), dim=1)
    sim = z @ z.T / temperature
    sim = sim.masked_fill(torch.eye(2 * n, dtype=torch.bool), float("-inf"))
    targets = torch.cat([torch.arange(n, 2 * n), torch.arange(n)])
    return nn.functional.cross_entropy(sim, targets)


def contrastive_pretrain(
    encoder: WindowEncoder,
    windows: torch.Tensor,
    temperature: float = 0.1,
    epochs: int = 20,
    lr: float = 1e-2,
    batch_size: int = 64,
    seed: int = 0,
    jitter: float = 0.03,
    scale: float = 0.1,
    min_crop: float = 0.7,
) -> PretrainReport:
    """SimCLR-style instance contrast on two augmented views; projection head is discarded."""
    _check_encoder_windows(encoder, windows)
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    _check_training(epochs, lr, batch_size)
    if batch_size < 2 or windows.shape[0] < 2:
        raise ValueError("contrastive pretraining needs batch_size >= 2 and at least 2 windows")
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    d = encoder.d_model
    projector = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
    optimizer = torch.optim.Adam([*encoder.parameters(), *projector.parameters()], lr=lr)
    encoder.train()
    losses: list[float] = []
    for _ in range(epochs):
        total, count = 0.0, 0
        for idx in _batches(windows.shape[0], batch_size, generator):
            if idx.numel() < 2:  # a lone window has no negatives
                continue
            batch = windows[idx]
            v1 = augment(batch, generator, jitter, scale, min_crop)
            v2 = augment(batch, generator, jitter, scale, min_crop)
            z = projector(encoder.embed(torch.cat([v1, v2])))
            loss = nt_xent_loss(z[: idx.numel()], z[idx.numel() :], temperature)
            optimizer.zero_grad()
            torch.autograd.backward(loss)
            optimizer.step()
            total += float(loss.detach()) * idx.numel()
            count += idx.numel()
        losses.append(total / count)
    encoder.eval()
    return PretrainReport(losses)


# ---------------------------------------------------------------- transfer learning


class FineTuneForecaster(nn.Module):
    """Encoder plus a linear head; ``forward(x) -> (B,)`` like the other zoo forecasters.

    With ``mask_query`` (the default) the window gets one extra zeroed step appended and the head
    reads the encoder's representation of that step: forecasting is posed as the same
    "rebuild the hidden step from its past" question that masked pretraining teaches, so the
    pretrained features transfer directly. With ``mask_query=False`` the head reads the pooled
    ``encoder.embed(x)`` (the last real step), the natural choice after contrastive pretraining.
    """

    def __init__(
        self, encoder: WindowEncoder, freeze_encoder: bool = True, mask_query: bool = True
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.mask_query = mask_query
        self.head = nn.Linear(encoder.d_model, 1)
        if freeze_encoder:
            self.freeze_encoder()

    def freeze_encoder(self) -> None:
        for p in self.encoder.parameters():
            p.requires_grad_(False)

    def unfreeze(self, n_last_modules: int | None = None) -> None:
        """Make the last ``n_last_modules`` encoder layers trainable (all of them when None)."""
        layers = self.encoder.layers()
        if n_last_modules is not None:
            if n_last_modules < 1:
                raise ValueError("n_last_modules must be >= 1 (or None for all)")
            layers = layers[-n_last_modules:]
        for layer in layers:
            for p in layer.parameters():
                p.requires_grad_(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mask_query:
            query = torch.zeros(x.shape[0], 1, x.shape[2], dtype=x.dtype)
            features = self.encoder(torch.cat([x, query], dim=1))[:, -1, :]
        else:
            features = self.encoder.embed(x)
        out: torch.Tensor = self.head(features)
        return out.squeeze(-1)


def _train_epochs(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    epochs: int,
    lr: float,
    batch_size: int,
    generator: torch.Generator,
    penalty: Callable[[], torch.Tensor] | None = None,
    replay: ExperienceReplayBuffer | None = None,
) -> list[float]:
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("model has no trainable parameters")
    optimizer = torch.optim.Adam(params, lr=lr)
    model.train()
    losses: list[float] = []
    for _ in range(epochs):
        total, count = 0.0, 0
        for idx in _batches(x.shape[0], batch_size, generator):
            bx, by = x[idx], y[idx]
            if replay is not None and len(replay) > 0:
                rx, ry = replay.sample(idx.numel())
                bx, by = torch.cat([bx, rx]), torch.cat([by, ry])
            loss = nn.functional.mse_loss(model(bx), by)
            total += float(loss.detach()) * idx.numel()
            count += idx.numel()
            if penalty is not None:
                loss = loss + penalty()
            optimizer.zero_grad()
            torch.autograd.backward(loss)
            optimizer.step()
        losses.append(total / count)
    model.eval()
    return losses


def fine_tune(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    epochs: int = 100,
    lr: float = 1e-2,
    seed: int = 0,
    batch_size: int = 32,
) -> list[float]:
    """Adam on the trainable parameters only (frozen ones stay put); returns MSE per epoch."""
    _check_xy(x, y)
    _check_training(epochs, lr, batch_size)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    return _train_epochs(model, x, y, epochs, lr, batch_size, generator)


# ---------------------------------------------------------------- continual learning


class ElasticWeightConsolidation:
    """EWC penalty ``lambda/2 * sum_i F_i (theta_i - theta*_i)^2`` (Kirkpatrick et al., 2017).

    ``consolidate`` estimates the diagonal Fisher on the old task and snapshots the weights.
    Repeated consolidations add up their Fisher terms and move the anchor to the latest weights.

    Without ``loss_fn`` it uses the model's Fisher for a unit-variance Gaussian likelihood,
    ``E[(d f / d theta)^2]``, estimated per mini-batch by Monte Carlo: targets are drawn from the
    model's own predictive distribution, so the estimate stays informative even when the old
    task is fitted perfectly. With ``loss_fn`` it uses the empirical Fisher, the squared
    mini-batch gradient of that loss on the true targets, which shrinks towards zero as the
    training loss does.
    """

    def __init__(self, model: nn.Module, lambda_: float = 100.0) -> None:
        if lambda_ < 0:
            raise ValueError("lambda_ must be >= 0")
        self.model = model
        self.lambda_ = lambda_
        self.fisher: dict[str, torch.Tensor] = {}
        self.anchor: dict[str, torch.Tensor] = {}
        self.n_consolidations = 0

    def consolidate(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        loss_fn: LossFn | None = None,
        n_batches: int = 10,
        seed: int = 0,
    ) -> None:
        _check_xy(x, y)
        if n_batches < 1:
            raise ValueError("n_batches must be >= 1")
        generator = torch.Generator().manual_seed(seed)
        params = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
        estimate = {n: torch.zeros_like(p) for n, p in params.items()}
        chunks = torch.arange(x.shape[0]).chunk(min(n_batches, x.shape[0]))
        was_training = self.model.training
        self.model.eval()
        for chunk in chunks:
            self.model.zero_grad()
            out = self.model(x[chunk])
            if loss_fn is None:
                # grad of sum(eps_i * f_i) squared has expectation sum_i (d f_i / d theta)^2
                eps = torch.randn(out.shape, generator=generator)
                ((eps * out).sum() / math.sqrt(chunk.numel())).backward()
            else:
                torch.autograd.backward(loss_fn(out, y[chunk]))
            for n, p in params.items():
                if p.grad is not None:
                    estimate[n] += p.grad.detach() ** 2
        self.model.zero_grad()
        self.model.train(was_training)
        for n, p in params.items():
            fisher = estimate[n] / len(chunks)
            self.fisher[n] = self.fisher[n] + fisher if n in self.fisher else fisher
            self.anchor[n] = p.detach().clone()
        self.n_consolidations += 1

    def penalty(self) -> torch.Tensor:
        total = torch.zeros(())
        for n, p in self.model.named_parameters():
            if n in self.fisher:
                total = total + (self.fisher[n] * (p - self.anchor[n]) ** 2).sum()
        return 0.5 * self.lambda_ * total


class ExperienceReplayBuffer:
    """Reservoir sample of at most ``capacity`` (window, target) pairs from a stream."""

    def __init__(self, capacity: int, seed: int = 0) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self.seen = 0
        self._rng = np.random.default_rng(seed)
        self._x: list[torch.Tensor] = []
        self._y: list[torch.Tensor] = []

    def __len__(self) -> int:
        return len(self._x)

    def add(self, x: torch.Tensor, y: torch.Tensor) -> None:
        _check_xy(x, y)
        for xi, yi in zip(x.detach(), y.detach(), strict=True):
            self.seen += 1
            if len(self._x) < self.capacity:
                self._x.append(xi.clone())
                self._y.append(yi.clone())
                continue
            slot = int(self._rng.integers(0, self.seen))
            if slot < self.capacity:
                self._x[slot] = xi.clone()
                self._y[slot] = yi.clone()

    def sample(self, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``min(k, len)`` distinct stored pairs, as stacked ``(x, y)`` tensors."""
        if k < 1:
            raise ValueError("k must be >= 1")
        if not self._x:
            raise ValueError("buffer is empty")
        picks = self._rng.choice(len(self._x), size=min(k, len(self._x)), replace=False)
        return (
            torch.stack([self._x[i] for i in picks]),
            torch.stack([self._y[i] for i in picks]),
        )


@dataclass(frozen=True, slots=True)
class ContinualReport:
    """``mse[i][j]`` is the MSE on task j right after training on task i (all tasks, T x T)."""

    method: str
    mse: list[list[float]]

    @property
    def final(self) -> list[float]:
        return self.mse[-1]

    @property
    def forgetting(self) -> list[float]:
        """Per earlier task: final MSE minus the MSE just after learning it (> 0 = forgot)."""
        last = len(self.mse) - 1
        return [self.mse[last][j] - self.mse[j][j] for j in range(last)]

    @property
    def backward_transfer(self) -> float:
        """Mean of ``mse[j][j] - mse[T-1][j]``; negative means forgetting, 0 for one task."""
        forgetting = self.forgetting
        return -sum(forgetting) / len(forgetting) if forgetting else 0.0


def _mse(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    with torch.no_grad():
        return float(nn.functional.mse_loss(model(x), y))


def train_continual(
    model: nn.Module,
    tasks: Sequence[tuple[torch.Tensor, torch.Tensor]],
    method: ContinualMethod = "naive",
    epochs: int = 50,
    lr: float = 1e-2,
    seed: int = 0,
    batch_size: int = 32,
    ewc_lambda: float = 100.0,
    ewc_batches: int = 10,
    replay_capacity: int = 200,
) -> ContinualReport:
    """Train on ``tasks`` in order and record the MSE on every task after each one.

    ``naive`` fine-tunes on each task in turn; ``ewc`` adds the EWC penalty from all earlier
    tasks; ``replay`` mixes an equal-sized reservoir sample of earlier examples into each batch.
    """
    if method not in CONTINUAL_METHODS:
        raise ValueError(f"method must be one of {CONTINUAL_METHODS}")
    if not tasks:
        raise ValueError("tasks must not be empty")
    for x, y in tasks:
        _check_xy(x, y)
    _check_training(epochs, lr, batch_size)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    ewc = ElasticWeightConsolidation(model, ewc_lambda) if method == "ewc" else None
    replay = ExperienceReplayBuffer(replay_capacity, seed) if method == "replay" else None
    matrix: list[list[float]] = []
    for x, y in tasks:
        penalty = ewc.penalty if ewc is not None and ewc.n_consolidations > 0 else None
        _train_epochs(model, x, y, epochs, lr, batch_size, generator, penalty, replay)
        matrix.append([_mse(model, tx, ty) for tx, ty in tasks])
        if ewc is not None:
            ewc.consolidate(x, y, n_batches=ewc_batches, seed=seed)
        if replay is not None:
            replay.add(x, y)
    return ContinualReport(method, matrix)


__all__ = [
    "CONTINUAL_METHODS",
    "ContinualReport",
    "ElasticWeightConsolidation",
    "ExperienceReplayBuffer",
    "FineTuneForecaster",
    "PretrainReport",
    "WindowEncoder",
    "augment",
    "contrastive_pretrain",
    "fine_tune",
    "masked_reconstruction_pretrain",
    "nt_xent_loss",
    "train_continual",
]
