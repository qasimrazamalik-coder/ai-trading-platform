"""Attention and multi-scale forecasters: Temporal Fusion Transformer, TimesNet and TimeMixer.

Compact CPU-sized reimplementations from the papers (no code copied from any repository):

* ``TemporalFusionTransformer``: Lim, Arik, Loeff and Pfister (2021), "Temporal Fusion
  Transformers for interpretable multi-horizon time series forecasting". Gated residual
  networks, a variable selection network over the input channels, an LSTM encoder,
  interpretable multi-head attention (one value projection shared by every head, heads
  averaged) under a causal mask, gated skip connections and a head on the last step.
  ``last_attention`` and ``last_variable_weights`` expose the weights of the last forward.
  With ``quantiles`` the head emits non-crossing quantiles (median plus cumulative softplus
  gaps, a small departure from the paper, which can cross).
* ``TimesNet``: Wu et al. (2023), "TimesNet: temporal 2D-variation modeling". Each block
  picks the top-k periods from the FFT amplitude, folds the 1-D sequence into a
  (cycles x period) grid, runs an inception-style 2-D convolution, unfolds it and sums the
  results weighted by the softmaxed amplitudes, plus a residual. Periods are picked per
  sample (the paper averages amplitudes over the batch), so one sample's forecast never
  depends on the other samples in its batch.
* ``TimeMixer``: Wang et al. (2024), "TimeMixer: decomposable multiscale mixing for time
  series forecasting". Average-pool downsampling into several scales, moving-average
  decomposition into seasonal and trend parts, past-decomposable mixing (seasonal parts mixed
  bottom-up from fine to coarse, trend parts top-down) and future multipredictor mixing (one
  linear predictor per scale, summed).

Every model takes a float tensor shaped (batch, lookback, input_size) and returns a (batch,)
one-step point forecast, so it plugs into ``deep_forecast.ModelSpec`` and ``train_deep``. A
model only reads the window it is given. Research only: nothing here sizes or sends an order.
"""

from __future__ import annotations

import itertools
import math

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - optional dependency
    raise RuntimeError(
        "PyTorch is required for quant_os_core.forecasting.deep_zoo.attention; install quant-os[dl]"
    ) from exc


def _check_positive(**values: int) -> None:
    bad = [name for name, value in values.items() if value < 1]
    if bad:
        raise ValueError(f"{', '.join(bad)} must be >= 1")


def _check_dropout(dropout: float) -> None:
    if not 0.0 <= dropout < 1.0:
        raise ValueError("dropout must be in [0, 1)")


def _check_window(x: torch.Tensor, lookback: int, input_size: int) -> None:
    if x.dim() != 3 or x.shape[1] != lookback or x.shape[2] != input_size:
        raise ValueError(
            f"expected input shaped (batch, {lookback}, {input_size}), got {tuple(x.shape)}"
        )


# ---------------------------------------------------------------- Temporal Fusion Transformer


class _GatedLinearUnit(nn.Module):
    def __init__(self, d_in: int, d_out: int, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_in, 2 * d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.glu(self.fc(self.dropout(x)), dim=-1)


class _GatedAddNorm(nn.Module):
    """LayerNorm(skip + GLU(x)): the gated skip connection used throughout the TFT."""

    def __init__(self, d_in: int, d_out: int, dropout: float) -> None:
        super().__init__()
        self.glu = _GatedLinearUnit(d_in, d_out, dropout)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.norm(skip + self.glu(x))


class _GatedResidualNetwork(nn.Module):
    """GRN(a) = LayerNorm(skip(a) + GLU(W1 ELU(W2 a + b2) + b1))."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float) -> None:
        super().__init__()
        self.fc_in = nn.Linear(d_in, d_hidden)
        self.fc_hidden = nn.Linear(d_hidden, d_hidden)
        self.skip: nn.Module = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.gate = _GatedAddNorm(d_hidden, d_out, dropout)

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        eta = self.fc_hidden(nn.functional.elu(self.fc_in(a)))
        return self.gate(eta, self.skip(a))


class _VariableSelectionNetwork(nn.Module):
    """Embeds each channel, weights the channels with a softmax and mixes their GRN outputs."""

    def __init__(self, n_vars: int, d_model: int, dropout: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_vars, d_model).uniform_(-1.0, 1.0))
        self.bias = nn.Parameter(torch.zeros(n_vars, d_model))
        self.selector = _GatedResidualNetwork(n_vars * d_model, d_model, n_vars, dropout)
        self.var_grns = nn.ModuleList(
            _GatedResidualNetwork(d_model, d_model, d_model, dropout) for _ in range(n_vars)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = x.unsqueeze(-1) * self.weight + self.bias  # (B, L, C, d)
        weights = torch.softmax(self.selector(embedded.flatten(-2)), dim=-1)  # (B, L, C)
        processed = torch.stack(
            [grn(embedded[..., i, :]) for i, grn in enumerate(self.var_grns)], dim=-2
        )
        return (weights.unsqueeze(-1) * processed).sum(dim=-2), weights


class _InterpretableMultiHeadAttention(nn.Module):
    """Per-head queries and keys, one shared value projection, heads averaged, causal mask."""

    def __init__(self, d_model: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.d_head = d_model // heads
        self.query = nn.Linear(d_model, heads * self.d_head)
        self.key = nn.Linear(d_model, heads * self.d_head)
        self.value = nn.Linear(d_model, self.d_head)
        self.out = nn.Linear(self.d_head, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, length, _ = x.shape
        q = self.query(x).view(batch, length, self.heads, self.d_head).transpose(1, 2)
        k = self.key(x).view(batch, length, self.heads, self.d_head).transpose(1, 2)
        v = self.value(x).unsqueeze(1)  # (B, 1, L, d_head), shared by every head
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)
        future = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
        attention = torch.softmax(scores.masked_fill(future, float("-inf")), dim=-1)
        heads_out = self.dropout(attention) @ v  # (B, H, L, d_head)
        return self.out(heads_out.mean(dim=1)), attention


class TemporalFusionTransformer(nn.Module):
    """Compact Temporal Fusion Transformer (Lim et al. 2021) for one-step forecasts.

    After a forward pass ``last_attention`` holds the attention weights shaped
    (batch, heads, lookback, lookback), lower-triangular with rows summing to 1, and
    ``last_variable_weights`` holds the channel weights shaped (batch, lookback, input_size),
    summing to 1 over channels. Both are detached copies.

    With ``quantiles`` (strictly increasing, inside (0, 1), containing 0.5) ``forward``
    returns the median and ``forward_quantiles`` returns every quantile, ordered by
    construction; train them with ``quantile_loss``.
    """

    def __init__(
        self,
        input_size: int,
        lookback: int,
        d_model: int = 16,
        heads: int = 4,
        lstm_layers: int = 1,
        dropout: float = 0.0,
        quantiles: tuple[float, ...] | None = None,
    ) -> None:
        super().__init__()
        _check_positive(
            input_size=input_size,
            lookback=lookback,
            d_model=d_model,
            heads=heads,
            lstm_layers=lstm_layers,
        )
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads")
        _check_dropout(dropout)
        if quantiles is not None:
            if not quantiles:
                raise ValueError("quantiles must not be empty")
            if any(not 0.0 < q < 1.0 for q in quantiles):
                raise ValueError("quantiles must lie strictly between 0 and 1")
            if any(b <= a for a, b in itertools.pairwise(quantiles)):
                raise ValueError("quantiles must be strictly increasing")
            if 0.5 not in quantiles:
                raise ValueError("quantiles must contain the median 0.5")
        self.input_size = input_size
        self.lookback = lookback
        self.quantiles = quantiles
        self._median = quantiles.index(0.5) if quantiles is not None else 0
        self.selection = _VariableSelectionNetwork(input_size, d_model, dropout)
        self.lstm = nn.LSTM(
            d_model,
            d_model,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.post_lstm = _GatedAddNorm(d_model, d_model, dropout)
        self.enrichment = _GatedResidualNetwork(d_model, d_model, d_model, dropout)
        self.attention = _InterpretableMultiHeadAttention(d_model, heads, dropout)
        self.post_attention = _GatedAddNorm(d_model, d_model, dropout)
        self.positionwise = _GatedResidualNetwork(d_model, d_model, d_model, dropout)
        self.post_block = _GatedAddNorm(d_model, d_model, dropout)
        self.head = nn.Linear(d_model, len(quantiles) if quantiles is not None else 1)
        self.last_attention: torch.Tensor | None = None
        self.last_variable_weights: torch.Tensor | None = None

    def _last_hidden(self, x: torch.Tensor) -> torch.Tensor:
        _check_window(x, self.lookback, self.input_size)
        selected, variable_weights = self.selection(x)
        encoded, _ = self.lstm(selected)
        temporal = self.post_lstm(encoded, selected)
        enriched = self.enrichment(temporal)
        attended, attention = self.attention(enriched)
        attended = self.post_attention(attended, enriched)
        out = self.post_block(self.positionwise(attended), temporal)
        self.last_attention = attention.detach()
        self.last_variable_weights = variable_weights.detach()
        return out[:, -1]

    def _ordered(self, raw: torch.Tensor) -> torch.Tensor:
        """Median as is; other quantiles step away from it by softplus gaps (no crossing)."""
        gaps = nn.functional.softplus(raw)
        columns: list[torch.Tensor] = [raw[:, self._median]]
        for j in range(self._median - 1, -1, -1):
            columns.insert(0, columns[0] - gaps[:, j])
        for j in range(self._median + 1, raw.shape[1]):
            columns.append(columns[-1] + gaps[:, j])
        return torch.stack(columns, dim=1)

    def forward_quantiles(self, x: torch.Tensor) -> torch.Tensor:
        """Every quantile forecast, shaped (batch, len(quantiles)) and ordered."""
        if self.quantiles is None:
            raise ValueError("this model was built without quantiles")
        return self._ordered(self.head(self._last_hidden(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quantiles is not None:
            return self.forward_quantiles(x)[:, self._median]
        out: torch.Tensor = self.head(self._last_hidden(x))
        return out.squeeze(-1)

    @staticmethod
    def quantile_loss(
        pred: torch.Tensor, y: torch.Tensor, quantiles: tuple[float, ...]
    ) -> torch.Tensor:
        """Pinball loss max(q e, (q - 1) e) with e = y - pred, averaged over rows and quantiles."""
        if pred.dim() != 2 or pred.shape[1] != len(quantiles) or y.shape != pred.shape[:1]:
            raise ValueError("pred must be (batch, len(quantiles)) and y must be (batch,)")
        q = torch.tensor(quantiles, dtype=pred.dtype, device=pred.device)
        error = y.unsqueeze(1) - pred
        return torch.maximum(q * error, (q - 1.0) * error).mean()


# ---------------------------------------------------------------- TimesNet


class _InceptionBlock2d(nn.Module):
    """Parallel 2-D convolutions with kernels 1, 3, 5, ... averaged (same spatial size)."""

    def __init__(self, ch_in: int, ch_out: int, num_kernels: int) -> None:
        super().__init__()
        self.kernels = nn.ModuleList(
            nn.Conv2d(ch_in, ch_out, kernel_size=2 * i + 1, padding=i) for i in range(num_kernels)
        )

        self.reach = num_kernels - 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The mean of centred convolutions equals one convolution with the mean of the kernels
        # zero-padded to the largest size: same output and gradients, one conv call.
        weights: list[torch.Tensor] = []
        biases: list[torch.Tensor] = []
        for i, conv in enumerate(self.kernels):
            assert isinstance(conv, nn.Conv2d) and conv.bias is not None
            weights.append(nn.functional.pad(conv.weight, [self.reach - i] * 4))
            biases.append(conv.bias)
        weight = torch.stack(weights).mean(dim=0)
        bias = torch.stack(biases).mean(dim=0)
        return nn.functional.conv2d(x, weight, bias, padding=self.reach)


def _top_periods(x: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample top-k periods (B, k) and their FFT amplitudes (B, k) for x shaped (B, T, D).

    The zero frequency is skipped; k is capped at the number of non-zero frequencies.
    """
    length = x.shape[1]
    amplitude = torch.fft.rfft(x, dim=1).abs().mean(dim=-1)[:, 1:]  # (B, T // 2)
    values, index = torch.topk(amplitude, min(top_k, amplitude.shape[1]), dim=1)
    return length // (index + 1), values


class _TimesBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int, num_kernels: int, top_k: int) -> None:
        super().__init__()
        self.top_k = top_k
        self.conv = nn.Sequential(
            _InceptionBlock2d(d_model, d_ff, num_kernels),
            nn.GELU(),
            _InceptionBlock2d(d_ff, d_model, num_kernels),
        )

    def _fold_conv(self, x: torch.Tensor, period: int) -> torch.Tensor:
        rows, length, channels = x.shape
        padded_length = math.ceil(length / period) * period
        if padded_length > length:  # zero-pad the end so the sequence fills whole cycles
            x = torch.cat([x, x.new_zeros(rows, padded_length - length, channels)], dim=1)
        grid = x.reshape(rows, padded_length // period, period, channels).permute(0, 3, 1, 2)
        out: torch.Tensor = self.conv(grid)
        return out.permute(0, 2, 3, 1).reshape(rows, padded_length, channels)[:, :length]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        periods, amplitudes = _top_periods(x, self.top_k)
        weights = torch.softmax(amplitudes, dim=1)  # (B, k)
        total = torch.zeros_like(x)
        for period in torch.unique(periods).tolist():
            chosen = periods == period  # (B, k); one sample may pick a period twice
            rows = chosen.any(dim=1).nonzero().squeeze(1)
            weight = (weights * chosen).sum(dim=1)[rows]
            folded = self._fold_conv(x[rows], int(period))
            total = total.index_add(0, rows, folded * weight[:, None, None])
        return total + x


class TimesNet(nn.Module):
    """TimesNet (Wu et al. 2023): FFT periods, 2-D inception convolutions, one-step head.

    The embedded window (lookback steps) is extended by a linear map along time to
    lookback + 1 steps, as the paper does for the forecast horizon; the stacked TimesBlocks
    then refine all steps and a linear head reads the extra (forecast) step.
    """

    def __init__(
        self,
        input_size: int,
        lookback: int,
        d_model: int = 16,
        d_ff: int = 16,
        layers: int = 2,
        top_k: int = 2,
        num_kernels: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        _check_positive(
            input_size=input_size,
            lookback=lookback,
            d_model=d_model,
            d_ff=d_ff,
            layers=layers,
            top_k=top_k,
            num_kernels=num_kernels,
        )
        _check_dropout(dropout)
        self.input_size = input_size
        self.lookback = lookback
        self.embed = nn.Linear(input_size, d_model)
        self.position = nn.Parameter(torch.zeros(1, lookback, d_model))
        self.dropout = nn.Dropout(dropout)
        self.extend = nn.Linear(lookback, lookback + 1)
        self.blocks = nn.ModuleList(
            _TimesBlock(d_model, d_ff, num_kernels, top_k) for _ in range(layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(d_model) for _ in range(layers))
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_window(x, self.lookback, self.input_size)
        hidden = self.dropout(self.embed(x) + self.position)  # (B, L, d)
        hidden = self.extend(hidden.transpose(1, 2)).transpose(1, 2)  # (B, L + 1, d)
        for block, norm in zip(self.blocks, self.norms, strict=True):
            hidden = norm(block(hidden))
        out: torch.Tensor = self.head(hidden[:, -1])
        return out.squeeze(-1)


# ---------------------------------------------------------------- TimeMixer


class _SeriesDecomposition(nn.Module):
    """Moving-average trend (edge values repeated at both ends) and seasonal remainder."""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        half = (self.kernel_size - 1) // 2
        padded = torch.cat(
            [x[:, :1].expand(-1, half, -1), x, x[:, -1:].expand(-1, half, -1)], dim=1
        )
        trend = nn.functional.avg_pool1d(
            padded.transpose(1, 2), self.kernel_size, stride=1
        ).transpose(1, 2)
        return x - trend, trend


def _time_mlp(length_in: int, length_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(length_in, length_out), nn.GELU(), nn.Linear(length_out, length_out)
    )


class _PastDecomposableMixing(nn.Module):
    """Seasonal parts mixed bottom-up (fine to coarse), trend parts top-down (coarse to fine)."""

    def __init__(
        self, lengths: list[int], d_model: int, d_ff: int, moving_avg: int, dropout: float
    ) -> None:
        super().__init__()
        self.decompose = _SeriesDecomposition(moving_avg)
        self.season_up = nn.ModuleList(
            _time_mlp(lengths[i], lengths[i + 1]) for i in range(len(lengths) - 1)
        )
        self.trend_down = nn.ModuleList(
            _time_mlp(lengths[i + 1], lengths[i]) for i in range(len(lengths) - 1)
        )
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model), nn.Dropout(dropout)
        )

    def forward(self, scales: list[torch.Tensor]) -> list[torch.Tensor]:
        seasons: list[torch.Tensor] = []
        trends: list[torch.Tensor] = []
        for h in scales:  # each (B, L_m, d); mix along time as (B, d, L_m)
            season, trend = self.decompose(h)
            seasons.append(season.transpose(1, 2))
            trends.append(trend.transpose(1, 2))
        mixed_season = [seasons[0]]
        for i, mlp in enumerate(self.season_up):
            mixed_season.append(seasons[i + 1] + mlp(mixed_season[-1]))
        mixed_trend = [trends[-1]]
        for i in range(len(self.trend_down) - 1, -1, -1):
            mixed_trend.insert(0, trends[i] + self.trend_down[i](mixed_trend[0]))
        return [
            h + self.feed_forward((s + t).transpose(1, 2))
            for h, s, t in zip(scales, mixed_season, mixed_trend, strict=True)
        ]


class TimeMixer(nn.Module):
    """Compact TimeMixer (Wang et al. 2024) with one-step future multipredictor mixing.

    Scales are the window and ``down_sampling_layers`` successive average-pool halvings
    (floor), so ``lookback`` must be at least ``2 ** down_sampling_layers``.
    """

    def __init__(
        self,
        input_size: int,
        lookback: int,
        d_model: int = 16,
        d_ff: int = 32,
        layers: int = 2,
        down_sampling_layers: int = 2,
        moving_avg: int = 5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        _check_positive(
            input_size=input_size,
            lookback=lookback,
            d_model=d_model,
            d_ff=d_ff,
            layers=layers,
            moving_avg=moving_avg,
        )
        if down_sampling_layers < 0:
            raise ValueError("down_sampling_layers must be >= 0")
        if moving_avg % 2 == 0:
            raise ValueError("moving_avg must be odd")
        if lookback < 2**down_sampling_layers:
            raise ValueError("lookback must be >= 2 ** down_sampling_layers")
        _check_dropout(dropout)
        self.input_size = input_size
        self.lookback = lookback
        self.down_sampling_layers = down_sampling_layers
        lengths = [lookback // 2**m for m in range(down_sampling_layers + 1)]
        self.embed = nn.Linear(input_size, d_model)
        self.mixing = nn.ModuleList(
            _PastDecomposableMixing(lengths, d_model, d_ff, moving_avg, dropout)
            for _ in range(layers)
        )
        self.predictors = nn.ModuleList(nn.Linear(length, 1) for length in lengths)
        self.projection = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_window(x, self.lookback, self.input_size)
        series = [x.transpose(1, 2)]  # (B, C, L)
        for _ in range(self.down_sampling_layers):
            series.append(nn.functional.avg_pool1d(series[-1], 2))
        scales = [self.embed(s.transpose(1, 2)) for s in series]  # each (B, L_m, d)
        for block in self.mixing:
            scales = block(scales)
        total = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
        for h, predictor in zip(scales, self.predictors, strict=True):
            future = predictor(h.transpose(1, 2)).squeeze(-1)  # (B, d)
            total = total + self.projection(future).squeeze(-1)
        return total
