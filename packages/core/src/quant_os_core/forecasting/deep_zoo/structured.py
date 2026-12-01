"""Structured deep forecasters: CNNs over windows, images and panels; graphs; limit order books.

Reimplemented from the papers (no code copied from any repository), sized for a CPU:

* ``CNN1DForecaster``: causal dilated 1-D convolutions over a ``(B, L, C)`` window; the head
  reads the last step together with a global average over time.
* ``gramian_angular_field`` and ``CNN2DForecaster``: each channel's window becomes a Gramian
  Angular Field image (Wang & Oates, 2015) and a small 2-D CNN reads the image stack.
* ``GraphConvLayer`` (Kipf & Welling, 2017), ``GraphAttentionLayer`` (Velickovic et al., 2018)
  and ``AssetGraphForecaster``: a per-asset GRU encoder, graph layers that mix information
  across assets (fixed, correlation-based or learned adjacency, Graph WaveNet / MTGNN style)
  and a per-asset head. ``correlation_adjacency`` builds a graph from a returns panel.
* ``CNN3DForecaster``: the asset panel as a 3-D volume read by ``Conv3d``.
* ``DeepLOB`` (Zhang, Zohren & Roberts, 2019), compact: convolutions over limit order book
  snapshots, an inception module and an LSTM, classifying the next move as down/flat/up.
  ``lob_mid_price_labels`` builds the matching labels.

Contracts:

* Single series: constructor ``(input_size, lookback, ...)``, ``forward(x: (B, L, C)) -> (B,)``.
* Panel: ``forward(x: (B, N assets, L, C)) -> (B, N)``.
* ``DeepLOB``: ``forward(x: (B, T, 4 * levels)) -> logits (B, 3)``.

Research only: nothing here sizes or sends an order.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - optional dependency
    raise RuntimeError(
        "PyTorch is required for quant_os_core.forecasting.deep_zoo.structured; "
        "install quant-os[dl]"
    ) from exc

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
GafKind = Literal["summation", "difference"]
GraphKind = Literal["gat", "gcn"]

__all__ = [
    "AssetGraphForecaster",
    "CNN1DForecaster",
    "CNN2DForecaster",
    "CNN3DForecaster",
    "DeepLOB",
    "GraphAttentionLayer",
    "GraphConvLayer",
    "correlation_adjacency",
    "gramian_angular_field",
    "lob_mid_price_labels",
    "normalize_adjacency",
]


def _check_window(x: torch.Tensor, lookback: int, input_size: int) -> None:
    if x.ndim != 3 or x.shape[1] != lookback or x.shape[2] != input_size:
        raise ValueError(f"expected x of shape (B, {lookback}, {input_size}), got {tuple(x.shape)}")


def _check_panel(x: torch.Tensor, n_assets: int, lookback: int, input_size: int) -> None:
    if x.ndim != 4 or tuple(x.shape[1:]) != (n_assets, lookback, input_size):
        raise ValueError(
            f"expected x of shape (B, {n_assets}, {lookback}, {input_size}), got {tuple(x.shape)}"
        )


def _check_sizes(**sizes: int) -> None:
    bad = [name for name, value in sizes.items() if value < 1]
    if bad:
        raise ValueError(f"{', '.join(bad)} must be >= 1")


# ---------------------------------------------------------------- 1-D CNN


class _CausalConv1d(nn.Module):
    def __init__(self, ch_in: int, ch_out: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(ch_in, ch_out, kernel_size, dilation=dilation)
        self.skip: nn.Module = nn.Conv1d(ch_in, ch_out, 1) if ch_in != ch_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv: torch.Tensor = self.conv(nn.functional.pad(x, (self.pad, 0)))  # left pad: causal
        skip: torch.Tensor = self.skip(x)
        return torch.relu(conv) + skip


class CNN1DForecaster(nn.Module):
    """Causal dilated 1-D conv stack; the head reads the last step and the mean over time."""

    def __init__(
        self,
        input_size: int,
        lookback: int,
        channels: int = 16,
        layers: int = 3,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        _check_sizes(input_size=input_size, lookback=lookback, channels=channels, layers=layers)
        if kernel_size < 2:
            raise ValueError("kernel_size must be >= 2")
        self.input_size = input_size
        self.lookback = lookback
        self.net = nn.Sequential(
            *(
                _CausalConv1d(input_size if i == 0 else channels, channels, kernel_size, 2**i)
                for i in range(layers)
            )
        )
        self.head = nn.Linear(2 * channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_window(x, self.lookback, self.input_size)
        hidden: torch.Tensor = self.net(x.transpose(1, 2))  # (B, channels, L)
        pooled = torch.cat([hidden[:, :, -1], hidden.mean(dim=2)], dim=1)
        out: torch.Tensor = self.head(pooled)
        return out.squeeze(-1)


# ---------------------------------------------------------------- Gramian angular field + 2-D CNN


def gramian_angular_field(x: torch.Tensor, kind: GafKind = "summation") -> torch.Tensor:
    """Gramian Angular Field of each row of ``x`` (Wang & Oates, 2015): ``(B, L) -> (B, L, L)``.

    Each window is min-max scaled to ``[-1, 1]`` on its own values (a constant window maps to
    0), read as angles ``phi = arccos(s)``, and turned into ``cos(phi_i + phi_j)`` (GASF,
    symmetric) or ``sin(phi_i - phi_j)`` (GADF, antisymmetric). The trigonometric identities
    are evaluated algebraically, which is exact and avoids ``arccos`` at the end points.
    """
    if kind not in ("summation", "difference"):
        raise ValueError("kind must be 'summation' or 'difference'")
    if x.ndim != 2:
        raise ValueError(f"expected x of shape (B, L), got {tuple(x.shape)}")
    lo = x.min(dim=1, keepdim=True).values
    hi = x.max(dim=1, keepdim=True).values
    span = hi - lo
    safe = torch.where(span > 0, span, torch.ones_like(span))
    scaled = torch.where(span > 0, 2.0 * (x - lo) / safe - 1.0, torch.zeros_like(x))
    s = scaled.clamp(-1.0, 1.0)
    r = (1.0 - s * s).clamp_min(0.0).sqrt()  # sin(phi), phi in [0, pi]
    if kind == "summation":
        gaf = s.unsqueeze(2) * s.unsqueeze(1) - r.unsqueeze(2) * r.unsqueeze(1)
    else:
        gaf = r.unsqueeze(2) * s.unsqueeze(1) - s.unsqueeze(2) * r.unsqueeze(1)
    return gaf.clamp(-1.0, 1.0)


class CNN2DForecaster(nn.Module):
    """Each channel's window becomes a GAF image (channels -> image channels); 2-D CNN reads it.

    The GAF throws away level and scale (every window is min-max scaled), so the head also
    sees each channel's last value, minimum and maximum. The image is average-pooled to a
    ``pool x pool`` grid, which keeps coarse position (the latest step is the bottom-right
    corner).
    """

    def __init__(
        self,
        input_size: int,
        lookback: int,
        channels: int = 8,
        kind: GafKind = "summation",
        pool: int = 4,
    ) -> None:
        super().__init__()
        _check_sizes(input_size=input_size, lookback=lookback, channels=channels, pool=pool)
        if kind not in ("summation", "difference"):
            raise ValueError("kind must be 'summation' or 'difference'")
        self.input_size = input_size
        self.lookback = lookback
        self.kind: GafKind = kind
        self.body = nn.Sequential(
            nn.Conv2d(input_size, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(pool),
        )
        self.head = nn.Linear(channels * pool * pool + 3 * input_size, 1)

    def images(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, L, C) -> (B, C, L, L)`` GAF image stack."""
        _check_window(x, self.lookback, self.input_size)
        batch = x.shape[0]
        rows = x.transpose(1, 2).reshape(batch * self.input_size, self.lookback)
        gaf = gramian_angular_field(rows, self.kind)
        return gaf.reshape(batch, self.input_size, self.lookback, self.lookback)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats: torch.Tensor = self.body(self.images(x)).flatten(1)
        scale = torch.cat([x[:, -1, :], x.min(dim=1).values, x.max(dim=1).values], dim=1)
        out: torch.Tensor = self.head(torch.cat([feats, scale], dim=1))
        return out.squeeze(-1)


# ---------------------------------------------------------------- graphs


def normalize_adjacency(adj: torch.Tensor) -> torch.Tensor:
    """Kipf & Welling renormalisation ``D^-1/2 (A + I) D^-1/2`` for ``(N, N)`` or ``(B, N, N)``."""
    if adj.ndim not in (2, 3) or adj.shape[-1] != adj.shape[-2]:
        raise ValueError(f"expected adjacency of shape (N, N) or (B, N, N), got {tuple(adj.shape)}")
    eye = torch.eye(adj.shape[-1], dtype=adj.dtype, device=adj.device)
    a_hat = adj + eye
    inv_sqrt = a_hat.sum(dim=-1).clamp_min(1e-12).rsqrt()
    return inv_sqrt.unsqueeze(-1) * a_hat * inv_sqrt.unsqueeze(-2)


class GraphConvLayer(nn.Module):
    """Graph convolution (Kipf & Welling, 2017): ``norm(A + I) @ H @ W``.

    ``forward(h: (B, N, F_in), adj: (N, N) | (B, N, N)) -> (B, N, F_out)``. ``adj`` holds
    non-negative edge weights; self loops are added by the normalisation.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        _check_sizes(in_features=in_features, out_features=out_features)
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        if h.ndim != 3:
            raise ValueError(f"expected h of shape (B, N, F), got {tuple(h.shape)}")
        norm = normalize_adjacency(adj)
        out: torch.Tensor = self.linear(torch.matmul(norm, h))
        return out


class GraphAttentionLayer(nn.Module):
    """Multi-head graph attention (Velickovic et al., 2018).

    ``e_ij = LeakyReLU(a_dst . W h_i + a_src . W h_j)``, softmax over the neighbours ``j`` of
    ``i`` given by ``adj`` (non-zero = edge; self loops are always added, so every row has a
    neighbour). Non-edges get exactly zero attention. An optional additive ``bias`` on the
    logits (``(N, N)`` or ``(B, N, N)``) lets a learned graph steer attention. Heads are
    concatenated (``concat=True``) or averaged. The last attention weights are kept, detached,
    in ``last_attention`` with shape ``(B, heads, N, N)``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        heads: int = 2,
        concat: bool = True,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        _check_sizes(in_features=in_features, out_features=out_features, heads=heads)
        if negative_slope < 0:
            raise ValueError("negative_slope must be >= 0")
        self.heads = heads
        self.out_features = out_features
        self.concat = concat
        self.negative_slope = negative_slope
        self.linear = nn.Linear(in_features, heads * out_features, bias=False)
        self.att_src = nn.Parameter(torch.empty(heads, out_features))
        self.att_dst = nn.Parameter(torch.empty(heads, out_features))
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        self.last_attention: torch.Tensor | None = None

    def forward(
        self, h: torch.Tensor, adj: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        if h.ndim != 3:
            raise ValueError(f"expected h of shape (B, N, F), got {tuple(h.shape)}")
        batch, n, _ = h.shape
        if adj.ndim not in (2, 3) or tuple(adj.shape[-2:]) != (n, n):
            raise ValueError(f"expected adjacency of shape (N, N) or (B, N, N) with N={n}")
        wh = self.linear(h).view(batch, n, self.heads, self.out_features)
        score_dst = (wh * self.att_dst).sum(-1)  # (B, N, heads)
        score_src = (wh * self.att_src).sum(-1)
        logits = score_dst.permute(0, 2, 1).unsqueeze(-1) + score_src.permute(0, 2, 1).unsqueeze(-2)
        logits = nn.functional.leaky_relu(logits, self.negative_slope)  # (B, heads, N, N)
        if bias is not None:
            logits = logits + (bias.unsqueeze(1) if bias.ndim == 3 else bias)
        eye = torch.eye(n, dtype=torch.bool, device=h.device)
        mask = (adj != 0) | eye
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        logits = logits.masked_fill(~mask, float("-inf"))
        attention = torch.softmax(logits, dim=-1)
        self.last_attention = attention.detach()
        out = torch.einsum("bhij,bjhf->bihf", attention, wh)  # (B, N, heads, F)
        if self.concat:
            return out.reshape(batch, n, self.heads * self.out_features)
        return out.mean(dim=2)


def correlation_adjacency(returns: npt.ArrayLike, threshold: float = 0.5) -> FloatArray:
    """Graph from a ``(T, N)`` returns panel: edge where ``|corr| > threshold``, plus self loops.

    Constant columns have undefined correlation and get no edges (only their self loop).
    """
    data = np.asarray(returns, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError("returns must be a 2-D (T, N) array")
    if data.shape[0] < 3 or data.shape[1] < 1:
        raise ValueError("returns needs at least 3 rows and 1 column")
    if not np.isfinite(data).all():
        raise ValueError("returns must be finite")
    if not 0.0 <= threshold < 1.0:
        raise ValueError("threshold must be in [0, 1)")
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.atleast_2d(np.corrcoef(data, rowvar=False))
    corr = np.nan_to_num(corr, nan=0.0)
    adj = (np.abs(corr) > threshold).astype(np.float64)
    np.fill_diagonal(adj, 1.0)
    return adj


class AssetGraphForecaster(nn.Module):
    """Cross-asset forecaster: per-asset GRU -> graph layers -> per-asset head.

    ``forward(x: (B, N, L, C)) -> (B, N)``. The GRU (shared by all assets) encodes each asset's
    window into a vector; ``graph_layers`` GAT or GCN layers mix those vectors across assets
    (with residual connections and ELU); the head reads the asset's own encoding next to its
    graph-mixed one.

    ``adjacency`` is an ``(N, N)`` array of non-negative edge weights (for example from
    ``correlation_adjacency``); ``None`` means a fully connected graph. ``learn_adjacency``
    adds a learnable node-embedding graph ``softmax(ReLU(E E^T))`` (row softmax; Graph WaveNet
    / MTGNN style). For GCN it is added to the fixed weights; for GAT the fixed graph stays the
    attention mask and the log of the learned weights is added to the attention logits.
    """

    def __init__(
        self,
        input_size: int,
        lookback: int,
        n_assets: int,
        adjacency: npt.ArrayLike | None = None,
        kind: GraphKind = "gat",
        learn_adjacency: bool = False,
        hidden: int = 16,
        graph_layers: int = 1,
        heads: int = 2,
        embed_dim: int = 8,
    ) -> None:
        super().__init__()
        _check_sizes(
            input_size=input_size,
            lookback=lookback,
            n_assets=n_assets,
            hidden=hidden,
            graph_layers=graph_layers,
            heads=heads,
            embed_dim=embed_dim,
        )
        if kind not in ("gat", "gcn"):
            raise ValueError("kind must be 'gat' or 'gcn'")
        if adjacency is None:
            adj = np.ones((n_assets, n_assets))
        else:
            adj = np.asarray(adjacency, dtype=np.float64)
            if adj.shape != (n_assets, n_assets):
                raise ValueError(f"adjacency must have shape ({n_assets}, {n_assets})")
            if not np.isfinite(adj).all() or (adj < 0).any():
                raise ValueError("adjacency must be finite and non-negative")
        self.input_size = input_size
        self.lookback = lookback
        self.n_assets = n_assets
        self.kind: GraphKind = kind
        self.register_buffer("adjacency", torch.as_tensor(adj, dtype=torch.float32))
        self.embedding: nn.Parameter | None = (
            nn.Parameter(torch.randn(n_assets, embed_dim)) if learn_adjacency else None
        )
        self.encoder = nn.GRU(input_size, hidden, batch_first=True)
        self.graph = nn.ModuleList(
            GraphAttentionLayer(hidden, hidden, heads=heads, concat=False)
            if kind == "gat"
            else GraphConvLayer(hidden, hidden)
            for _ in range(graph_layers)
        )
        self.head = nn.Linear(2 * hidden, 1)

    def learned_adjacency(self) -> torch.Tensor | None:
        """Row-stochastic ``softmax(ReLU(E E^T))`` or ``None`` without ``learn_adjacency``."""
        if self.embedding is None:
            return None
        return torch.softmax(torch.relu(self.embedding @ self.embedding.T), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_panel(x, self.n_assets, self.lookback, self.input_size)
        batch = x.shape[0]
        flat = x.reshape(batch * self.n_assets, self.lookback, self.input_size)
        _, h_last = self.encoder(flat)
        encoded = h_last[-1].reshape(batch, self.n_assets, -1)
        fixed = self.get_buffer("adjacency")
        learned = self.learned_adjacency()
        h = encoded
        for layer in self.graph:
            if isinstance(layer, GraphAttentionLayer):
                bias = None if learned is None else torch.log(learned + 1e-8)
                mixed = layer(h, fixed, bias)
            else:
                mixed = layer(h, fixed if learned is None else fixed + learned)
            h = h + nn.functional.elu(mixed)
        out: torch.Tensor = self.head(torch.cat([encoded, h], dim=-1))
        return out.squeeze(-1)


# ---------------------------------------------------------------- 3-D CNN


class CNN3DForecaster(nn.Module):
    """The asset panel as a 3-D volume read by ``Conv3d``: ``(B, N, L, C) -> (B, N)``.

    Layout: ``(B, N, L, C)`` is permuted to ``(batch, channels=C, depth=N assets,
    height=L time, width=1)``. Kernels span ``asset_kernel`` neighbouring assets (zero-padded
    so every asset keeps its slot) and ``time_kernel`` steps (left-padded: causal). The
    output at each asset reads its last step and its mean over time through a shared head.
    Neighbourhoods follow the order of the asset axis, so a stable, meaningful ordering
    (for example by sector) matters; ``asset_kernel=1`` disables cross-asset mixing.
    """

    def __init__(
        self,
        input_size: int,
        lookback: int,
        n_assets: int,
        channels: int = 8,
        asset_kernel: int = 3,
        time_kernel: int = 3,
    ) -> None:
        super().__init__()
        _check_sizes(
            input_size=input_size,
            lookback=lookback,
            n_assets=n_assets,
            channels=channels,
            time_kernel=time_kernel,
        )
        if asset_kernel < 1 or asset_kernel % 2 == 0:
            raise ValueError("asset_kernel must be a positive odd number")
        self.input_size = input_size
        self.lookback = lookback
        self.n_assets = n_assets
        self.time_pad = time_kernel - 1
        kernel = (asset_kernel, time_kernel, 1)
        self.conv1 = nn.Conv3d(input_size, channels, kernel, padding=(asset_kernel // 2, 0, 0))
        self.conv2 = nn.Conv3d(channels, channels, kernel, padding=(asset_kernel // 2, 0, 0))
        self.head = nn.Linear(2 * channels, 1)

    def _causal(self, conv: nn.Module, v: torch.Tensor) -> torch.Tensor:
        # pad order for 5-D input: (W left, W right, H left, H right, D left, D right)
        out: torch.Tensor = conv(nn.functional.pad(v, (0, 0, self.time_pad, 0)))
        return torch.relu(out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_panel(x, self.n_assets, self.lookback, self.input_size)
        volume = x.permute(0, 3, 1, 2).unsqueeze(-1)  # (B, C, N, L, 1)
        h = self._causal(self.conv2, self._causal(self.conv1, volume)).squeeze(-1)
        pooled = torch.cat([h[..., -1], h.mean(dim=-1)], dim=1)  # (B, 2 * channels, N)
        out: torch.Tensor = self.head(pooled.transpose(1, 2))
        return out.squeeze(-1)


# ---------------------------------------------------------------- DeepLOB


class _TimeConv(nn.Module):
    """``(k, 1)`` convolution along time, left-padded so step ``t`` sees only steps ``<= t``."""

    def __init__(self, ch_in: int, ch_out: int, kernel: int) -> None:
        super().__init__()
        self.pad = kernel - 1
        self.conv = nn.Conv2d(ch_in, ch_out, (kernel, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.conv(nn.functional.pad(x, (0, 0, self.pad, 0)))
        return out


def _leaky(slope: float) -> nn.Module:
    return nn.LeakyReLU(slope)


class DeepLOB(nn.Module):
    """Compact DeepLOB (Zhang, Zohren & Roberts, 2019) over limit order book snapshots.

    Input ``(B, T, 4 * levels)``: per level, in order, ask price, ask size, bid price, bid size
    (the FI-2010 layout), best level first. The network:

    1. ``(1, 2)`` stride-2 conv: combines each price with its size, then two time convs.
    2. ``(1, 2)`` stride-2 conv: combines the ask and bid side of each level, then time convs.
    3. ``(1, levels)`` conv: combines all levels, then time convs.
    4. Inception module over time: 1x1 -> 3x1, 1x1 -> 5x1, and 3x1 max-pool -> 1x1 branches.
    5. LSTM over time; a linear head on the last step gives logits over (down, flat, up).

    Time convolutions and pooling are left-padded, so no step reads a later snapshot. Defaults
    are smaller than the paper (16/32/64) to stay quick on a CPU.
    """

    def __init__(
        self,
        levels: int = 10,
        conv_channels: int = 8,
        inception_channels: int = 16,
        lstm_hidden: int = 32,
        n_classes: int = 3,
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()
        _check_sizes(
            levels=levels,
            conv_channels=conv_channels,
            inception_channels=inception_channels,
            lstm_hidden=lstm_hidden,
        )
        if n_classes < 2:
            raise ValueError("n_classes must be >= 2")
        if negative_slope < 0:
            raise ValueError("negative_slope must be >= 0")
        self.levels = levels
        self.n_features = 4 * levels
        c, ic, s = conv_channels, inception_channels, negative_slope

        def block(first: nn.Module) -> nn.Sequential:
            return nn.Sequential(
                first, _leaky(s), _TimeConv(c, c, 4), _leaky(s), _TimeConv(c, c, 4), _leaky(s)
            )

        self.price_size = block(nn.Conv2d(1, c, (1, 2), stride=(1, 2)))
        self.ask_bid = block(nn.Conv2d(c, c, (1, 2), stride=(1, 2)))
        self.across_levels = block(nn.Conv2d(c, c, (1, levels)))
        self.branch3 = nn.Sequential(
            nn.Conv2d(c, ic, 1), _leaky(s), _TimeConv(ic, ic, 3), _leaky(s)
        )
        self.branch5 = nn.Sequential(
            nn.Conv2d(c, ic, 1), _leaky(s), _TimeConv(ic, ic, 5), _leaky(s)
        )
        self.pool_proj = nn.Sequential(nn.Conv2d(c, ic, 1), _leaky(s))
        self.lstm = nn.LSTM(3 * ic, lstm_hidden, batch_first=True)
        self.head = nn.Linear(lstm_hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.n_features or x.shape[1] < 1:
            raise ValueError(f"expected x of shape (B, T, {self.n_features}), got {tuple(x.shape)}")
        h = self.price_size(x.unsqueeze(1))  # (B, c, T, 2 * levels)
        h = self.ask_bid(h)  # (B, c, T, levels)
        h = self.across_levels(h)  # (B, c, T, 1)
        pooled = nn.functional.max_pool2d(
            nn.functional.pad(h, (0, 0, 2, 0), mode="replicate"), (3, 1), stride=1
        )
        mixed = torch.cat([self.branch3(h), self.branch5(h), self.pool_proj(pooled)], dim=1)
        seq = mixed.squeeze(-1).transpose(1, 2)  # (B, T, 3 * ic)
        out, _ = self.lstm(seq)
        logits: torch.Tensor = self.head(out[:, -1, :])
        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Class probabilities ``(B, n_classes)`` (down, flat, up); no gradient is tracked."""
        with torch.no_grad():
            return torch.softmax(self.forward(x), dim=-1)


def lob_mid_price_labels(mid: npt.ArrayLike, horizon: int, threshold: float) -> IntArray:
    """Down/flat/up labels ``{0, 1, 2}`` from the smoothed future mid-price change.

    ``l_t = (mean(p_{t+1}, ..., p_{t+horizon}) - p_t) / p_t`` (the DeepLOB smoothing): label 2
    if ``l_t > threshold``, 0 if ``l_t < -threshold``, else 1. The label at ``t`` uses only
    the next ``horizon`` mids, nothing further. The last ``horizon`` entries have no complete
    future window and are ``-1``: drop them (``labels >= 0``) before training.
    """
    prices = np.asarray(mid, dtype=np.float64)
    if prices.ndim != 1:
        raise ValueError("mid must be a 1-D array")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if threshold < 0:
        raise ValueError("threshold must be >= 0")
    if prices.size <= horizon:
        raise ValueError("mid needs more than horizon points")
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("mid must be finite and positive")
    n = prices.size
    csum = np.concatenate([[0.0], np.cumsum(prices)])
    t = np.arange(n - horizon)
    future_mean = (csum[t + horizon + 1] - csum[t + 1]) / horizon
    change = (future_mean - prices[t]) / prices[t]
    labels = np.full(n, -1, dtype=np.int64)
    labels[t] = np.where(change > threshold, 2, np.where(change < -threshold, 0, 1))
    return labels
