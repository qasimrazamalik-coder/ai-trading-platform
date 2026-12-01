"""Formulaic alpha operators, an Alpha158-style feature set and IC-based signal evaluation.

Panels are 2-D float arrays shaped ``(T, N)``: rows are time (oldest first), columns are
assets, NaN marks a missing value. Every time-series operator looks only backward: row ``t``
uses rows ``t - w + 1 .. t``, so the first ``w - 1`` rows are NaN, and a window holding any
NaN gives NaN. Cross-sectional operators work row by row and skip NaN cells.

The operator set is inspired by Microsoft Qlib's expression engine and WorldQuant's
"101 Formulaic Alphas"; it is a clean reimplementation, no code is copied. Research tools
only: nothing here sizes or sends orders.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike, NDArray

from quant_os_core.quant._validation import FloatArray

ICMethod = Literal["pearson", "spearman"]
_Reducer = Callable[[FloatArray], FloatArray]

_DEFAULT_EPS = 1e-12
# A window whose spread is below this fraction of |mean| is treated as constant.
_REL_FLAT = 1e-12
_MIN_IC_ASSETS = 3


@dataclass(frozen=True, slots=True)
class ICSummary:
    """Summary of a per-period information coefficient series (NaN periods dropped)."""

    mean_ic: float
    ic_std: float
    icir: float
    t_stat: float
    hit_rate: float
    n: int


# ----------------------------------------------------------------------------- validation


def _panel(values: ArrayLike, name: str = "x") -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2-D (time, assets) panel")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if np.isinf(array).any():
        raise ValueError(f"{name} must not contain infinite values")
    return array.copy()


def _pair(x: ArrayLike, y: ArrayLike, x_name: str, y_name: str) -> tuple[FloatArray, FloatArray]:
    a = _panel(x, x_name)
    b = _panel(y, y_name)
    if a.shape != b.shape:
        raise ValueError(f"{x_name} and {y_name} must have the same shape")
    return a, b


def _check_int(value: int, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return int(value)


def _rolling(panel: FloatArray, w: int, reduce: _Reducer) -> FloatArray:
    """Apply ``reduce`` to ``(T - w + 1, N, w)`` trailing windows and NaN-pad the warm-up."""
    out = np.full_like(panel, np.nan)
    if w <= panel.shape[0]:
        out[w - 1 :] = reduce(sliding_window_view(panel, w, axis=0))
    return out


def _flat(spread: FloatArray, mean: FloatArray) -> NDArray[np.bool_]:
    return np.asarray(spread <= _REL_FLAT * np.abs(mean), dtype=np.bool_)


# ----------------------------------------------------------------------------- element-wise


def safe_div(num: ArrayLike, den: ArrayLike, eps: float = _DEFAULT_EPS) -> FloatArray:
    """Element-wise ``num / den``; NaN where ``|den| < eps`` (or is zero) or a side is NaN."""
    if not (math.isfinite(eps) and eps >= 0):
        raise ValueError("eps must be finite and >= 0")
    n = np.asarray(num, dtype=np.float64)
    d = np.asarray(den, dtype=np.float64)
    bad = ~(np.abs(d) >= eps) | (d == 0.0)
    return np.asarray(np.where(bad, np.nan, n / np.where(bad, 1.0, d)), dtype=np.float64)


def signed_power(x: ArrayLike, exponent: float) -> FloatArray:
    """``sign(x) * |x| ** exponent`` element-wise (NaN stays NaN)."""
    if not math.isfinite(exponent):
        raise ValueError("exponent must be finite")
    arr = np.asarray(x, dtype=np.float64)
    return np.asarray(np.sign(arr) * np.abs(arr) ** exponent, dtype=np.float64)


# ----------------------------------------------------------------------------- time series


def delay(x: ArrayLike, d: int) -> FloatArray:
    """Value ``d`` rows ago; the first ``d`` rows are NaN."""
    panel = _panel(x)
    lag = _check_int(d, "d", 0)
    out = np.full_like(panel, np.nan)
    if lag < panel.shape[0]:
        out[lag:] = panel[: panel.shape[0] - lag]
    return out


def delta(x: ArrayLike, d: int) -> FloatArray:
    """``x - delay(x, d)`` for ``d >= 1``."""
    lag = _check_int(d, "d", 1)
    panel = _panel(x)
    return panel - delay(panel, lag)


def ts_sum(x: ArrayLike, w: int) -> FloatArray:
    """Trailing sum over ``w`` rows."""
    return _rolling(_panel(x), _check_int(w, "window", 1), lambda v: v.sum(axis=-1))


def ts_mean(x: ArrayLike, w: int) -> FloatArray:
    """Trailing mean over ``w`` rows."""
    return _rolling(_panel(x), _check_int(w, "window", 1), lambda v: v.mean(axis=-1))


def ts_std(x: ArrayLike, w: int) -> FloatArray:
    """Trailing sample standard deviation (ddof=1) over ``w >= 2`` rows."""
    return _rolling(_panel(x), _check_int(w, "window", 2), lambda v: v.std(axis=-1, ddof=1))


def ts_min(x: ArrayLike, w: int) -> FloatArray:
    """Trailing minimum over ``w`` rows."""
    return _rolling(_panel(x), _check_int(w, "window", 1), lambda v: v.min(axis=-1))


def ts_max(x: ArrayLike, w: int) -> FloatArray:
    """Trailing maximum over ``w`` rows."""
    return _rolling(_panel(x), _check_int(w, "window", 1), lambda v: v.max(axis=-1))


def ts_argmax(x: ArrayLike, w: int) -> FloatArray:
    """Offset of the window maximum from the window start (0 = oldest, ``w - 1`` = latest).

    Ties resolve to the oldest occurrence.
    """
    return _rolling(_panel(x), _check_int(w, "window", 1), lambda v: _arg(v, np.argmax))


def ts_argmin(x: ArrayLike, w: int) -> FloatArray:
    """Offset of the window minimum from the window start (0 = oldest, ``w - 1`` = latest)."""
    return _rolling(_panel(x), _check_int(w, "window", 1), lambda v: _arg(v, np.argmin))


def ts_rank(x: ArrayLike, w: int) -> FloatArray:
    """Percentile rank of the latest value in its window, in ``[1/w, 1]``; ties averaged.

    Equals ``(count_below + (count_equal + 1) / 2) / w``.
    """
    window = _check_int(w, "window", 1)

    def rank(v: FloatArray) -> FloatArray:
        last = v[..., -1:]
        below = (v < last).sum(axis=-1)
        equal = (v == last).sum(axis=-1)
        out = (below + (equal + 1) / 2.0) / window
        return np.where(np.isnan(v).any(axis=-1), np.nan, out)

    return _rolling(_panel(x), window, rank)


def ts_cov(x: ArrayLike, y: ArrayLike, w: int) -> FloatArray:
    """Trailing sample covariance (ddof=1) over ``w >= 2`` rows."""
    a, b = _pair(x, y, "x", "y")
    window = _check_int(w, "window", 2)
    joint = np.stack([a, b], axis=-1)

    def cov(v: FloatArray) -> FloatArray:
        dev = v - v.mean(axis=-1, keepdims=True)
        return np.asarray((dev[:, :, 0] * dev[:, :, 1]).sum(axis=-1) / (window - 1))

    return _rolling_pair(joint, window, cov)


def ts_corr(x: ArrayLike, y: ArrayLike, w: int) -> FloatArray:
    """Trailing Pearson correlation over ``w >= 2`` rows; NaN when either window is flat."""
    a, b = _pair(x, y, "x", "y")
    window = _check_int(w, "window", 2)
    joint = np.stack([a, b], axis=-1)

    def corr(v: FloatArray) -> FloatArray:
        mean = v.mean(axis=-1, keepdims=True)
        dev = v - mean
        spread = np.sqrt((dev * dev).sum(axis=-1))
        flat = _flat(spread, mean[..., 0]).any(axis=-1)
        num = (dev[:, :, 0] * dev[:, :, 1]).sum(axis=-1)
        den = np.where(flat, 1.0, spread[:, :, 0] * spread[:, :, 1])
        return np.where(flat, np.nan, np.clip(num / den, -1.0, 1.0))

    return _rolling_pair(joint, window, corr)


def decay_linear(x: ArrayLike, w: int) -> FloatArray:
    """Linearly decaying weighted mean; weights ``1..w`` normalised, newest row heaviest."""
    window = _check_int(w, "window", 1)
    weights = np.arange(1, window + 1, dtype=np.float64)
    weights /= weights.sum()
    return _rolling(_panel(x), window, lambda v: np.asarray(v @ weights))


def ewm(x: ArrayLike, halflife: float) -> FloatArray:
    """Recursive exponential mean ``s_t = a x_t + (1 - a) s_(t-1)``, ``a = 1 - 0.5**(1/hl)``.

    Each column starts at its first valid value; a NaN input carries the previous state
    forward. There is no window, so only leading missing values are NaN.
    """
    panel = _panel(x)
    if not (math.isfinite(halflife) and halflife > 0):
        raise ValueError("halflife must be finite and > 0")
    alpha = 1.0 - 0.5 ** (1.0 / halflife)
    out = np.full_like(panel, np.nan)
    state = np.full(panel.shape[1], np.nan)
    for t in range(panel.shape[0]):
        row = panel[t]
        blended = np.where(np.isnan(state), row, alpha * row + (1.0 - alpha) * state)
        state = np.where(np.isnan(row), state, blended)
        out[t] = state
    return out


def _arg(v: FloatArray, fn: Callable[..., np.ndarray]) -> FloatArray:
    idx = fn(np.nan_to_num(v), axis=-1).astype(np.float64)
    return np.where(np.isnan(v).any(axis=-1), np.nan, idx)


def _rolling_pair(joint: FloatArray, w: int, reduce: _Reducer) -> FloatArray:
    """Like `_rolling` for a ``(T, N, 2)`` stack; windows are ``(T - w + 1, N, 2, w)``."""
    out = np.full(joint.shape[:2], np.nan)
    if w <= joint.shape[0]:
        out[w - 1 :] = reduce(sliding_window_view(joint, w, axis=0))
    return out


# ----------------------------------------------------------------------------- cross-section


def _avg_rank(values: FloatArray) -> FloatArray:
    """1-based average ranks of a NaN-free 1-D array."""
    ordered = np.sort(values)
    below = np.searchsorted(ordered, values, side="left")
    upto = np.searchsorted(ordered, values, side="right")
    return np.asarray((below + upto + 1) / 2.0, dtype=np.float64)


def cs_rank(x: ArrayLike) -> FloatArray:
    """Per-row percentile rank ``rank / n_valid`` in ``(0, 1]``; ties averaged, NaN kept."""
    panel = _panel(x)
    out = np.full_like(panel, np.nan)
    for t in range(panel.shape[0]):
        valid = ~np.isnan(panel[t])
        if valid.any():
            out[t, valid] = _avg_rank(panel[t, valid]) / valid.sum()
    return out


def _row_moments(panel: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    count = (~np.isnan(panel)).sum(axis=1).astype(np.float64)
    safe = np.maximum(count, 1.0)
    mean = np.where(count > 0, np.nansum(panel, axis=1) / safe, np.nan)
    sq = np.nansum((panel - mean[:, None]) ** 2, axis=1)
    std = np.where(count > 0, np.sqrt(sq / safe), np.nan)
    return mean, std, count


def cs_demean(x: ArrayLike) -> FloatArray:
    """Subtract each row's NaN-aware mean."""
    panel = _panel(x)
    mean, _, _ = _row_moments(panel)
    return panel - mean[:, None]


def cs_zscore(x: ArrayLike) -> FloatArray:
    """Per-row ``(x - mean) / std`` (population std); NaN rows with < 2 values or zero spread."""
    panel = _panel(x)
    mean, std, count = _row_moments(panel)
    ok = (count >= 2) & ~_flat(std, mean) & (std > 0)
    scale = np.where(ok, std, np.nan)
    return (panel - mean[:, None]) / scale[:, None]


# ----------------------------------------------------------------------------- features


def alpha158_lite(
    open_: ArrayLike,
    high: ArrayLike,
    low: ArrayLike,
    close: ArrayLike,
    volume: ArrayLike,
    windows: tuple[int, ...] = (5, 10, 20, 60),
) -> dict[str, FloatArray]:
    """A documented subset of Qlib Alpha158-style features, each a ``(T, N)`` panel.

    Candle shape (no window): ``KMID (c-o)/o``, ``KLEN (h-l)/o``, ``KMID2 (c-o)/(h-l)``,
    ``KUP (h-max(o,c))/o``, ``KUP2 (h-max(o,c))/(h-l)``, ``KLOW (min(o,c)-l)/o``,
    ``KLOW2 (min(o,c)-l)/(h-l)``, ``KSFT (2c-h-l)/o``, ``OPEN0 o/c``, ``HIGH0 h/c``,
    ``LOW0 l/c``.

    Per window ``d`` (keys like ``"ROC5"``): ``ROC c[t-d]/c`` (Qlib convention), ``MA``
    mean(c)/c, ``STD`` std(c)/c, ``MAX`` max(h)/c, ``MIN`` min(l)/c, ``RANK`` ts_rank(c),
    ``RSV (c-min(l))/(max(h)-min(l))``, ``IMAX``/``IMIN`` (argmax(h)+1)/d and (argmin(l)+1)/d,
    ``CORR`` corr(c, log(1+v)), ``CORD`` corr(c/c[t-1], log(1+v/v[t-1])), ``CNTP`` share of
    up days, ``SUMP`` sum of gains / sum of |moves| (RSI-like), ``VMA`` mean(v)/v, ``VSTD``
    std(v)/v, ``WVMA`` std(|r| v)/mean(|r| v). Ratios use `safe_div`, so a zero denominator
    gives NaN rather than a huge number.
    """
    o = _panel(open_, "open_")
    h, lo, c, v = (
        _panel(a, n)
        for a, n in ((high, "high"), (low, "low"), (close, "close"), (volume, "volume"))
    )
    if not all(arr.shape == o.shape for arr in (h, lo, c, v)):
        raise ValueError("open_, high, low, close and volume must have the same shape")
    for arr, name in ((o, "open_"), (h, "high"), (lo, "low"), (c, "close")):
        if (arr <= 0).any():
            raise ValueError(f"{name} must be > 0")
    if (v < 0).any():
        raise ValueError("volume must be >= 0")
    if not windows:
        raise ValueError("windows must not be empty")
    ws = [_check_int(d, "window", 2) for d in windows]
    if len(set(ws)) != len(ws):
        raise ValueError("windows must be unique")

    rng = h - lo
    top, bottom = np.fmax(o, c), np.fmin(o, c)
    feats: dict[str, FloatArray] = {
        "KMID": safe_div(c - o, o),
        "KLEN": safe_div(rng, o),
        "KMID2": safe_div(c - o, rng),
        "KUP": safe_div(h - top, o),
        "KUP2": safe_div(h - top, rng),
        "KLOW": safe_div(bottom - lo, o),
        "KLOW2": safe_div(bottom - lo, rng),
        "KSFT": safe_div(2.0 * c - h - lo, o),
        "OPEN0": safe_div(o, c),
        "HIGH0": safe_div(h, c),
        "LOW0": safe_div(lo, c),
    }
    log_v = np.log1p(v)
    prev_c = delay(c, 1)
    move = c - prev_c
    ret = safe_div(c, prev_c)
    vol_chg = np.log1p(safe_div(v, delay(v, 1)))
    up = np.where(np.isnan(move), np.nan, (move > 0).astype(np.float64))
    gain = np.where(np.isnan(move), np.nan, np.fmax(move, 0.0))
    dollar = np.abs(ret - 1.0) * v
    for d in ws:
        hi_d, lo_d = ts_max(h, d), ts_min(lo, d)
        feats[f"ROC{d}"] = safe_div(delay(c, d), c)
        feats[f"MA{d}"] = safe_div(ts_mean(c, d), c)
        feats[f"STD{d}"] = safe_div(ts_std(c, d), c)
        feats[f"MAX{d}"] = safe_div(hi_d, c)
        feats[f"MIN{d}"] = safe_div(lo_d, c)
        feats[f"RANK{d}"] = ts_rank(c, d)
        feats[f"RSV{d}"] = safe_div(c - lo_d, hi_d - lo_d)
        feats[f"IMAX{d}"] = (ts_argmax(h, d) + 1.0) / d
        feats[f"IMIN{d}"] = (ts_argmin(lo, d) + 1.0) / d
        feats[f"CORR{d}"] = ts_corr(c, log_v, d)
        feats[f"CORD{d}"] = ts_corr(ret, vol_chg, d)
        feats[f"CNTP{d}"] = ts_mean(up, d)
        feats[f"SUMP{d}"] = safe_div(ts_sum(gain, d), ts_sum(np.abs(move), d))
        feats[f"VMA{d}"] = safe_div(ts_mean(v, d), v)
        feats[f"VSTD{d}"] = safe_div(ts_std(v, d), v)
        feats[f"WVMA{d}"] = safe_div(ts_std(dollar, d), ts_mean(dollar, d))
    return feats


# ----------------------------------------------------------------------------- evaluation


def forward_returns(close: ArrayLike, horizon: int = 1) -> FloatArray:
    """Row ``t`` holds the return from ``t`` to ``t + horizon``; the last ``horizon`` rows NaN."""
    panel = _panel(close, "close")
    h = _check_int(horizon, "horizon", 1)
    if h >= panel.shape[0]:
        raise ValueError("horizon must be smaller than the number of rows")
    out = np.full_like(panel, np.nan)
    out[:-h] = safe_div(panel[h:], panel[:-h]) - 1.0
    return out


def _pearson(a: FloatArray, b: FloatArray) -> float:
    da, db = a - a.mean(), b - b.mean()
    sa, sb = math.sqrt(float(da @ da)), math.sqrt(float(db @ db))
    if sa <= _REL_FLAT * abs(float(a.mean())) or sb <= _REL_FLAT * abs(float(b.mean())):
        return math.nan
    return max(-1.0, min(1.0, float(da @ db) / (sa * sb)))


def information_coefficient(
    signal: ArrayLike, forward_returns: ArrayLike, method: ICMethod = "spearman"
) -> FloatArray:
    """Per-row cross-sectional IC; NaN rows with fewer than 3 assets valid in both panels."""
    if method not in ("pearson", "spearman"):
        raise ValueError("method must be 'pearson' or 'spearman'")
    s, f = _pair(signal, forward_returns, "signal", "forward_returns")
    out = np.full(s.shape[0], np.nan)
    for t in range(s.shape[0]):
        valid = ~(np.isnan(s[t]) | np.isnan(f[t]))
        if valid.sum() < _MIN_IC_ASSETS:
            continue
        a, b = s[t, valid], f[t, valid]
        if method == "spearman":
            a, b = _avg_rank(a), _avg_rank(b)
        out[t] = _pearson(a, b)
    return out


def ic_summary(ic: ArrayLike) -> ICSummary:
    """Mean, std (ddof=1), ICIR = mean/std, t = ICIR * sqrt(n) and hit rate of an IC series."""
    arr = np.asarray(ic, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("ic must be one-dimensional")
    vals = arr[np.isfinite(arr)]
    if vals.size < 2:
        raise ValueError("ic needs at least 2 finite values")
    mean = float(vals.mean())
    std = float(vals.std(ddof=1))
    icir = mean / std if std > 0 else math.nan
    return ICSummary(
        mean_ic=mean,
        ic_std=std,
        icir=icir,
        t_stat=icir * math.sqrt(vals.size),
        hit_rate=float((vals > 0).mean()),
        n=int(vals.size),
    )


def rank_weights(signal: ArrayLike) -> FloatArray:
    """Dollar-neutral weights from `cs_rank`: demeaned per row, scaled to ``sum |w| = 1``.

    Missing assets get weight 0; rows with fewer than 2 valid assets or all-equal ranks are
    NaN.
    """
    ranks = cs_rank(signal)
    centred = cs_demean(ranks)
    gross = np.nansum(np.abs(centred), axis=1)
    ok = gross > 0
    weights = np.where(np.isnan(centred), 0.0, centred) / np.where(ok, gross, 1.0)[:, None]
    weights[~ok] = np.nan
    return np.asarray(weights, dtype=np.float64)


def turnover(signal: ArrayLike) -> float:
    """Mean over time of ``sum |w_t - w_(t-1)|`` for `rank_weights`, in ``[0, 2]``.

    Pairs touching a NaN weight row are skipped; NaN when no valid pair exists.
    """
    weights = rank_weights(signal)
    if weights.shape[0] < 2:
        raise ValueError("signal needs at least 2 rows")
    change = np.abs(np.diff(weights, axis=0)).sum(axis=1)
    valid = change[~np.isnan(change)]
    return float(valid.mean()) if valid.size else math.nan


def quantile_spread(signal: ArrayLike, forward_returns: ArrayLike, n_groups: int = 5) -> FloatArray:
    """Per-row mean forward return of the top signal group minus the bottom group.

    Assets valid in both panels are sorted by signal and split into ``n_groups`` near-equal
    groups; rows with fewer valid assets than groups are NaN.
    """
    s, f = _pair(signal, forward_returns, "signal", "forward_returns")
    groups = _check_int(n_groups, "n_groups", 2)
    out = np.full(s.shape[0], np.nan)
    for t in range(s.shape[0]):
        valid = ~(np.isnan(s[t]) | np.isnan(f[t]))
        if valid.sum() < groups:
            continue
        order = np.argsort(s[t, valid], kind="stable")
        buckets = np.array_split(f[t, valid][order], groups)
        out[t] = float(buckets[-1].mean() - buckets[0].mean())
    return out
