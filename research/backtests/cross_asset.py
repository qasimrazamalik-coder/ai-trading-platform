"""Cross-asset and calendar strategies for the matrices (they see the whole basket at once).

Each function takes a ``Basket`` and its timeframe and returns weights shaped (assets, bars),
each in [-1, 1] of the asset's position cap, decided on the close of bar t. Lookbacks are set
in calendar terms and converted to bars per timeframe, so "12 months" means 12 monthly bars,
52 weekly bars or 252 daily bars.

Sources (public rules):
* dual momentum: Antonacci, "Risk Premia Harvesting Through Dual Momentum" (2013).
* gtaa_10m_sma: Faber, "A Quantitative Approach to Tactical Asset Allocation" (2007).
* protective (PAA-style breadth): Keller & Keuning, "Protective Asset Allocation" (2016).
* turn_of_month: Lakonishok & Smidt (1988); McConnell & Xu (2008).
* tsmom_12m: Moskowitz, Ooi & Pedersen, JFE (2012); Hurst, Ooi & Pedersen (2017).
* vol_target_pure: Harvey et al., "The Impact of Volatility Targeting", JPM (2018).
* weekly_momentum: Liu & Tsyvinski, "Risks and Returns of Cryptocurrency", RFS (2021).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from strategy_matrix import Basket, sma

Arr = np.ndarray
BARS_PER_MONTH = {"1m": 390 * 21, "1h": 7 * 21, "1d": 21, "1w": 4.33, "1mo": 1}


def _months(tf: str, months: float) -> int:
    return max(2, round(BARS_PER_MONTH[tf] * months))


def _past_return(c: Arr, n: int) -> Arr:
    out = np.full(c.shape, np.nan)
    out[..., n:] = c[..., n:] / c[..., :-n] - 1
    return out


def dual_momentum(b: Basket, tf: str) -> Arr:
    """Hold the top half of the basket by 12-month return, only those with a positive return."""

    r = _past_return(b.close, _months(tf, 12))
    n, bars = r.shape
    k = max(1, n // 2)
    w = np.zeros_like(r)
    for t in range(bars):
        col = r[:, t]
        if np.isnan(col).any():
            continue
        for i in np.argsort(-col)[:k]:
            if col[i] > 0:
                w[i, t] = 1.0
    return w


def gtaa_10m_sma(b: Basket, tf: str) -> Arr:
    """Faber: hold each asset while its close is above its 10-month moving average."""

    n = _months(tf, 10)
    return np.array([(c > sma(c, n)).astype(float) for c in b.close])


def protective_breadth(b: Basket, tf: str) -> Arr:
    """PAA-style: equal weight in assets with positive 12-month momentum, scaled down by the
    share of the basket with negative momentum (bad breadth moves money to cash)."""

    r = _past_return(b.close, _months(tf, 12))
    good = (r > 0).astype(float)
    breadth = good.mean(axis=0, keepdims=True)
    return np.where(np.isnan(r), 0.0, good * breadth)


def turn_of_month(b: Basket, tf: str) -> Arr:
    """Long from the last trading day of a month through the third day of the next."""

    if tf != "1d":
        return np.zeros_like(b.close)
    months = [t[:7] for t in b.times]
    bars = len(months)
    on = np.zeros(bars)
    day_in_month = 0
    for t in range(bars):
        day_in_month = 1 if t == 0 or months[t] != months[t - 1] else day_in_month + 1
        last_day = t + 1 < bars and months[t + 1] != months[t]
        if last_day or day_in_month <= 2:  # held over the next bar: days 1-3 of the month
            on[t] = 1.0
    return np.tile(on, (b.close.shape[0], 1))


def dual_momentum_ls(b: Basket, tf: str) -> Arr:
    """Long the top half, short the bottom half, by 12-month return (unrestricted only)."""

    r = _past_return(b.close, _months(tf, 12))
    n, bars = r.shape
    k = max(1, n // 2)
    w = np.zeros_like(r)
    for t in range(bars):
        col = r[:, t]
        if np.isnan(col).any():
            continue
        order = np.argsort(-col)
        w[order[:k], t] = 1.0
        w[order[-k:], t] = -1.0 if n > 1 else 0.0
    return w


def _vol_scale(c: Arr) -> Arr:
    """0.5 x (250-bar median vol / 20-bar vol), capped at 1: 1x gross at typical volatility,
    up to 2x in calm markets under the 2x cap (Harvey et al. 2018 volatility targeting)."""

    r = np.diff(np.log(c), prepend=np.log(c[0]))
    vol = np.array([r[max(0, i - 19) : i + 1].std() for i in range(c.size)])
    ref = np.array([np.median(vol[max(0, i - 249) : i + 1]) for i in range(c.size)])
    return np.clip(0.5 * ref / np.maximum(vol, 1e-12), 0.0, 1.0)


def tsmom_12m_ls(b: Basket, tf: str) -> Arr:
    """Moskowitz-Ooi-Pedersen: sign of the 12-month return, long or short, vol scaled."""

    r = _past_return(b.close, _months(tf, 12))
    scale = np.array([_vol_scale(c) for c in b.close])
    return np.where(np.isnan(r), 0.0, np.sign(r) * scale)


def tsmom_12m_long(b: Basket, tf: str) -> Arr:
    """Long-only side of the same rule (cash instead of short)."""

    return np.maximum(tsmom_12m_ls(b, tf), 0.0)


def vol_target_pure(b: Basket, tf: str) -> Arr:
    """Always long, sized by volatility alone (no trend filter)."""

    return np.array([_vol_scale(c) for c in b.close])


def weekly_momentum(b: Basket, tf: str) -> Arr:
    """Liu-Tsyvinski (crypto): long next week if the past week's return was positive."""

    n = max(1, round(BARS_PER_MONTH[tf] / 4.33))
    r = _past_return(b.close, n) if tf != "1mo" else np.full(b.close.shape, np.nan)
    return np.where(np.isnan(r), 0.0, (r > 0).astype(float))


LONG_ONLY: dict[str, Callable[[Basket, str], Arr]] = {
    "dual_momentum": dual_momentum,
    "gtaa_10m_sma": gtaa_10m_sma,
    "protective_breadth": protective_breadth,
    "turn_of_month": turn_of_month,
    "tsmom_12m_long": tsmom_12m_long,
    "weekly_momentum": weekly_momentum,
}
CROSS_ASSET: dict[str, Callable[[Basket, str], Arr]] = {
    **LONG_ONLY,
    "dual_momentum_ls": dual_momentum_ls,
    "tsmom_12m_ls": tsmom_12m_ls,
    "vol_target_pure": vol_target_pure,
}
