"""Diversified core: a monthly, long-only, unlevered allocation across halal ETFs.

This is the bot's default book after the edge hunt (``research/backtests/edge_hunt.py``)
found no signal that beats diversified holding out of sample. Two owner-selectable modes,
both measured on 2005-2026 daily data with next-day execution and 0.10% costs:

* ``GROWTH``: inverse-volatility weights across the universe (risk parity without
  leverage). Out of sample 2019-2026: 14.3% CAGR, Sharpe 0.93, worst drawdown -30.7%.
* ``DEFENSIVE``: the same weights, but an asset below its 200-day average is held as cash.
  Out of sample 2019-2026: 8.2% CAGR, Sharpe 0.87, worst drawdown -13.6%.

Neither is a forecast. They are allocations, so they carry no expected-edge number and
must still pass the Shariah gate and the risk engine before any order is sent.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_DOWN, Decimal
from enum import StrEnum
from itertools import pairwise

CORE_UNIVERSE = ("SPY", "QQQ", "GLD", "XLK", "XLE", "XLV", "XLP", "XLY", "XLI", "XLB", "XLU")
VOL_WINDOW = 63
TREND_WINDOW = 200
TRADING_DAYS = 252
_WEIGHT_STEP = Decimal("0.0001")
_CENT = Decimal("0.01")


class CoreMode(StrEnum):
    GROWTH = "growth"
    DEFENSIVE = "defensive"


@dataclass(frozen=True, slots=True)
class RebalanceOrder:
    symbol: str
    side: str  # "buy" or "sell"
    notional: Decimal  # dollars, rounded down to the cent

    def __post_init__(self) -> None:
        if self.side not in ("buy", "sell"):
            raise ValueError("side must be 'buy' or 'sell'")
        if self.notional <= 0:
            raise ValueError("notional must be positive")


def _annual_vol(closes: Sequence[float], window: int) -> float:
    tail = closes[-(window + 1) :]
    rets = [math.log(b / a) for a, b in pairwise(tail)]
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    return math.sqrt(max(var, 1e-12) * TRADING_DAYS)


def _portfolio_vol(
    closes: Mapping[str, Sequence[float]], weights: Mapping[str, float], window: int
) -> float:
    """Annualised volatility of the weighted book from the covariance of log returns."""

    held = [s for s, w in weights.items() if w > 0]
    rets: dict[str, list[float]] = {}
    for symbol in held:
        tail = closes[symbol][-(window + 1) :]
        rets[symbol] = [math.log(b / a) for a, b in pairwise(tail)]
    means = {s: sum(r) / len(r) for s, r in rets.items()}
    var = 0.0
    for a in held:
        for b in held:
            cov = sum(
                (x - means[a]) * (y - means[b]) for x, y in zip(rets[a], rets[b], strict=True)
            ) / len(rets[a])
            var += weights[a] * weights[b] * cov
    return math.sqrt(max(var, 0.0) * TRADING_DAYS)


WEIGHTINGS = ("inverse_vol", "equal", "momentum", "top_momentum")
MOMENTUM_WINDOW = 126  # about six months of trading days
TOP_MOMENTUM_WINDOW = 189  # about nine months: fits the live loop's ~220-bar lookback


def _cap_and_redistribute(
    weights: Mapping[str, float], caps: Mapping[str, float]
) -> dict[str, float]:
    """Cap each weight at its own cap and hand the excess to funds still below theirs, pro rata.

    Only funds that already hold a weight receive any (a fund held as cash by the trend rule
    stays cash), and the total never grows; what no fund can take stays cash.
    """

    out = dict(weights)
    for _ in range(len(out)):
        excess = sum(w - caps[s] for s, w in out.items() if w > caps[s])
        if excess <= 1e-12:
            break
        out = {s: min(w, caps[s]) for s, w in out.items()}
        room = {s: w for s, w in out.items() if 0 < w < caps[s]}
        total = sum(room.values())
        if total <= 0:
            break
        for symbol, weight in room.items():
            out[symbol] = weight + excess * weight / total
    return {s: min(w, caps[s]) for s, w in out.items()}


def target_weights(
    closes: Mapping[str, Sequence[float]],
    mode: CoreMode = CoreMode.DEFENSIVE,
    *,
    vol_window: int = VOL_WINDOW,
    trend_window: int = TREND_WINDOW,
    target_vol: float | None = None,
    weighting: str = "inverse_vol",
    max_weight: float | None = None,
    symbol_caps: Mapping[str, float] | None = None,
    trend_filter_symbols: frozenset[str] = frozenset(),
    top_n: int = 5,
) -> dict[str, Decimal]:
    """Target weight per symbol from daily closes ending at the decision bar.

    Weights are non-negative and sum to at most 1; the remainder is cash. ``weighting`` is
    ``inverse_vol`` (calmer funds get more), ``equal``, or ``momentum`` (weight in proportion
    to the six-month gain; a fund that fell over that window gets none and its share stays
    cash), or ``top_momentum`` (dual momentum in the style of Gary Antonacci: equal weights in
    the ``top_n`` funds with the best nine-month gain, only those that rose; the rest cash).
    ``trend_filter_symbols`` applies the defensive trend rule (held only above the
    200-day average) to those symbols in any mode. ``symbol_caps`` sets a lower cap for
    chosen symbols (e.g. a small crypto sleeve); capped excess is redistributed the same way.
    With ``max_weight`` (e.g. just under the risk engine's 20% position cap), a weight above
    it is capped and the excess handed to the other held funds instead of sitting in cash.
    With ``target_vol`` (annualised, e.g. 0.10), a book whose recent volatility is above the
    target is scaled down pro rata and the rest held as cash; it is never scaled up.
    """

    if target_vol is not None and not (math.isfinite(target_vol) and target_vol > 0):
        raise ValueError("target_vol must be a positive finite number")
    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {WEIGHTINGS}")
    if max_weight is not None and not (math.isfinite(max_weight) and 0 < max_weight <= 1):
        raise ValueError("max_weight must be in (0, 1]")
    if not closes:
        raise ValueError("closes must not be empty")
    need = max(
        vol_window + 1,
        trend_window if mode is CoreMode.DEFENSIVE or trend_filter_symbols else 0,
        MOMENTUM_WINDOW + 1 if weighting == "momentum" else 0,
        TOP_MOMENTUM_WINDOW + 1 if weighting == "top_momentum" else 0,
    )
    for symbol, series in closes.items():
        if len(series) < need:
            raise ValueError(f"{symbol}: need at least {need} closes, got {len(series)}")
        if any(not math.isfinite(p) or p <= 0 for p in series[-need:]):
            raise ValueError(f"{symbol}: closes must be finite and positive")
    if weighting == "equal":
        inverse = {s: 1.0 for s in closes}
    elif weighting == "top_momentum":
        if top_n < 1:
            raise ValueError("top_n must be at least 1")
        gains = {
            s: float(c[-1]) / float(c[-1 - TOP_MOMENTUM_WINDOW]) - 1.0 for s, c in closes.items()
        }
        winners = sorted((s for s, g in gains.items() if g > 0), key=lambda s: -gains[s])
        chosen = set(winners[:top_n])
        if not chosen:  # nothing rose: hold cash
            return {s: Decimal(0) for s in closes}
        inverse = {s: 1.0 if s in chosen else 0.0 for s in closes}
    elif weighting == "momentum":
        gains = {s: float(c[-1]) / float(c[-1 - MOMENTUM_WINDOW]) - 1.0 for s, c in closes.items()}
        inverse = {s: max(g, 0.0) for s, g in gains.items()}
        if not any(inverse.values()):  # nothing rose over the window: hold cash
            return {s: Decimal(0) for s in closes}
    else:
        inverse = {s: 1.0 / _annual_vol(c, vol_window) for s, c in closes.items()}
    total = sum(inverse.values())
    raw: dict[str, float] = {}
    for symbol, inv in inverse.items():
        weight = inv / total
        if mode is CoreMode.DEFENSIVE or symbol in trend_filter_symbols:
            series = closes[symbol]
            average = sum(series[-trend_window:]) / trend_window
            if series[-1] <= average:
                weight = 0.0
        raw[symbol] = weight
    if max_weight is not None or symbol_caps:
        top = 1.0 if max_weight is None else max_weight
        caps = {s: min(top, (symbol_caps or {}).get(s, top)) for s in raw}
        raw = _cap_and_redistribute(raw, caps)
    if target_vol is not None and any(w > 0 for w in raw.values()):
        book_vol = _portfolio_vol(closes, raw, vol_window)
        if book_vol > target_vol:
            raw = {s: w * target_vol / book_vol for s, w in raw.items()}
    return {s: Decimal(repr(w)).quantize(_WEIGHT_STEP, rounding=ROUND_DOWN) for s, w in raw.items()}


def is_rebalance_day(today: date, last_rebalance: date | None) -> bool:
    """Rebalance once per calendar month, on the first run of a new month."""

    return last_rebalance is None or (today.year, today.month) != (
        last_rebalance.year,
        last_rebalance.month,
    )


def rebalance_orders(
    targets: Mapping[str, Decimal],
    holdings: Mapping[str, Decimal],
    cash: Decimal,
    *,
    band: Decimal = Decimal("0.02"),
    min_notional: Decimal = Decimal("1.00"),
) -> list[RebalanceOrder]:
    """Orders that move ``holdings`` (market value per symbol) towards ``targets``.

    A position is traded only when its weight is off target by more than ``band``, or
    when the target is zero (full exit). Sells come first; buys are funded only by cash
    on hand plus sale proceeds, scaled down pro rata if short, so the book never levers.
    """

    if cash < 0 or any(v < 0 for v in holdings.values()):
        raise ValueError("cash and holdings must be non-negative (no margin, no shorts)")
    if any(w < 0 for w in targets.values()) or sum(targets.values(), Decimal(0)) > 1:
        raise ValueError("targets must be long-only and sum to at most 1")
    equity = cash + sum(holdings.values(), Decimal(0))
    if equity <= 0:
        return []
    sells: list[RebalanceOrder] = []
    wanted: dict[str, Decimal] = {}
    for symbol in sorted(set(targets) | set(holdings)):
        held = holdings.get(symbol, Decimal(0))
        goal = equity * targets.get(symbol, Decimal(0))
        drift = abs(held - goal) / equity
        if drift <= band and not (goal == 0 and held > 0):
            continue
        delta = (goal - held).quantize(_CENT, rounding=ROUND_DOWN)
        if delta <= -min_notional:
            sells.append(RebalanceOrder(symbol, "sell", -delta))
        elif delta >= min_notional:
            wanted[symbol] = delta
    budget = cash + sum((o.notional for o in sells), Decimal(0))
    need = sum(wanted.values(), Decimal(0))
    scale = min(Decimal(1), budget / need) if need > 0 else Decimal(1)
    buys = [
        RebalanceOrder(s, "buy", (d * scale).quantize(_CENT, rounding=ROUND_DOWN))
        for s, d in wanted.items()
        if d * scale >= min_notional
    ]
    return sells + buys
