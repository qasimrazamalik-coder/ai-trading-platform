"""Default entry signal for the paper loop: Donchian breakout with an ATR stop.

Breakouts above the N-bar high in an uptrend are one of the best-documented trend signals.
The stop sits ``atr_mult`` ATRs below entry and the target ``reward_to_risk`` times that
distance above, so every plan carries the exit numbers the pipeline requires. Confidence is a
fixed prior until the meta-labeller supplies calibrated probabilities.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

from quant_os_core.agents.exits import Bar
from quant_os_core.agents.trade_plan import TradePlan


def atr(bars: Sequence[Bar], window: int = 14) -> Decimal | None:
    if len(bars) < window + 1:
        return None
    ranges = []
    for prev, cur in zip(bars[-window - 1 : -1], bars[-window:], strict=True):
        ranges.append(
            max(cur.high - cur.low, abs(cur.high - prev.close), abs(cur.low - prev.close))
        )
    return sum(ranges, Decimal("0")) / Decimal(window)


@dataclass(frozen=True, slots=True)
class DonchianBreakout:
    lookback: int = 20
    trend_window: int = 50
    atr_mult: Decimal = Decimal("2")
    reward_to_risk: Decimal = Decimal("2")
    confidence: Decimal = Decimal("0.6")

    def __call__(self, symbol: str, bars: Sequence[Bar]) -> TradePlan | None:
        if len(bars) < max(self.lookback, self.trend_window) + 2:
            return None
        last = bars[-1]
        prior_high = max(b.high for b in bars[-self.lookback - 1 : -1])
        trend = sum((b.close for b in bars[-self.trend_window :]), Decimal("0")) / Decimal(
            self.trend_window
        )
        if last.close <= prior_high or last.close <= trend:
            return None
        volatility = atr(bars)
        if volatility is None or volatility <= 0:
            return None
        risk = volatility * self.atr_mult
        stop = last.close - risk
        if stop <= 0:
            return None
        return TradePlan(
            symbol=symbol,
            entry_price=last.close,
            profit_target=last.close + risk * self.reward_to_risk,
            stop_loss=stop,
            invalidation_condition=f"close back below the {self.lookback}-bar breakout level",
            confidence=self.confidence,
            justification=f"{self.lookback}-bar breakout above the {self.trend_window}-bar average",
        )


@dataclass(frozen=True, slots=True)
class ForecastBreakout:
    """Breakout whose stop comes from a volatility *forecast* over the holding horizon.

    EWMA (RiskMetrics, lambda 0.94) forecasts next-bar variance; the horizon volatility is
    ``sigma * sqrt(horizon)``. Stops scale with expected movement instead of past range, so
    they widen before turbulent periods and tighten in calm ones.
    """

    lookback: int = 20
    trend_window: int = 50
    horizon: int = 10
    stop_sigmas: Decimal = Decimal("1.5")
    reward_to_risk: Decimal = Decimal("2")
    confidence: Decimal = Decimal("0.6")

    def __call__(self, symbol: str, bars: Sequence[Bar]) -> TradePlan | None:
        import math

        import numpy as np

        from quant_os_core.forecasting.volatility import ewma_variance

        if len(bars) < max(self.lookback, self.trend_window, 60) + 2:
            return None
        last = bars[-1]
        prior_high = max(b.high for b in bars[-self.lookback - 1 : -1])
        trend = sum((b.close for b in bars[-self.trend_window :]), Decimal("0")) / Decimal(
            self.trend_window
        )
        if last.close <= prior_high or last.close <= trend:
            return None
        closes = np.array([float(b.close) for b in bars[-250:]])
        sigma = math.sqrt(float(ewma_variance(np.diff(np.log(closes)))[-1]) * self.horizon)
        risk = last.close * Decimal(str(round(sigma, 8))) * self.stop_sigmas
        if risk <= 0 or last.close - risk <= 0:
            return None
        return TradePlan(
            symbol=symbol,
            entry_price=last.close,
            profit_target=last.close + risk * self.reward_to_risk,
            stop_loss=last.close - risk,
            invalidation_condition=f"close back below the {self.lookback}-bar breakout level",
            confidence=self.confidence,
            justification=f"breakout; stop = {self.stop_sigmas} x {self.horizon}-bar EWMA vol",
        )


@dataclass(frozen=True, slots=True)
class CoreTrendSignal:
    """Diversified core in trade-plan mode: hold a fund while it is above its long average.

    This routes the core through the full entry pipeline (plan, edge-over-cost, Shariah,
    protections, governor, council, risk). The stop is volatility based (``atr_mult`` ATRs,
    clamped to 1-15% of entry so ``validate_plan`` accepts it) and is a real exit: a fund
    that falls that far is sold. Confidence is the pipeline's fixed prior, not a forecast,
    so the edge check here measures volatility against cost, not predicted skill.
    """

    trend_window: int = 200
    atr_mult: Decimal = Decimal("3")
    reward_to_risk: Decimal = Decimal("2")
    confidence: Decimal = Decimal("0.6")

    def __call__(self, symbol: str, bars: Sequence[Bar]) -> TradePlan | None:
        if len(bars) < self.trend_window + 2:
            return None
        last = bars[-1]
        trend = sum((b.close for b in bars[-self.trend_window :]), Decimal("0")) / Decimal(
            self.trend_window
        )
        if last.close <= trend:
            return None
        volatility = atr(bars)
        if volatility is None or volatility <= 0:
            return None
        risk = volatility * self.atr_mult
        risk = min(max(risk, last.close * Decimal("0.011")), last.close * Decimal("0.149"))
        return TradePlan(
            symbol=symbol,
            entry_price=last.close,
            profit_target=last.close + risk * self.reward_to_risk,
            stop_loss=last.close - risk,
            invalidation_condition=f"close back below the {self.trend_window}-bar average",
            confidence=self.confidence,
            justification=f"diversified core: fund above its {self.trend_window}-bar average",
        )


# ---- challengers from the strategy matrix (research/backtests/strategy_matrix.py) ---------


def _closes(bars: Sequence[Bar]) -> list[float]:
    return [float(b.close) for b in bars]


def _sma(xs: list[float], n: int) -> float:
    return sum(xs[-n:]) / n


def _ema_series(xs: list[float], n: int) -> list[float]:
    a, out = 2 / (n + 1), [xs[0]]
    for x in xs[1:]:
        out.append(a * x + (1 - a) * out[-1])
    return out


def _supertrend_up(bars: Sequence[Bar], n: int = 10, mult: float = 3.0) -> bool:
    """ATR(n) x mult trailing band (same rules as the research matrix)."""

    h = [float(b.high) for b in bars]
    lo = [float(b.low) for b in bars]
    c = _closes(bars)
    tr = [h[0] - lo[0]] + [
        max(h[i] - lo[i], abs(h[i] - c[i - 1]), abs(lo[i] - c[i - 1])) for i in range(1, len(c))
    ]
    band = [x * mult for x in _ema_series(tr, 2 * n - 1)]
    up, final_up, final_lo = True, (h[0] + lo[0]) / 2 + band[0], (h[0] + lo[0]) / 2 - band[0]
    for i in range(1, len(c)):
        mid = (h[i] + lo[i]) / 2
        upper, lower = mid + band[i], mid - band[i]
        final_up = min(upper, final_up) if c[i - 1] <= final_up else upper
        final_lo = max(lower, final_lo) if c[i - 1] >= final_lo else lower
        if up and c[i] < final_lo:
            up = False
        elif not up and c[i] > final_up:
            up = True
    return up


def _plan(
    symbol: str, bars: Sequence[Bar], atr_mult: Decimal, rr: Decimal, conf: Decimal, why: str
) -> TradePlan | None:
    last = bars[-1]
    volatility = atr(bars)
    if volatility is None or volatility <= 0:
        return None
    risk = volatility * atr_mult
    risk = min(max(risk, last.close * Decimal("0.011")), last.close * Decimal("0.149"))
    return TradePlan(
        symbol=symbol,
        entry_price=last.close,
        profit_target=last.close + risk * rr,
        stop_loss=last.close - risk,
        invalidation_condition="trend vote falls below half",
        confidence=conf,
        justification=why,
    )


@dataclass(frozen=True, slots=True)
class EnsembleVoteSignal:
    """Average of four trend votes: SMA 50/200, supertrend, MACD(12,26,9), 50-bar momentum.

    Enters when at least ``min_votes`` of four agree. Passed the matrix gate on conventional
    daily ETFs with 10 and with 16 strategies tried (DSR 0.99, PBO <= 0.19). The paper loop
    exits on the plan's stop, target or trail, not on the vote flipping, so paper results will
    differ from the matrix.
    """

    min_votes: int = 3
    atr_mult: Decimal = Decimal("3")
    reward_to_risk: Decimal = Decimal("3")
    confidence: Decimal = Decimal("0.6")

    def votes(self, bars: Sequence[Bar]) -> int:
        c = _closes(bars)
        line = [a - b for a, b in zip(_ema_series(c, 12), _ema_series(c, 26), strict=True)]
        return sum(
            (
                _sma(c, 50) > _sma(c, 200),
                _supertrend_up(bars),
                line[-1] > _ema_series(line, 9)[-1],
                c[-1] > c[-51],
            )
        )

    def __call__(self, symbol: str, bars: Sequence[Bar]) -> TradePlan | None:
        if len(bars) < 202:
            return None
        votes = self.votes(bars)
        if votes < self.min_votes:
            return None
        return _plan(
            symbol,
            bars,
            self.atr_mult,
            self.reward_to_risk,
            self.confidence,
            f"ensemble trend vote {votes}/4",
        )


@dataclass(frozen=True, slots=True)
class VolTargetTrendSignal:
    """Hold above the 100-bar average while volatility is at or below its 250-bar median.

    The matrix's halal-ETF daily pick (Sharpe 1.27, worst drawdown -7.4%, DSR 0.94). The matrix
    scales size by median/current volatility; the paper loop sizes by risk per trade, so here
    the scale acts as a filter: no entry when volatility is above its median.
    """

    trend_window: int = 100
    atr_mult: Decimal = Decimal("3")
    reward_to_risk: Decimal = Decimal("3")
    confidence: Decimal = Decimal("0.6")

    def __call__(self, symbol: str, bars: Sequence[Bar]) -> TradePlan | None:
        import statistics

        if len(bars) < 272:
            return None
        c = _closes(bars)
        if c[-1] <= _sma(c, self.trend_window):
            return None
        r = [c[i] / c[i - 1] - 1 for i in range(len(c) - 270, len(c))]
        vols = [statistics.pstdev(r[i - 19 : i + 1]) for i in range(19, len(r))]
        if vols[-1] > statistics.median(vols[-250:]):
            return None
        return _plan(
            symbol,
            bars,
            self.atr_mult,
            self.reward_to_risk,
            self.confidence,
            f"above {self.trend_window}-bar average with calm volatility",
        )
