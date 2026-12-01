"""Strategy agents: the spot bots as plan-proposing agents inside the paper loop.

The grid and DCA bots in ``strategies.bots`` are backtest simulators with their own wallet.
These agents carry the same ideas into live paper trading in the one shape the loop accepts:
a :class:`~quant_os_core.agents.trade_plan.TradePlan` (long only, with a stop and a target).
An agent only proposes. Every plan still goes through the full entry pipeline: the Shariah
gate, the protections, the plan governor, the analyst council, the risk engine and the
edge-over-cost filter. No agent can place an order.

* :class:`GridAgent` - buys a dip to a grid level inside the recent range, targets the next
  level up, and stops out below the range.
* :class:`DcaAgent` - buys once per period while the trend is up (dollar-cost averaging with a
  falling-knife guard); each buy is its own plan with a stop and a target.
* The breakout agent is :class:`~quant_os_core.ops.signals.DonchianBreakout`.
* :class:`AgentCrew` - asks every agent and keeps the plan with the highest expected edge.

The market-making and arbitrage bots are left out on purpose: quoting both sides and buying
on one venue to sell on another do not fit a single long plan with a stop.

``confidence`` on these agents is a starting guess. Check it against the weekly report's
calibration bands once 30+ trades have closed, and lower it if a band wins less than it says.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Protocol

from quant_os_core.agents.exits import Bar
from quant_os_core.agents.profit_engine import expected_edge
from quant_os_core.agents.trade_plan import PlanPolicy, TradePlan, validate_plan
from quant_os_core.strategies.bots.grid import Spacing, grid_levels

_ONE = Decimal(1)
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class StrategyAgent(Protocol):
    def __call__(self, symbol: str, bars: Sequence[Bar]) -> TradePlan | None: ...


def _mean_close(bars: Sequence[Bar]) -> Decimal:
    return sum((b.close for b in bars), Decimal(0)) / Decimal(len(bars))


@dataclass(frozen=True, slots=True)
class GridAgent:
    """Buy a dip to a grid level in the recent range; sell higher up the grid.

    The target is the first grid level that pays at least ``min_reward_to_risk`` times the
    distance to the stop (2 here, above the plan governor's default minimum of 1.5). When no
    level in the range pays that much, the agent proposes nothing.
    """

    lookback: int = 60  # bars that define the range
    levels: int = 9
    spacing: Spacing = Spacing.GEOMETRIC
    stop_margin: Decimal = Decimal("0.01")  # stop this far below the bottom of the range
    min_range: Decimal = Decimal("0.04")  # a range narrower than this is noise, not a grid
    min_reward_to_risk: Decimal = Decimal("2")
    confidence: Decimal = Decimal("0.6")

    def __call__(self, symbol: str, bars: Sequence[Bar]) -> TradePlan | None:
        if len(bars) < self.lookback + 2:
            return None
        window = bars[-self.lookback - 1 : -1]  # the range before the latest bar
        lower, upper = min(b.low for b in window), max(b.high for b in window)
        if lower <= 0 or upper / lower - _ONE < self.min_range:
            return None
        last, prev = bars[-1], bars[-2]
        grid = grid_levels(lower, upper, self.levels, self.spacing)
        # Buy only when this bar crossed down through a level in the lower half of the grid.
        crossed = [
            level for level in grid[1 : len(grid) // 2 + 1] if last.close <= level < prev.close
        ]
        if not crossed or last.close < lower:
            return None
        level = min(crossed)
        stop = lower * (_ONE - self.stop_margin)
        if not stop < last.close:
            return None
        needed = last.close + (last.close - stop) * self.min_reward_to_risk
        targets = [g for g in grid if g >= needed]
        if not targets:
            return None
        target = targets[0]
        return TradePlan(
            symbol=symbol,
            entry_price=last.close,
            profit_target=target,
            stop_loss=stop,
            invalidation_condition=f"close below the {self.lookback}-bar range low {lower}",
            confidence=self.confidence,
            justification=f"[grid] dip to grid level {level:.4f} in the {self.lookback}-bar "
            f"range {lower}-{upper}",
        )


@dataclass(frozen=True, slots=True)
class DcaAgent:
    """Buy once per period while price is above its trend average."""

    period: timedelta = timedelta(days=7)
    trend_window: int = 100
    stop_fraction: Decimal = Decimal("0.06")
    target_fraction: Decimal = Decimal("0.09")  # 1.5 reward/risk: the governor's minimum
    confidence: Decimal = Decimal("0.55")  # the governor's minimum confidence

    def _bucket(self, when: datetime) -> int:
        return int((when - _EPOCH) / self.period)

    def __call__(self, symbol: str, bars: Sequence[Bar]) -> TradePlan | None:
        if len(bars) < self.trend_window + 1:
            return None
        last, prev = bars[-1], bars[-2]
        if self._bucket(last.time) == self._bucket(prev.time):  # not a new period yet
            return None
        trend = _mean_close(bars[-self.trend_window :])
        if last.close <= trend:  # do not average into a falling market
            return None
        return TradePlan(
            symbol=symbol,
            entry_price=last.close,
            profit_target=last.close * (_ONE + self.target_fraction),
            stop_loss=last.close * (_ONE - self.stop_fraction),
            invalidation_condition=f"close below the {self.trend_window}-bar average",
            confidence=self.confidence,
            justification=f"[dca] scheduled buy for the period starting {last.time:%Y-%m-%d}, "
            f"above the {self.trend_window}-bar average",
        )


@dataclass(frozen=True, slots=True)
class AgentCrew:
    """Ask every agent; keep the plan with the highest expected edge before costs.

    With a ``policy``, plans the plan governor would refuse are dropped first, so a refused
    plan cannot crowd out a valid one from another agent.
    """

    agents: tuple[tuple[str, StrategyAgent], ...]
    policy: PlanPolicy | None = None

    def __call__(self, symbol: str, bars: Sequence[Bar]) -> TradePlan | None:
        best: tuple[Decimal, TradePlan] | None = None
        for name, agent in self.agents:
            plan = agent(symbol, bars)
            if plan is None:
                continue
            if self.policy is not None and not validate_plan(plan, self.policy).accepted:
                continue
            if not plan.justification.startswith("["):
                plan = plan.model_copy(update={"justification": f"[{name}] {plan.justification}"})
            edge = expected_edge(plan)
            if best is None or edge > best[0]:
                best = (edge, plan)
        return best[1] if best else None


# ---- published strategies of well-known traders (long-only, spot) -------------------------
#
# Each is reduced to the one shape the paper loop trades: a long plan with a stop and a
# target. Their own exits (a trailing channel, a moving-average cross back) are approximated
# by an ATR stop and an ATR target meeting the plan governor's 1.5:1 minimum; the exit
# policy's trailing stop and time limit still apply on top. Confidence values are priors
# from the published win rates and must be checked against the calibration report.


def _sma(bars: Sequence[Bar], window: int) -> Decimal:
    return sum((b.close for b in bars[-window:]), Decimal(0)) / Decimal(window)


def _atr(bars: Sequence[Bar], window: int = 14) -> Decimal | None:
    if len(bars) < window + 1:
        return None
    ranges = [
        max(cur.high - cur.low, abs(cur.high - prev.close), abs(cur.low - prev.close))
        for prev, cur in zip(bars[-window - 1 : -1], bars[-window:], strict=True)
    ]
    return sum(ranges, Decimal(0)) / Decimal(window)


def _plan(
    symbol: str,
    entry: Decimal,
    risk: Decimal,
    reward_to_risk: Decimal,
    confidence: Decimal,
    invalidation: str,
    why: str,
) -> TradePlan | None:
    stop = entry - risk
    if risk <= 0 or stop <= 0:
        return None
    return TradePlan(
        symbol=symbol,
        entry_price=entry,
        profit_target=entry + risk * reward_to_risk,
        stop_loss=stop,
        invalidation_condition=invalidation,
        confidence=confidence,
        justification=why,
    )


@dataclass(frozen=True, slots=True)
class TurtleBreakout:
    """Richard Dennis's Turtle system 2: buy a close above the 55-day high, stop 2 ATR below.

    The Turtles exited on a 20-day low; here the target is 4 ATR (2:1) and the trailing stop
    of the exit policy follows the trend.
    """

    entry_window: int = 55
    atr_stop: Decimal = Decimal(2)
    reward_to_risk: Decimal = Decimal(2)
    confidence: Decimal = Decimal("0.55")

    def __call__(self, symbol: str, bars: Sequence[Bar]) -> TradePlan | None:
        if len(bars) < self.entry_window + 16:
            return None
        last = bars[-1]
        high = max(b.high for b in bars[-self.entry_window - 1 : -1])
        volatility = _atr(bars)
        if last.close <= high or volatility is None:
            return None
        return _plan(
            symbol,
            last.close,
            volatility * self.atr_stop,
            self.reward_to_risk,
            self.confidence,
            "close back below the 20-day low",
            f"[turtle] close above the {self.entry_window}-day high",
        )


@dataclass(frozen=True, slots=True)
class GoldenCross:
    """Buy the day the 50-day average crosses above the 200-day average."""

    fast: int = 50
    slow: int = 200
    atr_stop: Decimal = Decimal(3)
    reward_to_risk: Decimal = Decimal(2)
    confidence: Decimal = Decimal("0.55")

    def __call__(self, symbol: str, bars: Sequence[Bar]) -> TradePlan | None:
        if len(bars) < self.slow + 2:
            return None
        now_fast, now_slow = _sma(bars, self.fast), _sma(bars, self.slow)
        was_fast, was_slow = _sma(bars[:-1], self.fast), _sma(bars[:-1], self.slow)
        volatility = _atr(bars)
        if not (was_fast <= was_slow and now_fast > now_slow) or volatility is None:
            return None
        return _plan(
            symbol,
            bars[-1].close,
            volatility * self.atr_stop,
            self.reward_to_risk,
            self.confidence,
            f"the {self.fast}-day average falls back below the {self.slow}-day",
            f"[golden_cross] {self.fast}-day average crossed above the {self.slow}-day",
        )


def _rsi(bars: Sequence[Bar], window: int) -> Decimal | None:
    if len(bars) < window + 1:
        return None
    gains = losses = Decimal(0)
    for prev, cur in zip(bars[-window - 1 : -1], bars[-window:], strict=True):
        change = cur.close - prev.close
        if change > 0:
            gains += change
        else:
            losses -= change
    if losses == 0:
        return Decimal(100)
    return Decimal(100) - Decimal(100) / (Decimal(1) + gains / losses)


@dataclass(frozen=True, slots=True)
class Rsi2Pullback:
    """Larry Connors's RSI(2): buy a sharp dip (RSI(2) under 10) in a long uptrend.

    Connors sold on a close above the 5-day average; here the target is 3 ATR against a
    2 ATR stop (1.5:1).
    """

    rsi_window: int = 2
    oversold: Decimal = Decimal(10)
    trend_window: int = 200
    atr_stop: Decimal = Decimal(2)
    reward_to_risk: Decimal = Decimal("1.5")
    confidence: Decimal = Decimal("0.62")

    def __call__(self, symbol: str, bars: Sequence[Bar]) -> TradePlan | None:
        if len(bars) < self.trend_window + 1:
            return None
        last = bars[-1]
        rsi = _rsi(bars, self.rsi_window)
        volatility = _atr(bars)
        if rsi is None or volatility is None or rsi >= self.oversold:
            return None
        if last.close <= _sma(bars, self.trend_window):  # only dips inside an uptrend
            return None
        return _plan(
            symbol,
            last.close,
            volatility * self.atr_stop,
            self.reward_to_risk,
            self.confidence,
            f"close below the {self.trend_window}-day average",
            f"[rsi2] RSI({self.rsi_window}) {rsi:.1f} under {self.oversold} above the "
            f"{self.trend_window}-day average",
        )
