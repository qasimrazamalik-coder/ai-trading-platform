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
