"""New sub-agents for the macro and micro trading agents (docs/AGENT_ORG.md 4.5).

Both are deterministic and can only make things *smaller or later*:

* :class:`RegimeSwitcher` (macro) scales risky sleeve weights down in risk-off regimes. It
  never raises a weight above its input and never takes total exposure above 1.0
  (no leverage); the difference stays in cash.
* :class:`ExecutionTimer` (micro) decides *when* and *at what limit* a buy that the entry
  pipeline already approved should be worked: skip the opening and closing minutes, wait
  when the spread is wide, and quote maker-first at the bid. It never sizes, never changes
  the side, and never sells short.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, time
from decimal import ROUND_DOWN, Decimal
from enum import StrEnum
from zoneinfo import ZoneInfo

from quant_os_core.regimes.base import RiskRegime

_ONE = Decimal(1)
_ZERO = Decimal(0)
_BPS = Decimal(10_000)


@dataclass(frozen=True, slots=True)
class RegimeSwitcher:
    """Scale risky sleeves by risk regime; defensive sleeves keep their weight."""

    defensive: frozenset[str] = frozenset({"gold", "sukuk", "cash"})
    scale: Mapping[RiskRegime, Decimal] = field(
        default_factory=lambda: {
            RiskRegime.RISK_ON: Decimal(1),
            RiskRegime.NEUTRAL: Decimal("0.75"),
            RiskRegime.RISK_OFF: Decimal("0.5"),
        }
    )

    def __post_init__(self) -> None:
        for regime in RiskRegime:
            factor = self.scale.get(regime)
            if factor is None or not _ZERO <= factor <= _ONE:
                raise ValueError(f"scale for {regime} must be in [0, 1]")

    def apply(self, weights: Mapping[str, Decimal], regime: RiskRegime) -> dict[str, Decimal]:
        if any(w < 0 for w in weights.values()):
            raise ValueError("weights must be non-negative (long only)")
        total = sum(weights.values(), _ZERO)
        if total > _ONE:
            raise ValueError("input weights exceed 1.0 (no leverage)")
        factor = self.scale[regime]
        return {name: (w if name in self.defensive else w * factor) for name, w in weights.items()}


class TimerAction(StrEnum):
    WAIT = "wait"
    LIMIT = "limit"
    SKIP = "skip"


@dataclass(frozen=True, slots=True)
class ExecutionAdvice:
    action: TimerAction
    limit_price: Decimal | None
    reason: str


@dataclass(frozen=True, slots=True)
class ExecutionTimer:
    """Exchange hours in ``tz``; any aware ``now`` is converted first. Holidays not modelled:
    the broker rejects orders on a closed session and the runner fails closed."""

    tz: ZoneInfo = field(default_factory=lambda: ZoneInfo("America/New_York"))
    market_open: time = time(9, 30)
    market_close: time = time(16, 0)
    avoid_open_minutes: int = 15
    avoid_close_minutes: int = 10
    max_spread_bps: Decimal = Decimal(20)
    tick: Decimal = Decimal("0.01")
    max_chase_bps: Decimal = Decimal(30)  # give up if the bid ran this far above the plan entry

    def advise(
        self, *, now: datetime, bid: Decimal, ask: Decimal, plan_entry: Decimal
    ) -> ExecutionAdvice:
        """Advice for an already-approved long entry. ``now`` must be timezone-aware."""
        if now.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        if bid <= 0 or ask < bid or plan_entry <= 0:
            raise ValueError("need 0 < bid <= ask and a positive plan entry")
        local = now.astimezone(self.tz)
        if local.weekday() >= 5:
            return ExecutionAdvice(TimerAction.WAIT, None, "market closed (weekend)")
        minutes = local.hour * 60 + local.minute
        open_min = self.market_open.hour * 60 + self.market_open.minute
        close_min = self.market_close.hour * 60 + self.market_close.minute
        if not open_min <= minutes < close_min:
            return ExecutionAdvice(TimerAction.WAIT, None, "market closed")
        if minutes < open_min + self.avoid_open_minutes:
            return ExecutionAdvice(TimerAction.WAIT, None, "opening minutes")
        if minutes >= close_min - self.avoid_close_minutes:
            return ExecutionAdvice(TimerAction.SKIP, None, "closing minutes")
        mid = (bid + ask) / 2
        spread_bps = (ask - bid) / mid * _BPS
        if spread_bps > self.max_spread_bps:
            return ExecutionAdvice(TimerAction.WAIT, None, f"spread {spread_bps:.1f} bps")
        if (bid - plan_entry) / plan_entry * _BPS > self.max_chase_bps:
            return ExecutionAdvice(TimerAction.SKIP, None, "price ran away from the plan")
        # Maker-first: join the bid, improve by one tick only if that stays below the ask.
        improved = bid + self.tick
        price = improved if improved < ask else bid
        price = price.quantize(self.tick, rounding=ROUND_DOWN)
        return ExecutionAdvice(TimerAction.LIMIT, price, "maker limit at the bid")
