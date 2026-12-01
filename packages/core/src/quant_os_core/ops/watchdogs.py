"""Watchdog agents: rule-based checks that run inside every paper-loop step.

They use no LLM and no data source beyond the broker and state the loop already holds. Each
watchdog reads the step's context and returns findings; a finding with ``pause_entries`` stops
new entries for that step (exits keep running). Watchdogs never place, cancel or change an
order, and they can only make the bot more careful: the cost learner raises the cost model's
spread and slippage, never lowers them, so the edge-over-cost filter only gets stricter.

* :class:`OrphanOrderWatch` - a working order at the broker that the bot does not track (left
  by a crash or placed by hand) pauses entries until someone looks at it.
* :class:`FillQualityWatch` - recent fills landing far from the planned prices raise a warning
  once a day.
* :class:`CostLearner` - when real fills cost more than the cost model assumes, it raises the
  model's slippage for that asset class, and keeps the learned value in the state store.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal
from typing import Protocol

from quant_os_core.agents.pipeline import EntryPipeline
from quant_os_core.execution.broker import ExecutionBroker
from quant_os_core.instruments import AssetClass
from quant_os_core.ops.fills import fill_slippage
from quant_os_core.ops.state import StateStore

_BPS = Decimal(10_000)


@dataclass(frozen=True, slots=True)
class Finding:
    watchdog: str
    level: str  # "info", "warning" or "critical"
    message: str
    pause_entries: bool = False


@dataclass(frozen=True, slots=True)
class WatchContext:
    now: datetime
    store: StateStore
    broker: ExecutionBroker
    pipeline: EntryPipeline
    tracked_order_ids: frozenset[str]  # every order the bot is following this step
    asset_classes: Mapping[str, AssetClass]  # symbol -> asset class, from the universe


class Watchdog(Protocol):
    name: str

    def inspect(self, ctx: WatchContext) -> list[Finding]: ...


@dataclass(slots=True)
class OrphanOrderWatch:
    """Working broker orders the bot does not track pause entries."""

    name: str = "orphan orders"

    def inspect(self, ctx: WatchContext) -> list[Finding]:
        try:
            working = ctx.broker.open_orders()
        except Exception as exc:  # the loop's own breaker deals with a broker outage
            return [Finding(self.name, "warning", f"could not list open orders: {exc!r}")]
        orphans = sorted(
            o.client_order_id for o in working if o.client_order_id not in ctx.tracked_order_ids
        )
        if not orphans:
            return []
        return [
            Finding(
                self.name,
                "critical",
                f"{len(orphans)} working order(s) the bot does not track: {', '.join(orphans)}; "
                "new entries paused until they are cancelled or filled",
                pause_entries=True,
            )
        ]


@dataclass(slots=True)
class FillQualityWatch:
    """Warn once a day when recent fills land far from the planned prices."""

    window: int = 20  # most recent closed trades to look at
    min_trades: int = 5
    max_round_trip_bps: Decimal = Decimal(20)
    name: str = "fill quality"

    def inspect(self, ctx: WatchContext) -> list[Finding]:
        key = f"watch:fill:{ctx.now.date().isoformat()}"
        if ctx.store.get_value(key):
            return []
        slippage = fill_slippage(ctx.store.recent("closed_trades", self.window))
        if slippage is None or slippage.trades < self.min_trades:
            return []
        if slippage.round_trip_bps <= self.max_round_trip_bps:
            return []
        ctx.store.set_value(key, "sent")
        return [
            Finding(
                self.name,
                "warning",
                f"last {slippage.trades} trades filled {slippage.round_trip_bps:.1f} bp worse per "
                f"round trip than planned (limit {self.max_round_trip_bps} bp)",
            )
        ]


def _learned_key(asset: AssetClass) -> str:
    return f"cost_learned:{asset.value}"


@dataclass(slots=True)
class CostLearner:
    """Raise the cost model's slippage to what real fills cost; never lower it.

    Measured cost per side = half the mean round-trip slippage against the planned prices. When
    it is above the model's half-spread plus slippage for an asset class, the model's slippage
    is raised to close the gap. The learned value is stored, so a restart keeps it.
    """

    min_trades: int = 20  # per asset class, before anything is learned
    window: int = 200
    name: str = "cost learner"

    def inspect(self, ctx: WatchContext) -> list[Finding]:
        model = ctx.pipeline.cost_model
        if model is None:
            return []
        costs = dict(model.costs)
        findings: list[Finding] = []
        rows = ctx.store.recent("closed_trades", self.window)
        for asset, venue in model.costs.items():
            stored = ctx.store.get_value(_learned_key(asset))
            target = Decimal(stored) if stored else venue.slippage
            mine = [r for r in rows if ctx.asset_classes.get(r["symbol"]) is asset]
            slippage = fill_slippage(mine)
            if slippage is not None and slippage.trades >= self.min_trades:
                per_side = max(slippage.round_trip_bps, Decimal(0)) / 2 / _BPS
                needed = per_side - venue.half_spread
                if needed > target:
                    target = needed
                    ctx.store.set_value(_learned_key(asset), str(target))
                    findings.append(
                        Finding(
                            self.name,
                            "info",
                            f"{asset.value} fills cost {per_side * _BPS:.1f} bp per side; "
                            f"slippage in the cost model raised to {target * _BPS:.1f} bp",
                        )
                    )
            if target > venue.slippage:
                costs[asset] = replace(venue, slippage=target)
        if costs != dict(model.costs):
            ctx.pipeline.cost_model = replace(model, costs=costs)
        return findings


def default_watchdogs() -> tuple[Watchdog, ...]:
    return (OrphanOrderWatch(), FillQualityWatch(), CostLearner())


def run_watchdogs(watchdogs: Sequence[Watchdog], ctx: WatchContext) -> list[Finding]:
    """Run every watchdog; one that crashes becomes a finding that pauses entries."""

    findings: list[Finding] = []
    for dog in watchdogs:
        try:
            findings.extend(dog.inspect(ctx))
        except Exception as exc:
            findings.append(
                Finding(dog.name, "critical", f"watchdog failed: {exc!r}", pause_entries=True)
            )
    return findings
