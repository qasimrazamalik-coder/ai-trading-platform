from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from quant_os_core.agents.pipeline import EntryPipeline
from quant_os_core.agents.profit_engine import CostModel
from quant_os_core.backtesting.models import OrderSide, OrderType
from quant_os_core.execution.broker import PaperBroker
from quant_os_core.execution.models import BrokerOrderRequest
from quant_os_core.instruments import AssetClass, InstrumentId
from quant_os_core.ops.state import StateStore
from quant_os_core.ops.watchdogs import (
    CostLearner,
    FillQualityWatch,
    Finding,
    OrphanOrderWatch,
    WatchContext,
    run_watchdogs,
)
from quant_os_core.risk_engine import ClosedTrade, ExitReason

T0 = datetime(2026, 11, 23, 15, tzinfo=UTC)
IID = InstrumentId(venue="PAPER", symbol="SPUS")


class _Pipeline:
    """Only the attribute the watchdogs touch."""

    def __init__(self, model: CostModel | None) -> None:
        self.cost_model = model


def _context(
    store: StateStore, broker: PaperBroker, pipeline: object, tracked: set[str] | None = None
) -> WatchContext:
    return WatchContext(
        now=T0,
        store=store,
        broker=broker,
        pipeline=pipeline,  # type: ignore[arg-type]
        tracked_order_ids=frozenset(tracked or set()),
        asset_classes={"SPUS": AssetClass.ETF},
    )


def _resting_buy(broker: PaperBroker, cid: str) -> None:
    broker.update_mark(IID, Decimal("50"))
    broker.submit(
        BrokerOrderRequest(
            client_order_id=cid,
            instrument_id=IID,
            side=OrderSide.BUY,
            quantity=Decimal("1"),
            order_type=OrderType.LIMIT,
            limit_price=Decimal("10"),
        )
    )


def _trade(store: StateStore, n: int, entry: str, exit_price: str) -> None:
    for i in range(n):
        store.record_close(
            ClosedTrade("SPUS", T0 - timedelta(hours=i), Decimal("0.01"), ExitReason.SIGNAL),
            Decimal("1"),
            Decimal(entry),
            Decimal(exit_price),
            planned_entry=Decimal("100"),
            planned_exit=Decimal("110"),
        )


def test_orphan_order_watch_pauses_entries_for_untracked_orders(tmp_path: Path) -> None:
    store, broker = StateStore(tmp_path / "s.db"), PaperBroker()
    _resting_buy(broker, "manual-1")
    watch = OrphanOrderWatch()
    found = watch.inspect(_context(store, broker, _Pipeline(None)))
    assert found and found[0].pause_entries and "manual-1" in found[0].message
    assert watch.inspect(_context(store, broker, _Pipeline(None), {"manual-1"})) == []


def test_fill_quality_watch_warns_once_a_day(tmp_path: Path) -> None:
    store, broker = StateStore(tmp_path / "s.db"), PaperBroker()
    _trade(store, 5, "100.2", "109.8")  # 20 bp + ~18 bp: 38 bp per round trip
    watch = FillQualityWatch()
    found = watch.inspect(_context(store, broker, _Pipeline(None)))
    assert found and found[0].level == "warning" and not found[0].pause_entries
    assert watch.inspect(_context(store, broker, _Pipeline(None))) == []  # once a day


def test_cost_learner_only_raises_costs_and_remembers_them(tmp_path: Path) -> None:
    store, broker = StateStore(tmp_path / "s.db"), PaperBroker()
    model = CostModel()
    base = model.costs[AssetClass.ETF]
    pipeline = _Pipeline(model)
    _trade(store, 20, "100.3", "109.67")  # about 60 bp per round trip, 30 bp per side
    found = CostLearner().inspect(_context(store, broker, pipeline))
    learned = pipeline.cost_model.costs[AssetClass.ETF]  # type: ignore[union-attr]
    assert found and learned.slippage > base.slippage
    assert learned.half_spread + learned.slippage >= Decimal("0.0029")
    assert pipeline.cost_model.round_trip(AssetClass.ETF) > model.round_trip(AssetClass.ETF)  # type: ignore[union-attr]
    # A restarted bot with a fresh model picks the learned cost up from the state store.
    fresh = _Pipeline(CostModel())
    CostLearner(min_trades=1000).inspect(_context(store, broker, fresh))
    assert fresh.cost_model.costs[AssetClass.ETF].slippage == learned.slippage  # type: ignore[union-attr]


def test_cost_learner_never_lowers_costs(tmp_path: Path) -> None:
    store, broker = StateStore(tmp_path / "s.db"), PaperBroker()
    model = CostModel()
    pipeline = _Pipeline(model)
    _trade(store, 20, "99", "111")  # filled better than planned
    assert CostLearner().inspect(_context(store, broker, pipeline)) == []
    assert pipeline.cost_model == model


def test_a_crashing_watchdog_pauses_entries(tmp_path: Path) -> None:
    class Broken:
        name = "broken"

        def inspect(self, ctx: WatchContext) -> list[Finding]:
            raise RuntimeError("bug")

    store, broker = StateStore(tmp_path / "s.db"), PaperBroker()
    found = run_watchdogs([Broken()], _context(store, broker, _Pipeline(None)))
    assert found[0].pause_entries and "watchdog failed" in found[0].message


def test_entry_pipeline_cost_model_is_assignable() -> None:
    assert "cost_model" in EntryPipeline.__dataclass_fields__
