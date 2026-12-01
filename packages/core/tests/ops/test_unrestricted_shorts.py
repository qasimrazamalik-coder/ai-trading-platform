"""Short trade plans in the paper loop (unrestricted mode only) and carry wiring."""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from quant_os_core.agents.council import AnalystCouncil, RuleAnalyst
from quant_os_core.agents.exits import Bar, OpenPosition
from quant_os_core.agents.pipeline import EntryPipeline
from quant_os_core.agents.profit_engine import CostModel, RiskDial, dial_policy
from quant_os_core.agents.simulator import ExitPolicy
from quant_os_core.agents.trade_plan import PlanGovernor, TradePlan
from quant_os_core.backtesting.models import OrderSide, OrderType
from quant_os_core.execution.broker import PaperBroker
from quant_os_core.execution.contracts import ContractSpec
from quant_os_core.execution.models import BrokerOrderRequest
from quant_os_core.execution.sim_derivatives import SimDerivativesBroker
from quant_os_core.instruments import AssetClass, Instrument, InstrumentId, InstrumentType
from quant_os_core.ops.alerts import StoreSink
from quant_os_core.ops.paper_loop import PaperTrader, UniverseItem, trade_result
from quant_os_core.ops.state import StateStore
from quant_os_core.risk_engine import ExitReason, ProtectionManager, RiskEngine
from quant_os_core.risk_engine.models import unrestricted_risk_limits
from quant_os_core.shariah import Destination, ShariahGate, ShariahProfile

T0 = datetime(2026, 3, 2, 15, tzinfo=UTC)
SPY = InstrumentId(venue="SIM", symbol="SPY")


def _short_plan(entry: str = "100", stop: str = "103", target: str = "94") -> TradePlan:
    return TradePlan(
        symbol="SPY",
        direction="short",
        entry_price=Decimal(entry),
        profit_target=Decimal(target),
        stop_loss=Decimal(stop),
        invalidation_condition="daily close back above the breakdown level",
        confidence=Decimal("0.6"),
        justification="test",
    )


def _spec(
    *,
    borrow: str = "0",
    initial: str = "0.5",
    maintenance: str = "0.25",
) -> ContractSpec:
    return ContractSpec(
        symbol="SPY",
        asset_class=AssetClass.EQUITY,
        instrument_type=InstrumentType.SPOT,
        multiplier=Decimal("1"),
        tick_size=Decimal("0.01"),
        initial_margin=Decimal(initial),
        maintenance_margin=Decimal(maintenance),
        expiry=None,
        roll_days_before_expiry=None,
        funding_rate_daily=Decimal("0"),
        financing_rate_annual=Decimal("0"),
        borrow_rate_annual=Decimal(borrow),
        data_symbol="SPY",
        price_scale=Decimal("1"),
        data_available=True,
    )


def _sim(store: StateStore, spec: ContractSpec | None = None) -> SimDerivativesBroker:
    return SimDerivativesBroker(
        {"SPY": spec or _spec()},
        Decimal("10000"),
        Decimal("0"),
        Decimal("0"),
        Decimal("2"),
        store=store,
    )


def _instrument() -> Instrument:
    return Instrument(
        instrument_id=SPY,
        asset_class=AssetClass.EQUITY,
        instrument_type=InstrumentType.SPOT,
        base_currency="SPY",
        quote_currency="USD",
        price_precision=2,
        quantity_precision=4,
    )


def _trader(
    store: StateStore,
    broker: object,
    profile: ShariahProfile,
    plans: list[TradePlan],
    destination: Destination,
) -> PaperTrader:
    pipeline = EntryPipeline(
        shariah=ShariahGate(profile),
        protections=ProtectionManager([]),
        governor=PlanGovernor(dial_policy(RiskDial.BALANCED)),
        council=AnalystCouncil([RuleAnalyst("trend", Decimal("0.6"))]),
        risk=RiskEngine(unrestricted_risk_limits(Decimal("2"))),
        cost_model=CostModel(),
    )

    def signal(symbol: str, bars: Sequence[Bar]) -> TradePlan | None:
        return plans.pop(0) if plans else None

    return PaperTrader(
        broker=broker,  # type: ignore[arg-type]
        store=store,
        pipeline=pipeline,
        universe={"SPY": UniverseItem(_instrument())},
        signal=signal,
        alerts=StoreSink(store),
        exit_policy=ExitPolicy(trail_fraction=None, max_holding=None),
        destination=destination,
    )


def _net(entry: str, cover: str, quantity: Decimal) -> Decimal:
    """Short profit after the equity venue's fees (the entry is a sell: the sell fee applies)."""

    venue = CostModel().costs[AssetClass.EQUITY]
    return trade_result(
        Decimal(entry), Decimal(cover), quantity, venue, maker_entry=False, short=True
    ).profit_ratio


def _bar(when: datetime, high: str, low: str, close: str) -> Bar:
    return Bar(when, Decimal(high), Decimal(low), Decimal(close))


def _unrestricted(tmp_path: Path, spec: ContractSpec | None = None, plans=None):  # type: ignore[no-untyped-def]
    store = StateStore(tmp_path / "trading.unrestricted.db")
    broker = _sim(store, spec)
    trader = _trader(
        store,
        broker,
        ShariahProfile.unrestricted(),
        list(plans or []),
        Destination.SIM_PAPER,
    )
    return store, broker, trader


def _step(trader: PaperTrader, broker: SimDerivativesBroker, bar: Bar):  # type: ignore[no-untyped-def]
    broker.update_mark(SPY, bar.close, bar.time)  # run_paper.feed_marks does this first
    return trader.step(bar.time, {"SPY": [bar]})


# ---- TradePlan ---------------------------------------------------------------------
def test_short_plan_validation() -> None:
    plan = _short_plan()
    assert plan.direction == "short"
    assert plan.risk_per_unit == Decimal("3")
    assert plan.reward_per_unit == Decimal("6")
    assert plan.reward_to_risk == Decimal("2")
    assert plan.stop_distance == Decimal("0.03")
    with pytest.raises(ValidationError, match="short plan requires"):
        _short_plan(stop="97", target="110")  # long geometry on a short
    with pytest.raises(ValidationError, match="long plan requires"):
        TradePlan(
            symbol="SPY",
            entry_price=Decimal("100"),
            profit_target=Decimal("94"),
            stop_loss=Decimal("103"),
            invalidation_condition="daily close below the 50-day average",
            confidence=Decimal("0.6"),
            justification="test",
        )
    with pytest.raises(ValidationError):
        TradePlan(
            symbol="SPY",
            direction="sideways",  # type: ignore[arg-type]
            entry_price=Decimal("100"),
            profit_target=Decimal("110"),
            stop_loss=Decimal("97"),
            invalidation_condition="daily close below the 50-day average",
            confidence=Decimal("0.6"),
            justification="test",
        )
    long = TradePlan.model_validate_json(
        '{"symbol":"SPY","entry_price":"100","profit_target":"110","stop_loss":"97",'
        '"invalidation_condition":"daily close below the 50-day average",'
        '"confidence":"0.6","justification":"stored before shorts existed"}'
    )
    assert long.direction == "long"
    assert TradePlan.model_validate_json(plan.model_dump_json()) == plan


# ---- paper loop --------------------------------------------------------------------
@pytest.mark.parametrize(
    ("profile", "destination"),
    [
        (ShariahProfile.conventional(), Destination.BROKER_PAPER),
        (ShariahProfile(), Destination.BROKER_PAPER),
    ],
)
def test_short_plan_dropped_in_conventional(
    tmp_path: Path, profile: ShariahProfile, destination: Destination
) -> None:
    store = StateStore(tmp_path / "trading.db")
    broker = PaperBroker(
        initial_cash=Decimal("10000"), fee_rate=Decimal("0"), slippage_bps=Decimal("0")
    )
    trader = _trader(store, broker, profile, [_short_plan()], destination)
    broker.update_mark(SPY, Decimal("100"))
    report = trader.step(T0, {"SPY": [_bar(T0, "101", "99", "100")]})
    assert report.blocked == {"SPY": "short plans need unrestricted mode"}
    assert report.entries_submitted == []
    assert store.pending() == [] and store.open_positions() == []
    assert broker.open_orders() == () and broker.account().positions == ()
    decision = store.recent("decisions", 1)[0]
    assert decision["blocked_by"] == "short plans need unrestricted mode"
    assert any(
        e["message"] == "SPY plan dropped: short plans need unrestricted mode"
        for e in store.recent("events", 20)
    )


def test_short_plan_opens_and_stops_out_in_unrestricted(tmp_path: Path) -> None:
    store, broker, trader = _unrestricted(tmp_path, plans=[_short_plan()])
    report = _step(trader, broker, _bar(T0, "100.5", "99.5", "100"))
    assert report.entries_submitted == ["SPY"] and report.fills == ["SPY"]
    [stored] = store.open_positions()
    quantity = stored.position.quantity
    assert stored.position.plan.direction == "short" and quantity > 0
    [held] = broker.account().positions
    assert held.quantity == -quantity  # the broker books a short as a negative position
    assert broker.fills()[0].side is OrderSide.SELL

    later = T0 + timedelta(hours=1)
    report = _step(trader, broker, _bar(later, "104", "101", "104"))  # up through the stop
    assert report.exits == ["SPY"]
    assert not any("position mismatch" in issue for issue in report.issues)
    assert store.open_positions() == []
    assert broker.account().positions == ()
    cover = broker.fills()[-1]
    assert cover.side is OrderSide.BUY and cover.quantity == quantity
    [trade] = store.closed_trades()
    assert trade.exit_reason is ExitReason.STOP_LOSS
    assert trade.profit_ratio == _net("100", "104", quantity)  # sold 100, bought back 104
    assert abs(trade.profit_ratio - Decimal("-0.04")) < Decimal("0.0001")  # fees are tiny
    row = store.recent("closed_trades", 1)[0]
    assert Decimal(row["entry_price"]) == Decimal("100")
    assert Decimal(row["exit_price"]) == Decimal("104")
    assert broker.account().equity == Decimal("10000") - 4 * quantity


def test_short_plan_hits_target(tmp_path: Path) -> None:
    store, broker, trader = _unrestricted(tmp_path, plans=[_short_plan()])
    _step(trader, broker, _bar(T0, "100.5", "99.5", "100"))
    [stored] = store.open_positions()
    quantity = stored.position.quantity

    report = _step(trader, broker, _bar(T0 + timedelta(hours=1), "96", "93", "93"))
    assert report.exits == ["SPY"]
    assert store.open_positions() == [] and broker.account().positions == ()
    assert broker.fills()[-1].side is OrderSide.BUY
    [trade] = store.closed_trades()
    assert trade.exit_reason is ExitReason.TAKE_PROFIT
    assert trade.profit_ratio == _net("100", "93", quantity)  # covered at the 93 mark
    assert abs(trade.profit_ratio - Decimal("0.07")) < Decimal("0.0001")
    assert broker.account().equity == Decimal("10000") + 7 * quantity


def test_short_with_broker_stop_rests_a_buy_stop_above(tmp_path: Path) -> None:
    store, broker, trader = _unrestricted(tmp_path, plans=[_short_plan()])
    trader.broker_stops = frozenset({AssetClass.EQUITY})
    _step(trader, broker, _bar(T0, "100.5", "99.5", "100"))
    [stop] = broker.open_orders()
    request = broker._requests[stop.client_order_id]
    assert request.side is OrderSide.BUY and request.order_type is OrderType.STOP
    assert request.stop_price == Decimal("103")
    assert request.quantity == store.open_positions()[0].position.quantity.to_integral_value(
        rounding="ROUND_DOWN"
    )


def test_unrestricted_step_accrues_carry_once_and_logs_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, broker, trader = _unrestricted(
        tmp_path, spec=_spec(borrow="0.0365"), plans=[_short_plan()]
    )
    calls: list[datetime] = []
    real = broker.accrue

    def counting(now: datetime):  # type: ignore[no-untyped-def]
        calls.append(now)
        return real(now)

    monkeypatch.setattr(broker, "accrue", counting)
    _step(trader, broker, _bar(T0, "100.5", "99.5", "100"))
    assert calls == [T0]
    quantity = store.open_positions()[0].position.quantity

    next_day = T0 + timedelta(days=1)
    report = _step(trader, broker, _bar(next_day, "100.5", "99.5", "100"))
    assert calls == [T0, next_day]
    [charge] = broker.carry_charges()
    expected = (-quantity * Decimal("100") * Decimal("0.0365") / Decimal("365")).quantize(
        Decimal("0.0001")
    )
    assert charge.kind == "borrow" and charge.amount == expected
    assert any("borrow" in line for line in report.carry)
    events = [e for e in store.recent("events", 50) if e["kind"] == "carry"]
    assert len(events) == 1 and "borrow" in events[0]["message"] and "SPY" in events[0]["message"]


def test_conventional_step_does_not_accrue(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "trading.db")
    broker = PaperBroker(
        initial_cash=Decimal("10000"), fee_rate=Decimal("0"), slippage_bps=Decimal("0")
    )
    trader = _trader(store, broker, ShariahProfile.conventional(), [], Destination.BROKER_PAPER)
    report = trader.step(T0, {"SPY": [_bar(T0, "101", "99", "100")]})
    assert report.carry == []
    assert [e for e in store.recent("events", 50) if e["kind"] == "carry"] == []


def test_liquidation_closes_the_loop_position_cleanly(tmp_path: Path) -> None:
    store, broker, trader = _unrestricted(tmp_path)
    broker.update_mark(SPY, Decimal("100"), T0)
    broker.submit(
        BrokerOrderRequest(
            client_order_id="seed-short",
            instrument_id=SPY,
            side=OrderSide.SELL,
            quantity=Decimal("50"),
            order_type=OrderType.MARKET,
        )
    )
    store.set_value("entry_fill:SPY", "100")
    store.save_position(OpenPosition(_short_plan(), Decimal("50"), T0), "equity")

    later = T0 + timedelta(hours=2)
    # equity 10000 - 50 x 200 = 0 is below maintenance 50 x 300 x 0.25: the broker liquidates
    report = _step(trader, broker, _bar(later, "300", "290", "300"))
    assert broker.account().positions == ()
    assert store.open_positions() == []
    assert store.get_value("entry_fill:SPY") == ""
    assert not any("position mismatch" in issue for issue in report.issues)
    assert not report.unknown_state
    assert any("liquidat" in issue for issue in report.issues)
    [trade] = store.closed_trades()
    assert trade.exit_reason is ExitReason.STOP_LOSS
    assert trade.profit_ratio == _net("100", "300", Decimal("50"))  # forced buy-back at 300
    assert abs(trade.profit_ratio - Decimal("-2")) < Decimal("0.0001")
    assert any("liquidation" in line for line in report.carry)
    assert report.exits == ["SPY"]

    # the next step finds the bot and the broker in agreement
    again = _step(trader, broker, _bar(later + timedelta(hours=1), "300", "290", "300"))
    assert not again.unknown_state
    assert not any("position mismatch" in issue for issue in again.issues)


def test_short_trailing_stop_only_moves_down_and_entry_never_chases() -> None:
    from quant_os_core.agents.exits import ExitManager
    from quant_os_core.ops.orders import entry_order

    position = OpenPosition(_short_plan(), Decimal("10"), T0, trail_fraction=Decimal("0.02"))
    manager = ExitManager()
    assert manager.on_bar(position, _bar(T0, "99", "97", "98"), (Decimal("98"),)) is None
    assert position.highest == Decimal("97")  # best (lowest) price so far
    assert position.stop == Decimal("98.94")  # 97 x 1.02, down from 103
    assert manager.on_bar(position, _bar(T0, "98.5", "98", "98.5"), (Decimal("98.5"),)) is None
    assert position.stop == Decimal("98.94")  # a bounce never raises a short's stop
    event = manager.on_bar(position, _bar(T0, "99.5", "98.6", "99"), (Decimal("99"),))
    assert event is not None and event.reason is ExitReason.TAKE_PROFIT  # trailed below entry
    assert event.price == Decimal("98.94") and event.trade.profit_ratio == Decimal("0.0106")

    sell = entry_order(_short_plan(), SPY, Decimal("5"), Decimal("100.1"), T0)
    assert sell is not None and sell.side is OrderSide.SELL and sell.limit_price == Decimal("100.1")
    assert entry_order(_short_plan(), SPY, Decimal("5"), Decimal("99.7"), T0) is None  # ran away


def test_short_trade_profit_includes_its_borrow_carry(tmp_path: Path) -> None:
    """Per-trade profit, win rate and mean trade count the carry the position paid."""

    store, broker, trader = _unrestricted(tmp_path, _spec(borrow="0.10"), plans=[_short_plan()])
    _step(trader, broker, _bar(T0, "100.5", "99.5", "100"))
    [stored] = store.open_positions()
    quantity = stored.position.quantity
    for day in (1, 2):  # two nights of borrow, booked by the step's accrue
        _step(trader, broker, _bar(T0 + timedelta(days=day), "100.5", "99.5", "100"))
    report = _step(trader, broker, _bar(T0 + timedelta(days=3), "96", "93", "93"))
    assert report.exits == ["SPY"]
    carry = sum((c.amount for c in broker.carry_charges() if c.symbol == "SPY"), Decimal(0))
    assert carry < 0  # borrow on the short, including the night settled at the close
    [trade] = store.closed_trades()
    price_only = _net("100", "93", quantity)
    assert trade.profit_ratio == price_only + carry / (Decimal("100") * quantity)
    row = store.recent("closed_trades", 1)[0]
    assert Decimal(row["carry"]) == carry
    cautious = Decimal(row["cautious_profit_ratio"])
    assert cautious < price_only  # the cautious figure carries the same cost
    assert store.get_value(f"carry_booked:SPY@{stored.position.entry_time.isoformat()}") == ""


def test_trades_without_carry_record_zero_carry_in_unrestricted(tmp_path: Path) -> None:
    store, broker, trader = _unrestricted(tmp_path, plans=[_short_plan()])  # borrow 0
    _step(trader, broker, _bar(T0, "100.5", "99.5", "100"))
    [stored] = store.open_positions()
    _step(trader, broker, _bar(T0 + timedelta(hours=1), "96", "93", "93"))
    [trade] = store.closed_trades()
    assert trade.profit_ratio == _net("100", "93", stored.position.quantity)
    assert Decimal(store.recent("closed_trades", 1)[0]["carry"]) == 0
