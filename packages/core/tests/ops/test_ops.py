import dataclasses
import json
import sqlite3
import threading
import urllib.request
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from quant_os_core.agents.board import AgentBoard, AnalystRole, BoardAnalyst
from quant_os_core.agents.council import AnalystCouncil, RuleAnalyst, Stance
from quant_os_core.agents.day_trading import Market, flatten_time, session_close, settlement_time
from quant_os_core.agents.exits import Bar, InvalidationRule, OpenPosition, RuleKind
from quant_os_core.agents.pipeline import EntryPipeline
from quant_os_core.agents.profit_engine import CostModel, RiskDial, dial_policy
from quant_os_core.agents.simulator import ExitPolicy
from quant_os_core.agents.strategy_agents import AgentCrew, GridAgent
from quant_os_core.agents.trade_plan import PlanGovernor, TradePlan
from quant_os_core.backtesting.models import OrderSide, OrderStatus, OrderType
from quant_os_core.execution.broker import PaperBroker
from quant_os_core.execution.models import BrokerOrderState, BrokerPosition
from quant_os_core.instruments import AssetClass, Instrument, InstrumentId, InstrumentType
from quant_os_core.ml.champion import compare, run_gate
from quant_os_core.ops.alerts import MultiSink, NtfySink, StoreSink, WebhookSink
from quant_os_core.ops.alpaca_paper import AlpacaPaperBroker
from quant_os_core.ops.dashboard import make_handler, snapshot
from quant_os_core.ops.ledger import Ledger
from quant_os_core.ops.orders import client_order_id, entry_order
from quant_os_core.ops.paper_loop import PaperTrader, UniverseItem, trade_result
from quant_os_core.ops.resilience import (
    BreakerOpenError,
    BreakerState,
    CircuitBreaker,
    TransientError,
    retry,
)
from quant_os_core.ops.signals import DonchianBreakout
from quant_os_core.ops.state import StateStore
from quant_os_core.ops.watchdogs import default_watchdogs
from quant_os_core.risk_engine import ClosedTrade, ExitReason, ProtectionManager, RiskEngine
from quant_os_core.risk_engine.protections import CooldownPeriod
from quant_os_core.shariah import CryptoAsset, ShariahGate, ShariahProfile, halal_risk_limits

T0 = datetime(2026, 11, 23, 15, 0, tzinfo=UTC)


def _plan(symbol: str = "BTC/USD", entry: str = "100", stop: str = "96", target: str = "110"):  # type: ignore[no-untyped-def]
    return TradePlan(
        symbol=symbol,
        entry_price=Decimal(entry),
        profit_target=Decimal(target),
        stop_loss=Decimal(stop),
        invalidation_condition="daily close below the 50-day average",
        confidence=Decimal("0.6"),
        justification="test",
    )


# ---- state ----
def test_state_round_trip_restores_positions_exactly(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "s" / "trading.db")
    pos = OpenPosition(
        _plan(),
        Decimal("0.25"),
        T0,
        rules=(InvalidationRule(RuleKind.CLOSE_BELOW, level=Decimal("95")),),
        trail_fraction=Decimal("0.05"),
        max_holding=timedelta(days=3),
        flatten_at=T0 + timedelta(hours=6),
    )
    pos.stop, pos.highest = Decimal("101.5"), Decimal("107")
    store.save_position(pos, "crypto")
    restored = StateStore(tmp_path / "s" / "trading.db").open_positions()[0]  # "after a crash"
    p = restored.position
    assert (p.stop, p.highest, p.quantity, p.max_holding) == (
        Decimal("101.5"),
        Decimal("107"),
        Decimal("0.25"),
        timedelta(days=3),
    )
    assert p.rules[0].level == Decimal("95") and p.flatten_at == T0 + timedelta(hours=6)
    store.record_close(
        ClosedTrade("BTC/USD", T0, Decimal("0.02"), ExitReason.TAKE_PROFIT),
        Decimal("0.25"),
        Decimal("100"),
        Decimal("102"),
    )
    assert store.closed_trades()[0].profit_ratio == Decimal("0.02")
    store.set_kill_switch(True, "test")
    assert store.kill_switch_on() and store.recent("events")[0]["kind"] == "kill_switch"
    with pytest.raises(ValueError):
        store.recent("kv")


# ---- resilience ----
def test_retry_backs_off_then_raises() -> None:
    calls, sleeps = [], []

    def flaky() -> str:
        calls.append(1)
        if len(calls) < 3:
            raise TransientError("429")
        return "ok"

    assert retry(flaky, sleep=sleeps.append, jitter=lambda: 1.0) == "ok"
    assert sleeps == [0.5, 1.0]
    with pytest.raises(TransientError):
        retry(lambda: (_ for _ in ()).throw(TransientError("x")), attempts=2, sleep=lambda _s: None)
    with pytest.raises(ValueError):  # non-transient errors are not retried
        retry(lambda: (_ for _ in ()).throw(ValueError("bad")), sleep=lambda _s: None)


def test_circuit_breaker_opens_half_opens_and_closes() -> None:
    now = [0.0]
    breaker = CircuitBreaker("broker", failure_threshold=2, reset_after=60, clock=lambda: now[0])

    def boom() -> None:
        raise ConnectionError("down")

    for _ in range(2):
        with pytest.raises(ConnectionError):
            breaker.call(boom)
    assert breaker.state is BreakerState.OPEN
    with pytest.raises(BreakerOpenError):
        breaker.call(lambda: 1)
    now[0] = 61
    assert breaker.state is BreakerState.HALF_OPEN
    with pytest.raises(ConnectionError):
        breaker.call(boom)  # failed trial re-opens immediately
    assert breaker.state is BreakerState.OPEN
    now[0] = 130
    assert breaker.call(lambda: 5) == 5 and breaker.healthy


# ---- alpaca paper adapter ----
class FakeAlpaca:
    def __init__(self) -> None:
        self.orders: dict[str, dict[str, object]] = {}
        self.calls: list[tuple[str, str]] = []

    def __call__(self, method: str, url: str, headers: Mapping[str, str], body: bytes | None):  # type: ignore[no-untyped-def]
        path = url.removeprefix("https://paper-api.alpaca.markets")
        self.calls.append((method, path))
        if method == "POST" and path == "/v2/orders":
            data = json.loads(body or b"{}")
            order = {
                **data,
                "id": f"id-{len(self.orders)}",
                "status": "filled",
                "filled_qty": data["qty"],
                "filled_avg_price": "100.5",
            }
            self.orders[str(data["client_order_id"])] = order
            return 200, json.dumps(order).encode()
        if path.startswith("/v2/orders:by_client_order_id"):
            cid = path.split("client_order_id=")[1]
            order = self.orders.get(cid)
            return (200, json.dumps(order).encode()) if order else (404, b"{}")
        if path == "/v2/account":
            return 200, json.dumps({"cash": "40.00", "equity": "50.05"}).encode()
        if path == "/v2/positions":
            return 200, json.dumps(
                [
                    {
                        "symbol": "BTCUSD",
                        "asset_class": "crypto",
                        "qty": "0.1",
                        "avg_entry_price": "100.5",
                        "current_price": "100.5",
                    }
                ]
            ).encode()
        return 500, b"oops"


def test_alpaca_adapter_maps_orders_idempotently_and_refuses_live() -> None:
    fake = FakeAlpaca()
    broker = AlpacaPaperBroker("k", "s", http=fake)
    plan = _plan()
    req = entry_order(
        plan, InstrumentId(venue="ALPACA", symbol="BTC/USD"), Decimal("0.1"), Decimal("100"), T0
    )
    assert req is not None
    state = broker.submit(req)
    assert state.status is OrderStatus.FILLED and state.average_fill_price == Decimal("100.5")
    sent = fake.orders[req.client_order_id]
    assert sent["time_in_force"] == "gtc" and sent["type"] == "limit"
    broker.submit(req)  # second submit finds the existing order; no new POST
    assert sum(1 for m, p in fake.calls if m == "POST") == 1
    account = broker.account()
    assert account.buying_power == Decimal("40.00")  # settled cash, never margin
    assert account.positions[0].instrument_id.symbol == "BTC/USD"
    with pytest.raises(ValueError):
        AlpacaPaperBroker("k", "s", base_url="https://api.alpaca.markets")


def test_alpaca_adapter_sends_notional_buys_and_uses_the_smallest_cash_figure() -> None:
    from quant_os_core.execution.models import BrokerOrderRequest
    from quant_os_core.ops.alpaca_paper import settled_cash

    fake = FakeAlpaca()
    posted: list[dict[str, object]] = []

    def http(method: str, url: str, headers: Mapping[str, str], body: bytes | None):  # type: ignore[no-untyped-def]
        if method == "POST":
            data = json.loads(body or b"{}")
            posted.append(data)
            body = json.dumps({"qty": "0", **data}).encode()  # Alpaca fills in qty later
        return fake(method, url, headers, body)

    broker = AlpacaPaperBroker("k", "s", http=http)
    assert broker.supports_notional
    iid = InstrumentId(venue="ALPACA", symbol="SPUS")
    buy = BrokerOrderRequest(
        client_order_id="n-1",
        instrument_id=iid,
        side=OrderSide.BUY,
        quantity=Decimal("2.5"),
        notional=Decimal("101.25"),
    )
    broker.submit(buy)
    assert posted[0]["notional"] == "101.25" and "qty" not in posted[0]
    assert posted[0]["type"] == "market" and posted[0]["time_in_force"] == "day"
    sell = BrokerOrderRequest(
        client_order_id="q-1", instrument_id=iid, side=OrderSide.SELL, quantity=Decimal("1.5")
    )
    broker.submit(sell)
    assert posted[1]["qty"] == "1.5" and "notional" not in posted[1]
    with pytest.raises(ValueError, match="notional"):
        BrokerOrderRequest(
            client_order_id="bad",
            instrument_id=iid,
            side=OrderSide.BUY,
            quantity=Decimal("1"),
            order_type="limit",
            limit_price=Decimal("10"),
            notional=Decimal("10"),
        )
    # settled cash: the smaller of cash and non-marginable buying power, never margin
    assert settled_cash({"cash": "500", "non_marginable_buying_power": "320.5"}) == Decimal("320.5")
    assert settled_cash({"cash": "200", "non_marginable_buying_power": "900"}) == Decimal("200")
    assert settled_cash({"cash": "75", "buying_power": "300"}) == Decimal("75")


# ---- orders ----
def test_entry_orders_never_chase() -> None:
    iid = InstrumentId(venue="X", symbol="AAPL")
    assert entry_order(_plan("AAPL"), iid, Decimal("1"), Decimal("100.50"), T0) is None
    order = entry_order(_plan("AAPL"), iid, Decimal("1"), Decimal("99.876"), T0)
    assert order is not None and order.limit_price == Decimal("99.87")
    assert client_order_id("BTC/USD", OrderSide.SELL, T0) == "qos-BTCUSD-sell-202611231500"


# ---- alerts ----
def test_alert_sinks_and_isolation(tmp_path: Path) -> None:
    sent: list[tuple[str, bytes, Mapping[str, str]]] = []
    ntfy = NtfySink("quant-os-private-topic-123", post=lambda u, b, h: sent.append((u, b, h)))
    hook = WebhookSink("https://example.invalid/hook", post=lambda u, b, h: sent.append((u, b, h)))

    def broken(_u: str, _b: bytes, _h: Mapping[str, str]) -> None:
        raise ConnectionError("no network")

    store = StateStore(tmp_path / "a.db")
    sink = MultiSink([ntfy, WebhookSink("https://x.invalid", post=broken), hook, StoreSink(store)])
    sink.send("critical", "kill switch", "flattened all positions")
    assert sent[0][0].endswith("/quant-os-private-topic-123") and sent[0][2]["Priority"] == "5"
    assert json.loads(sent[1][1])["content"].startswith("[CRITICAL]")
    assert store.recent("events")[0]["kind"] == "alert"
    with pytest.raises(ValueError):
        NtfySink("short")
    quiet = MultiSink([ntfy], min_level="warning")
    quiet.send("info", "x", "y")
    assert len(sent) == 2


# ---- paper loop end to end ----
def _bars(prices: Sequence[str], start: datetime = T0) -> list[Bar]:
    return [
        Bar(start + timedelta(hours=i), Decimal(p) + 1, Decimal(p) - 1, Decimal(p))
        for i, p in enumerate(prices)
    ]


def _trader(tmp_path: Path, broker: PaperBroker, board: AgentBoard | None = None) -> PaperTrader:
    store = StateStore(tmp_path / "trading.db")
    instrument = Instrument(
        instrument_id=InstrumentId(venue="PAPER", symbol="BTC/USD"),
        asset_class=AssetClass.CRYPTO,
        instrument_type=InstrumentType.SPOT,
        base_currency="BTC",
        quote_currency="USD",
        price_precision=2,
        quantity_precision=6,
    )
    pipeline = EntryPipeline(
        shariah=ShariahGate(ShariahProfile.spot_crypto_and_day_trading()),
        protections=ProtectionManager([]),
        governor=PlanGovernor(dial_policy(RiskDial.BALANCED)),
        council=AnalystCouncil([RuleAnalyst("trend", Decimal("0.6"))]),
        risk=RiskEngine(halal_risk_limits()),
        cost_model=CostModel(),
    )
    fired = {"done": False}

    def signal(symbol: str, bars: Sequence[Bar]) -> TradePlan | None:
        if fired["done"]:
            return None
        fired["done"] = True
        return _plan(symbol)

    return PaperTrader(
        broker=broker,
        store=store,
        pipeline=pipeline,
        universe={"BTC/USD": UniverseItem(instrument, crypto_asset=CryptoAsset("BTC", "layer1"))},
        signal=signal,
        alerts=StoreSink(store),
        exit_policy=ExitPolicy(trail_fraction=None, max_holding=None),
        board=board,
    )


def test_paper_loop_enters_exits_and_survives_restart(tmp_path: Path) -> None:
    broker = PaperBroker(
        initial_cash=Decimal("1000"), fee_rate=Decimal("0"), slippage_bps=Decimal("0")
    )
    board = AgentBoard(tmp_path / "board.db")
    trader = _trader(tmp_path, broker, board)
    iid = trader.universe["BTC/USD"].instrument.instrument_id
    # An analyst called it before the entry (reports after entry are not graded).
    board.submit_report(
        symbol="BTC/USD",
        role=AnalystRole.NEWS_SENTIMENT,
        source="claude",
        stance=Stance.BULLISH,
        conviction=Decimal("0.7"),
        rationale="Flows supportive and no negative headlines this week.",
    )
    start = datetime.now(UTC) + timedelta(seconds=1)
    broker.update_mark(iid, Decimal("100"))
    first = trader.step(start, {"BTC/USD": _bars(["100"], start)})
    assert first.entries_submitted == ["BTC/USD"] and first.fills == ["BTC/USD"]
    assert len(board.open_tasks()) == 3  # bot asked the analysts to review the trade
    # "Crash": rebuild the trader from disk; the open position must still be there.
    trader2 = _trader(tmp_path, broker, board)
    assert trader2.store.open_positions()[0].position.plan.symbol == "BTC/USD"
    broker.update_mark(iid, Decimal("111"))
    second = trader2.step(start + timedelta(hours=1), {"BTC/USD": _bars(["100", "111"], start)})
    assert second.exits == ["BTC/USD"] and not trader2.store.open_positions()
    trade = trader2.store.closed_trades()[-1]
    assert trade.exit_reason is ExitReason.TAKE_PROFIT and trade.profit_ratio > 0
    assert board.leaderboard()[0]["source"] == "claude"  # the call was graded


def test_paper_loop_pauses_on_mismatch_and_kill_switch_flattens(tmp_path: Path) -> None:
    broker = PaperBroker(
        initial_cash=Decimal("1000"), fee_rate=Decimal("0"), slippage_bps=Decimal("0")
    )
    trader = _trader(tmp_path, broker)
    iid = trader.universe["BTC/USD"].instrument.instrument_id
    broker.update_mark(iid, Decimal("100"))
    trader.step(T0, {"BTC/USD": _bars(["100"])})
    stored = trader.store.open_positions()[0].position
    stored.quantity = stored.quantity * 2  # bot and broker now disagree
    trader.store.save_position(stored, "crypto")
    report = trader.step(T0 + timedelta(hours=1), {"BTC/USD": _bars(["100", "100"])})
    assert report.unknown_state and any("mismatch" in i for i in report.issues)
    stored.quantity = stored.quantity / 2
    trader.store.save_position(stored, "crypto")
    trader.store.set_kill_switch(True, "test")
    killed = trader.step(T0 + timedelta(hours=2), {"BTC/USD": _bars(["100", "100", "99"])})
    assert killed.killed and killed.exits == ["BTC/USD"] and not trader.store.open_positions()


def test_paper_loop_measures_profit_from_the_real_entry_fill(tmp_path: Path) -> None:
    broker = PaperBroker(
        initial_cash=Decimal("1000"), fee_rate=Decimal("0"), slippage_bps=Decimal("0")
    )
    trader = _trader(tmp_path, broker)
    iid = trader.universe["BTC/USD"].instrument.instrument_id
    broker.update_mark(iid, Decimal("99"))  # plan says 100, the limit fills at 99
    trader.step(T0, {"BTC/USD": _bars(["99"])})
    broker.update_mark(iid, Decimal("111"))
    report = trader.step(T0 + timedelta(hours=1), {"BTC/USD": _bars(["99", "111"])})
    assert report.exits == ["BTC/USD"]
    trade = trader.store.closed_trades()[-1]
    # Net of the crypto taker fee (0.25%) on both sides: the limit entry fills at once.
    paid, received = Decimal("99") * Decimal("1.0025"), Decimal("111") * Decimal("0.9975")
    assert trade.profit_ratio == received / paid - Decimal("1")


def test_paper_loop_keeps_a_partial_fill_when_the_rest_times_out(tmp_path: Path) -> None:
    class PartialBroker(PaperBroker):
        """Fills half of every buy; the broker account shows only that half."""

        def _half(self, state):  # type: ignore[no-untyped-def]
            half = state.submitted_quantity / 2
            status = (
                OrderStatus.CANCELLED
                if state.status is OrderStatus.CANCELLED
                else OrderStatus.PARTIALLY_FILLED
            )
            return state.model_copy(update={"status": status, "filled_quantity": half})

        def order(self, client_order_id):  # type: ignore[no-untyped-def]
            state = super().order(client_order_id)
            if state is None or "-sell-" in client_order_id:
                return state
            return self._half(state)

        def cancel(self, client_order_id):  # type: ignore[no-untyped-def]
            super().cancel(client_order_id)
            state = super().order(client_order_id)
            assert state is not None
            return self._half(state.model_copy(update={"status": OrderStatus.CANCELLED}))

        def account(self):  # type: ignore[no-untyped-def]
            snap = super().account()
            positions = tuple(
                BrokerPosition(p.instrument_id, p.quantity / 2, p.average_price, p.mark_price)
                for p in snap.positions
            )
            return dataclasses.replace(snap, positions=positions)

    broker = PartialBroker(
        initial_cash=Decimal("1000"), fee_rate=Decimal("0"), slippage_bps=Decimal("0")
    )
    trader = _trader(tmp_path, broker)
    iid = trader.universe["BTC/USD"].instrument.instrument_id
    broker.update_mark(iid, Decimal("100"))
    first = trader.step(T0, {"BTC/USD": _bars(["100"])})
    assert first.entries_submitted == ["BTC/USD"]
    assert not first.unknown_state  # the half already filled is not a "mismatch"
    submitted = trader.store.pending()[0]["quantity"]
    working = trader.step(T0 + timedelta(minutes=5), {"BTC/USD": _bars(["100", "100"])})
    assert not working.unknown_state  # half bought, half still working: no mismatch
    late = T0 + timedelta(minutes=31)
    second = trader.step(late, {"BTC/USD": _bars(["100", "100"])})
    assert second.fills == ["BTC/USD"] and not second.unknown_state
    assert trader.store.open_positions()[0].position.quantity == submitted / 2
    assert not trader.store.pending()


def test_paper_loop_keeps_tracking_an_entry_whose_cancel_fails(tmp_path: Path) -> None:
    class StuckBroker(PaperBroker):
        """Buys never fill and cannot be cancelled until ``fixed`` is set."""

        fixed = False

        def submit(self, request):  # type: ignore[no-untyped-def]
            if request.side is OrderSide.BUY:
                request = request.model_copy(update={"limit_price": Decimal("1")})
            return super().submit(request)

        def cancel(self, client_order_id):  # type: ignore[no-untyped-def]
            if not self.fixed:
                raise ConnectionError("cancel timed out")
            return super().cancel(client_order_id)

    broker = StuckBroker(
        initial_cash=Decimal("1000"), fee_rate=Decimal("0"), slippage_bps=Decimal("0")
    )
    trader = _trader(tmp_path, broker)
    iid = trader.universe["BTC/USD"].instrument.instrument_id
    broker.update_mark(iid, Decimal("100"))
    trader.step(T0, {"BTC/USD": _bars(["100"])})
    assert len(trader.store.pending()) == 1
    late = trader.step(T0 + timedelta(minutes=31), {"BTC/USD": _bars(["100", "100"])})
    assert any("cancel failed" in i for i in late.issues)
    assert len(trader.store.pending()) == 1  # the live order is still tracked
    broker.fixed = True
    trader.step(T0 + timedelta(minutes=32), {"BTC/USD": _bars(["100", "100", "100"])})
    assert not trader.store.pending() and not trader.store.open_positions()


def test_a_sell_whose_submit_times_out_is_tracked_not_sent_twice(tmp_path: Path) -> None:
    class TimeoutAfterPlacing(PaperBroker):
        """Sells are queued at the broker, then the HTTP call times out."""

        def submit(self, request):  # type: ignore[no-untyped-def]
            if request.side is OrderSide.SELL:
                queued = request.model_copy(
                    update={"order_type": OrderType.LIMIT, "limit_price": Decimal("100000")}
                )
                super().submit(queued)
                raise TimeoutError("read timed out")
            return super().submit(request)

    broker = TimeoutAfterPlacing(
        initial_cash=Decimal("1000"), fee_rate=Decimal("0"), slippage_bps=Decimal("0")
    )
    trader = _trader(tmp_path, broker)
    iid = trader.universe["BTC/USD"].instrument.instrument_id
    broker.update_mark(iid, Decimal("100"))
    trader.step(T0, {"BTC/USD": _bars(["100"])})
    trader.store.set_kill_switch(True, "test")
    first = trader.step(T0 + timedelta(minutes=5), {"BTC/USD": _bars(["100", "100"])})
    assert any("exit failed" in i for i in first.issues)
    trader.step(T0 + timedelta(minutes=10), {"BTC/USD": _bars(["100", "100", "100"])})
    sells = [o for o in broker.open_orders() if o.client_order_id.startswith("qos-BTCUSD-sell")]
    assert len(sells) == 1 and sells[0].client_order_id.endswith("-1")
    assert trader.store.open_positions()  # nothing is booked until the sell fills


def test_paper_loop_waits_for_an_asynchronous_cancel_to_finish(tmp_path: Path) -> None:
    class AsyncCancelBroker(PaperBroker):
        """Buys never fill; a cancel only acknowledges (Alpaca's pending_cancel) until ``done``."""

        done = False

        def submit(self, request):  # type: ignore[no-untyped-def]
            if request.side is OrderSide.BUY:
                request = request.model_copy(update={"limit_price": Decimal("1")})
            return super().submit(request)

        def cancel(self, client_order_id):  # type: ignore[no-untyped-def]
            if not self.done:
                return super().order(client_order_id)  # still PENDING
            return super().cancel(client_order_id)

    broker = AsyncCancelBroker(
        initial_cash=Decimal("1000"), fee_rate=Decimal("0"), slippage_bps=Decimal("0")
    )
    trader = _trader(tmp_path, broker)
    iid = trader.universe["BTC/USD"].instrument.instrument_id
    broker.update_mark(iid, Decimal("100"))
    trader.step(T0, {"BTC/USD": _bars(["100"])})
    trader.step(T0 + timedelta(minutes=31), {"BTC/USD": _bars(["100", "100"])})
    assert len(trader.store.pending()) == 1  # cancel acknowledged, not done: keep tracking
    broker.done = True
    trader.step(T0 + timedelta(minutes=32), {"BTC/USD": _bars(["100", "100", "100"])})
    assert not trader.store.pending()


def test_paper_loop_records_the_broker_exit_price_when_the_fill_arrives_late(
    tmp_path: Path,
) -> None:
    class SlowExitBroker(PaperBroker):
        """Market sells come back unfilled; the fill shows up on the next lookup."""

        def submit(self, request):  # type: ignore[no-untyped-def]
            state = super().submit(request)
            if request.side is OrderSide.SELL:
                return state.model_copy(
                    update={"status": OrderStatus.PENDING, "average_fill_price": None}
                )
            return state

    broker = SlowExitBroker(
        initial_cash=Decimal("1000"), fee_rate=Decimal("0"), slippage_bps=Decimal("50")
    )
    trader = _trader(tmp_path, broker)
    iid = trader.universe["BTC/USD"].instrument.instrument_id
    broker.update_mark(iid, Decimal("100"))
    trader.step(T0, {"BTC/USD": _bars(["100"])})
    broker.update_mark(iid, Decimal("111"))
    trader.step(T0 + timedelta(hours=1), {"BTC/USD": _bars(["100", "111"])})
    real_exit = broker.fills[-1].price  # 111 less 50 bps of slippage
    assert real_exit < Decimal("111")
    trade = trader.store.closed_trades()[-1]
    entry = broker.fills[0].price
    assert trade.profit_ratio == (real_exit * Decimal("0.9975")) / (
        entry * Decimal("1.0025")
    ) - Decimal("1")


class _PartialSellBroker(PaperBroker):
    """The first sell fills half and keeps working; cancelling it keeps the half sold."""

    def __init__(self, **kwargs):  # type: ignore[no-untyped-def]
        super().__init__(**kwargs)
        self.partial: dict[str, BrokerOrderState] = {}

    def submit(self, request):  # type: ignore[no-untyped-def]
        if request.side is not OrderSide.SELL or self.partial:
            return super().submit(request)
        half = super().submit(request.model_copy(update={"quantity": request.quantity / 2}))
        state = half.model_copy(
            update={
                "status": OrderStatus.PARTIALLY_FILLED,
                "submitted_quantity": request.quantity,
                "filled_quantity": request.quantity / 2,
            }
        )
        self.partial[request.client_order_id] = state
        return state

    def order(self, client_order_id):  # type: ignore[no-untyped-def]
        return self.partial.get(client_order_id) or super().order(client_order_id)

    def cancel(self, client_order_id):  # type: ignore[no-untyped-def]
        state = self.partial[client_order_id].model_copy(update={"status": OrderStatus.CANCELLED})
        self.partial[client_order_id] = state
        return state


def test_paper_loop_keeps_the_unsold_part_when_an_exit_fills_partly(tmp_path: Path) -> None:
    broker = _PartialSellBroker(
        initial_cash=Decimal("1000"), fee_rate=Decimal("0"), slippage_bps=Decimal("0")
    )
    trader = _trader(tmp_path, broker)
    trader.ledger = Ledger(tmp_path / "trading.db")
    iid = trader.universe["BTC/USD"].instrument.instrument_id
    broker.update_mark(iid, Decimal("100"))
    trader.step(T0, {"BTC/USD": _bars(["100"])})
    bought = trader.store.open_positions()[0].position.quantity
    broker.update_mark(iid, Decimal("111"))
    first = trader.step(T0 + timedelta(hours=1), {"BTC/USD": _bars(["100", "111"])})
    assert first.exits == [] and not first.unknown_state  # half sold, half still working
    assert trader.store.open_positions()[0].position.quantity == bought
    retry = trader.step(T0 + timedelta(hours=1, minutes=5), {"BTC/USD": _bars(["100", "111"])})
    assert retry.exits == [] and not retry.unknown_state  # no second sell while one works
    late = T0 + timedelta(hours=1, minutes=31)
    second = trader.step(late, {"BTC/USD": _bars(["100", "111"])})
    # The stale sell is cancelled with half sold; the take-profit fires again for the rest.
    assert second.exits == ["BTC/USD", "BTC/USD"] and not second.unknown_state
    assert any("exit partly filled" in i for i in second.issues)
    assert not trader.store.open_positions() and not broker.account().positions
    rows = trader.store.recent("closed_trades")
    assert sum(Decimal(r["quantity"]) for r in rows) == bought
    sells = [f for f in trader.ledger.fills("BTC/USD") if f.side == "sell"]
    assert sum(f.quantity for f in sells) == bought and all(f.fee > 0 for f in sells)


def test_paper_loop_keeps_the_position_when_an_exit_is_rejected(tmp_path: Path) -> None:
    class RejectFirstSell(PaperBroker):
        rejected = False

        def submit(self, request):  # type: ignore[no-untyped-def]
            if request.side is OrderSide.SELL and not self.rejected:
                self.rejected = True
                return BrokerOrderState(
                    client_order_id=request.client_order_id,
                    venue_order_id="rejected",
                    instrument_id=request.instrument_id,
                    status=OrderStatus.REJECTED,
                    submitted_quantity=request.quantity,
                    updated_at=T0,
                )
            return super().submit(request)

    broker = RejectFirstSell(
        initial_cash=Decimal("1000"), fee_rate=Decimal("0"), slippage_bps=Decimal("0")
    )
    trader = _trader(tmp_path, broker)
    iid = trader.universe["BTC/USD"].instrument.instrument_id
    broker.update_mark(iid, Decimal("100"))
    trader.step(T0, {"BTC/USD": _bars(["100"])})
    broker.update_mark(iid, Decimal("111"))
    first = trader.step(T0 + timedelta(hours=1), {"BTC/USD": _bars(["100", "111"])})
    assert first.exits == [] and any("exit not filled" in i for i in first.issues)
    assert trader.store.open_positions()  # nothing was sold, so nothing is booked
    second = trader.step(T0 + timedelta(hours=2), {"BTC/USD": _bars(["100", "111", "111"])})
    assert second.exits == ["BTC/USD"] and not trader.store.open_positions()


def test_closed_trades_store_fees_and_a_cautious_profit(tmp_path: Path) -> None:
    broker = PaperBroker(
        initial_cash=Decimal("1000"), fee_rate=Decimal("0"), slippage_bps=Decimal("0")
    )
    trader = _trader(tmp_path, broker)
    iid = trader.universe["BTC/USD"].instrument.instrument_id
    broker.update_mark(iid, Decimal("100"))
    trader.step(T0, {"BTC/USD": _bars(["100"])})
    broker.update_mark(iid, Decimal("111"))
    trader.step(T0 + timedelta(hours=1), {"BTC/USD": _bars(["100", "111"])})
    row = trader.store.recent("closed_trades")[0]
    gross = Decimal("111") / Decimal("100") - Decimal("1")
    assert Decimal(row["cautious_profit_ratio"]) < Decimal(row["profit_ratio"]) < gross
    assert Decimal(row["fees"]) > 0
    assert (row["planned_entry"], row["planned_exit"], row["confidence"]) == ("100", "110", "0.6")


def test_trade_result_without_costs_is_the_gross_move() -> None:
    result = trade_result(Decimal("100"), Decimal("105"), Decimal("2"), None, maker_entry=True)
    assert result.profit_ratio == result.cautious_profit_ratio == Decimal("0.05")
    assert result.fees == 0


def test_state_store_adds_new_closed_trade_columns_to_an_old_file(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    with db:
        db.execute(
            "CREATE TABLE closed_trades (id INTEGER PRIMARY KEY, symbol TEXT NOT NULL, "
            "exit_time TEXT NOT NULL, profit_ratio TEXT NOT NULL, exit_reason TEXT NOT NULL, "
            "quantity TEXT NOT NULL, entry_price TEXT NOT NULL, exit_price TEXT NOT NULL)"
        )
        db.execute(
            "INSERT INTO closed_trades(symbol, exit_time, profit_ratio, exit_reason, quantity, "
            "entry_price, exit_price) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("X", T0.isoformat(), "0.01", "take_profit", "1", "1", "1"),
        )
    db.close()
    store = StateStore(path)
    row = store.recent("closed_trades")[0]
    assert row["cautious_profit_ratio"] == "" and row["confidence"] == ""
    assert store.closed_trades()[0].profit_ratio == Decimal("0.01")


def test_paper_loop_fails_closed_when_broker_is_down(tmp_path: Path) -> None:
    class DownBroker(PaperBroker):
        def account(self):  # type: ignore[no-untyped-def]
            raise ConnectionError("broker down")

    trader = _trader(tmp_path, DownBroker(initial_cash=Decimal("1000")))
    report = trader.step(T0, {"BTC/USD": _bars(["100"])})
    assert report.unknown_state and not report.entries_submitted


# ---- dashboard ----
def test_dashboard_state_and_kill_switch(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "d.db")
    store.record_equity(T0, Decimal("50"), Decimal("50"))
    store.record_equity(T0 + timedelta(days=1), Decimal("45"), Decimal("45"))
    store.record_decision(T0, "AAPL", False, "edge", Decimal("0"), [])
    snap = snapshot(store)
    assert snap["max_drawdown"] == pytest.approx(-0.1) and snap["blocked_by"] == {"edge": 1}
    token = "d" * 20
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store, token))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/", timeout=5).read().decode()
        assert "Kill switch" in page and "<svg" in page
        req = urllib.request.Request(
            base + "/api/kill",
            data=b'{"on": true}',
            method="POST",
            headers={"Authorization": "Bearer wrong"},
        )
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(req, timeout=5)
        req = urllib.request.Request(
            base + "/api/kill",
            data=b'{"on": true}',
            method="POST",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert json.loads(urllib.request.urlopen(req, timeout=5).read())["kill_switch"] is True
    finally:
        httpd.shutdown()
        httpd.server_close()


# ---- champion / challenger, grading ----
def test_champion_challenger_gate(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "m.db")
    first = run_gate(store, "meta", "v1", None, [0.1] * 5, deflated_sharpe=0.97, pbo=0.3)
    assert first.promote and store.champion("meta")["version"] == "v1"  # type: ignore[index]
    worse = run_gate(store, "meta", "v2", [0.1] * 5, [0.09] * 5, deflated_sharpe=0.97, pbo=0.3)
    assert not worse.promote and store.champion("meta")["version"] == "v1"  # type: ignore[index]
    better = run_gate(
        store,
        "meta",
        "v3",
        [0.1] * 5,
        [0.12, 0.11, 0.13, 0.09, 0.12],
        deflated_sharpe=0.96,
        pbo=0.2,
    )
    assert better.promote and store.champion("meta")["version"] == "v3"  # type: ignore[index]
    overfit = compare([0.1] * 5, [0.2] * 5, deflated_sharpe=0.5, pbo=0.2)
    assert not overfit.promote and "deflated" in overfit.reason
    assert not compare([0.1] * 3, [0.2] * 3, deflated_sharpe=1, pbo=0).promote  # too few folds


def test_analyst_grading_weights_council_seats(tmp_path: Path) -> None:
    board = AgentBoard(tmp_path / "g.db")
    entry = datetime.now(UTC)
    for i in range(10):
        board.submit_report(
            symbol="AAPL",
            role=AnalystRole.TECHNICAL,
            source="gpt",
            stance=Stance.BULLISH,
            conviction=Decimal("0.8"),
            rationale=f"breakout number {i} with rising volume",
        )
    assert board.grade_trade("AAPL", entry + timedelta(seconds=1), Decimal("-0.03")) == 10
    assert board.grade_trade("AAPL", entry + timedelta(seconds=1), Decimal("-0.03")) == 0
    assert board.reliability("gpt", "technical") == 0.25  # always wrong -> cut to the floor
    seat = BoardAnalyst(board, AnalystRole.TECHNICAL)
    assert seat.review(_plan("AAPL")).conviction == Decimal("0.2000")
    assert board.reliability("nobody", "technical") == 0.75


def test_a_good_analyst_earns_full_weight_only_after_30_graded_calls(tmp_path: Path) -> None:
    board = AgentBoard(tmp_path / "g.db")
    entry = datetime.now(UTC)

    def call(count: int, symbol: str) -> None:
        for i in range(count):
            board.submit_report(
                symbol=symbol,
                role=AnalystRole.TECHNICAL,
                source="claude",
                stance=Stance.BULLISH,
                conviction=Decimal("0.8"),
                rationale=f"trend intact, higher lows, call {i}",
            )
        board.grade_trade(symbol, entry + timedelta(seconds=1), Decimal("0.03"))

    call(10, "AAPL")
    assert board.reliability("claude", "technical") == 0.75  # ten wins are not a record yet
    call(20, "MSFT")
    assert board.reliability("claude", "technical") == 1.0


# ---- PSX and the default signal ----
def test_psx_sessions_and_settlement() -> None:
    thursday = datetime(2026, 11, 26, 6, 0, tzinfo=UTC)  # 11:00 Karachi
    close = session_close(AssetClass.EQUITY, thursday, Market.PSX)
    assert close is not None and close.astimezone(UTC) == datetime(2026, 11, 26, 10, 30, tzinfo=UTC)
    friday = thursday + timedelta(days=1)
    fri_close = session_close(AssetClass.EQUITY, friday, Market.PSX)
    assert fri_close is not None and fri_close.hour == 16 and fri_close.minute == 30
    flat = flatten_time(AssetClass.EQUITY, thursday, market=Market.PSX)
    assert flat == close - timedelta(minutes=15)
    settle = settlement_time(AssetClass.EQUITY, friday, market=Market.PSX)
    assert settle.date().isoformat() == "2026-11-30"  # T+1 skips the weekend


def test_donchian_signal_builds_valid_plans() -> None:
    prices = [str(100 + i * 0.2) for i in range(60)] + ["115"]
    plan = DonchianBreakout()("AAPL", _bars(prices))
    assert plan is not None and plan.stop_loss < plan.entry_price < plan.profit_target
    assert DonchianBreakout()("AAPL", _bars([*prices[:-1], "100"])) is None


def test_runner_builds_from_example_config_and_reads_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quant_os_core.ops.run_paper import build_trader, load_csv_bars

    monkeypatch.setenv("APCA_API_KEY_ID", "paper-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "paper-secret")
    example = Path(__file__).resolve().parents[4] / "examples" / "paper.json"
    config = json.loads(example.read_text()) | {
        "state": str(tmp_path / "t.db"),
        "board": str(tmp_path / "b.db"),
        "day_trading": True,
    }
    trader, _ = build_trader(config)
    assert set(trader.universe) == {"AAPL", "BTC/USD"}
    assert trader.pipeline.governor.policy.risk_per_trade == Decimal("0.005")  # half of 1%
    assert trader.exit_policy.flatten_before_close
    csv_file = tmp_path / "MEBL.csv"
    csv_file.write_text("time,high,low,close\n2026-11-20T10:30:00+00:00,301,295,299.5\n")
    assert load_csv_bars(csv_file)[0].close == Decimal("299.5")


def test_watchdogs_pause_entries_for_an_orphan_order_but_not_for_the_bots_own(
    tmp_path: Path,
) -> None:
    broker = _PartialSellBroker(
        initial_cash=Decimal("1000"), fee_rate=Decimal("0"), slippage_bps=Decimal("0")
    )
    trader = _trader(tmp_path, broker)
    trader.watchdogs = default_watchdogs()
    iid = trader.universe["BTC/USD"].instrument.instrument_id
    broker.update_mark(iid, Decimal("100"))
    first = trader.step(T0, {"BTC/USD": _bars(["100"])})
    assert first.entries_submitted == ["BTC/USD"] and not first.issues
    broker.update_mark(iid, Decimal("111"))
    trader.step(T0 + timedelta(hours=1), {"BTC/USD": _bars(["100", "111"])})  # sell working
    own = trader.step(T0 + timedelta(hours=1, minutes=5), {"BTC/USD": _bars(["100", "111"])})
    assert not any("orphan" in i for i in own.issues)  # the working sell is the bot's own

    other = _trader(tmp_path / "b", PaperBroker(initial_cash=Decimal("1000")))
    other.watchdogs = default_watchdogs()
    oid = other.universe["BTC/USD"].instrument.instrument_id
    other.broker.update_mark(oid, Decimal("100"))  # type: ignore[attr-defined]
    other.broker.submit(
        entry_order(_plan(), oid, Decimal("0.1"), Decimal("100"), T0).model_copy(  # type: ignore[union-attr]
            update={"client_order_id": "placed-by-hand", "limit_price": Decimal("1")}
        )
    )
    paused = other.step(T0, {"BTC/USD": _bars(["100"])})
    assert paused.entries_submitted == [] and any("placed-by-hand" in i for i in paused.issues)


def _stop_trader(tmp_path: Path, trail: str | None = None) -> tuple[PaperTrader, PaperBroker]:
    broker = PaperBroker(
        initial_cash=Decimal("1000"), fee_rate=Decimal("0"), slippage_bps=Decimal("0")
    )
    trader = _trader(tmp_path, broker)
    trader.broker_stops = frozenset({AssetClass.CRYPTO})
    trader.watchdogs = default_watchdogs()
    if trail is not None:
        trader.exit_policy = ExitPolicy(trail_fraction=Decimal(trail), max_holding=None)
    return trader, broker


def _stops(broker: PaperBroker) -> list[BrokerOrderState]:
    return [o for o in broker.open_orders() if "-stop-" in o.client_order_id]


def test_a_broker_stop_protects_the_position_while_the_loop_is_down(tmp_path: Path) -> None:
    trader, broker = _stop_trader(tmp_path)
    iid = trader.universe["BTC/USD"].instrument.instrument_id
    broker.update_mark(iid, Decimal("100"))
    first = trader.step(T0, {"BTC/USD": _bars(["100"])})
    assert first.fills == ["BTC/USD"] and len(_stops(broker)) == 1
    assert not first.issues  # the bot's own stop is not an orphan
    broker.update_mark(iid, Decimal("95"))  # the loop is down; the broker stop fires at 95
    back = trader.step(T0 + timedelta(hours=2), {"BTC/USD": _bars(["100", "95", "95"])})
    assert back.exits == ["BTC/USD"] and not back.unknown_state
    assert not trader.store.open_positions() and not broker.account().positions
    trade = trader.store.closed_trades()[-1]
    assert trade.exit_reason is ExitReason.STOP_LOSS
    assert trader.store.recent("closed_trades")[0]["exit_price"] == "95"


def test_a_market_exit_cancels_the_broker_stop_first(tmp_path: Path) -> None:
    trader, broker = _stop_trader(tmp_path)
    iid = trader.universe["BTC/USD"].instrument.instrument_id
    broker.update_mark(iid, Decimal("100"))
    trader.step(T0, {"BTC/USD": _bars(["100"])})
    broker.update_mark(iid, Decimal("111"))
    report = trader.step(T0 + timedelta(hours=1), {"BTC/USD": _bars(["100", "111"])})
    assert report.exits == ["BTC/USD"] and not _stops(broker)
    assert not broker.account().positions  # exactly one sell: nothing short
    broker.update_mark(iid, Decimal("90"))  # a stale stop would have fired here
    assert not broker.account().positions


def test_a_trailed_stop_replaces_the_broker_order(tmp_path: Path) -> None:
    trader, broker = _stop_trader(tmp_path, trail="0.05")
    iid = trader.universe["BTC/USD"].instrument.instrument_id
    broker.update_mark(iid, Decimal("100"))
    trader.step(T0, {"BTC/USD": _bars(["100"])})
    assert broker.order(_stops(broker)[0].client_order_id) is not None
    broker.update_mark(iid, Decimal("105"))
    trader.step(T0 + timedelta(hours=1), {"BTC/USD": _bars(["100", "105"])})  # high 106
    resting = _stops(broker)
    assert len(resting) == 1
    stored = json.loads(trader.store.get_value("stop_order:BTC/USD"))
    assert Decimal(stored["stop"]) == Decimal("100.70")  # 106 x 0.95
    assert stored["cid"] == resting[0].client_order_id


def test_no_broker_stop_before_settlement_on_the_strict_profile(tmp_path: Path) -> None:
    trader, _ = _stop_trader(tmp_path)
    position = OpenPosition(_plan(), Decimal("1"), T0, earliest_exit=T0 + timedelta(days=1))
    assert not trader._wants_broker_stop(position, AssetClass.CRYPTO, T0)
    assert trader._wants_broker_stop(position, AssetClass.CRYPTO, T0 + timedelta(days=1))
    assert not trader._wants_broker_stop(position, AssetClass.EQUITY, T0 + timedelta(days=1))


def test_strategy_agent_plans_go_through_the_entry_pipeline(tmp_path: Path) -> None:
    broker = PaperBroker(initial_cash=Decimal("1000"))
    trader = _trader(tmp_path, broker)
    trader.signal = AgentCrew((("grid", GridAgent()),))
    swing = ["95", "100", "105", "100"] * 15
    bars = _bars([*swing, "100", "97"], T0 - timedelta(hours=61))
    broker.update_mark(trader.universe["BTC/USD"].instrument.instrument_id, Decimal("97"))
    report = trader.step(T0, {"BTC/USD": bars})
    decision = trader.store.recent("decisions")[0]
    assert decision["symbol"] == "BTC/USD"  # the grid plan was judged by every pipeline stage
    stages = [s["stage"] for s in json.loads(decision["stages"])]
    assert stages[0] == "plan" and json.loads(decision["stages"])[0]["passed"]  # 2:1 or better
    assert len(stages) > 1  # judged by the later stages too
    assert report.entries_submitted == ["BTC/USD"] or "BTC/USD" in report.blocked


def test_a_position_sold_in_parts_counts_as_one_position(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "s.db")
    for qty, profit, reason in (
        ("1", "0.10", ExitReason.STOP_LOSS),
        ("3", "-0.02", ExitReason.SIGNAL),
    ):
        store.record_close(
            ClosedTrade("BTC/USD", T0, Decimal(profit), reason),
            Decimal(qty),
            Decimal("100"),
            Decimal("100"),
            position_id="BTC/USD@2026-11-23T15:00:00+00:00",
        )
    store.record_close(
        ClosedTrade("ETH/USD", T0 + timedelta(hours=1), Decimal("0.05"), ExitReason.SIGNAL),
        Decimal("1"),
        Decimal("1"),
        Decimal("1"),
    )
    positions = store.closed_positions()
    assert [t.symbol for t in positions] == ["BTC/USD", "ETH/USD"]
    assert positions[0].profit_ratio == (Decimal("0.10") + Decimal("-0.06")) / 4
    assert positions[0].exit_reason is ExitReason.STOP_LOSS  # the worst part's reason wins
    assert len(store.closed_trades()) == 3  # protections still count every part


def test_paper_loop_end_to_end_on_a_broker_that_fills_in_halves(tmp_path: Path) -> None:
    broker = PaperBroker(
        initial_cash=Decimal("1000"),
        fee_rate=Decimal("0"),
        slippage_bps=Decimal("0"),
        fill_fraction=Decimal("0.5"),
    )
    trader = _trader(tmp_path, broker)
    trader.watchdogs = default_watchdogs()
    iid = trader.universe["BTC/USD"].instrument.instrument_id
    broker.update_mark(iid, Decimal("100"))
    first = trader.step(T0, {"BTC/USD": _bars(["100"])})
    assert first.entries_submitted == ["BTC/USD"] and not first.unknown_state  # half bought
    broker.update_mark(iid, Decimal("100"))  # the rest of the buy fills
    second = trader.step(T0 + timedelta(minutes=5), {"BTC/USD": _bars(["100", "100"])})
    assert second.fills == ["BTC/USD"] and not second.unknown_state
    bought = trader.store.open_positions()[0].position.quantity
    broker.update_mark(iid, Decimal("111"))
    selling = trader.step(T0 + timedelta(hours=1), {"BTC/USD": _bars(["100", "111"])})
    assert selling.exits == [] and not selling.unknown_state  # half sold, half working
    broker.update_mark(iid, Decimal("111"))
    done = trader.step(T0 + timedelta(hours=1, minutes=5), {"BTC/USD": _bars(["100", "111"])})
    assert done.exits == ["BTC/USD"] and not done.unknown_state and not done.issues
    assert not trader.store.open_positions() and not broker.account().positions
    assert Decimal(trader.store.recent("closed_trades")[0]["quantity"]) == bought


def test_no_broker_stop_for_a_quantity_in_dispute(tmp_path: Path) -> None:
    trader, broker = _stop_trader(tmp_path, trail="0.05")
    iid = trader.universe["BTC/USD"].instrument.instrument_id
    broker.update_mark(iid, Decimal("100"))
    trader.step(T0, {"BTC/USD": _bars(["100"])})
    old = _stops(broker)[0]
    stored = trader.store.open_positions()[0].position
    stored.quantity = stored.quantity * 2  # the bot now claims more than the broker holds
    trader.store.save_position(stored, "crypto")
    broker.update_mark(iid, Decimal("105"))
    report = trader.step(T0 + timedelta(hours=1), {"BTC/USD": _bars(["100", "105"])})
    assert report.unknown_state
    assert [o.client_order_id for o in _stops(broker)] == [old.client_order_id]  # untouched
    assert _stops(broker)[0].submitted_quantity <= broker.account().positions[0].quantity


def test_a_broker_stop_out_starts_the_cooldown_in_the_same_step(tmp_path: Path) -> None:
    trader, broker = _stop_trader(tmp_path)
    trader.pipeline.protections = ProtectionManager([CooldownPeriod(timedelta(hours=1))])
    iid = trader.universe["BTC/USD"].instrument.instrument_id
    broker.update_mark(iid, Decimal("100"))
    trader.step(T0, {"BTC/USD": _bars(["100"])})
    broker.update_mark(iid, Decimal("95"))
    now = T0 + timedelta(hours=2)
    report = trader.step(now, {"BTC/USD": _bars(["100", "95", "95"])})
    assert report.exits == ["BTC/USD"]
    assert trader.store.closed_trades()[-1].exit_time == now  # not the later lookup time
