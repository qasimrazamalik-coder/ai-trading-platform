"""Simulated derivatives broker: fills, signed positions, margin and buying power."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from quant_os_core.backtesting.models import OrderSide, OrderStatus, OrderType
from quant_os_core.execution.broker import ExecutionBroker
from quant_os_core.execution.contracts import ContractSpec, load_contracts
from quant_os_core.execution.models import BrokerOrderRequest
from quant_os_core.execution.sim_derivatives import SimDerivativesBroker, stored_book
from quant_os_core.instruments import InstrumentId
from quant_os_core.ops.state import StateStore

SEED = Path(__file__).resolve().parents[4] / "config" / "contracts.json"
T0 = datetime(2026, 11, 24, 15, tzinfo=UTC)
CONTRACTS = load_contracts(SEED)


def _iid(symbol: str) -> InstrumentId:
    return InstrumentId(venue="SIM", symbol=symbol)


def _es() -> ContractSpec:
    # The seed ES row has no futures series (data_available=false); this test copy has one.
    return replace(CONTRACTS["ES"], data_available=True, price_scale=Decimal("1"))


def _broker(
    contracts: dict[str, ContractSpec] | None = None,
    *,
    cash: str = "100000",
    fee: str = "0",
    slippage: str = "0",
    leverage: str = "2",
    store: StateStore | None = None,
) -> SimDerivativesBroker:
    return SimDerivativesBroker(
        contracts if contracts is not None else CONTRACTS,
        Decimal(cash),
        Decimal(fee),
        Decimal(slippage),
        Decimal(leverage),
        store=store,
    )


def _order(
    cid: str, symbol: str, side: OrderSide, quantity: str, **extra: object
) -> BrokerOrderRequest:
    return BrokerOrderRequest(
        client_order_id=cid,
        instrument_id=_iid(symbol),
        side=side,
        quantity=Decimal(quantity),
        **extra,  # type: ignore[arg-type]
    )


def test_implements_execution_broker_protocol() -> None:
    broker: ExecutionBroker = _broker()
    assert broker.open_orders() == ()


def test_short_open_and_cover_pnl() -> None:
    broker = _broker()
    broker.update_mark(_iid("SPY"), Decimal("500"), T0)
    opened = broker.submit(_order("s1", "SPY", OrderSide.SELL, "10"))
    assert opened.status is OrderStatus.FILLED
    (position,) = broker.positions()
    assert position.quantity == Decimal("-10")  # signed: negative is short
    assert position.average_price == Decimal("500")
    broker.update_mark(_iid("SPY"), Decimal("480"), T0)
    assert broker.unrealized_pnl() == Decimal("200")
    covered = broker.submit(_order("s2", "SPY", OrderSide.BUY, "10"))
    assert covered.status is OrderStatus.FILLED
    assert broker.positions() == ()
    assert broker.realized_pnl() == Decimal("200")
    assert broker.account().cash == Decimal("100200")


def test_future_multiplier_pnl() -> None:
    broker = _broker({"ES": _es()}, leverage="4")
    broker.update_mark(_iid("ES"), Decimal("5000"), T0)
    assert broker.submit(_order("f1", "ES", OrderSide.BUY, "1")).status is OrderStatus.FILLED
    broker.update_mark(_iid("ES"), Decimal("5010"), T0)
    assert broker.unrealized_pnl() == Decimal("500")
    account = broker.account()
    assert account.equity == Decimal("100500")
    assert account.cash == Decimal("100000")  # a future exchanges no notional, only P&L
    # margin: 1 x 5010 x 50 x 6% initial
    assert broker.margin_used() == Decimal("15030")


def test_order_over_buying_power_rejected() -> None:
    perp = replace(CONTRACTS["BTC-PERP"], initial_margin=Decimal("0.10"))
    broker = _broker({"BTC-PERP": perp}, cash="10000", leverage="2")
    broker.update_mark(_iid("BTC-PERP"), Decimal("50000"), T0)
    assert broker.account().buying_power == Decimal("20000")  # 10000 x 2 - 0 gross
    state = broker.submit(_order("b1", "BTC-PERP", OrderSide.BUY, "0.5"))  # notional 25000
    assert state.status is OrderStatus.REJECTED
    assert state.reason is not None and "buying power" in state.reason
    assert broker.positions() == ()
    ok = broker.submit(_order("b2", "BTC-PERP", OrderSide.BUY, "0.3"))  # notional 15000
    assert ok.status is OrderStatus.FILLED
    assert broker.account().buying_power == Decimal("5000")  # 10000 x 2 - 15000


def test_reducing_order_allowed_when_over_buying_power() -> None:
    perp = replace(CONTRACTS["BTC-PERP"], initial_margin=Decimal("0.10"))
    broker = _broker({"BTC-PERP": perp}, cash="10000", leverage="2")
    broker.update_mark(_iid("BTC-PERP"), Decimal("50000"), T0)
    broker.submit(_order("b1", "BTC-PERP", OrderSide.BUY, "0.38"))  # notional 19000
    broker.update_mark(_iid("BTC-PERP"), Decimal("45000"), T0)  # loss shrinks buying power
    assert broker.account().buying_power < 0
    closing = broker.submit(_order("b2", "BTC-PERP", OrderSide.SELL, "0.38"))
    assert closing.status is OrderStatus.FILLED  # cutting risk is never blocked


def test_order_over_initial_margin_rejected() -> None:
    # SPY needs 50% initial margin: with leverage 4 the margin, not buying power, binds.
    broker = _broker(cash="10000", leverage="4")
    broker.update_mark(_iid("SPY"), Decimal("100"), T0)
    state = broker.submit(_order("m1", "SPY", OrderSide.BUY, "250"))  # 25000 notional
    assert state.status is OrderStatus.REJECTED
    assert state.reason is not None and "margin" in state.reason
    assert broker.submit(_order("m2", "SPY", OrderSide.BUY, "150")).status is OrderStatus.FILLED
    assert broker.margin_used() == Decimal("7500")


def test_unknown_symbol_rejected() -> None:
    broker = _broker()
    state = broker.submit(_order("u1", "NOPE", OrderSide.BUY, "1"))
    assert state.status is OrderStatus.REJECTED
    assert state.reason is not None and "no contract spec" in state.reason
    assert broker.order("u1") == state
    assert broker.fills() == ()


def test_symbol_without_price_data_rejected() -> None:
    broker = _broker()  # seed ES row: data_available=false
    state = broker.submit(_order("d1", "ES", OrderSide.BUY, "1"))
    assert state.status is OrderStatus.REJECTED
    assert state.reason is not None and "no price data" in state.reason
    with pytest.raises(ValueError, match="no price data"):
        broker.update_mark(_iid("ES"), Decimal("500"), T0)


def test_market_order_without_mark_rejected() -> None:
    state = _broker().submit(_order("n1", "SPY", OrderSide.BUY, "1"))
    assert state.status is OrderStatus.REJECTED
    assert state.reason is not None and "no mark" in state.reason


def test_update_mark_applies_price_scale() -> None:
    gold = replace(CONTRACTS["XAUUSD"], data_available=True)  # price_scale 100
    broker = _broker({"XAUUSD": gold}, leverage="4")
    broker.update_mark(_iid("XAUUSD"), Decimal("20"), T0)  # ETF series price
    broker.submit(_order("g1", "XAUUSD", OrderSide.BUY, "1"))
    (position,) = broker.positions()
    assert position.average_price == Decimal("2000")
    assert position.mark_price == Decimal("2000")
    broker.update_mark(_iid("XAUUSD"), Decimal("20.5"), T0)
    assert broker.unrealized_pnl() == Decimal("5000")  # 50 x 100 oz


def test_slippage_applied_against_trader() -> None:
    broker = _broker(slippage="10")  # 10 bps
    broker.update_mark(_iid("SPY"), Decimal("100"), T0)
    buy = broker.submit(_order("p1", "SPY", OrderSide.BUY, "1"))
    assert buy.average_fill_price == Decimal("100.10")
    sell = broker.submit(_order("p2", "SPY", OrderSide.SELL, "1"))
    assert sell.average_fill_price == Decimal("99.90")
    assert broker.realized_pnl() == Decimal("-0.20")


def test_fee_charged_on_multiplied_notional() -> None:
    broker = _broker({"ES": _es()}, cash="150000", fee="0.0001", leverage="4")
    broker.update_mark(_iid("ES"), Decimal("5000"), T0)
    broker.submit(_order("f1", "ES", OrderSide.BUY, "2"))
    (fill,) = broker.fills()
    assert fill.fee == Decimal("50")  # 2 x 5000 x 50 x 0.0001
    assert broker.account().cash == Decimal("149950")


def test_signed_averaging_and_flip() -> None:
    broker = _broker(leverage="4")
    broker.update_mark(_iid("SPY"), Decimal("100"), T0)
    broker.submit(_order("a1", "SPY", OrderSide.BUY, "10"))
    broker.update_mark(_iid("SPY"), Decimal("110"), T0)
    broker.submit(_order("a2", "SPY", OrderSide.BUY, "10"))
    (position,) = broker.positions()
    assert position.average_price == Decimal("105")
    broker.update_mark(_iid("SPY"), Decimal("120"), T0)
    broker.submit(_order("a3", "SPY", OrderSide.SELL, "30"))  # close 20, open 10 short
    (position,) = broker.positions()
    assert position.quantity == Decimal("-10")
    assert position.average_price == Decimal("120")
    assert broker.realized_pnl() == Decimal("300")  # 20 x (120 - 105)


def test_stop_order_rests_until_mark_triggers_it() -> None:
    broker = _broker()
    broker.update_mark(_iid("SPY"), Decimal("100"), T0)
    broker.submit(_order("o1", "SPY", OrderSide.BUY, "5"))
    stop = broker.submit(
        _order("o2", "SPY", OrderSide.SELL, "5", order_type=OrderType.STOP, stop_price="95")
    )
    assert stop.status is OrderStatus.PENDING
    assert broker.open_orders() == (stop,)
    broker.update_mark(_iid("SPY"), Decimal("96"), T0)
    assert broker.order("o2").status is OrderStatus.PENDING  # type: ignore[union-attr]
    broker.update_mark(_iid("SPY"), Decimal("94"), T0)
    filled = broker.order("o2")
    assert filled is not None and filled.status is OrderStatus.FILLED
    assert broker.positions() == ()
    assert broker.realized_pnl() == Decimal("-30")


def test_cancel_resting_order() -> None:
    broker = _broker()
    broker.update_mark(_iid("SPY"), Decimal("100"), T0)
    broker.submit(
        _order("c1", "SPY", OrderSide.BUY, "1", order_type=OrderType.LIMIT, limit_price="90")
    )
    assert broker.cancel("c1").status is OrderStatus.CANCELLED
    assert broker.open_orders() == ()


def test_duplicate_client_order_id_is_idempotent() -> None:
    broker = _broker()
    broker.update_mark(_iid("SPY"), Decimal("100"), T0)
    first = broker.submit(_order("i1", "SPY", OrderSide.BUY, "1"))
    assert broker.submit(_order("i1", "SPY", OrderSide.BUY, "1")) == first
    assert len(broker.fills()) == 1
    with pytest.raises(ValueError, match="different request"):
        broker.submit(_order("i1", "SPY", OrderSide.BUY, "2"))


def test_leverage_has_a_hard_ceiling() -> None:
    _broker(leverage="4.0")
    with pytest.raises(ValueError, match="max_leverage"):
        _broker(leverage="4.01")
    with pytest.raises(ValueError, match="max_leverage"):
        _broker(leverage="0")


def test_naive_mark_time_rejected() -> None:
    with pytest.raises(ValueError, match="timezone"):
        _broker().update_mark(_iid("SPY"), Decimal("100"), datetime(2026, 1, 1))


def test_book_persists_and_reloads(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "trading.unrestricted.db")
    broker = _broker(store=store, fee="0.001")
    broker.update_mark(_iid("SPY"), Decimal("500"), T0)
    broker.submit(_order("r1", "SPY", OrderSide.SELL, "10"))
    broker.submit(
        _order("r2", "SPY", OrderSide.BUY, "10", order_type=OrderType.STOP, stop_price="550")
    )
    before = broker.account()

    reloaded = _broker(store=StateStore(store.path), cash="1")  # initial cash ignored on reload
    after = reloaded.account()
    assert after.cash == before.cash
    assert after.equity == before.equity
    assert after.positions == before.positions
    assert reloaded.open_orders() == broker.open_orders()
    assert reloaded.order("r1") == broker.order("r1")
    assert reloaded.fills() == broker.fills()
    assert stored_book(store) == (["SPY"], 1)
    # the reloaded book keeps trading: the resting stop still fires
    reloaded.update_mark(_iid("SPY"), Decimal("551"), T0)
    assert reloaded.positions() == ()
    assert stored_book(StateStore(store.path)) == ([], 0)


def test_stored_book_of_an_unused_store_is_flat(tmp_path: Path) -> None:
    assert stored_book(StateStore(tmp_path / "x.db")) == ([], 0)
