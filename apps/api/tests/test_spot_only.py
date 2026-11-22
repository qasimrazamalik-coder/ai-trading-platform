"""The web terminal's paper API must refuse short sales (IIFA Resolution 63, AAOIFI 21)."""

from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from quant_os_api.main import app
from quant_os_api.paper_session import PaperTradingSession
from quant_os_core.backtesting.models import OrderSide, OrderType
from quant_os_core.execution import BrokerOrderRequest
from quant_os_core.instruments import InstrumentId

BTC = InstrumentId(venue="PAPER", symbol="BTCUSDT")


def _order(cid: str, side: OrderSide, qty: str, **extra: object) -> BrokerOrderRequest:
    return BrokerOrderRequest(
        client_order_id=cid, instrument_id=BTC, side=side, quantity=Decimal(qty), **extra
    )


def test_sell_without_holding_is_refused() -> None:
    session = PaperTradingSession(fee_rate=Decimal("0"), slippage_bps=Decimal("0"))
    session.update_mark(BTC, Decimal("100"))
    with pytest.raises(ValueError, match="short selling is blocked"):
        session.submit_spot(_order("s1", OrderSide.SELL, "1"))
    assert session.orders() == ()


def test_sell_up_to_holding_counts_open_sells() -> None:
    session = PaperTradingSession(fee_rate=Decimal("0"), slippage_bps=Decimal("0"))
    session.update_mark(BTC, Decimal("100"))
    session.submit_spot(_order("b1", OrderSide.BUY, "2"))
    resting = _order(
        "s1", OrderSide.SELL, "1.5", order_type=OrderType.LIMIT, limit_price=Decimal("500")
    )
    session.submit_spot(resting)
    with pytest.raises(ValueError):
        session.submit_spot(_order("s2", OrderSide.SELL, "1"))  # 1.5 already promised
    assert session.submit_spot(_order("s3", OrderSide.SELL, "0.5")).status.value == "filled"
    assert session.submit_spot(resting).client_order_id == "s1"  # idempotent repeat still works


def test_api_rejects_short_sale_with_400() -> None:
    client = TestClient(app)
    assert client.get("/terminal/demo-state").status_code == 200
    payload = {
        "client_order_id": "api-short-attempt",
        "symbol": "SHORTTEST",
        "side": "sell",
        "quantity": "1",
        "order_type": "limit",
        "limit_price": "10",
    }
    response = client.post("/paper/orders", json=payload)
    assert response.status_code == 400
    assert "short selling is blocked" in response.json()["detail"]


def test_buys_go_through_the_shariah_gate_and_need_screening_data() -> None:
    session = PaperTradingSession(fee_rate=Decimal("0"), slippage_bps=Decimal("0"))
    other = InstrumentId(venue="PAPER", symbol="BANKCO")
    session.update_mark(other, Decimal("10"))
    request = BrokerOrderRequest(
        client_order_id="u1", instrument_id=other, side=OrderSide.BUY, quantity=Decimal("1")
    )
    with pytest.raises(ValueError, match="no screening data"):
        session.submit_spot(request)


def test_buys_cannot_spend_more_than_free_cash() -> None:
    session = PaperTradingSession(
        initial_cash=Decimal("1000"), fee_rate=Decimal("0"), slippage_bps=Decimal("0")
    )
    session.update_mark(BTC, Decimal("100"))
    resting = _order(
        "r1", OrderSide.BUY, "1.5", order_type=OrderType.LIMIT, limit_price=Decimal("90")
    )
    session.submit_spot(resting)  # 135 of cash promised to a resting buy
    with pytest.raises(ValueError, match="R3"):  # 9 x 100 = 900 > 1000 - 135
        session.submit_spot(_order("b1", OrderSide.BUY, "9"))


def test_buys_respect_the_position_cap() -> None:
    session = PaperTradingSession(
        initial_cash=Decimal("1000"), fee_rate=Decimal("0"), slippage_bps=Decimal("0")
    )
    session.update_mark(BTC, Decimal("100"))
    with pytest.raises(ValueError, match="20% of equity"):
        session.submit_spot(_order("b1", OrderSide.BUY, "3"))  # 300 > 20% of 1000
    assert session.submit_spot(_order("b2", OrderSide.BUY, "2")).status.value == "filled"


def test_the_position_cap_counts_open_buys() -> None:
    session = PaperTradingSession(
        initial_cash=Decimal("1000"), fee_rate=Decimal("0"), slippage_bps=Decimal("0")
    )
    session.update_mark(BTC, Decimal("100"))
    first = _order(
        "r1", OrderSide.BUY, "1.5", order_type=OrderType.LIMIT, limit_price=Decimal("99")
    )
    session.submit_spot(first)  # resting: 1.5 of the 2-unit cap already promised
    second = _order("r2", OrderSide.BUY, "1", order_type=OrderType.LIMIT, limit_price=Decimal("99"))
    with pytest.raises(ValueError, match="20% of equity"):
        session.submit_spot(second)


def test_a_stop_buy_is_priced_at_the_higher_of_stop_and_mark() -> None:
    session = PaperTradingSession(
        initial_cash=Decimal("1000"), fee_rate=Decimal("0"), slippage_bps=Decimal("0")
    )
    session.update_mark(BTC, Decimal("150"))  # above the stop: it would fill near 150
    stop = _order("s1", OrderSide.BUY, "1.4", order_type=OrderType.STOP, stop_price=Decimal("120"))
    with pytest.raises(ValueError, match="20% of equity"):  # 1.4 x 150 = 210 > 200
        session.submit_spot(stop)
