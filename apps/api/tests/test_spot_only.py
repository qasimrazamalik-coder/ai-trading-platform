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
