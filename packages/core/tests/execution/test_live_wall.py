"""The live wall refuses non-spot, short and margin orders, whatever the settings say."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from quant_os_core.backtesting.models import OrderSide, OrderStatus
from quant_os_core.execution import live_wall
from quant_os_core.execution.live_wall import (
    LiveAdapterBase,
    LiveOrderRefused,
    assert_live_order_permitted,
)
from quant_os_core.execution.models import BrokerOrderRequest, BrokerOrderState
from quant_os_core.instruments import AssetClass, Instrument, InstrumentId, InstrumentType

ONE = Decimal("1")
ZERO = Decimal("0")


def _instrument(asset_class: AssetClass, instrument_type: InstrumentType) -> Instrument:
    return Instrument(
        instrument_id=InstrumentId(venue="LIVE", symbol="XYZ"),
        asset_class=asset_class,
        instrument_type=instrument_type,
        base_currency="USD",
        quote_currency="USD",
        price_precision=2,
        quantity_precision=0,
    )


def _spot_equity() -> Instrument:
    return _instrument(AssetClass.EQUITY, InstrumentType.SPOT)


def _buy(instrument: Instrument | None = None, **overrides: object) -> None:
    kwargs: dict[str, object] = {
        "is_sell": False,
        "quantity": ONE,
        "owned_quantity": ZERO,
        "margin": False,
    }
    kwargs.update(overrides)
    assert_live_order_permitted(instrument or _spot_equity(), **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("asset_class", "instrument_type"),
    [
        (AssetClass.FUTURE, InstrumentType.FUTURE),
        (AssetClass.CRYPTO, InstrumentType.PERPETUAL),
        (AssetClass.OPTION, InstrumentType.OPTION),
        (AssetClass.CFD, InstrumentType.CFD),
        (AssetClass.BINARY, InstrumentType.BINARY),
        (AssetClass.PREDICTION, InstrumentType.BINARY),
        (AssetClass.INDEX, InstrumentType.CASH),
        # Asset class alone refuses even when the type claims spot.
        (AssetClass.FUTURE, InstrumentType.SPOT),
        (AssetClass.OPTION, InstrumentType.SPOT),
        (AssetClass.CFD, InstrumentType.SPOT),
        (AssetClass.BINARY, InstrumentType.SPOT),
        (AssetClass.PREDICTION, InstrumentType.SPOT),
        (AssetClass.INDEX, InstrumentType.SPOT),
    ],
)
def test_wall_refuses_each_non_spot_type(
    asset_class: AssetClass, instrument_type: InstrumentType
) -> None:
    with pytest.raises(LiveOrderRefused):
        _buy(_instrument(asset_class, instrument_type))


def test_wall_refuses_forex_spot() -> None:
    with pytest.raises(LiveOrderRefused):
        _buy(_instrument(AssetClass.FOREX, InstrumentType.SPOT))


def test_wall_refuses_short() -> None:
    with pytest.raises(LiveOrderRefused):
        _buy(is_sell=True, quantity=Decimal("5"), owned_quantity=Decimal("2"))
    with pytest.raises(LiveOrderRefused):
        _buy(is_sell=True, quantity=ONE, owned_quantity=ZERO)


def test_wall_refuses_margin() -> None:
    with pytest.raises(LiveOrderRefused):
        _buy(margin=True)


def test_wall_allows_spot_equity_buy_and_owned_sell() -> None:
    _buy()
    _buy(is_sell=True, quantity=Decimal("3"), owned_quantity=Decimal("3"))
    _buy(_instrument(AssetClass.CRYPTO, InstrumentType.SPOT))
    _buy(_instrument(AssetClass.ETF, InstrumentType.SPOT))


class _RecordingLiveAdapter(LiveAdapterBase):
    def __init__(self) -> None:
        self.sent: list[BrokerOrderRequest] = []

    def _send(self, request: BrokerOrderRequest) -> BrokerOrderState:
        self.sent.append(request)
        return BrokerOrderState(
            client_order_id=request.client_order_id,
            venue_order_id="v-1",
            instrument_id=request.instrument_id,
            status=OrderStatus.PENDING,
            submitted_quantity=request.quantity,
            updated_at=datetime.now(UTC),
        )


def _request(side: OrderSide = OrderSide.BUY, quantity: str = "1") -> BrokerOrderRequest:
    return BrokerOrderRequest(
        client_order_id="c-1",
        instrument_id=InstrumentId(venue="LIVE", symbol="XYZ"),
        side=side,
        quantity=Decimal(quantity),
    )


def test_fake_live_adapter_never_sends_refused_order() -> None:
    adapter = _RecordingLiveAdapter()
    spot = _spot_equity()
    refused: list[tuple[OrderSide, Instrument, Decimal, bool]] = [
        (OrderSide.BUY, _instrument(AssetClass.FUTURE, InstrumentType.FUTURE), ZERO, False),
        (OrderSide.BUY, _instrument(AssetClass.OPTION, InstrumentType.OPTION), ZERO, False),
        (OrderSide.BUY, _instrument(AssetClass.FOREX, InstrumentType.SPOT), ZERO, False),
        (OrderSide.BUY, spot, ZERO, True),
        (OrderSide.SELL, spot, ZERO, False),
    ]
    for side, instrument, owned, margin in refused:
        with pytest.raises(LiveOrderRefused):
            adapter.submit(
                _request(side), instrument=instrument, owned_quantity=owned, margin=margin
            )
    assert adapter.sent == []

    state = adapter.submit(_request(), instrument=_spot_equity(), owned_quantity=ZERO, margin=False)
    assert len(adapter.sent) == 1
    assert state.venue_order_id == "v-1"


def test_wall_module_reads_no_settings() -> None:
    source = Path(live_wall.__file__).read_text(encoding="utf-8")
    pattern = re.compile(
        r"^\s*(?:from|import)\s+quant_os_core\.(?:settings|ops|shariah)\b", re.MULTILINE
    )
    assert pattern.search(source) is None
    assert "os.environ" not in source


def test_subclass_cannot_override_submit() -> None:
    with pytest.raises(TypeError):

        class _Bypass(LiveAdapterBase):
            def submit(self, *args: object, **kwargs: object) -> BrokerOrderState:  # type: ignore[override]
                raise AssertionError("unreachable")

            def _send(self, request: BrokerOrderRequest) -> BrokerOrderState:
                raise AssertionError("unreachable")


def test_submit_refuses_instrument_not_matching_request() -> None:
    adapter = _RecordingLiveAdapter()
    future_request = BrokerOrderRequest(
        client_order_id="c-2",
        instrument_id=InstrumentId(venue="LIVE", symbol="ESZ6"),
        side=OrderSide.BUY,
        quantity=ONE,
    )
    with pytest.raises(LiveOrderRefused):
        adapter.submit(future_request, instrument=_spot_equity(), owned_quantity=ZERO, margin=False)
    assert adapter.sent == []


def test_mixin_cannot_override_submit() -> None:
    class _Mixin:
        def submit(self, *args: object, **kwargs: object) -> BrokerOrderState:
            raise AssertionError("unreachable")

    with pytest.raises(TypeError):

        class _Bypass(_Mixin, LiveAdapterBase):
            def _send(self, request: BrokerOrderRequest) -> BrokerOrderState:
                raise AssertionError("unreachable")
