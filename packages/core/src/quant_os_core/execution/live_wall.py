"""Settings-free wall in front of every live order.

Derivatives, shorts and margin may run in backtest and paper modes, never live. This module
is the second, independent barrier: it reads no settings, profile, ops or shariah code, so no
configuration, environment variable or agent can switch it off. Every live adapter must
subclass ``LiveAdapterBase`` so its orders pass through the wall before leaving the process.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from decimal import Decimal

from quant_os_core.backtesting.models import OrderSide
from quant_os_core.execution.models import BrokerOrderRequest, BrokerOrderState
from quant_os_core.instruments import AssetClass, Instrument, InstrumentType

_REFUSED_ASSET_CLASSES = frozenset(
    {
        AssetClass.FUTURE,
        AssetClass.OPTION,
        AssetClass.CFD,
        AssetClass.BINARY,
        AssetClass.PREDICTION,
        AssetClass.INDEX,
        AssetClass.FOREX,
    }
)


class LiveOrderRefused(Exception):
    """A live order was refused because it is non-spot, short or on margin."""


def assert_live_order_permitted(
    instrument: Instrument,
    *,
    is_sell: bool,
    quantity: Decimal,
    owned_quantity: Decimal,
    margin: bool,
) -> None:
    if instrument.instrument_type is not InstrumentType.SPOT:
        raise LiveOrderRefused(
            f"live trading refuses {instrument.instrument_type.value} instruments"
        )
    if instrument.asset_class in _REFUSED_ASSET_CLASSES:
        raise LiveOrderRefused(f"live trading refuses {instrument.asset_class.value} instruments")
    if is_sell and quantity > owned_quantity:
        raise LiveOrderRefused("live trading refuses short selling")
    if margin:
        raise LiveOrderRefused("live trading refuses margin")


class LiveAdapterBase(ABC):
    """Base for every live adapter: ``submit`` calls the wall, then ``_send``."""

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if cls.submit is not LiveAdapterBase.submit:
            raise TypeError(f"{cls.__name__} must not override submit: it enforces the live wall")

    @abstractmethod
    def _send(self, request: BrokerOrderRequest) -> BrokerOrderState:
        """Transmit an already-permitted order to the venue."""

    def submit(
        self,
        request: BrokerOrderRequest,
        *,
        instrument: Instrument,
        owned_quantity: Decimal,
        margin: bool,
    ) -> BrokerOrderState:
        """Run the wall, then send.

        ``owned_quantity`` and ``margin`` must come from broker-side state, never agent input.
        """
        if instrument.instrument_id != request.instrument_id:
            raise LiveOrderRefused("instrument does not match the order's instrument_id")
        assert_live_order_permitted(
            instrument,
            is_sell=request.side is OrderSide.SELL,
            quantity=request.quantity,
            owned_quantity=owned_quantity,
            margin=margin,
        )
        return self._send(request)
