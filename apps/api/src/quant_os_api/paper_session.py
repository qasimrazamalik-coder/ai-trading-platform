"""Thread-safe in-memory paper execution session for the local API."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from threading import RLock

from quant_os_core.backtesting.models import OrderSide
from quant_os_core.execution import BrokerOrderRequest, PaperBroker
from quant_os_core.execution.models import AccountSnapshot, BrokerOrderState, ExecutionFill
from quant_os_core.instruments import InstrumentId


class PaperTradingSession:
    """Own a deterministic paper broker behind a process-local lock.

    The session is deliberately in-memory. It is suitable for tutorials, UI verification,
    and paper execution on a single API process. Durable multi-process paper trading belongs
    behind the persistent OMS/event-store layer rather than this convenience surface.
    """

    def __init__(
        self,
        *,
        initial_cash: Decimal = Decimal("100000"),
        fee_rate: Decimal = Decimal("0.0005"),
        slippage_bps: Decimal = Decimal("1"),
    ) -> None:
        self._initial_cash = initial_cash
        self._fee_rate = fee_rate
        self._slippage_bps = slippage_bps
        self._lock = RLock()
        self._broker = self._new_broker()
        self._sell_ids: set[str] = set()

    def _new_broker(self) -> PaperBroker:
        return PaperBroker(
            initial_cash=self._initial_cash,
            fee_rate=self._fee_rate,
            slippage_bps=self._slippage_bps,
        )

    def reset(self) -> None:
        with self._lock:
            self._broker = self._new_broker()
            self._sell_ids.clear()

    def update_mark(
        self,
        instrument_id: InstrumentId,
        price: Decimal,
        *,
        timestamp: datetime | None = None,
    ) -> tuple[ExecutionFill, ...]:
        with self._lock:
            return self._broker.update_mark(instrument_id, price, timestamp=timestamp)

    def submit(self, request: BrokerOrderRequest) -> BrokerOrderState:
        with self._lock:
            return self._broker.submit(request)

    def submit_spot(self, request: BrokerOrderRequest) -> BrokerOrderState:
        """Submit like ``submit`` but refuse a short sale.

        A sell may not exceed the quantity held minus sells still open for the same
        instrument. A repeated ``client_order_id`` goes straight to the broker, which returns
        the stored order (idempotency) or rejects a changed request.
        """

        with self._lock:
            known = self._broker.order(request.client_order_id) is not None
            if request.side is OrderSide.SELL and not known:
                held = sum(
                    (
                        p.quantity
                        for p in self._broker.account().positions
                        if p.instrument_id == request.instrument_id
                    ),
                    Decimal("0"),
                )
                open_sells = sum(
                    (
                        o.remaining_quantity
                        for o in self._broker.open_orders()
                        if o.client_order_id in self._sell_ids
                        and o.instrument_id == request.instrument_id
                    ),
                    Decimal("0"),
                )
                if request.quantity > held - open_sells:
                    raise ValueError(
                        "short selling is blocked: sell at most the quantity you hold "
                        f"({max(held - open_sells, Decimal('0'))})"
                    )
            state = self._broker.submit(request)
            if request.side is OrderSide.SELL:
                self._sell_ids.add(request.client_order_id)
            return state

    def cancel(self, client_order_id: str) -> BrokerOrderState:
        with self._lock:
            return self._broker.cancel(client_order_id)

    def order(self, client_order_id: str) -> BrokerOrderState | None:
        with self._lock:
            return self._broker.order(client_order_id)

    def orders(self) -> tuple[BrokerOrderState, ...]:
        with self._lock:
            return self._broker.orders()

    def account(self) -> AccountSnapshot:
        with self._lock:
            return self._broker.account()
