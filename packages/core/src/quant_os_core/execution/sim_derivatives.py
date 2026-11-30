"""Simulated derivatives broker for unrestricted mode (backtest and paper only, never live).

One margin account holds signed positions (negative = short) in any contract from
``config/contracts.json``. Every instrument, spot shares included, is booked the way a margin
account books a future: no notional changes hands, cash moves only by realised P&L and fees,
and equity is cash plus unrealised P&L (multiplier-aware). Market orders fill at the mark
plus adverse slippage; limit and stop orders rest until a later mark makes them executable.

Fail closed: an order for a symbol with no contract spec, or whose spec has no real price
series (``data_available=false``), or a market order with no mark yet, is REJECTED with the
reason in the order state. Nothing is ever priced from a guess. An order that adds exposure
is rejected when it would take gross notional above ``equity x max_leverage`` (the buying
power) or initial margin above equity; orders that reduce exposure are never blocked.

Not modelled yet (Task 6): funding, financing and borrow carry, futures expiry and roll,
maintenance-margin calls and liquidation. They plug in as an ``accrue(at)`` step that moves
``_cash`` and closes positions through ``_book``.

Pass ``store`` (the unrestricted state file's ``StateStore``) in paper mode: the whole book
is saved after every change and reloaded on construction, so a restart resumes it.
Backtests leave it out and run in memory.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Protocol
from uuid import UUID, uuid4

from quant_os_core.backtesting.models import OrderSide, OrderStatus, OrderType
from quant_os_core.execution.contracts import ContractSpec
from quant_os_core.execution.models import (
    AccountSnapshot,
    BrokerOrderRequest,
    BrokerOrderState,
    BrokerPosition,
    ExecutionFill,
)
from quant_os_core.instruments import InstrumentId

MAX_LEVERAGE_CEILING = Decimal("5.0")  # hard ceiling in code; no setting can raise it
BOOK_KEY = "sim_broker:book"
_OPEN = frozenset({OrderStatus.PENDING, OrderStatus.PARTIALLY_FILLED})
_FINAL = frozenset({OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED})
_ZERO = Decimal("0")


class KeyValueStore(Protocol):
    """The slice of ``ops.state.StateStore`` the broker persists through."""

    def get_value(self, key: str, default: str = "") -> str: ...
    def set_value(self, key: str, value: str) -> None: ...


@dataclass(frozen=True, slots=True)
class _Mark:
    instrument_id: InstrumentId
    price: Decimal  # contract price: series price x price_scale
    at: datetime


@dataclass(frozen=True, slots=True)
class _Position:
    instrument_id: InstrumentId
    quantity: Decimal  # signed: negative is short
    average_price: Decimal


class SimDerivativesBroker:
    def __init__(
        self,
        contracts: dict[str, ContractSpec],
        initial_cash: Decimal,
        fee_rate: Decimal,
        slippage_bps: Decimal,
        max_leverage: Decimal,
        *,
        store: KeyValueStore | None = None,
    ) -> None:
        if initial_cash <= 0:
            raise ValueError("initial_cash must be positive")
        if fee_rate < 0 or slippage_bps < 0:
            raise ValueError("fees and slippage cannot be negative")
        if not _ZERO < max_leverage <= MAX_LEVERAGE_CEILING:
            raise ValueError(f"max_leverage must be in (0, {MAX_LEVERAGE_CEILING}]")
        self._contracts = {symbol.upper(): spec for symbol, spec in contracts.items()}
        self._fee_rate = fee_rate
        self._slippage_bps = slippage_bps
        self._max_leverage = max_leverage
        self._store = store
        self._cash = initial_cash
        self._realized = _ZERO
        self._marks: dict[str, _Mark] = {}
        self._positions: dict[str, _Position] = {}
        self._orders: dict[str, BrokerOrderState] = {}
        self._requests: dict[str, BrokerOrderRequest] = {}
        self._fills: list[ExecutionFill] = []
        if store is not None:
            raw = store.get_value(BOOK_KEY)
            if raw:
                self._load(raw)

    # ---- ExecutionBroker ------------------------------------------------------------
    def submit(self, request: BrokerOrderRequest) -> BrokerOrderState:
        existing = self._orders.get(request.client_order_id)
        if existing is not None:
            if self._requests[request.client_order_id] != request:
                raise ValueError("client_order_id already exists with a different request")
            return existing
        now = datetime.now(UTC)
        state = BrokerOrderState(
            client_order_id=request.client_order_id,
            venue_order_id=f"SIM-{uuid4().hex[:16]}",
            instrument_id=request.instrument_id,
            status=OrderStatus.PENDING,
            submitted_quantity=request.quantity,
            updated_at=now,
        )
        self._requests[request.client_order_id] = request
        mark = self._marks.get(request.instrument_id.key)
        reason = self._untradable(request.instrument_id)
        if reason is None and request.order_type is OrderType.MARKET and mark is None:
            reason = f"no mark for {request.instrument_id.symbol}: cannot price a market order"
        if reason is not None:
            state = self._reject(state, reason, now)
        else:
            self._orders[request.client_order_id] = state
            if mark is not None and self._triggered(request, mark.price):
                state = self._fill(request, state, mark.price, now)
        self._save()
        return state

    def cancel(self, client_order_id: str) -> BrokerOrderState:
        state = self._orders.get(client_order_id)
        if state is None:
            raise KeyError(client_order_id)
        if state.status in _FINAL:
            return state
        cancelled = state.model_copy(
            update={"status": OrderStatus.CANCELLED, "updated_at": datetime.now(UTC)}
        )
        self._orders[client_order_id] = cancelled
        self._save()
        return cancelled

    def order(self, client_order_id: str) -> BrokerOrderState | None:
        return self._orders.get(client_order_id)

    def open_orders(self) -> tuple[BrokerOrderState, ...]:
        return tuple(s for s in self._orders.values() if s.status in _OPEN)

    def account(self) -> AccountSnapshot:
        equity = self._equity()
        return AccountSnapshot(
            cash=self._cash,
            equity=equity,
            buying_power=equity * self._max_leverage - self._gross(self._positions),
            positions=self.positions(),
            timestamp=datetime.now(UTC),
        )

    # ---- simulator API --------------------------------------------------------------
    def update_mark(self, instrument_id: InstrumentId, price: Decimal, at: datetime) -> None:
        """Record the latest series price; the contract mark is ``price x price_scale``.

        Resting orders for the instrument fill if the new mark makes them executable.
        """

        reason = self._untradable(instrument_id)
        if reason is not None:
            raise ValueError(reason)
        if price <= 0:
            raise ValueError("mark price must be positive")
        if at.tzinfo is None or at.utcoffset() is None:
            raise ValueError("mark time must be timezone-aware")
        spec = self._contracts[instrument_id.symbol]
        mark = price * spec.price_scale
        self._marks[instrument_id.key] = _Mark(instrument_id, mark, at)
        for client_order_id in tuple(self._orders):
            state = self._orders[client_order_id]
            request = self._requests[client_order_id]
            if state.status not in _OPEN or request.instrument_id != instrument_id:
                continue
            if self._triggered(request, mark):
                self._fill(request, state, mark, at)
        self._save()

    def positions(self) -> tuple[BrokerPosition, ...]:
        return tuple(
            BrokerPosition(p.instrument_id, p.quantity, p.average_price, self._mark_of(key, p))
            for key, p in self._positions.items()
        )

    def data_symbol(self, symbol: str) -> str:
        """The price series a contract is marked from; ``ValueError`` if it has none."""

        reason = self._untradable(InstrumentId(venue="SIM", symbol=symbol))
        if reason is not None:
            raise ValueError(reason)
        return self._contracts[symbol.upper()].data_symbol

    def fills(self) -> tuple[ExecutionFill, ...]:
        return tuple(self._fills)

    def margin_used(self) -> Decimal:
        """Initial margin held against open positions, at the current marks."""

        return self._margin(self._positions)

    def realized_pnl(self) -> Decimal:
        return self._realized

    def unrealized_pnl(self) -> Decimal:
        return sum(
            (
                p.quantity * (self._mark_of(key, p) - p.average_price) * self._multiplier(p)
                for key, p in self._positions.items()
            ),
            _ZERO,
        )

    # ---- internals ------------------------------------------------------------------
    def _untradable(self, instrument_id: InstrumentId) -> str | None:
        spec = self._contracts.get(instrument_id.symbol)
        if spec is None:
            return f"no contract spec for {instrument_id.symbol}"
        if not spec.data_available:
            return f"no price data for {instrument_id.symbol} (data_available=false)"
        return None

    def _reject(self, state: BrokerOrderState, reason: str, at: datetime) -> BrokerOrderState:
        rejected = state.model_copy(
            update={"status": OrderStatus.REJECTED, "reason": reason, "updated_at": at}
        )
        self._orders[state.client_order_id] = rejected
        return rejected

    def _multiplier(self, position: _Position) -> Decimal:
        return self._contracts[position.instrument_id.symbol].multiplier

    def _mark_of(self, key: str, position: _Position) -> Decimal:
        mark = self._marks.get(key)
        return mark.price if mark is not None else position.average_price

    def _equity(self) -> Decimal:
        return self._cash + self.unrealized_pnl()

    def _gross(self, positions: dict[str, _Position]) -> Decimal:
        return sum(
            (
                abs(p.quantity) * self._mark_of(key, p) * self._multiplier(p)
                for key, p in positions.items()
            ),
            _ZERO,
        )

    def _margin(self, positions: dict[str, _Position]) -> Decimal:
        return sum(
            (
                abs(p.quantity)
                * self._mark_of(key, p)
                * self._multiplier(p)
                * self._contracts[p.instrument_id.symbol].initial_margin
                for key, p in positions.items()
            ),
            _ZERO,
        )

    def _risk_rejection(self, instrument_id: InstrumentId, delta: Decimal) -> str | None:
        """Why adding ``delta`` would breach buying power or initial margin, if it would."""

        key = instrument_id.key
        old = self._positions.get(key, _Position(instrument_id, _ZERO, _ZERO))
        after = dict(self._positions)
        after[key] = _Position(instrument_id, old.quantity + delta, old.average_price)
        equity = self._equity()
        gross_before, gross_after = self._gross(self._positions), self._gross(after)
        if gross_after > gross_before and gross_after > equity * self._max_leverage:
            buying_power = equity * self._max_leverage - gross_before
            return (
                f"exceeds buying power: order adds {gross_after - gross_before} notional, "
                f"buying power {buying_power} (equity {equity} x {self._max_leverage})"
            )
        margin_before, margin_after = self._margin(self._positions), self._margin(after)
        if margin_after > margin_before and margin_after > equity:
            return f"insufficient initial margin: needs {margin_after}, equity {equity}"
        return None

    @staticmethod
    def _triggered(request: BrokerOrderRequest, mark: Decimal) -> bool:
        if request.order_type is OrderType.MARKET:
            return True
        if request.order_type is OrderType.LIMIT:
            assert request.limit_price is not None
            if request.side is OrderSide.BUY:
                return mark <= request.limit_price
            return mark >= request.limit_price
        assert request.stop_price is not None
        if request.side is OrderSide.BUY:
            return mark >= request.stop_price
        return mark <= request.stop_price

    def _execution_price(self, request: BrokerOrderRequest, mark: Decimal) -> Decimal:
        slip = self._slippage_bps / Decimal("10000")
        if request.side is OrderSide.BUY:
            price = mark * (Decimal("1") + slip)
            if request.order_type is OrderType.LIMIT and request.limit_price is not None:
                return min(price, request.limit_price)
            return price
        price = mark * (Decimal("1") - slip)
        if request.order_type is OrderType.LIMIT and request.limit_price is not None:
            return max(price, request.limit_price)
        return price

    def _fill(
        self,
        request: BrokerOrderRequest,
        state: BrokerOrderState,
        mark: Decimal,
        at: datetime,
    ) -> BrokerOrderState:
        quantity = state.remaining_quantity
        delta = quantity if request.side is OrderSide.BUY else -quantity
        reason = self._risk_rejection(request.instrument_id, delta)
        if reason is not None:
            return self._reject(state, reason, at)
        price = self._execution_price(request, mark)
        spec = self._contracts[request.instrument_id.symbol]
        fee = quantity * price * spec.multiplier * self._fee_rate
        self._cash -= fee
        self._book(request.instrument_id, delta, price, spec.multiplier)
        total = state.filled_quantity + quantity
        average = (
            price
            if state.average_fill_price is None
            else (state.average_fill_price * state.filled_quantity + price * quantity) / total
        )
        filled = state.model_copy(
            update={
                "status": OrderStatus.FILLED,
                "filled_quantity": total,
                "average_fill_price": average,
                "updated_at": at,
            }
        )
        self._orders[request.client_order_id] = filled
        self._fills.append(
            ExecutionFill(
                fill_id=uuid4(),
                client_order_id=request.client_order_id,
                venue_order_id=filled.venue_order_id,
                instrument_id=request.instrument_id,
                side=request.side,
                quantity=quantity,
                price=price,
                fee=fee,
                timestamp=at,
            )
        )
        return filled

    def _book(
        self, instrument_id: InstrumentId, delta: Decimal, price: Decimal, multiplier: Decimal
    ) -> None:
        """Apply a signed fill to the position; realised P&L goes to cash."""

        key = instrument_id.key
        old = self._positions.get(key, _Position(instrument_id, _ZERO, _ZERO))
        new_quantity = old.quantity + delta
        if old.quantity == 0 or (old.quantity > 0) == (delta > 0):
            gross = abs(old.quantity) + abs(delta)
            average = (abs(old.quantity) * old.average_price + abs(delta) * price) / gross
        else:
            closed = min(abs(old.quantity), abs(delta))
            direction = Decimal("1") if old.quantity > 0 else Decimal("-1")
            realized = closed * (price - old.average_price) * multiplier * direction
            self._realized += realized
            self._cash += realized
            flipped = new_quantity != 0 and (new_quantity > 0) != (old.quantity > 0)
            average = price if flipped else old.average_price
        if new_quantity == 0:
            self._positions.pop(key, None)
        else:
            self._positions[key] = _Position(instrument_id, new_quantity, average)

    # ---- persistence ----------------------------------------------------------------
    def _save(self) -> None:
        if self._store is None:
            return
        book = {
            "version": 1,
            "cash": str(self._cash),
            "realized": str(self._realized),
            "marks": {
                key: {
                    "instrument_id": m.instrument_id.model_dump(),
                    "price": str(m.price),
                    "at": m.at.isoformat(),
                }
                for key, m in self._marks.items()
            },
            "positions": {
                key: {
                    "instrument_id": p.instrument_id.model_dump(),
                    "quantity": str(p.quantity),
                    "average_price": str(p.average_price),
                }
                for key, p in self._positions.items()
            },
            "orders": [
                {
                    "request": self._requests[cid].model_dump(mode="json"),
                    "state": state.model_dump(mode="json"),
                }
                for cid, state in self._orders.items()
            ],
            "fills": [_fill_to_json(fill) for fill in self._fills],
        }
        self._store.set_value(BOOK_KEY, json.dumps(book))

    def _load(self, raw: str) -> None:
        try:
            book = json.loads(raw)
            if book.get("version") != 1:
                raise ValueError(f"unsupported book version {book.get('version')!r}")
            self._cash = Decimal(book["cash"])
            self._realized = Decimal(book["realized"])
            self._marks = {
                key: _Mark(
                    InstrumentId(**m["instrument_id"]),
                    Decimal(m["price"]),
                    datetime.fromisoformat(m["at"]),
                )
                for key, m in book["marks"].items()
            }
            self._positions = {
                key: _Position(
                    InstrumentId(**p["instrument_id"]),
                    Decimal(p["quantity"]),
                    Decimal(p["average_price"]),
                )
                for key, p in book["positions"].items()
            }
            for row in book["orders"]:
                request = BrokerOrderRequest.model_validate(row["request"])
                self._requests[request.client_order_id] = request
                self._orders[request.client_order_id] = BrokerOrderState.model_validate(
                    row["state"]
                )
            self._fills = [_fill_from_json(row) for row in book["fills"]]
        except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
            raise ValueError(f"simulated broker book is unreadable: {exc!r}") from exc


def stored_book(store: KeyValueStore) -> tuple[list[str], int]:
    """Symbols held and open-order count in a saved book, read without building a broker."""

    raw = store.get_value(BOOK_KEY)
    if not raw:
        return [], 0
    book = json.loads(raw)
    held = sorted(
        p["instrument_id"]["symbol"]
        for p in book["positions"].values()
        if Decimal(p["quantity"]) != 0
    )
    working = sum(1 for row in book["orders"] if OrderStatus(row["state"]["status"]) in _OPEN)
    return held, working


def _fill_to_json(fill: ExecutionFill) -> dict[str, Any]:
    return {
        "fill_id": str(fill.fill_id),
        "client_order_id": fill.client_order_id,
        "venue_order_id": fill.venue_order_id,
        "instrument_id": fill.instrument_id.model_dump(),
        "side": fill.side.value,
        "quantity": str(fill.quantity),
        "price": str(fill.price),
        "fee": str(fill.fee),
        "timestamp": fill.timestamp.isoformat(),
    }


def _fill_from_json(row: dict[str, Any]) -> ExecutionFill:
    return ExecutionFill(
        fill_id=UUID(row["fill_id"]),
        client_order_id=row["client_order_id"],
        venue_order_id=row["venue_order_id"],
        instrument_id=InstrumentId(**row["instrument_id"]),
        side=OrderSide(row["side"]),
        quantity=Decimal(row["quantity"]),
        price=Decimal(row["price"]),
        fee=Decimal(row["fee"]),
        timestamp=datetime.fromisoformat(row["timestamp"]),
    )
