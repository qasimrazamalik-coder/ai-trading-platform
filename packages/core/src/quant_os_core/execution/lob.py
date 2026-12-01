"""Limit-order-book execution simulation for centralised spot exchanges.

The module models what a paper fill would really have cost on an L2 book:

* :class:`OrderBook` - an aggregated (L2) book with ``Decimal`` prices and sizes.
* Microstructure features - microprice, book imbalance, order-flow imbalance and a
  DeepLOB / FI-2010 style feature vector.
* :func:`walk_book` - a market order eating the book level by level.
* :class:`QueuePosition` - where a passive limit order sits in the queue at its price and
  when trades reach it (queue-position ideas from hftbacktest, reimplemented).
* :class:`LatencyModel` - deterministic, seeded submit and acknowledgement delays.
* :class:`ExchangeRules` - tick, lot, minimum-notional and maximum-size rules (the
  "trading rules" idea from Hummingbot, reimplemented).
* :class:`CexExecutionSimulator` - ties the pieces together and returns :class:`SimFill`
  records with timezone-aware timestamps.

Money (prices, sizes, notionals, fees) is always ``Decimal``. Floats appear only in the
model-input feature vector and in the probability draw of the probabilistic queue model;
neither is ever used as a money amount. The simulator is spot only: a sell is an exit of an
owned position, never a short.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from enum import StrEnum
from typing import Literal
from uuid import NAMESPACE_URL, uuid5

from quant_os_core.backtesting.costs import ProportionalFeeModel
from quant_os_core.backtesting.models import OrderSide
from quant_os_core.execution.models import ExecutionFill
from quant_os_core.instruments import InstrumentId

_ZERO = Decimal("0")
_TWO = Decimal("2")
_BPS = Decimal("10000")

Level = tuple[Decimal, Decimal]
CancelModel = Literal["pessimistic", "proportional", "probabilistic"]


class BookSide(StrEnum):
    BID = "bid"
    ASK = "ask"


def _require_aware(value: datetime, name: str) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")


# --------------------------------------------------------------------------- order book


class OrderBook:
    """Aggregated (L2) order book: one size per price on each side."""

    __slots__ = ("_asks", "_bids")

    def __init__(self) -> None:
        self._bids: dict[Decimal, Decimal] = {}
        self._asks: dict[Decimal, Decimal] = {}

    @classmethod
    def from_levels(cls, bids: Iterable[Level], asks: Iterable[Level]) -> OrderBook:
        """Build a book from ``(price, size)`` levels; rejects bad or crossed input."""
        book = cls()
        for side, levels in ((BookSide.BID, bids), (BookSide.ASK, asks)):
            target = book._side(side)
            for price, size in levels:
                if price <= 0:
                    raise ValueError(f"{side} price must be > 0")
                if size <= 0:
                    raise ValueError(f"{side} size must be > 0")
                if price in target:
                    raise ValueError(f"duplicate {side} price {price}")
                target[price] = size
        book._check_not_crossed()
        return book

    def copy(self) -> OrderBook:
        clone = OrderBook()
        clone._bids = dict(self._bids)
        clone._asks = dict(self._asks)
        return clone

    def _side(self, side: BookSide) -> dict[Decimal, Decimal]:
        return self._bids if side is BookSide.BID else self._asks

    def _check_not_crossed(self) -> None:
        bid, ask = self.best_bid, self.best_ask
        if bid is not None and ask is not None and bid >= ask:
            raise ValueError(f"crossed book: best bid {bid} >= best ask {ask}")

    @property
    def best_bid(self) -> Decimal | None:
        return max(self._bids) if self._bids else None

    @property
    def best_ask(self) -> Decimal | None:
        return min(self._asks) if self._asks else None

    @property
    def best_bid_size(self) -> Decimal:
        bid = self.best_bid
        return _ZERO if bid is None else self._bids[bid]

    @property
    def best_ask_size(self) -> Decimal:
        ask = self.best_ask
        return _ZERO if ask is None else self._asks[ask]

    def _top(self) -> tuple[Decimal, Decimal]:
        bid, ask = self.best_bid, self.best_ask
        if bid is None or ask is None:
            raise ValueError("book needs both a bid and an ask")
        return bid, ask

    @property
    def mid(self) -> Decimal:
        bid, ask = self._top()
        return (bid + ask) / _TWO

    @property
    def spread(self) -> Decimal:
        bid, ask = self._top()
        return ask - bid

    def depth(self, side: BookSide, levels: int | None = None) -> list[Level]:
        """Levels best first: bids high to low, asks low to high."""
        if levels is not None and levels <= 0:
            raise ValueError("levels must be > 0")
        book_side = self._side(side)
        prices = sorted(book_side, reverse=side is BookSide.BID)
        if levels is not None:
            prices = prices[:levels]
        return [(price, book_side[price]) for price in prices]

    def size_at(self, side: BookSide, price: Decimal) -> Decimal:
        return self._side(side).get(price, _ZERO)

    def apply_delta(self, side: BookSide, price: Decimal, size: Decimal) -> None:
        """Set the size at ``price``; size 0 removes the level. A crossing update is refused."""
        if price <= 0:
            raise ValueError("price must be > 0")
        if size < 0:
            raise ValueError("size cannot be negative")
        book_side = self._side(side)
        if size == 0:
            book_side.pop(price, None)
            return
        opposite = self.best_ask if side is BookSide.BID else self.best_bid
        if opposite is not None and (
            price >= opposite if side is BookSide.BID else price <= opposite
        ):
            raise ValueError(f"crossed book: {side} {price} would cross {opposite}")
        book_side[price] = size


# --------------------------------------------------------------------------- features


def microprice(book: OrderBook) -> Decimal:
    """Size-weighted mid (Stoikov's first-order microprice).

    ``(bid * ask_size + ask * bid_size) / (bid_size + ask_size)``: a heavy bid pulls the
    fair price towards the ask, because the ask is more likely to trade next.
    """
    bid, ask = book._top()
    bid_size, ask_size = book.best_bid_size, book.best_ask_size
    return (bid * ask_size + ask * bid_size) / (bid_size + ask_size)


def book_imbalance(book: OrderBook, levels: int = 1) -> Decimal:
    """``(bid volume - ask volume) / (bid volume + ask volume)`` over the top levels."""
    bid_volume = sum((size for _, size in book.depth(BookSide.BID, levels)), _ZERO)
    ask_volume = sum((size for _, size in book.depth(BookSide.ASK, levels)), _ZERO)
    total = bid_volume + ask_volume
    if total == 0:
        raise ValueError("book is empty")
    return (bid_volume - ask_volume) / total


def order_flow_imbalance(prev_book: OrderBook, book: OrderBook) -> Decimal:
    """Best-level order-flow imbalance of Cont, Kukanov & Stoikov (2014).

    ``e = 1{Pb >= Pb'} qb - 1{Pb <= Pb'} qb' - 1{Pa <= Pa'} qa + 1{Pa >= Pa'} qa'``
    where primes are the previous book. Positive means net buying pressure (bid up or
    bid size added); negative means selling pressure (ask down or ask size added).
    """
    prev_bid, prev_ask = prev_book._top()
    bid, ask = book._top()
    prev_bid_size, prev_ask_size = prev_book.best_bid_size, prev_book.best_ask_size
    bid_size, ask_size = book.best_bid_size, book.best_ask_size
    flow = _ZERO
    if bid >= prev_bid:
        flow += bid_size
    if bid <= prev_bid:
        flow -= prev_bid_size
    if ask <= prev_ask:
        flow -= ask_size
    if ask >= prev_ask:
        flow += prev_ask_size
    return flow


def to_deeplob_features(book: OrderBook, levels: int = 10) -> list[float]:
    """FI-2010 / DeepLOB layout: ask price, ask size, bid price, bid size per level.

    Returns ``4 * levels`` floats; missing levels are padded with ``0.0``. Floats are
    deliberate: this is neural-network input, never a money amount.
    """
    if levels <= 0:
        raise ValueError("levels must be > 0")
    asks = book.depth(BookSide.ASK, levels)
    bids = book.depth(BookSide.BID, levels)
    features: list[float] = []
    for index in range(levels):
        ask_price, ask_size = asks[index] if index < len(asks) else (_ZERO, _ZERO)
        bid_price, bid_size = bids[index] if index < len(bids) else (_ZERO, _ZERO)
        features.extend([float(ask_price), float(ask_size), float(bid_price), float(bid_size)])
    return features


# --------------------------------------------------------------------------- market orders


@dataclass(frozen=True, slots=True)
class LevelFill:
    price: Decimal
    quantity: Decimal
    level: int


@dataclass(frozen=True, slots=True)
class MarketFillResult:
    side: OrderSide
    requested: Decimal
    filled: Decimal
    unfilled: Decimal
    fills: tuple[LevelFill, ...]
    reference_price: Decimal | None
    vwap: Decimal | None
    worst_price: Decimal | None
    slippage_bps: Decimal | None
    stopped_by_protection: bool


def walk_book(
    book: OrderBook,
    side: OrderSide,
    quantity: Decimal,
    *,
    max_slippage_bps: Decimal | None = None,
) -> MarketFillResult:
    """Fill a market order level by level against the opposite side of ``book``.

    The reference price is the mid, or the touched side's best price when the other side
    is empty. ``slippage_bps`` is adverse-positive: ``sign * (vwap - ref) / ref * 10000``.
    With ``max_slippage_bps`` the walk stops before any level priced worse than
    ``ref * (1 + sign * max_slippage_bps / 10000)``; the rest stays unfilled.
    """
    if quantity <= 0:
        raise ValueError("quantity must be > 0")
    if max_slippage_bps is not None and max_slippage_bps < 0:
        raise ValueError("max_slippage_bps cannot be negative")
    levels = book.depth(BookSide.ASK if side is OrderSide.BUY else BookSide.BID)
    if not levels:
        return MarketFillResult(side, quantity, _ZERO, quantity, (), None, None, None, None, False)
    bid, ask = book.best_bid, book.best_ask
    reference = (bid + ask) / _TWO if bid is not None and ask is not None else levels[0][0]
    limit: Decimal | None = None
    if max_slippage_bps is not None:
        limit = reference * (Decimal("1") + side.sign * max_slippage_bps / _BPS)

    remaining = quantity
    fills: list[LevelFill] = []
    stopped = False
    for index, (price, size) in enumerate(levels):
        if remaining == 0:
            break
        if limit is not None and side.sign * (price - limit) > 0:
            stopped = True
            break
        take = min(size, remaining)
        fills.append(LevelFill(price, take, index))
        remaining -= take

    filled = quantity - remaining
    if not fills:
        return MarketFillResult(
            side, quantity, _ZERO, quantity, (), reference, None, None, None, stopped
        )
    vwap = sum((fill.price * fill.quantity for fill in fills), _ZERO) / filled
    slippage = side.sign * (vwap - reference) / reference * _BPS
    return MarketFillResult(
        side=side,
        requested=quantity,
        filled=filled,
        unfilled=remaining,
        fills=tuple(fills),
        reference_price=reference,
        vwap=vwap,
        worst_price=fills[-1].price,
        slippage_bps=slippage,
        stopped_by_protection=stopped,
    )


# --------------------------------------------------------------------------- queue model


@dataclass(slots=True)
class QueuePosition:
    """A passive limit order resting in the FIFO queue at ``price``.

    ``queue_ahead`` is resting size that must trade (or cancel) before this order;
    ``queue_behind`` is size that joined later. Cancel attribution follows hftbacktest's
    families of queue models:

    * ``pessimistic`` - cancels come from behind first; ahead shrinks only when there is
      nothing left behind.
    * ``proportional`` - a cancel is split between ahead and behind in proportion to size.
    * ``probabilistic`` - the cancel comes from ahead with probability
      ``ahead**power / (ahead**power + behind**power)`` (seeded draw), else from behind.
    """

    price: Decimal
    size: Decimal
    queue_ahead: Decimal
    side: OrderSide = OrderSide.BUY
    queue_behind: Decimal = _ZERO
    power: float = 3.0
    seed: int = 0
    filled: Decimal = field(default=_ZERO, init=False)
    _rng: random.Random = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.price <= 0:
            raise ValueError("price must be > 0")
        if self.size <= 0:
            raise ValueError("size must be > 0")
        if self.queue_ahead < 0 or self.queue_behind < 0:
            raise ValueError("queue sizes cannot be negative")
        if self.power <= 0:
            raise ValueError("power must be > 0")
        self._rng = random.Random(self.seed)

    @property
    def remaining(self) -> Decimal:
        return self.size - self.filled

    @property
    def is_filled(self) -> bool:
        return self.remaining == 0

    def _trades_through(self, price: Decimal) -> bool:
        # A sell trading below a resting bid (or a buy above a resting ask) swept our level.
        return price < self.price if self.side is OrderSide.BUY else price > self.price

    def on_trade(self, price: Decimal, size: Decimal) -> Decimal:
        """Apply a trade print; returns the quantity of this order filled by it."""
        if size <= 0:
            raise ValueError("trade size must be > 0")
        if self.is_filled:
            return _ZERO
        if self._trades_through(price):
            fill = self.remaining
            self.queue_ahead = _ZERO
            self.filled += fill
            return fill
        if price != self.price:
            return _ZERO
        from_ahead = min(size, self.queue_ahead)
        self.queue_ahead -= from_ahead
        leftover = size - from_ahead
        fill = min(leftover, self.remaining)
        self.filled += fill
        self.queue_behind -= min(leftover - fill, self.queue_behind)
        return fill

    def on_add(self, price: Decimal, size: Decimal) -> None:
        """New resting size at our price joins the back of the queue."""
        if size <= 0:
            raise ValueError("add size must be > 0")
        if price == self.price:
            self.queue_behind += size

    def on_cancel(
        self, price: Decimal, size: Decimal, model: CancelModel = "pessimistic"
    ) -> Decimal:
        """Remove cancelled size at our price; returns how much ``queue_ahead`` shrank.

        Cancels never fill this order, so the filled quantity they cause is always zero.
        """
        if size <= 0:
            raise ValueError("cancel size must be > 0")
        if price != self.price:
            return _ZERO
        ahead, behind = self.queue_ahead, self.queue_behind
        if size > ahead + behind:
            raise ValueError("cancel is larger than the other resting size at this price")
        if model == "pessimistic":
            from_behind = min(size, behind)
            from_ahead = size - from_behind
        elif model == "proportional":
            from_ahead = size * ahead / (ahead + behind)
            from_behind = size - from_ahead
        elif model == "probabilistic":
            weight_ahead = float(ahead) ** self.power
            weight_behind = float(behind) ** self.power
            probability = weight_ahead / (weight_ahead + weight_behind)
            if self._rng.random() < probability:
                from_ahead = min(size, ahead)
                from_behind = size - from_ahead
            else:
                from_behind = min(size, behind)
                from_ahead = size - from_behind
        else:
            raise ValueError(f"unknown cancel model {model!r}")
        self.queue_ahead = ahead - from_ahead
        self.queue_behind = behind - from_behind
        return from_ahead


# --------------------------------------------------------------------------- latency


def _to_micros(value: Decimal | int, name: str) -> int:
    if isinstance(value, float):
        raise ValueError(f"{name} must be Decimal or int, not float")
    micros = Decimal(value) * 1000
    if micros < 0:
        raise ValueError(f"{name} cannot be negative")
    if micros != micros.to_integral_value():
        raise ValueError(f"{name} must be a whole number of microseconds")
    return int(micros)


class LatencyModel:
    """Fixed submit/ack delays plus seeded uniform jitter in ``[0, jitter_ms]``.

    Delays are whole microseconds, so two models with the same seed produce exactly the
    same sequence of delays.
    """

    __slots__ = ("_ack_us", "_jitter_us", "_rng", "_submit_us", "seed")

    def __init__(
        self,
        submit_ms: Decimal | int,
        ack_ms: Decimal | int = 0,
        jitter_ms: Decimal | int = 0,
        seed: int = 0,
    ) -> None:
        self._submit_us = _to_micros(submit_ms, "submit_ms")
        self._ack_us = _to_micros(ack_ms, "ack_ms")
        self._jitter_us = _to_micros(jitter_ms, "jitter_ms")
        self.seed = seed
        self._rng = random.Random(seed)

    def reset(self) -> None:
        self._rng = random.Random(self.seed)

    def _jitter(self) -> int:
        return self._rng.randint(0, self._jitter_us) if self._jitter_us else 0

    def submit_delay(self) -> timedelta:
        """Order travel time to the matching engine."""
        return timedelta(microseconds=self._submit_us + self._jitter())

    def ack_delay(self) -> timedelta:
        """Acknowledgement travel time back to us."""
        return timedelta(microseconds=self._ack_us + self._jitter())


# --------------------------------------------------------------------------- exchange rules


def _is_multiple(value: Decimal, step: Decimal) -> bool:
    return value % step == 0


@dataclass(frozen=True, slots=True)
class ExchangeRules:
    """Venue trading rules: price tick, quantity lot, minimum notional, maximum size."""

    tick_size: Decimal
    lot_size: Decimal
    min_notional: Decimal = _ZERO
    max_order_size: Decimal | None = None

    def __post_init__(self) -> None:
        if self.tick_size <= 0:
            raise ValueError("tick_size must be > 0")
        if self.lot_size <= 0:
            raise ValueError("lot_size must be > 0")
        if self.min_notional < 0:
            raise ValueError("min_notional cannot be negative")
        if self.max_order_size is not None and self.max_order_size <= 0:
            raise ValueError("max_order_size must be > 0")

    def round_price(self, price: Decimal, side: OrderSide, *, passive: bool = True) -> Decimal:
        """Round to the tick. Passive buys round down and sells up (never more aggressive);
        aggressive orders round the other way so they stay marketable."""
        if price <= 0:
            raise ValueError("price must be > 0")
        down = (side is OrderSide.BUY) == passive
        steps = (price / self.tick_size).to_integral_value(ROUND_FLOOR if down else ROUND_CEILING)
        rounded = steps * self.tick_size
        if rounded <= 0:
            raise ValueError(f"price {price} rounds to zero at tick {self.tick_size}")
        return rounded

    def round_quantity(self, quantity: Decimal) -> Decimal:
        """Round down to a whole number of lots."""
        if quantity < 0:
            raise ValueError("quantity cannot be negative")
        return (quantity / self.lot_size).to_integral_value(ROUND_FLOOR) * self.lot_size

    def validate_quantity(self, quantity: Decimal) -> None:
        if quantity <= 0:
            raise ValueError("quantity must be > 0")
        if not _is_multiple(quantity, self.lot_size):
            raise ValueError(f"quantity {quantity} is not a multiple of lot size {self.lot_size}")
        if self.max_order_size is not None and quantity > self.max_order_size:
            raise ValueError(f"quantity {quantity} exceeds max order size {self.max_order_size}")

    def check_notional(self, price: Decimal, quantity: Decimal) -> None:
        notional = price * quantity
        if notional < self.min_notional:
            raise ValueError(f"notional {notional} is below min notional {self.min_notional}")

    def validate(self, price: Decimal, quantity: Decimal) -> None:
        """Raise ``ValueError`` naming the first rule the order breaks."""
        if price <= 0:
            raise ValueError("price must be > 0")
        if not _is_multiple(price, self.tick_size):
            raise ValueError(f"price {price} is not a multiple of tick size {self.tick_size}")
        self.validate_quantity(quantity)
        self.check_notional(price, quantity)


# --------------------------------------------------------------------------- simulator


@dataclass(frozen=True, slots=True)
class SimFill:
    price: Decimal
    quantity: Decimal
    fee: Decimal
    is_maker: bool
    timestamp: datetime
    liquidity_level: int

    @property
    def notional(self) -> Decimal:
        return self.price * self.quantity


def to_execution_fills(
    fills: Sequence[SimFill],
    *,
    client_order_id: str,
    venue_order_id: str,
    instrument_id: InstrumentId,
    side: OrderSide,
) -> list[ExecutionFill]:
    """Convert simulator fills to :class:`ExecutionFill` with deterministic fill ids."""
    return [
        ExecutionFill(
            fill_id=uuid5(NAMESPACE_URL, f"sim-fill:{venue_order_id}:{client_order_id}:{index}"),
            client_order_id=client_order_id,
            venue_order_id=venue_order_id,
            instrument_id=instrument_id,
            side=side,
            quantity=fill.quantity,
            price=fill.price,
            fee=fill.fee,
            timestamp=fill.timestamp,
        )
        for index, fill in enumerate(fills)
    ]


class QueueEventKind(StrEnum):
    TRADE = "trade"
    CANCEL = "cancel"
    ADD = "add"


@dataclass(frozen=True, slots=True)
class QueueEvent:
    """One market event at a price level: a trade print, a cancel or a new resting order."""

    timestamp: datetime
    kind: QueueEventKind
    price: Decimal
    size: Decimal


class CexExecutionSimulator:
    """Paper execution against an L2 book with fees, latency and venue rules."""

    def __init__(
        self,
        rules: ExchangeRules,
        fee_model: ProportionalFeeModel,
        latency: LatencyModel | None = None,
    ) -> None:
        self.rules = rules
        self.fee_model = fee_model
        self.latency = latency

    def _arrival(self, now: datetime) -> datetime:
        _require_aware(now, "now")
        return now if self.latency is None else now + self.latency.submit_delay()

    def market_order(
        self,
        book_at: Callable[[datetime], OrderBook],
        side: OrderSide,
        quantity: Decimal,
        now: datetime,
        *,
        max_slippage_bps: Decimal | None = None,
    ) -> list[SimFill]:
        """Take liquidity from the book seen when the order *arrives* (stale-quote effect).

        ``book_at(t)`` must return the book at time ``t``; with latency the order fills
        against ``book_at(now + submit_delay)``. Each level becomes one taker fill.
        """
        self.rules.validate_quantity(quantity)
        arrival = self._arrival(now)
        book = book_at(arrival)
        result = walk_book(book, side, quantity, max_slippage_bps=max_slippage_bps)
        if result.fills:
            self.rules.check_notional(result.fills[0].price, quantity)
        return [
            SimFill(
                price=fill.price,
                quantity=fill.quantity,
                fee=self.fee_model.calculate(notional=fill.price * fill.quantity),
                is_maker=False,
                timestamp=arrival,
                liquidity_level=fill.level,
            )
            for fill in result.fills
        ]

    def limit_order(
        self,
        side: OrderSide,
        price: Decimal,
        quantity: Decimal,
        now: datetime,
        *,
        queue_ahead: Decimal,
        events: Iterable[QueueEvent],
        model: CancelModel = "pessimistic",
        seed: int = 0,
        book: OrderBook | None = None,
    ) -> list[SimFill]:
        """Rest a post-only limit order and fill it from a stream of level events.

        ``queue_ahead`` is the size resting at ``price`` when the order arrives. Events
        before the arrival time are ignored (the order is not in the book yet). If ``book``
        is given, a price that would cross it is refused: the order would take liquidity.
        """
        self.rules.validate(price, quantity)
        if book is not None:
            ask, bid = book.best_ask, book.best_bid
            crosses = (
                ask is not None and price >= ask
                if side is OrderSide.BUY
                else bid is not None and price <= bid
            )
            if crosses:
                raise ValueError("limit price crosses the book; a post-only order would take")
        arrival = self._arrival(now)
        queue = QueuePosition(price, quantity, queue_ahead, side=side, seed=seed)
        fills: list[SimFill] = []
        last: datetime | None = None
        for event in events:
            _require_aware(event.timestamp, "event timestamp")
            if last is not None and event.timestamp < last:
                raise ValueError("events must be in time order")
            last = event.timestamp
            if event.timestamp < arrival:
                continue
            if event.kind is QueueEventKind.TRADE:
                filled = queue.on_trade(event.price, event.size)
                if filled > 0:
                    fills.append(
                        SimFill(
                            price=price,
                            quantity=filled,
                            fee=self.fee_model.calculate(notional=price * filled, is_maker=True),
                            is_maker=True,
                            timestamp=event.timestamp,
                            liquidity_level=0,
                        )
                    )
                    if queue.is_filled:
                        break
            elif event.kind is QueueEventKind.CANCEL:
                queue.on_cancel(event.price, event.size, model)
            else:
                queue.on_add(event.price, event.size)
        return fills


__all__ = [
    "BookSide",
    "CancelModel",
    "CexExecutionSimulator",
    "ExchangeRules",
    "LatencyModel",
    "LevelFill",
    "MarketFillResult",
    "OrderBook",
    "QueueEvent",
    "QueueEventKind",
    "QueuePosition",
    "SimFill",
    "book_imbalance",
    "microprice",
    "order_flow_imbalance",
    "to_deeplob_features",
    "to_execution_fills",
    "walk_book",
]
