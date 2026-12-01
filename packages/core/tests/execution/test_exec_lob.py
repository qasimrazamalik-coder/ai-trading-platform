from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from quant_os_core.backtesting.costs import ProportionalFeeModel
from quant_os_core.backtesting.models import OrderSide
from quant_os_core.execution.lob import (
    BookSide,
    CexExecutionSimulator,
    ExchangeRules,
    LatencyModel,
    OrderBook,
    QueueEvent,
    QueueEventKind,
    QueuePosition,
    SimFill,
    book_imbalance,
    microprice,
    order_flow_imbalance,
    to_deeplob_features,
    to_execution_fills,
    walk_book,
)
from quant_os_core.execution.models import ExecutionFill
from quant_os_core.instruments import InstrumentId

D = Decimal
NOW = datetime(2026, 1, 5, 14, 30, tzinfo=UTC)


def lv(*pairs: tuple[str, str]) -> list[tuple[Decimal, Decimal]]:
    return [(D(price), D(size)) for price, size in pairs]


def sample_book() -> OrderBook:
    return OrderBook.from_levels(
        lv(("100", "2"), ("99", "3"), ("98", "5")),
        lv(("101", "1"), ("102", "4"), ("103", "10")),
    )


def mid100_book() -> OrderBook:
    # mid exactly 100 so slippage in bps is a whole number
    return OrderBook.from_levels(
        lv(("99", "2"), ("98", "3")),
        lv(("101", "1"), ("102", "4"), ("104", "5")),
    )


# --------------------------------------------------------------------------- order book


def test_book_top_mid_spread_and_depth():
    book = sample_book()
    assert book.best_bid == D("100")
    assert book.best_ask == D("101")
    assert book.best_bid_size == D("2")
    assert book.best_ask_size == D("1")
    assert book.mid == D("100.5")
    assert book.spread == D("1")
    assert book.depth(BookSide.BID, 2) == lv(("100", "2"), ("99", "3"))
    assert book.depth(BookSide.ASK) == lv(("101", "1"), ("102", "4"), ("103", "10"))
    assert book.size_at(BookSide.ASK, D("102")) == D("4")
    assert book.size_at(BookSide.ASK, D("200")) == D("0")


def test_apply_delta_updates_adds_and_removes_levels():
    book = sample_book()
    book.apply_delta(BookSide.BID, D("100"), D("7"))
    assert book.best_bid_size == D("7")
    book.apply_delta(BookSide.BID, D("100.5"), D("1"))
    assert book.best_bid == D("100.5")
    book.apply_delta(BookSide.ASK, D("101"), D("0"))
    assert book.best_ask == D("102")
    book.apply_delta(BookSide.ASK, D("150"), D("0"))  # removing a missing level is a no-op
    assert book.depth(BookSide.ASK) == lv(("102", "4"), ("103", "10"))


def test_copy_is_independent():
    book = sample_book()
    clone = book.copy()
    clone.apply_delta(BookSide.BID, D("100"), D("0"))
    assert book.best_bid == D("100")
    assert clone.best_bid == D("99")


def test_crossed_book_is_rejected():
    with pytest.raises(ValueError, match="crossed book"):
        OrderBook.from_levels(lv(("101", "1")), lv(("101", "1")))
    book = sample_book()
    with pytest.raises(ValueError, match="crossed book"):
        book.apply_delta(BookSide.BID, D("101"), D("1"))
    with pytest.raises(ValueError, match="crossed book"):
        book.apply_delta(BookSide.ASK, D("99.5"), D("1"))
    assert book.best_bid == D("100") and book.best_ask == D("101")


@pytest.mark.parametrize(
    ("bids", "asks", "message"),
    [
        (lv(("0", "1")), [], "bid price must be > 0"),
        (lv(("100", "0")), [], "bid size must be > 0"),
        ([], lv(("101", "-1")), "ask size must be > 0"),
        (lv(("100", "1"), ("100", "2")), [], "duplicate bid price"),
    ],
)
def test_from_levels_rejects_bad_levels(bids, asks, message):
    with pytest.raises(ValueError, match=message):
        OrderBook.from_levels(bids, asks)


def test_book_value_errors():
    book = sample_book()
    with pytest.raises(ValueError, match="levels must be > 0"):
        book.depth(BookSide.BID, 0)
    with pytest.raises(ValueError, match="price must be > 0"):
        book.apply_delta(BookSide.BID, D("0"), D("1"))
    with pytest.raises(ValueError, match="size cannot be negative"):
        book.apply_delta(BookSide.BID, D("99"), D("-1"))
    one_sided = OrderBook.from_levels(lv(("100", "1")), [])
    assert one_sided.best_ask is None
    assert one_sided.best_ask_size == D("0")
    with pytest.raises(ValueError, match="both a bid and an ask"):
        _ = one_sided.mid
    with pytest.raises(ValueError, match="both a bid and an ask"):
        _ = OrderBook().spread
    assert OrderBook().best_bid_size == D("0")


# --------------------------------------------------------------------------- features


def test_microprice_is_size_weighted():
    # (100 * 1 + 101 * 2) / 3: heavy bid pulls fair value towards the ask
    assert microprice(sample_book()) == D("302") / D("3")
    balanced = OrderBook.from_levels(lv(("100", "5")), lv(("102", "5")))
    assert microprice(balanced) == D("101")


def test_book_imbalance_over_levels():
    book = sample_book()
    assert book_imbalance(book) == D("1") / D("3")  # (2 - 1) / 3
    assert book_imbalance(book, 2) == D("0")  # (5 - 5) / 10
    assert book_imbalance(book, 3) == D("-0.2")  # (10 - 15) / 25
    with pytest.raises(ValueError, match="book is empty"):
        book_imbalance(OrderBook())


def test_order_flow_imbalance_signs():
    prev = OrderBook.from_levels(lv(("100", "2")), lv(("101", "1")))
    bid_up = OrderBook.from_levels(lv(("100.5", "3")), lv(("101", "1")))
    ask_down = OrderBook.from_levels(lv(("100", "2")), lv(("100.8", "4")))
    bid_down = OrderBook.from_levels(lv(("99", "3")), lv(("101", "1")))
    ask_up = OrderBook.from_levels(lv(("100", "2")), lv(("102", "6")))
    size_change = OrderBook.from_levels(lv(("100", "5")), lv(("101", "3")))
    assert order_flow_imbalance(prev, bid_up) == D("3")
    assert order_flow_imbalance(prev, ask_down) == D("-4")
    assert order_flow_imbalance(prev, bid_down) == D("-2")
    assert order_flow_imbalance(prev, ask_up) == D("1")
    assert order_flow_imbalance(prev, size_change) == D("1")  # (5 - 2) - (3 - 1)
    assert order_flow_imbalance(prev, prev) == D("0")


def test_deeplob_features_layout_and_padding():
    book = sample_book()
    assert to_deeplob_features(book, 2) == [101.0, 1.0, 100.0, 2.0, 102.0, 4.0, 99.0, 3.0]
    padded = to_deeplob_features(book, 4)
    assert len(padded) == 16
    assert padded[12:] == [0.0, 0.0, 0.0, 0.0]
    assert all(isinstance(value, float) for value in padded)
    assert len(to_deeplob_features(book)) == 40
    with pytest.raises(ValueError, match="levels must be > 0"):
        to_deeplob_features(book, 0)


# --------------------------------------------------------------------------- walk_book


def test_walk_book_buy_vwap_and_slippage():
    result = walk_book(mid100_book(), OrderSide.BUY, D("5"))
    assert [(f.price, f.quantity, f.level) for f in result.fills] == [
        (D("101"), D("1"), 0),
        (D("102"), D("4"), 1),
    ]
    assert result.filled == D("5")
    assert result.unfilled == D("0")
    assert result.reference_price == D("100")
    assert result.vwap == D("101.8")  # (101 + 408) / 5
    assert result.worst_price == D("102")
    assert result.slippage_bps == D("180")
    assert result.stopped_by_protection is False


def test_walk_book_leaves_remainder_when_depth_runs_out():
    result = walk_book(mid100_book(), OrderSide.BUY, D("20"))
    assert result.filled == D("10")
    assert result.unfilled == D("10")
    assert result.vwap == D("102.9")  # (101 + 408 + 520) / 10
    assert result.worst_price == D("104")
    assert result.slippage_bps == D("290")


def test_walk_book_sell_slippage_is_adverse_positive():
    result = walk_book(mid100_book(), OrderSide.SELL, D("4"))
    assert result.vwap == D("98.5")  # (2 * 99 + 2 * 98) / 4
    assert result.slippage_bps == D("150")


def test_walk_book_max_slippage_stops_early():
    result = walk_book(mid100_book(), OrderSide.BUY, D("10"), max_slippage_bps=D("200"))
    assert result.filled == D("5")  # limit 102: the 104 level is skipped
    assert result.unfilled == D("5")
    assert result.stopped_by_protection is True
    assert result.slippage_bps == D("180")
    nothing = walk_book(mid100_book(), OrderSide.BUY, D("1"), max_slippage_bps=D("50"))
    assert nothing.fills == ()
    assert nothing.filled == D("0")
    assert nothing.vwap is None and nothing.slippage_bps is None
    assert nothing.reference_price == D("100")
    assert nothing.stopped_by_protection is True


def test_walk_book_one_sided_books():
    bids_only = OrderBook.from_levels(lv(("99", "2")), [])
    empty = walk_book(bids_only, OrderSide.BUY, D("1"))
    assert empty.filled == D("0") and empty.unfilled == D("1")
    assert empty.reference_price is None and empty.vwap is None
    sold = walk_book(bids_only, OrderSide.SELL, D("1"))
    assert sold.reference_price == D("99")  # no mid: best price of the touched side
    assert sold.slippage_bps == D("0")


def test_walk_book_value_errors():
    with pytest.raises(ValueError, match="quantity must be > 0"):
        walk_book(mid100_book(), OrderSide.BUY, D("0"))
    with pytest.raises(ValueError, match="max_slippage_bps cannot be negative"):
        walk_book(mid100_book(), OrderSide.BUY, D("1"), max_slippage_bps=D("-1"))


# --------------------------------------------------------------------------- queue model

SCRIPT = [("cancel", "6"), ("trade", "5"), ("trade", "5"), ("trade", "5"), ("trade", "5")]


def fill_index(model: str, seed: int = 0) -> int:
    queue = QueuePosition(D("100"), D("1"), D("10"), queue_behind=D("10"), seed=seed)
    for index, (kind, size) in enumerate(SCRIPT):
        if kind == "cancel":
            queue.on_cancel(D("100"), D(size), model)  # type: ignore[arg-type]
        else:
            queue.on_trade(D("100"), D(size))
        if queue.is_filled:
            return index
    return len(SCRIPT)


def test_pessimistic_cancels_come_from_behind():
    queue = QueuePosition(D("100"), D("1"), D("10"), queue_behind=D("10"))
    assert queue.on_cancel(D("100"), D("6")) == D("0")
    assert (queue.queue_ahead, queue.queue_behind) == (D("10"), D("4"))
    assert queue.on_cancel(D("100"), D("6")) == D("2")  # 4 from behind, then 2 ahead
    assert (queue.queue_ahead, queue.queue_behind) == (D("8"), D("0"))


def test_proportional_cancels_split_by_share():
    queue = QueuePosition(D("100"), D("1"), D("10"), queue_behind=D("30"))
    assert queue.on_cancel(D("100"), D("8"), "proportional") == D("2")
    assert (queue.queue_ahead, queue.queue_behind) == (D("8"), D("24"))


def test_probabilistic_extremes_are_certain():
    nothing_behind = QueuePosition(D("100"), D("1"), D("10"))
    assert nothing_behind.on_cancel(D("100"), D("4"), "probabilistic") == D("4")
    nothing_ahead = QueuePosition(D("100"), D("1"), D("0"), queue_behind=D("5"))
    assert nothing_ahead.on_cancel(D("100"), D("4"), "probabilistic") == D("0")
    assert nothing_ahead.queue_behind == D("1")


def test_pessimistic_fills_last_on_scripted_stream():
    pessimistic = fill_index("pessimistic")
    proportional = fill_index("proportional")
    assert pessimistic == 3
    assert proportional == 2
    probabilistic = [fill_index("probabilistic", seed) for seed in range(20)]
    assert all(index <= pessimistic for index in probabilistic)
    assert any(index < pessimistic for index in probabilistic)


def test_probabilistic_is_deterministic_per_seed():
    def run(seed: int) -> list[Decimal]:
        queue = QueuePosition(D("100"), D("1"), D("50"), queue_behind=D("50"), seed=seed)
        return [queue.on_cancel(D("100"), D("1"), "probabilistic") for _ in range(30)]

    assert run(7) == run(7)
    assert run(7) != run(8)


def test_queue_trades_consume_ahead_then_fill():
    queue = QueuePosition(D("100"), D("3"), D("4"), queue_behind=D("5"))
    assert queue.on_trade(D("100"), D("3")) == D("0")
    assert queue.queue_ahead == D("1")
    assert queue.on_trade(D("100"), D("2")) == D("1")
    assert (queue.filled, queue.remaining) == (D("1"), D("2"))
    assert queue.on_trade(D("100"), D("4")) == D("2")  # 2 fill us, 2 eat the queue behind
    assert queue.queue_behind == D("3")
    assert queue.is_filled
    assert queue.on_trade(D("99"), D("10")) == D("0")


def test_queue_trade_through_fills_everything_and_worse_prices_do_not():
    buy = QueuePosition(D("100"), D("2"), D("50"))
    assert buy.on_trade(D("101"), D("9")) == D("0")
    assert buy.on_trade(D("99.5"), D("1")) == D("2")
    assert buy.queue_ahead == D("0")
    sell = QueuePosition(D("100"), D("2"), D("50"), side=OrderSide.SELL)
    assert sell.on_trade(D("99"), D("9")) == D("0")
    assert sell.on_trade(D("100.5"), D("1")) == D("2")


def test_queue_add_and_other_price_events():
    queue = QueuePosition(D("100"), D("1"), D("2"))
    queue.on_add(D("100"), D("3"))
    queue.on_add(D("101"), D("9"))
    assert queue.queue_behind == D("3")
    assert queue.on_cancel(D("101"), D("1")) == D("0")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"price": D("0")}, "price must be > 0"),
        ({"size": D("0")}, "size must be > 0"),
        ({"queue_ahead": D("-1")}, "queue sizes cannot be negative"),
        ({"queue_behind": D("-1")}, "queue sizes cannot be negative"),
        ({"power": 0.0}, "power must be > 0"),
    ],
)
def test_queue_position_validation(kwargs, message):
    base = {"price": D("100"), "size": D("1"), "queue_ahead": D("1")}
    with pytest.raises(ValueError, match=message):
        QueuePosition(**{**base, **kwargs})


def test_queue_event_value_errors():
    queue = QueuePosition(D("100"), D("1"), D("2"), queue_behind=D("1"))
    with pytest.raises(ValueError, match="trade size must be > 0"):
        queue.on_trade(D("100"), D("0"))
    with pytest.raises(ValueError, match="add size must be > 0"):
        queue.on_add(D("100"), D("0"))
    with pytest.raises(ValueError, match="cancel size must be > 0"):
        queue.on_cancel(D("100"), D("0"))
    with pytest.raises(ValueError, match="larger than the other resting size"):
        queue.on_cancel(D("100"), D("4"))
    with pytest.raises(ValueError, match="unknown cancel model"):
        queue.on_cancel(D("100"), D("1"), "optimistic")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- latency


def test_latency_is_deterministic_with_seed():
    first = LatencyModel(submit_ms=5, ack_ms=2, jitter_ms=3, seed=42)
    second = LatencyModel(submit_ms=5, ack_ms=2, jitter_ms=3, seed=42)
    a = [first.submit_delay() for _ in range(10)] + [first.ack_delay() for _ in range(5)]
    b = [second.submit_delay() for _ in range(10)] + [second.ack_delay() for _ in range(5)]
    assert a == b
    assert all(timedelta(milliseconds=5) <= d <= timedelta(milliseconds=8) for d in a[:10])
    assert all(timedelta(milliseconds=2) <= d <= timedelta(milliseconds=5) for d in a[10:])
    assert len(set(a[:10])) > 1
    first.reset()
    assert [first.submit_delay() for _ in range(10)] == a[:10]


def test_latency_without_jitter_is_exact():
    model = LatencyModel(submit_ms=D("1.5"), ack_ms=D("0.25"))
    assert model.submit_delay() == timedelta(microseconds=1500)
    assert model.ack_delay() == timedelta(microseconds=250)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"submit_ms": 1.0}, "not float"),
        ({"submit_ms": -1}, "submit_ms cannot be negative"),
        ({"submit_ms": 1, "ack_ms": D("-0.001")}, "ack_ms cannot be negative"),
        ({"submit_ms": 1, "jitter_ms": D("0.0005")}, "whole number of microseconds"),
    ],
)
def test_latency_validation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        LatencyModel(**kwargs)


# --------------------------------------------------------------------------- exchange rules

RULES = ExchangeRules(
    tick_size=D("0.01"), lot_size=D("0.001"), min_notional=D("10"), max_order_size=D("5")
)


def test_round_price_is_side_aware():
    assert RULES.round_price(D("100.237"), OrderSide.BUY) == D("100.23")
    assert RULES.round_price(D("100.231"), OrderSide.SELL) == D("100.24")
    assert RULES.round_price(D("100.237"), OrderSide.BUY, passive=False) == D("100.24")
    assert RULES.round_price(D("100.237"), OrderSide.SELL, passive=False) == D("100.23")
    assert RULES.round_price(D("100.25"), OrderSide.SELL) == D("100.25")


def test_round_price_errors():
    with pytest.raises(ValueError, match="price must be > 0"):
        RULES.round_price(D("0"), OrderSide.BUY)
    coarse = ExchangeRules(tick_size=D("1"), lot_size=D("1"))
    with pytest.raises(ValueError, match="rounds to zero"):
        coarse.round_price(D("0.5"), OrderSide.BUY)


def test_round_quantity_rounds_down_to_lot():
    assert RULES.round_quantity(D("1.23456")) == D("1.234")
    assert RULES.round_quantity(D("0.0009")) == D("0")
    with pytest.raises(ValueError, match="quantity cannot be negative"):
        RULES.round_quantity(D("-1"))


def test_validate_accepts_a_good_order():
    RULES.validate(D("100.25"), D("1.5"))


@pytest.mark.parametrize(
    ("price", "quantity", "message"),
    [
        ("0", "1", "price must be > 0"),
        ("100.005", "1", "not a multiple of tick size"),
        ("100", "0", "quantity must be > 0"),
        ("100", "1.0005", "not a multiple of lot size"),
        ("100", "6", "exceeds max order size"),
        ("1", "1", "below min notional"),
    ],
)
def test_validate_reasons(price, quantity, message):
    with pytest.raises(ValueError, match=message):
        RULES.validate(D(price), D(quantity))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"tick_size": D("0")}, "tick_size must be > 0"),
        ({"lot_size": D("0")}, "lot_size must be > 0"),
        ({"min_notional": D("-1")}, "min_notional cannot be negative"),
        ({"max_order_size": D("0")}, "max_order_size must be > 0"),
    ],
)
def test_exchange_rules_validation(kwargs, message):
    base = {"tick_size": D("0.01"), "lot_size": D("0.001")}
    with pytest.raises(ValueError, match=message):
        ExchangeRules(**{**base, **kwargs})


# --------------------------------------------------------------------------- simulator

FEES = ProportionalFeeModel(taker_bps=D("10"), maker_bps=D("2"))
SIM_RULES = ExchangeRules(tick_size=D("1"), lot_size=D("1"))


def test_market_order_taker_fee_is_notional_times_bps():
    sim = CexExecutionSimulator(SIM_RULES, FEES)
    fills = sim.market_order(lambda t: mid100_book(), OrderSide.BUY, D("5"), NOW)
    assert [(f.price, f.quantity, f.liquidity_level) for f in fills] == [
        (D("101"), D("1"), 0),
        (D("102"), D("4"), 1),
    ]
    assert [f.fee for f in fills] == [D("0.101"), D("0.408")]  # notional * 10 / 10000
    assert all(not f.is_maker for f in fills)
    assert all(f.timestamp == NOW and f.timestamp.tzinfo is not None for f in fills)
    assert fills[1].notional == D("408")


def test_latency_fills_against_the_later_worse_book():
    early = mid100_book()
    late = OrderBook.from_levels(lv(("99", "2")), lv(("105", "1"), ("106", "9")))
    seen: list[datetime] = []

    def book_at(t: datetime) -> OrderBook:
        seen.append(t)
        return early if t < NOW + timedelta(milliseconds=5) else late

    sim = CexExecutionSimulator(SIM_RULES, FEES, LatencyModel(submit_ms=5))
    fills = sim.market_order(book_at, OrderSide.BUY, D("2"), NOW)
    assert seen == [NOW + timedelta(milliseconds=5)]
    assert [(f.price, f.quantity) for f in fills] == [(D("105"), D("1")), (D("106"), D("1"))]
    assert all(f.timestamp == NOW + timedelta(milliseconds=5) for f in fills)
    assert all(f.timestamp.tzinfo is not None for f in fills)


def test_market_order_errors_and_empty_book():
    sim = CexExecutionSimulator(SIM_RULES, FEES)
    with pytest.raises(ValueError, match="timezone-aware"):
        sim.market_order(lambda t: mid100_book(), OrderSide.BUY, D("1"), datetime(2026, 1, 5))
    with pytest.raises(ValueError, match="not a multiple of lot size"):
        sim.market_order(lambda t: mid100_book(), OrderSide.BUY, D("1.5"), NOW)
    strict = CexExecutionSimulator(
        ExchangeRules(tick_size=D("1"), lot_size=D("1"), min_notional=D("1000")), FEES
    )
    with pytest.raises(ValueError, match="below min notional"):
        strict.market_order(lambda t: mid100_book(), OrderSide.BUY, D("1"), NOW)
    assert sim.market_order(lambda t: OrderBook(), OrderSide.BUY, D("1"), NOW) == []


def event(ms: int, kind: QueueEventKind, size: str, price: str = "99") -> QueueEvent:
    return QueueEvent(NOW + timedelta(milliseconds=ms), kind, D(price), D(size))


def test_limit_order_fills_only_after_queue_ahead_with_maker_fee():
    sim = CexExecutionSimulator(SIM_RULES, FEES)
    events = [
        event(1, QueueEventKind.TRADE, "3"),  # ahead 5 -> 2
        event(2, QueueEventKind.ADD, "4"),  # joins behind us
        event(3, QueueEventKind.CANCEL, "4"),  # pessimistic: all from behind
        event(4, QueueEventKind.TRADE, "1", price="100"),  # worse price: ignored
        event(5, QueueEventKind.TRADE, "3"),  # 2 ahead, then 1 fills us
        event(6, QueueEventKind.TRADE, "5"),  # last 1 fills us
        event(7, QueueEventKind.TRADE, "5"),  # order already done
    ]
    fills = sim.limit_order(OrderSide.BUY, D("99"), D("2"), NOW, queue_ahead=D("5"), events=events)
    assert [(f.price, f.quantity, f.timestamp) for f in fills] == [
        (D("99"), D("1"), NOW + timedelta(milliseconds=5)),
        (D("99"), D("1"), NOW + timedelta(milliseconds=6)),
    ]
    assert all(f.is_maker and f.liquidity_level == 0 for f in fills)
    assert all(f.fee == D("0.0198") for f in fills)  # 99 * 2 / 10000
    assert all(f.timestamp.tzinfo is not None for f in fills)


def test_limit_order_ignores_events_before_arrival():
    sim = CexExecutionSimulator(SIM_RULES, FEES, LatencyModel(submit_ms=5))
    events = [event(1, QueueEventKind.TRADE, "100"), event(6, QueueEventKind.TRADE, "3")]
    fills = sim.limit_order(OrderSide.BUY, D("99"), D("2"), NOW, queue_ahead=D("2"), events=events)
    assert [(f.quantity, f.timestamp) for f in fills] == [(D("1"), NOW + timedelta(milliseconds=6))]


def test_limit_order_cancel_model_changes_fill_timing():
    sim = CexExecutionSimulator(SIM_RULES, FEES)
    events = [
        event(1, QueueEventKind.ADD, "10"),
        event(2, QueueEventKind.CANCEL, "6"),
        event(3, QueueEventKind.TRADE, "5"),
        event(4, QueueEventKind.TRADE, "5"),
        event(5, QueueEventKind.TRADE, "5"),
    ]

    def first_fill(model: str) -> datetime:
        fills = sim.limit_order(
            OrderSide.BUY,
            D("99"),
            D("1"),
            NOW,
            queue_ahead=D("10"),
            events=events,
            model=model,  # type: ignore[arg-type]
        )
        return fills[0].timestamp

    assert first_fill("proportional") == NOW + timedelta(milliseconds=4)
    assert first_fill("pessimistic") == NOW + timedelta(milliseconds=5)


def test_limit_order_post_only_and_validation():
    sim = CexExecutionSimulator(SIM_RULES, FEES)
    book = mid100_book()
    with pytest.raises(ValueError, match="crosses the book"):
        sim.limit_order(
            OrderSide.BUY, D("101"), D("1"), NOW, queue_ahead=D("0"), events=[], book=book
        )
    with pytest.raises(ValueError, match="crosses the book"):
        sim.limit_order(
            OrderSide.SELL, D("99"), D("1"), NOW, queue_ahead=D("0"), events=[], book=book
        )
    assert (
        sim.limit_order(
            OrderSide.SELL, D("103"), D("1"), NOW, queue_ahead=D("0"), events=[], book=book
        )
        == []
    )
    assert (
        sim.limit_order(
            OrderSide.BUY, D("98"), D("1"), NOW, queue_ahead=D("0"), events=[], book=OrderBook()
        )
        == []
    )
    with pytest.raises(ValueError, match="not a multiple of tick size"):
        sim.limit_order(OrderSide.BUY, D("98.5"), D("1"), NOW, queue_ahead=D("0"), events=[])
    with pytest.raises(ValueError, match="timezone-aware"):
        sim.limit_order(
            OrderSide.BUY, D("98"), D("1"), datetime(2026, 1, 5), queue_ahead=D("0"), events=[]
        )


def test_limit_order_event_errors():
    sim = CexExecutionSimulator(SIM_RULES, FEES)
    naive = [QueueEvent(datetime(2026, 1, 5), QueueEventKind.TRADE, D("99"), D("1"))]
    with pytest.raises(ValueError, match="event timestamp must be timezone-aware"):
        sim.limit_order(OrderSide.BUY, D("99"), D("1"), NOW, queue_ahead=D("5"), events=naive)
    backwards = [event(5, QueueEventKind.TRADE, "1"), event(4, QueueEventKind.TRADE, "1")]
    with pytest.raises(ValueError, match="time order"):
        sim.limit_order(OrderSide.BUY, D("99"), D("1"), NOW, queue_ahead=D("5"), events=backwards)


def test_to_execution_fills_is_deterministic():
    instrument = InstrumentId(venue="PAPER", symbol="BTCUSDT")
    fills = [
        SimFill(D("101"), D("1"), D("0.101"), False, NOW, 0),
        SimFill(D("102"), D("4"), D("0.408"), False, NOW, 1),
    ]
    kwargs = {
        "client_order_id": "c-1",
        "venue_order_id": "v-1",
        "instrument_id": instrument,
        "side": OrderSide.BUY,
    }
    converted = to_execution_fills(fills, **kwargs)
    assert all(isinstance(fill, ExecutionFill) for fill in converted)
    assert [(f.price, f.quantity, f.fee) for f in converted] == [
        (D("101"), D("1"), D("0.101")),
        (D("102"), D("4"), D("0.408")),
    ]
    assert converted[0].fill_id != converted[1].fill_id
    assert [f.fill_id for f in to_execution_fills(fills, **kwargs)] == [
        f.fill_id for f in converted
    ]
    assert converted[0].instrument_id == instrument and converted[0].timestamp == NOW
