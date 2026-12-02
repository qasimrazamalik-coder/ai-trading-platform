"""Paper-trading loop: the full decision path against a broker, with durable state.

One ``step`` per bar (e.g. every 5 minutes for day trading, once a day for swing):

1. kill switch -> cancel pending entries, optionally flatten, stop;
2. account snapshot through a circuit breaker; any failure -> no new entries (fail closed);
3. reconcile stored positions with the broker; a mismatch -> no new entries, critical alert;
4. pending entries: fills become positions, stale orders are cancelled;
5. exits: working sells are settled (a partial fill keeps the rest of the position); then the
   exit manager on the latest bar; exits are market sells, tracked until the broker fills them
   (a short plan, unrestricted mode only, enters with a sell and exits with a buy to cover);
6. entries: signal -> research tasks for the analyst board -> pipeline -> patient limit order;
7. equity snapshot and a once-a-day summary alert.

Each closed trade stores its profit net of fees (from the pipeline's ``CostModel``) and a
cautious profit: both fills moved against the trade by the half-spread plus slippage, with
taker fees on both sides. Paper venues fill a limit as soon as price touches it, with no
queue, so judge a strategy on the cautious number.

Works with the deterministic ``PaperBroker`` (offline tests) or ``AlpacaPaperBroker``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import ROUND_DOWN, ROUND_UP, Decimal
from functools import partial

from quant_os_core.agents.board import AgentBoard, AnalystRole
from quant_os_core.agents.day_trading import Market, flatten_time, settlement_time
from quant_os_core.agents.exits import Bar, ExitManager, OpenPosition
from quant_os_core.agents.pipeline import EntryPipeline
from quant_os_core.agents.profit_engine import CostModel, VenueCost
from quant_os_core.agents.simulator import ExitPolicy
from quant_os_core.agents.trade_plan import TradePlan
from quant_os_core.backtesting.models import OrderSide, OrderStatus, OrderType
from quant_os_core.backtesting.slippage import BpsSlippageModel
from quant_os_core.execution.broker import ExecutionBroker
from quant_os_core.execution.models import (
    AccountSnapshot,
    BrokerOrderRequest,
    BrokerOrderState,
    ExecutionFill,
)
from quant_os_core.execution.sim_derivatives import SimDerivativesBroker
from quant_os_core.instruments import AssetClass, Instrument
from quant_os_core.ops.alerts import AlertSink
from quant_os_core.ops.ledger import Ledger, record_fill_safely
from quant_os_core.ops.orders import client_order_id, entry_order, exit_order, tick
from quant_os_core.ops.resilience import CircuitBreaker
from quant_os_core.ops.state import StateStore
from quant_os_core.ops.watchdogs import WatchContext, Watchdog, run_watchdogs
from quant_os_core.risk_engine import ClosedTrade, ExitReason, RiskContext, RiskPosition
from quant_os_core.shariah import CompanyFinancials, CryptoAsset, Destination, ShariahOrderContext

Signal = Callable[[str, Sequence[Bar]], TradePlan | None]
DEFAULT_REVIEW_ROLES = (
    AnalystRole.NEWS_SENTIMENT,
    AnalystRole.RISK_OFFICER,
    AnalystRole.BEAR_ADVOCATE,
)


_ZERO = Decimal("0")
_ONE = Decimal("1")
_BPS = Decimal("10000")
_FINAL = frozenset({OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED})
# Fill-id prefixes of closes the simulated broker makes by itself, and how the loop books them.
# A liquidation counts as a stop-out, so the stop-streak protections see it.
_FORCED_CLOSES = {"LIQ": ExitReason.STOP_LOSS, "EXPIRY": ExitReason.TIME}


def accrue_sim_carry(
    broker: SimDerivativesBroker, now: datetime, store: StateStore, report: StepReport
) -> list[tuple[ExecutionFill, ExitReason]]:
    """Run the simulated broker's ``accrue`` once: log each charge, return its forced closes.

    Every charge (funding, financing, borrow, roll, liquidation fee) becomes a ``carry`` event
    and a line in ``report.carry``. The returned fills are the closes the broker made by
    itself (liquidation or expiry), each with the exit reason to book it under. Errors from
    ``accrue`` propagate; the caller decides how to pause.
    """

    seen = len(broker.fills())
    charges = broker.accrue(now)
    for charge in charges:
        line = (
            f"{charge.kind} {charge.symbol} {charge.amount:+} "
            f"({charge.at.astimezone(UTC).date().isoformat()})"
        )
        report.carry.append(line)
        store.log("info", "carry", line)
    forced = []
    for fill in broker.fills()[seen:]:
        prefix = fill.client_order_id.split("-", 1)[0]
        if prefix in _FORCED_CLOSES:
            forced.append((fill, _FORCED_CLOSES[prefix]))
    return forced


def _carry_key(position_id: str) -> str:
    return f"carry_booked:{position_id}"


def _entry_fill_key(symbol: str) -> str:
    return f"entry_fill:{symbol}"


def _exit_key(symbol: str) -> str:
    """The working exit order for a symbol: JSON with its id, time, reason and trigger."""

    return f"exit_order:{symbol}"


def _stop_key(symbol: str) -> str:
    """The protective stop resting at the broker: JSON with its id, stop price and quantity."""

    return f"stop_order:{symbol}"


def _exit_seq_key(symbol: str) -> str:
    """How many sells were ever sent for a symbol; makes every exit order id unique."""

    return f"exit_seq:{symbol}"


@dataclass(frozen=True, slots=True)
class TradeResult:
    """Profit of one closed lot, as fractions of the money put in."""

    profit_ratio: Decimal  # actual fills, net of fees on both sides
    cautious_profit_ratio: Decimal  # fills moved by spread + slippage, taker fees both sides
    fees: Decimal  # money


def trade_result(
    entry: Decimal,
    exit_price: Decimal,
    quantity: Decimal,
    venue: VenueCost | None,
    *,
    maker_entry: bool,
    short: bool = False,
) -> TradeResult:
    """Net and cautious profit of a long lot bought at ``entry`` and sold at ``exit_price``.

    Entries are resting limits (maker fee when ``maker_entry``); exits are market sells (taker
    fee). The cautious figure assumes neither fill got any help: both cross the spread, slip,
    and pay the taker fee. Without a venue cost the fees and the cut are zero. ``short`` is a
    lot sold at ``entry`` and bought back at ``exit_price``; see ``_short_trade_result``.
    """

    if short:
        return _short_trade_result(entry, exit_price, quantity, venue, maker_entry=maker_entry)
    if venue is None:
        gross = exit_price / entry - _ONE
        return TradeResult(gross, gross, _ZERO)
    entry_fee = venue.maker_fee if maker_entry else venue.taker_fee
    exit_fee = venue.taker_fee + venue.sell_fee
    paid = entry * (_ONE + entry_fee)
    received = exit_price * (_ONE - exit_fee)
    cut = BpsSlippageModel(
        fixed_bps=venue.slippage * _BPS, half_spread_bps=venue.half_spread * _BPS
    )
    worse_entry = cut.adjust(
        reference_price=entry, side=OrderSide.BUY, quantity=quantity, bar_volume=_ZERO
    )
    worse_exit = cut.adjust(
        reference_price=exit_price, side=OrderSide.SELL, quantity=quantity, bar_volume=_ZERO
    )
    cautious = (worse_exit * (_ONE - exit_fee)) / (worse_entry * (_ONE + venue.taker_fee)) - _ONE
    fees = quantity * (entry * entry_fee + exit_price * exit_fee)
    return TradeResult(received / paid - _ONE, cautious, fees)


def _short_trade_result(
    entry: Decimal,
    exit_price: Decimal,
    quantity: Decimal,
    venue: VenueCost | None,
    *,
    maker_entry: bool,
) -> TradeResult:
    """A short lot: sold at ``entry`` (the sell fee applies), bought back at ``exit_price``.

    Profit is a fraction of the entry notional. Carry (borrow, funding) is not in it: the
    simulated broker books carry as separate cash charges, logged by the loop.
    """

    if venue is None:
        gross = _ONE - exit_price / entry
        return TradeResult(gross, gross, _ZERO)
    entry_fee = (venue.maker_fee if maker_entry else venue.taker_fee) + venue.sell_fee
    proceeds = entry * (_ONE - entry_fee)
    cost = exit_price * (_ONE + venue.taker_fee)
    cut = BpsSlippageModel(
        fixed_bps=venue.slippage * _BPS, half_spread_bps=venue.half_spread * _BPS
    )
    worse_entry = cut.adjust(
        reference_price=entry, side=OrderSide.SELL, quantity=quantity, bar_volume=_ZERO
    )
    worse_exit = cut.adjust(
        reference_price=exit_price, side=OrderSide.BUY, quantity=quantity, bar_volume=_ZERO
    )
    worse_proceeds = worse_entry * (_ONE - venue.taker_fee - venue.sell_fee)
    cautious = (worse_proceeds - worse_exit * (_ONE + venue.taker_fee)) / entry
    fees = quantity * (entry * entry_fee + exit_price * venue.taker_fee)
    return TradeResult((proceeds - cost) / entry, cautious, fees)


def _sign(plan: TradePlan) -> Decimal:
    """+1 for a long, -1 for a short: the broker books a short as a negative quantity."""

    return -_ONE if plan.is_short else _ONE


@dataclass(frozen=True, slots=True)
class UniverseItem:
    instrument: Instrument
    financials: CompanyFinancials | None = None
    crypto_asset: CryptoAsset | None = None
    market: Market = Market.US


@dataclass(slots=True)
class StepReport:
    time: datetime
    killed: bool = False
    unknown_state: bool = False
    entries_submitted: list[str] = field(default_factory=list)
    fills: list[str] = field(default_factory=list)
    exits: list[str] = field(default_factory=list)
    blocked: dict[str, str] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)
    carry: list[str] = field(default_factory=list)  # simulated broker charges booked this step


@dataclass(slots=True)
class PaperTrader:
    broker: ExecutionBroker
    store: StateStore
    pipeline: EntryPipeline
    universe: Mapping[str, UniverseItem]
    signal: Signal
    alerts: AlertSink
    exit_policy: ExitPolicy = field(default_factory=ExitPolicy)
    board: AgentBoard | None = None
    review_roles: tuple[AnalystRole, ...] = DEFAULT_REVIEW_ROLES
    pending_timeout: timedelta = timedelta(minutes=30)
    flatten_on_kill: bool = True
    quantity_tolerance: Decimal = Decimal("0.000001")
    broker_breaker: CircuitBreaker = field(
        default_factory=lambda: CircuitBreaker("broker", failure_threshold=3)
    )
    ledger: Ledger | None = None  # trade and fee ledger; fills are recorded automatically
    watchdogs: Sequence[Watchdog] = ()  # rule-based checks each step; see ops.watchdogs
    # Asset classes that get a stop order resting at the broker (protects positions while the
    # loop is down). Alpaca supports plain stops for stocks and ETFs, not for crypto.
    broker_stops: frozenset[AssetClass] = frozenset()
    # Where this trader's orders go, as the Shariah gate sees it (SIM_PAPER for unrestricted).
    destination: Destination = Destination.BROKER_PAPER
    _exits: ExitManager = field(default_factory=ExitManager)

    # ---- helpers ----------------------------------------------------------------------
    def _alert(self, level: str, title: str, message: str, report: StepReport) -> None:
        self.store.log(level, "loop", f"{title}: {message}")
        if level != "info":
            report.issues.append(f"{title}: {message}")
        self.alerts.send(level, title, message)

    def _account(self, report: StepReport) -> AccountSnapshot | None:
        try:
            return self.broker_breaker.call(self.broker.account)
        except Exception as exc:
            self._alert("critical", "broker unavailable", repr(exc), report)
            report.unknown_state = True
            return None

    @property
    def _costs(self) -> CostModel:
        return self.pipeline.cost_model or CostModel()

    def _venue(self, asset: AssetClass) -> VenueCost | None:
        return self._costs.costs.get(asset)

    def _reconcile(
        self,
        account: AccountSnapshot,
        report: StepReport,
        in_flight: Mapping[str, Decimal] | None = None,
    ) -> set[str]:
        """Symbols whose quantity differs between the bot and the broker.

        ``in_flight`` adjusts the bot's side for orders still working: shares already bought by
        a partly filled entry count as held (positive), shares already sold by a partly filled
        exit count as gone (negative). Quantities are signed as the broker books them: a short
        is negative, and its in-flight amounts arrive already signed.
        """

        broker_qty = {p.instrument_id.symbol: p.quantity for p in account.positions}
        mismatched: set[str] = set()
        stored = {
            s.position.plan.symbol: _sign(s.position.plan) * s.position.quantity
            for s in self.store.open_positions()
        }
        for symbol, quantity in (in_flight or {}).items():
            stored[symbol] = stored.get(symbol, _ZERO) + quantity
        for symbol in set(broker_qty) | set(stored):
            ours, theirs = stored.get(symbol, Decimal("0")), broker_qty.get(symbol, Decimal("0"))
            if abs(ours - theirs) > self.quantity_tolerance:
                mismatched.add(symbol)
                self._alert(
                    "critical",
                    "position mismatch",
                    f"{symbol}: bot thinks {ours}, broker has {theirs}; new entries paused",
                    report,
                )
        report.unknown_state = report.unknown_state or bool(mismatched)
        return mismatched

    def _fill_price(self, state: BrokerOrderState, plan: TradePlan) -> Decimal:
        if state.average_fill_price is not None:
            return state.average_fill_price
        self.store.log(
            "warning",
            "loop",
            f"{state.client_order_id}: broker gave no fill price; using planned {plan.entry_price}",
        )
        return plan.entry_price

    def _open(
        self, plan: TradePlan, state: BrokerOrderState, now: datetime, report: StepReport
    ) -> None:
        """A filled (or partly filled) entry becomes a stored position."""

        universe = self.universe.get(plan.symbol)
        if universe is None:
            self._alert(
                "critical", "unknown symbol", f"{plan.symbol} filled outside universe", report
            )
            return
        quantity, price = state.filled_quantity, self._fill_price(state, plan)
        asset = universe.instrument.asset_class
        strict = not self.pipeline.shariah.profile.allow_pre_settlement_resale
        position = OpenPosition(
            plan,
            quantity,
            now,
            rules=self.exit_policy.rules,
            trail_fraction=self.exit_policy.trail_fraction,
            max_holding=self.exit_policy.max_holding,
            flatten_at=(
                flatten_time(asset, now, market=universe.market)
                if self.exit_policy.flatten_before_close
                else None
            ),
            earliest_exit=(settlement_time(asset, now, market=universe.market) if strict else None),
        )
        # Profit is measured from the price actually paid, not the planned entry. The key is
        # written before the position so a stored position never lacks its entry price.
        self.store.set_value(_entry_fill_key(plan.symbol), str(price))
        self.store.save_position(position, asset.value)
        report.fills.append(plan.symbol)
        if plan.is_short:
            # The ledger books owned lots only (it refuses a sell it holds no lot for); a short
            # lives in the simulated broker's book, which keeps its own fills.
            self._alert(
                "info", "filled", f"SELL {quantity} {plan.symbol} @ {price} (short)", report
            )
            return
        venue = self._venue(asset)
        rate = _ZERO
        if venue is not None:
            rate = venue.taker_fee  # limits priced at the last trade usually fill at once
        record_fill_safely(
            self.ledger,
            self.store.log,
            now,
            plan.symbol,
            "buy",
            quantity,
            price,
            fee=quantity * price * rate,
        )
        self._alert("info", "filled", f"BUY {quantity} {plan.symbol} @ {price}", report)

    def _cancel_order(self, cid: str, report: StepReport) -> BrokerOrderState | None:
        """Cancel a working order. ``None`` means the cancel failed: keep tracking, retry later."""

        try:
            return self.broker.cancel(cid)
        except Exception as exc:
            self._alert("warning", "cancel failed", f"{cid}: {exc!r}", report)
            return None

    def _refresh_pending(self, now: datetime, report: StepReport) -> dict[str, Decimal]:
        """Turn fills into positions; returns quantities bought by orders still working.

        The quantities are signed: what a short entry has already sold counts as negative.
        """

        working: dict[str, Decimal] = {}
        for item in self.store.pending():
            cid, plan = item["client_order_id"], item["plan"]
            try:
                state = self.broker_breaker.call(partial(self.broker.order, cid))
            except Exception as exc:
                self._alert("warning", "order lookup failed", f"{cid}: {exc!r}", report)
                continue
            if state is None:
                self.store.remove_pending(cid)
                continue
            if state.status is OrderStatus.FILLED:
                self._open(plan, state, now, report)
                self.store.remove_pending(cid)
            elif state.status in {OrderStatus.CANCELLED, OrderStatus.REJECTED}:
                if state.filled_quantity > 0:  # cancelled after a partial fill: keep the part
                    self._open(plan, state, now, report)
                self.store.remove_pending(cid)
            elif now - item["submitted"] >= self.pending_timeout:
                final = self._cancel_order(cid, report)
                # Cancel failed, or the broker cancels asynchronously (Alpaca's pending_cancel):
                # the order may still buy, so keep tracking it and count what it bought.
                if final is None or final.status not in _FINAL:
                    bought = (final or state).filled_quantity
                    if bought > 0:
                        working[plan.symbol] = working.get(plan.symbol, _ZERO) + (
                            _sign(plan) * bought
                        )
                    continue
                if final.filled_quantity > 0:  # the shares already bought are ours
                    self._open(plan, final, now, report)
                self.store.remove_pending(cid)
                self.store.log("info", "loop", f"cancelled stale entry {cid}")
            elif state.filled_quantity > 0:
                working[plan.symbol] = working.get(plan.symbol, Decimal("0")) + (
                    _sign(plan) * state.filled_quantity
                )
        return working

    def _close(
        self,
        position: OpenPosition,
        price: Decimal,
        trade: ClosedTrade,
        now: datetime,
        report: StepReport,
    ) -> None:
        """Send a market sell for the whole position and track it until the broker fills it."""

        symbol = position.plan.symbol
        item = self.universe.get(symbol)
        if item is None:
            self._alert("critical", "unknown symbol", symbol, report)
            return
        if self.store.get_value(_exit_key(symbol)):  # a sell is already working
            return
        if not self._cancel_stop(position, item, now, report):
            self._alert(
                "warning",
                "exit waiting",
                f"{symbol}: the broker stop is not cancelled yet; market sell held",
                report,
            )
            return
        if not self._holds(symbol):  # the broker stop sold everything first
            return
        side = OrderSide.BUY if position.plan.is_short else OrderSide.SELL  # a short covers
        request = exit_order(
            symbol, item.instrument.instrument_id, position.quantity, trade.exit_time, side
        )
        # Every sell gets its own id: the minute-based id repeats when a later position exits on
        # the same bar, and a broker would hand back the old, filled order for it.
        seq = int(self.store.get_value(_exit_seq_key(symbol)) or 0) + 1
        request = request.model_copy(update={"client_order_id": f"{request.client_order_id}-{seq}"})
        pending = {
            "cid": request.client_order_id,
            "submitted": now.isoformat(),
            "exit_time": trade.exit_time.isoformat(),
            "reason": trade.exit_reason.value,
            "trigger": str(price),
        }
        # Recorded before the submit: a submit that times out may still have placed the order,
        # so the sell stays tracked and no second sell goes out. If the broker turns out to have
        # no such order, the next step clears this and the exit fires again.
        self.store.set_value(_exit_seq_key(symbol), str(seq))
        self.store.set_value(_exit_key(symbol), json.dumps(pending))
        try:
            state = self.broker_breaker.call(lambda: self.broker.submit(request))
        except Exception as exc:
            self._alert("critical", "exit failed", f"{symbol}: {exc!r}; tracking it", report)
            return
        if state.status not in _FINAL:  # a market order not reported filled yet: look once more
            try:
                later = self.broker_breaker.call(
                    partial(self.broker.order, request.client_order_id)
                )
            except Exception as exc:
                self.store.log("warning", "loop", f"exit fill lookup failed: {exc!r}")
                later = None
            if later is not None:
                state = later
        self._settle_exit(position, item, pending, state, now, report)

    def _refresh_exits(self, now: datetime, report: StepReport) -> dict[str, Decimal]:
        """Settle working sells; returns quantities already sold by sells still working.

        Signed like the position: what a working cover has bought back counts as negative,
        so subtracting it from the bot's (negative) short quantity shrinks the short.
        """

        sold: dict[str, Decimal] = {}
        for stored in self.store.open_positions():
            symbol = stored.position.plan.symbol
            raw = self.store.get_value(_exit_key(symbol))
            if not raw:
                continue
            item = self.universe.get(symbol)
            if item is None:
                self._alert("critical", "unknown symbol", symbol, report)
                continue
            pending = json.loads(raw)
            try:
                state = self.broker_breaker.call(partial(self.broker.order, pending["cid"]))
            except Exception as exc:
                self._alert("warning", "order lookup failed", f"{pending['cid']}: {exc!r}", report)
                continue
            if state is None:  # the broker has no such order: nothing was sold
                self.store.set_value(_exit_key(symbol), "")
                self._alert("warning", "exit order unknown", f"{symbol}: {pending['cid']}", report)
                continue
            working = self._settle_exit(stored.position, item, pending, state, now, report)
            if working > 0:
                sold[symbol] = _sign(stored.position.plan) * working
        return sold

    def _settle_exit(
        self,
        position: OpenPosition,
        item: UniverseItem,
        pending: Mapping[str, str],
        state: BrokerOrderState,
        now: datetime,
        report: StepReport,
    ) -> Decimal:
        """Book what a sell has filled. Returns the quantity sold by a sell still working.

        The working-exit key is cleared before the sale is booked: a crash in between leaves a
        position larger than the broker's, which the next reconcile reports, rather than
        booking the same sale twice.
        """

        symbol = position.plan.symbol
        if state.status is OrderStatus.FILLED:
            self.store.set_value(_exit_key(symbol), "")
            sold = min(state.filled_quantity, position.quantity) or position.quantity
            self._finish_exit(position, item, pending, sold, state, report)
            return _ZERO
        if state.status in {OrderStatus.CANCELLED, OrderStatus.REJECTED}:
            self.store.set_value(_exit_key(symbol), "")
            if state.filled_quantity > 0:
                sold = min(state.filled_quantity, position.quantity)
                self._finish_exit(position, item, pending, sold, state, report)
                if self.store.get_value(_entry_fill_key(symbol)):  # some shares are still held
                    self._alert(
                        "warning",
                        "exit partly filled",
                        f"{symbol}: sold {sold}, kept {position.quantity}; it exits again on "
                        "the next signal",
                        report,
                    )
            else:
                self._alert(
                    "critical",
                    "exit not filled",
                    f"{symbol}: sell {state.status.value}; position kept, exit retried",
                    report,
                )
            return _ZERO
        if now - datetime.fromisoformat(pending["submitted"]) >= self.pending_timeout:
            final = self._cancel_order(pending["cid"], report)
            if final is not None and final.status in _FINAL:
                return self._settle_exit(position, item, pending, final, now, report)
            return (final or state).filled_quantity
        return state.filled_quantity

    def _finish_exit(
        self,
        position: OpenPosition,
        item: UniverseItem,
        pending: Mapping[str, str],
        quantity: Decimal,
        state: BrokerOrderState,
        report: StepReport,
    ) -> None:
        """Record a filled sell of ``quantity``; the rest of the position, if any, stays open."""

        symbol = position.plan.symbol
        trigger = Decimal(pending["trigger"])
        when = datetime.fromisoformat(pending.get("exit_time") or pending["submitted"])
        reason = ExitReason(pending["reason"])
        fill = state.average_fill_price
        if fill is None:
            self.store.log(
                "warning", "loop", f"exit fill price for {symbol} unknown; using {trigger}"
            )
            fill = trigger
        asset = item.instrument.asset_class
        venue = self._venue(asset)
        key = _entry_fill_key(symbol)
        entry = Decimal(self.store.get_value(key) or position.plan.entry_price)
        short = position.plan.is_short
        result = trade_result(entry, fill, quantity, venue, maker_entry=False, short=short)
        if not short:  # the ledger books owned lots only (see ``_open``)
            record_fill_safely(
                self.ledger,
                self.store.log,
                when,
                symbol,
                "sell",
                quantity,
                fill,
                fee=quantity * fill * (venue.taker_fee + venue.sell_fee) if venue else _ZERO,
            )
        # A position sold in parts writes one row per part, all with the same position id;
        # ``StateStore.closed_trades`` merges them back into one trade.
        position_id = f"{symbol}@{position.entry_time.isoformat()}"
        profit_ratio, cautious = result.profit_ratio, result.cautious_profit_ratio
        carry = self._unbooked_carry(position, position_id)
        if carry is not None and entry * quantity > 0:  # carry is part of the trade's result
            profit_ratio += carry / (entry * quantity)
            cautious += carry / (entry * quantity)
        closed = ClosedTrade(symbol, when, profit_ratio, reason)
        self.store.record_close(
            closed,
            quantity,
            entry,
            fill,
            cautious_profit_ratio=cautious,
            fees=result.fees,
            planned_entry=position.plan.entry_price,
            planned_exit=trigger,
            confidence=position.plan.confidence,
            position_id=position_id,
            carry=carry,
        )
        remaining = position.quantity - quantity
        if remaining > self.quantity_tolerance:
            position.quantity = remaining
            self.store.save_position(position, asset.value)
            if carry is not None:  # the next part pays only carry booked after this one
                booked = Decimal(self.store.get_value(_carry_key(position_id)) or "0")
                self.store.set_value(_carry_key(position_id), str(booked + carry))
        else:
            self.store.remove_position(symbol)
            self.store.set_value(key, "")
            self.store.set_value(_carry_key(position_id), "")
            if self.board is not None:  # grade the analysts on the whole position
                whole = next(
                    (
                        trade.profit_ratio
                        for trade in reversed(self.store.closed_positions(50))
                        if trade.symbol == symbol
                    ),
                    result.profit_ratio,
                )
                self.board.grade_trade(symbol, position.entry_time, whole)
        report.exits.append(symbol)
        after = "after fees" if carry is None else f"after fees and carry {carry:+.2f}"
        self._alert(
            "info" if profit_ratio >= 0 else "warning",
            "closed",
            f"{'BUY to cover' if short else 'SELL'} {quantity} {symbol} @ {fill} "
            f"({profit_ratio:+.2%} {after}, cautious {cautious:+.2%}, {reason.value})",
            report,
        )

    def _unbooked_carry(self, position: OpenPosition, position_id: str) -> Decimal | None:
        """Carry this position paid that no earlier part of it was charged with.

        Unrestricted only (``None`` on other brokers): every charge the simulated book booked
        for the symbol since the entry, including the settlement at the closing fill and a
        liquidation fee, minus what earlier partial exits already took.
        """

        broker = self.broker
        if not isinstance(broker, SimDerivativesBroker):
            return None
        symbol = position.plan.symbol
        total = sum(
            (
                charge.amount
                for charge in broker.carry_charges()
                if charge.symbol == symbol and charge.at >= position.entry_time
            ),
            _ZERO,
        )
        booked = Decimal(self.store.get_value(_carry_key(position_id)) or "0")
        return total - booked

    # ---- protective stops resting at the broker ---------------------------------------
    def _holds(self, symbol: str) -> bool:
        return any(s.position.plan.symbol == symbol for s in self.store.open_positions())

    def _wants_broker_stop(self, position: OpenPosition, asset: AssetClass, now: datetime) -> bool:
        """Only for chosen asset classes, and never before settlement on the strict profile."""

        if asset not in self.broker_stops:
            return False
        return position.earliest_exit is None or now >= position.earliest_exit

    def _settle_stop(
        self,
        position: OpenPosition,
        item: UniverseItem,
        stop: Mapping[str, str],
        state: BrokerOrderState,
        now: datetime,
        report: StepReport,
    ) -> Decimal:
        """Book what a broker stop sold. Returns the quantity sold by a stop still working."""

        if state.status not in _FINAL:
            return state.filled_quantity
        symbol = position.plan.symbol
        self.store.set_value(_stop_key(symbol), "")  # cleared first, as for market sells
        filled = state.filled_quantity
        if state.status is OrderStatus.FILLED and filled <= 0:  # filled, size not reported
            filled = Decimal(stop["quantity"])
        if filled > 0:
            # Booked at the step's time: the broker's updated_at is the lookup time, later than
            # ``now``, and the protections ignore trades after ``now`` (no cooldown otherwise).
            pending = {
                "cid": stop["cid"],
                "submitted": now.isoformat(),
                "exit_time": now.isoformat(),
                "reason": ExitReason.STOP_LOSS.value,
                "trigger": stop["stop"],
            }
            sold = min(filled, position.quantity)
            self._finish_exit(position, item, pending, sold, state, report)
        return _ZERO

    def _refresh_stops(self, now: datetime, report: StepReport) -> dict[str, Decimal]:
        """Book broker stops that fired; returns quantities sold by stops still working."""

        sold: dict[str, Decimal] = {}
        for stored in self.store.open_positions():
            symbol = stored.position.plan.symbol
            raw = self.store.get_value(_stop_key(symbol))
            item = self.universe.get(symbol)
            if not raw or item is None:
                continue
            stop = json.loads(raw)
            try:
                state = self.broker_breaker.call(partial(self.broker.order, stop["cid"]))
            except Exception as exc:
                self._alert("warning", "order lookup failed", f"{stop['cid']}: {exc!r}", report)
                continue
            if state is None:  # never reached the broker; placed again below
                self.store.set_value(_stop_key(symbol), "")
                continue
            working = self._settle_stop(stored.position, item, stop, state, now, report)
            if working > 0:
                sold[symbol] = _sign(stored.position.plan) * working  # signed as in exits
        return sold

    def _cancel_stop(
        self, position: OpenPosition, item: UniverseItem, now: datetime, report: StepReport
    ) -> bool:
        """True when no broker stop can still sell this position (none, or cancelled for good).

        A market sell must not go out while a stop for the same shares may still fire: the two
        together would sell shares the bot no longer owns.
        """

        symbol = position.plan.symbol
        raw = self.store.get_value(_stop_key(symbol))
        if not raw:
            return True
        stop = json.loads(raw)
        final = self._cancel_order(stop["cid"], report)
        if final is None:  # the cancel failed; the broker may simply not have the order
            try:
                final = self.broker_breaker.call(partial(self.broker.order, stop["cid"]))
            except Exception:
                return False
            if final is None:
                self.store.set_value(_stop_key(symbol), "")
                return True
        if final.status not in _FINAL:
            return False
        self._settle_stop(position, item, stop, final, now, report)
        return True

    def _place_stops(
        self,
        now: datetime,
        report: StepReport,
        held: Mapping[str, Decimal],
        mismatched: set[str],
    ) -> None:
        """Keep a stop sell at the broker for each position, at the position's current stop.

        It protects the position while the loop is down. A trailed-up stop or a smaller
        position replaces the order (cancel first, then a new one). The stop never covers more
        than the broker holds (``held``, from this step's snapshot), and no stop is placed or
        changed for a symbol whose quantity is in dispute: either could sell shares the bot
        does not own. Stocks and ETFs get whole shares only, because Alpaca keeps a fractional
        order for one day at most; the fraction is left to the loop's own stop. A short gets
        the mirror image: a buy stop above the price, which only ever moves down.
        """

        for stored in self.store.open_positions():
            position = stored.position
            symbol = position.plan.symbol
            item = self.universe.get(symbol)
            if item is None or symbol in mismatched or self.store.get_value(_exit_key(symbol)):
                continue
            asset = item.instrument.asset_class
            if not self._wants_broker_stop(position, asset, now):
                continue
            short = position.plan.is_short
            # Held in the position's own direction only: a short is negative at the broker.
            quantity = min(position.quantity, _sign(position.plan) * held.get(symbol, _ZERO))
            if asset in {AssetClass.EQUITY, AssetClass.ETF}:
                quantity = quantity.to_integral_value(rounding=ROUND_DOWN)
            if quantity <= 0:
                continue
            stop_price = position.stop.quantize(
                tick(position.stop), rounding=ROUND_UP if short else ROUND_DOWN
            )
            raw = self.store.get_value(_stop_key(symbol))
            if raw:
                current = json.loads(raw)
                same_size = Decimal(current["quantity"]) == quantity
                resting = Decimal(current["stop"])
                unchanged = resting <= stop_price if short else resting >= stop_price
                if unchanged and same_size:
                    continue
                if not self._cancel_stop(position, item, now, report) or not self._holds(symbol):
                    continue
            side = OrderSide.BUY if short else OrderSide.SELL
            seq = int(self.store.get_value(_exit_seq_key(symbol)) or 0) + 1
            request = BrokerOrderRequest(
                client_order_id=f"{client_order_id(symbol, side, now)}-stop-{seq}",
                instrument_id=item.instrument.instrument_id,
                side=side,
                quantity=quantity,
                order_type=OrderType.STOP,
                stop_price=stop_price,
            )
            record = {
                "cid": request.client_order_id,
                "stop": str(stop_price),
                "quantity": str(quantity),
            }
            self.store.set_value(_exit_seq_key(symbol), str(seq))
            self.store.set_value(_stop_key(symbol), json.dumps(record))  # before the submit
            try:
                self.broker_breaker.call(partial(self.broker.submit, request))
            except Exception as exc:
                self._alert("warning", "stop not placed", f"{symbol}: {exc!r}", report)

    # ---- the step ---------------------------------------------------------------------
    def step(self, now: datetime, bars: Mapping[str, Sequence[Bar]]) -> StepReport:
        report = StepReport(now)
        # Unrestricted only: carry, roll, expiry and liquidation on the simulated book, after
        # the bar's marks (run_paper feeds them before the step) and before any equity is read.
        self._accrue_carry(now, report)
        if self.store.kill_switch_on():
            report.killed = True
            for item in self.store.pending():
                cid = item["client_order_id"]
                final = self._cancel_order(cid, report)
                if final is None:  # retried on the next step; drop it only if the broker has none
                    try:
                        if self.broker.order(cid) is None:
                            self.store.remove_pending(cid)
                    except Exception as exc:
                        self._alert("warning", "order lookup failed", f"{cid}: {exc!r}", report)
                    continue
                if final.status not in _FINAL:  # cancel still in progress: check next step
                    continue
                if final.filled_quantity > 0:  # the part already bought is flattened below
                    self._open(item["plan"], final, now, report)
                self.store.remove_pending(cid)
            if self.flatten_on_kill:
                self._refresh_stops(now, report)
                self._refresh_exits(now, report)
                for stored in self.store.open_positions():
                    series = bars.get(stored.position.plan.symbol) or ()
                    price = series[-1].close if series else stored.position.plan.entry_price
                    trade = ClosedTrade(
                        stored.position.plan.symbol, now, Decimal("0"), ExitReason.SIGNAL
                    )
                    self._close(stored.position, price, trade, now, report)
            return report

        account = self._account(report)
        if account is None:
            return report
        in_flight = self._refresh_pending(now, report)
        for symbol, sold in self._refresh_stops(now, report).items():
            in_flight[symbol] = in_flight.get(symbol, _ZERO) - sold
        for symbol, sold in self._refresh_exits(now, report).items():
            in_flight[symbol] = in_flight.get(symbol, _ZERO) - sold
        # Compare with a snapshot taken after the order lookups: an order that filled in between
        # would otherwise look like a mismatch for one step.
        account = self._account(report)
        if account is None:
            return report
        mismatched = self._reconcile(account, report, in_flight)
        paused = self._watch(now, report)
        healthy = not mismatched and not paused

        for stored in self.store.open_positions():
            position = stored.position
            series = bars.get(position.plan.symbol) or ()
            if not series:
                continue
            closes = tuple(b.close for b in series)
            event = self._exits.on_bar(position, series[-1], closes)
            # Exits still run for positions the broker agrees on: a known stop must fire.
            if event is not None and position.plan.symbol not in mismatched:
                self._close(position, event.price, event.trade, now, report)
            else:
                self.store.save_position(position, stored.asset_class)  # persist trailed stop

        if healthy and self.broker_breaker.healthy and not report.unknown_state:
            self._entries(now, bars, report)
            self._refresh_pending(now, report)  # instant fills become positions now
        if self.broker_stops and self.broker_breaker.healthy and not report.unknown_state:
            snapshot = self._account(report)
            if snapshot is not None:
                held = {p.instrument_id.symbol: p.quantity for p in snapshot.positions}
                self._place_stops(now, report, held, mismatched)

        refreshed = self._account(report)
        if refreshed is not None:
            self.store.record_equity(now, refreshed.equity, refreshed.cash)
            self._daily_summary(now, refreshed, report)
        return report

    # ---- carry on the simulated book (unrestricted mode) -------------------------------
    def _accrue_carry(self, now: datetime, report: StepReport) -> None:
        """Run the simulated broker's ``accrue`` once and record what it did.

        Every charge (funding, financing, borrow, roll, liquidation fee) becomes a ``carry``
        event and a line in ``report.carry``. A position the broker closed by itself
        (liquidation or expiry) is booked as a closed trade and dropped from the bot's
        records, so the next reconcile does not mistake it for a mismatch. Other brokers
        (halal and conventional modes) have no carry and are left alone.
        """

        broker = self.broker
        if not isinstance(broker, SimDerivativesBroker):
            return
        try:
            forced = accrue_sim_carry(broker, now, self.store, report)
        except Exception as exc:
            self._alert("critical", "carry failed", f"{exc!r}; new entries paused", report)
            report.unknown_state = True
            return
        for fill, reason in forced:
            self._forced_close(fill, reason, now, report)

    def _forced_close(
        self, fill: ExecutionFill, reason: ExitReason, now: datetime, report: StepReport
    ) -> None:
        """Book a broker-initiated close (liquidation or expiry) against the bot's position."""

        symbol = fill.instrument_id.symbol
        what = "liquidated" if reason is ExitReason.STOP_LOSS else "expired"
        stored = next(
            (s for s in self.store.open_positions() if s.position.plan.symbol == symbol), None
        )
        item = self.universe.get(symbol)
        if stored is None or item is None:
            self._alert(
                "critical", what, f"{symbol}: broker closed {fill.quantity} @ {fill.price}", report
            )
            return
        # The broker cancelled the symbol's resting orders; the bot stops tracking them.
        self.store.set_value(_exit_key(symbol), "")
        self.store.set_value(_stop_key(symbol), "")
        pending = {
            "cid": fill.client_order_id,
            "submitted": now.isoformat(),
            "exit_time": now.isoformat(),
            "reason": reason.value,
            "trigger": str(fill.price),
        }
        state = BrokerOrderState(
            client_order_id=fill.client_order_id,
            venue_order_id=fill.venue_order_id,
            instrument_id=fill.instrument_id,
            status=OrderStatus.FILLED,
            submitted_quantity=fill.quantity,
            filled_quantity=fill.quantity,
            average_fill_price=fill.price,
            updated_at=now,
        )
        # The broker is flat in this symbol now: the whole stored position is gone.
        self._finish_exit(stored.position, item, pending, stored.position.quantity, state, report)
        self._alert(
            "critical",
            what,
            f"{symbol}: the simulated broker closed {fill.quantity} @ {fill.price} by itself",
            report,
        )

    def _tracked_order_ids(self) -> frozenset[str]:
        ids = {item["client_order_id"] for item in self.store.pending()}
        for stored in self.store.open_positions():
            for key in (_exit_key, _stop_key):
                raw = self.store.get_value(key(stored.position.plan.symbol))
                if raw:
                    ids.add(json.loads(raw)["cid"])
        return frozenset(ids)

    def _watch(self, now: datetime, report: StepReport) -> bool:
        """Run the watchdogs; True when one of them pauses new entries for this step."""

        if not self.watchdogs:
            return False
        context = WatchContext(
            now=now,
            store=self.store,
            broker=self.broker,
            pipeline=self.pipeline,
            tracked_order_ids=self._tracked_order_ids(),
            asset_classes={s: u.instrument.asset_class for s, u in self.universe.items()},
        )
        paused = False
        for finding in run_watchdogs(self.watchdogs, context):
            self._alert(finding.level, finding.watchdog, finding.message, report)
            paused = paused or finding.pause_entries
        return paused

    def _entries(
        self, now: datetime, bars: Mapping[str, Sequence[Bar]], report: StepReport
    ) -> None:
        held = {s.position.plan.symbol for s in self.store.open_positions()}
        pending = {p["symbol"] for p in self.store.pending()}
        positions = self.store.open_positions()
        for symbol, item in self.universe.items():
            series = bars.get(symbol) or ()
            if symbol in held or symbol in pending or not series:
                continue
            plan = self.signal(symbol, series)
            if plan is None:
                continue
            if plan.is_short and not self.pipeline.shariah.profile.simulation_unrestricted:
                reason = "short plans need unrestricted mode"
                self.store.record_decision(now, symbol, False, reason, _ZERO, [])
                self.store.log("info", "loop", f"{symbol} plan dropped: {reason}")
                report.blocked[symbol] = reason
                continue
            self._request_reviews(plan, now)
            account = self.broker.account()
            marks = {
                s.position.plan.symbol: (bars.get(s.position.plan.symbol) or series)[-1].close
                for s in positions
            }
            equity = account.equity
            peak = max([equity, *(e for _, e in self.store.equity_curve(500))])
            decision = self.pipeline.decide(
                plan,
                instrument=item.instrument,
                financials=item.financials,
                crypto_asset=item.crypto_asset,
                account=ShariahOrderContext(
                    owned_quantity=Decimal("0"),
                    free_cash=account.buying_power,
                    destination=self.destination,
                ),
                risk_context=RiskContext(
                    equity=equity,
                    peak_equity=peak,
                    start_of_day_equity=self._start_of_day_equity(now, equity),
                    positions=tuple(
                        RiskPosition(
                            s.position.plan.symbol,
                            _sign(s.position.plan) * s.position.quantity,
                            marks[s.position.plan.symbol],
                            s.position.stop,
                        )
                        for s in positions
                    ),
                    mark_prices={**marks, symbol: plan.entry_price},
                    stop_prices={symbol: plan.stop_loss},
                ),
                closed_trades=self.store.closed_trades(),
                open_symbols=held | pending,
                now=now,
            )
            stages = [
                {"stage": s.stage, "passed": s.passed, "detail": s.detail} for s in decision.stages
            ]
            self.store.record_decision(
                now, symbol, decision.approved, decision.blocked_by, decision.quantity, stages
            )
            if not decision.approved:
                report.blocked[symbol] = decision.blocked_by or "unknown"
                continue
            request = entry_order(
                plan, item.instrument.instrument_id, decision.quantity, series[-1].close, now
            )
            if request is None:
                report.blocked[symbol] = "price ran past entry"
                continue
            try:
                self.broker_breaker.call(partial(self.broker.submit, request))
            except Exception as exc:
                self._alert("critical", "entry failed", f"{symbol}: {exc!r}", report)
                continue
            self.store.add_pending(
                request.client_order_id,
                plan,
                item.instrument.asset_class.value,
                decision.quantity,
                now,
            )
            self.pipeline.governor.record_entry(now)
            report.entries_submitted.append(symbol)

    def _request_reviews(self, plan: TradePlan, now: datetime) -> None:
        """Bot -> analysts: one review request per symbol per day on the agent board."""

        if self.board is None:
            return
        key = f"reviews:{plan.symbol}:{now.date().isoformat()}"
        if self.store.get_value(key):
            return
        for role in self.review_roles:
            self.board.post_task(
                plan.symbol,
                role,
                f"{'Short' if plan.is_short else 'Long'} {plan.symbol} planned: "
                f"entry {plan.entry_price}, stop {plan.stop_loss}, "
                f"target {plan.profit_target}. Review from the {role.value} seat.",
            )
        self.store.set_value(key, "posted")

    def _start_of_day_equity(self, now: datetime, equity: Decimal) -> Decimal:
        key = f"sod:{now.date().isoformat()}"
        stored = self.store.get_value(key)
        if stored:
            return Decimal(stored)
        self.store.set_value(key, str(equity))
        return equity

    def _daily_summary(self, now: datetime, account: AccountSnapshot, report: StepReport) -> None:
        key = f"summary:{now.date().isoformat()}"
        if self.store.get_value(key) or now.hour < 21:  # after the US close, in UTC
            return
        start = Decimal(self.store.get_value(f"sod:{now.date().isoformat()}") or account.equity)
        change = account.equity / start - Decimal("1") if start > 0 else Decimal("0")
        trades = [t for t in self.store.closed_trades(200) if t.exit_time.date() == now.date()]
        cautious = [
            Decimal(r["cautious_profit_ratio"])
            for r in self.store.recent("closed_trades", 200)
            if r["cautious_profit_ratio"]
            and datetime.fromisoformat(r["exit_time"]).date() == now.date()
        ]
        caution = (
            f", cautious mean trade {sum(cautious, _ZERO) / len(cautious):+.2%}" if cautious else ""
        )
        self.alerts.send(
            "info",
            "daily summary",
            f"equity {account.equity:.2f} ({change:+.2%}), trades closed today {len(trades)}"
            f"{caution}, open positions {len(account.positions)}",
        )
        self.store.set_value(key, "sent")
