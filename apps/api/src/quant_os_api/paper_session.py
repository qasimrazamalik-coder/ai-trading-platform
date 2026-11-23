"""Thread-safe in-memory paper execution session for the local API."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from threading import RLock

from quant_os_core.backtesting.models import OrderSide
from quant_os_core.execution import BrokerOrderRequest, PaperBroker
from quant_os_core.execution.models import AccountSnapshot, BrokerOrderState, ExecutionFill
from quant_os_core.instruments import AssetClass, Instrument, InstrumentId, InstrumentType
from quant_os_core.shariah import (
    CompanyFinancials,
    CryptoAsset,
    Destination,
    ShariahGate,
    ShariahOrderContext,
    ShariahProfile,
    halal_risk_limits,
)


@dataclass(frozen=True, slots=True)
class ScreenedInstrument:
    """What the Shariah gate needs to judge a buy: the instrument and its screening data."""

    instrument: Instrument
    crypto_asset: CryptoAsset | None = None
    financials: CompanyFinancials | None = None


def _paper_btc() -> ScreenedInstrument:
    return ScreenedInstrument(
        Instrument(
            instrument_id=InstrumentId(venue="PAPER", symbol="BTCUSDT"),
            asset_class=AssetClass.CRYPTO,
            instrument_type=InstrumentType.SPOT,
            base_currency="BTC",
            quote_currency="USDT",
            price_precision=2,
            quantity_precision=6,
        ),
        crypto_asset=CryptoAsset("BTC", "layer1"),
    )


DEFAULT_INSTRUMENTS: Mapping[str, ScreenedInstrument] = {"BTCUSDT": _paper_btc()}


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
        instruments: Mapping[str, ScreenedInstrument] | None = None,
        gate: ShariahGate | None = None,
    ) -> None:
        self._instruments = dict(DEFAULT_INSTRUMENTS if instruments is None else instruments)
        # The halal gate with crypto enabled, as in the paper loop's owner profile.
        self._gate = gate or ShariahGate(ShariahProfile.spot_crypto_and_day_trading())
        self._max_position = halal_risk_limits().max_position_fraction
        self._marks: dict[str, Decimal] = {}
        self._buy_prices: dict[str, Decimal] = {}  # open buys: price committed per unit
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
            self._marks.clear()
            self._buy_prices.clear()

    def update_mark(
        self,
        instrument_id: InstrumentId,
        price: Decimal,
        *,
        timestamp: datetime | None = None,
    ) -> tuple[ExecutionFill, ...]:
        with self._lock:
            self._marks[instrument_id.key] = price
            return self._broker.update_mark(instrument_id, price, timestamp=timestamp)

    def submit(self, request: BrokerOrderRequest) -> BrokerOrderState:
        with self._lock:
            return self._broker.submit(request)

    def _check_buy(self, request: BrokerOrderRequest) -> None:
        """The Shariah gate, free cash and the position cap, as the paper loop applies them."""

        screened = self._instruments.get(request.instrument_id.symbol)
        if screened is not None and screened.instrument.instrument_id != request.instrument_id:
            screened = None  # same symbol on another venue: not the instrument that was screened
        if screened is None:
            raise ValueError(
                f"no screening data for {request.instrument_id.symbol}: the Shariah gate "
                "blocks buys it cannot verify (R6/R13)"
            )
        price = self._worst_price(request)
        if price is None:
            raise ValueError("no price for this instrument yet; cannot check the order")
        account = self._broker.account()
        open_buys = [
            o for o in self._broker.open_orders() if o.client_order_id not in self._sell_ids
        ]
        committed = sum(
            (
                o.remaining_quantity * self._buy_prices.get(o.client_order_id, price)
                for o in open_buys
            ),
            Decimal("0"),
        )
        notional = request.quantity * price
        held = sum(
            (p.quantity for p in account.positions if p.instrument_id == request.instrument_id),
            Decimal("0"),
        )
        buying = sum(  # open buys for this instrument count towards the position cap
            (o.remaining_quantity for o in open_buys if o.instrument_id == request.instrument_id),
            Decimal("0"),
        )
        decision = self._gate.check_order(
            screened.instrument,
            is_sell=False,
            quantity=request.quantity,
            notional=notional,
            context=ShariahOrderContext(
                owned_quantity=held,
                free_cash=max(account.cash - committed, Decimal("0")),
                destination=Destination.BROKER_PAPER,
            ),
            financials=screened.financials,
            crypto_asset=screened.crypto_asset,
        )
        if not decision.allowed:
            raise ValueError(f"blocked by {decision.rule_id}: {decision.reason}")
        if (held + buying + request.quantity) * price > account.equity * self._max_position:
            raise ValueError(
                f"position would exceed {self._max_position:.0%} of equity (risk limit)"
            )

    def _worst_price(self, request: BrokerOrderRequest) -> Decimal | None:
        """Most a buy can cost per unit, fees and slippage included.

        A limit buy pays at most its limit. A market or stop buy fills at market, which can be
        above the mark or the stop after a gap, so it is priced at the higher of the two.
        """

        mark = self._marks.get(request.instrument_id.key)
        if request.limit_price is not None:
            base: Decimal | None = request.limit_price
        else:
            known = [p for p in (request.stop_price, mark) if p is not None]
            base = max(known) if known else None
        if base is None:
            return None
        return base * (Decimal("1") + self._fee_rate + self._slippage_bps / Decimal("10000"))

    def submit_spot(self, request: BrokerOrderRequest) -> BrokerOrderState:
        """Submit like ``submit`` but with the paper loop's checks.

        A buy goes through the Shariah gate (screening data required), may not spend more
        than free cash less open buys (no margin), and may not take a position above the risk
        engine's cap. A sell may not exceed the quantity held minus sells still open (no short
        selling). A repeated ``client_order_id`` goes straight to the broker, which returns the
        stored order (idempotency) or rejects a changed request.
        """

        with self._lock:
            known = self._broker.order(request.client_order_id) is not None
            if request.side is OrderSide.BUY and not known:
                self._check_buy(request)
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
            elif not known:
                worst = self._worst_price(request)
                self._buy_prices[request.client_order_id] = worst or Decimal("0")
            open_ids = {o.client_order_id for o in self._broker.open_orders()}
            self._sell_ids &= open_ids  # only open sells matter; keeps the sets small
            self._buy_prices = {k: v for k, v in self._buy_prices.items() if k in open_ids}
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
