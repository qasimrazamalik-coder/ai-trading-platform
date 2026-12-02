"""Simulated derivatives broker: carry costs, futures roll and expiry, margin liquidation."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from quant_os_core.backtesting.models import OrderSide, OrderStatus, OrderType
from quant_os_core.execution.contracts import ContractSpec, load_contracts
from quant_os_core.execution.models import BrokerOrderRequest
from quant_os_core.execution.sim_derivatives import CarryCharge, SimDerivativesBroker
from quant_os_core.instruments import InstrumentId
from quant_os_core.ops.state import StateStore

SEED = Path(__file__).resolve().parents[4] / "config" / "contracts.json"
CONTRACTS = load_contracts(SEED)
T0 = datetime(2026, 11, 24, 15, tzinfo=UTC)
DAY = timedelta(days=1)


def _iid(symbol: str) -> InstrumentId:
    return InstrumentId(venue="SIM", symbol=symbol)


def _broker(
    contracts: dict[str, ContractSpec],
    *,
    cash: str = "100000",
    fee: str = "0",
    leverage: str = "2",
    store: StateStore | None = None,
) -> SimDerivativesBroker:
    return SimDerivativesBroker(
        contracts, Decimal(cash), Decimal(fee), Decimal("0"), Decimal(leverage), store=store
    )


def _trade(broker: SimDerivativesBroker, cid: str, symbol: str, side: OrderSide, qty: str) -> None:
    request = BrokerOrderRequest(
        client_order_id=cid, instrument_id=_iid(symbol), side=side, quantity=Decimal(qty)
    )
    state = broker.submit(request)
    assert state.reason is None


def _perp() -> dict[str, ContractSpec]:
    return {"BTC-PERP": replace(CONTRACTS["BTC-PERP"], funding_rate_daily=Decimal("0.0001"))}


def _cfd() -> dict[str, ContractSpec]:
    spec = replace(
        CONTRACTS["XAUUSD"],
        data_available=True,
        price_scale=Decimal("1"),
        financing_rate_annual=Decimal("0.05"),
    )
    return {"XAUUSD": spec}


def _spy(borrow: str = "0.03") -> dict[str, ContractSpec]:
    return {"SPY": replace(CONTRACTS["SPY"], borrow_rate_annual=Decimal(borrow))}


def _es(roll: int | None) -> dict[str, ContractSpec]:
    spec = replace(
        CONTRACTS["ES"],
        data_available=True,
        price_scale=Decimal("1"),
        expiry=date(2027, 3, 19),
        roll_days_before_expiry=roll,
    )
    return {"ES": spec}


# ---- daily carry ---------------------------------------------------------------------
@pytest.mark.parametrize(("side", "expected"), [(OrderSide.BUY, "-1.00"), (OrderSide.SELL, "1.00")])
def test_perp_funding_long_pays(side: OrderSide, expected: str) -> None:
    broker = _broker(_perp())
    broker.update_mark(_iid("BTC-PERP"), Decimal("10000"), T0)
    _trade(broker, "p1", "BTC-PERP", side, "1")  # notional 10000
    assert broker.accrue(T0) == ()  # same UTC day: nothing yet
    cash = broker.account().cash

    (charge,) = broker.accrue(T0 + DAY)
    assert charge == CarryCharge("BTC-PERP", "funding", Decimal(expected), T0 + DAY)
    assert broker.account().cash == cash + Decimal(expected)
    assert broker.accrue(T0 + DAY + timedelta(hours=3)) == ()  # once per UTC day


def test_cfd_financing_daily() -> None:
    for side in (OrderSide.BUY, OrderSide.SELL):  # financing is a cost on either side
        broker = _broker(_cfd())
        broker.update_mark(_iid("XAUUSD"), Decimal("100"), T0)
        _trade(broker, "c1", "XAUUSD", side, "1")  # 1 lot x 100 oz x 100 = 10000
        (charge,) = broker.accrue(T0 + DAY)
        # 10000 x 0.05 / 365 = 1.369863... -> 1.3699 (4 dp, half-even, ACT/365)
        assert charge.kind == "financing"
        assert charge.amount == Decimal("-1.3699")
        assert broker.account().cash == Decimal("100000") - Decimal("1.3699")


def test_short_borrow_fee() -> None:
    broker = _broker(_spy())
    broker.update_mark(_iid("SPY"), Decimal("500"), T0)
    _trade(broker, "b1", "SPY", OrderSide.SELL, "10")  # short notional 5000
    (charge,) = broker.accrue(T0 + DAY)
    # 5000 x 0.03 / 365 = 0.410958... -> 0.4110
    assert charge == CarryCharge("SPY", "borrow", Decimal("-0.4110"), T0 + DAY)

    long_book = _broker(_spy())
    long_book.update_mark(_iid("SPY"), Decimal("500"), T0)
    _trade(long_book, "b2", "SPY", OrderSide.BUY, "10")
    assert long_book.accrue(T0 + DAY) == ()  # a long SPY position pays no borrow


def test_carry_covers_every_elapsed_day() -> None:
    broker = _broker(_spy())
    broker.update_mark(_iid("SPY"), Decimal("500"), T0)
    _trade(broker, "b1", "SPY", OrderSide.SELL, "10")
    (charge,) = broker.accrue(T0 + 3 * DAY)  # e.g. over a weekend: ACT/365, 3 days
    # 5000 x 0.03 x 3 / 365 = 1.232876... -> 1.2329
    assert charge.amount == Decimal("-1.2329")
    assert broker.carry_charges() == (charge,)


def test_accrue_rejects_naive_time() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        _broker(_spy()).accrue(datetime(2026, 11, 25))


# ---- futures roll and expiry ---------------------------------------------------------
def test_roll_before_expiry() -> None:
    broker = _broker(_es(roll=5), cash="1000000", fee="0.0005")
    es = _iid("ES")
    broker.update_mark(es, Decimal("5000"), datetime(2027, 3, 10, 21, tzinfo=UTC))
    _trade(broker, "e1", "ES", OrderSide.BUY, "2")  # fee 2 x 5000 x 50 x 0.0005 = 250
    broker.update_mark(es, Decimal("5100"), datetime(2027, 3, 13, 21, tzinfo=UTC))
    assert broker.accrue(datetime(2027, 3, 13, 21, tzinfo=UTC)) == ()  # day before roll day

    roll_day = datetime(2027, 3, 14, 21, tzinfo=UTC)  # expiry 19 Mar - 5 days
    broker.update_mark(es, Decimal("5100"), roll_day)
    (charge,) = broker.accrue(roll_day)
    # two legs at the last mark: 2 x (2 x 5100 x 50 x 0.0005) = 510
    assert charge == CarryCharge("ES", "roll", Decimal("-510.0000"), roll_day)
    (position,) = broker.positions()
    assert position.quantity == Decimal("2")  # still long, now in the next contract
    assert position.average_price == Decimal("5100")  # re-opened at the roll mark
    assert broker.realized_pnl() == Decimal("10000")  # 2 x 100 x 50 realised by the roll
    assert broker.account().cash == Decimal("1000000") - 250 + 10000 - 510
    roll_fills = [f for f in broker.fills() if f.client_order_id.startswith("ROLL-")]
    assert [(f.side, f.quantity, f.price) for f in roll_fills] == [
        (OrderSide.SELL, Decimal("2"), Decimal("5100")),
        (OrderSide.BUY, Decimal("2"), Decimal("5100")),
    ]

    expiry_day = datetime(2027, 3, 19, 21, tzinfo=UTC)
    broker.update_mark(es, Decimal("5120"), expiry_day)
    assert broker.accrue(expiry_day) == ()  # rolled once; not closed at the old expiry
    assert broker.positions()[0].quantity == Decimal("2")


def test_expiry_without_roll_closes_position() -> None:
    broker = _broker(_es(roll=None), cash="1000000")
    es = _iid("ES")
    broker.update_mark(es, Decimal("5000"), datetime(2027, 3, 10, 21, tzinfo=UTC))
    _trade(broker, "e1", "ES", OrderSide.BUY, "2")
    broker.update_mark(es, Decimal("5050"), datetime(2027, 3, 18, 21, tzinfo=UTC))
    assert broker.accrue(datetime(2027, 3, 18, 21, tzinfo=UTC)) == ()
    assert len(broker.positions()) == 1

    expiry_day = datetime(2027, 3, 19, 14, tzinfo=UTC)
    broker.accrue(expiry_day)  # no new mark: settles at the last one (5050)
    assert broker.positions() == ()  # not carried past expiry
    assert broker.realized_pnl() == Decimal("5000")  # 2 x 50 x 50
    assert broker.account().cash == Decimal("1005000")
    last = broker.fills()[-1]
    assert last.client_order_id.startswith("EXPIRY-")
    assert (last.side, last.quantity, last.price) == (OrderSide.SELL, Decimal("2"), Decimal("5050"))


def test_roll_missed_past_expiry_closes_position() -> None:
    broker = _broker(_es(roll=5), cash="1000000")
    es = _iid("ES")
    broker.update_mark(es, Decimal("5000"), datetime(2027, 3, 10, 21, tzinfo=UTC))
    _trade(broker, "e1", "ES", OrderSide.BUY, "1")
    broker.accrue(datetime(2027, 3, 22, 21, tzinfo=UTC))  # first call after expiry
    assert broker.positions() == ()  # too late to roll: an expired contract is closed


# ---- maintenance margin and liquidation ----------------------------------------------
def _short_spy_book(fee: str = "0") -> SimDerivativesBroker:
    # cash 10000, short 40 SPY at 500: notional 20000 (2x), initial 50% = 10000 = equity
    broker = _broker(_spy(borrow="0"), cash="10000", fee=fee)
    broker.update_mark(_iid("SPY"), Decimal("500"), T0)
    _trade(broker, "s1", "SPY", OrderSide.SELL, "40")
    return broker


def test_margin_call_liquidates_at_maintenance() -> None:
    broker = _short_spy_book()
    spy = _iid("SPY")
    # mark 576: equity 10000 - 40 x 76 = 6960 >= maintenance 40 x 576 x 0.3 = 6912
    broker.update_mark(spy, Decimal("576"), T0)
    assert broker.accrue(T0) == ()
    assert len(broker.positions()) == 1

    # mark 577: equity 6920 < maintenance 6924 -> forced close at 577
    broker.update_mark(spy, Decimal("577"), T0)
    (charge,) = broker.accrue(T0)
    assert charge == CarryCharge("SPY", "liquidation", Decimal("0.0000"), T0)
    assert broker.positions() == ()
    snapshot = broker.account()
    assert snapshot.cash == Decimal("6920")
    assert snapshot.equity == Decimal("6920")
    last = broker.fills()[-1]
    assert last.client_order_id.startswith("LIQ-")
    assert (last.side, last.quantity, last.price) == (OrderSide.BUY, Decimal("40"), Decimal("577"))


def test_liquidation_fee_is_a_carry_charge() -> None:
    broker = _short_spy_book(fee="0.0005")  # opening fee 40 x 500 x 0.0005 = 10
    broker.update_mark(_iid("SPY"), Decimal("600"), T0)
    (charge,) = broker.accrue(T0)
    # liquidation fee 40 x 600 x 0.0005 = 12, booked once as the charge (fill fee is 0)
    assert charge.amount == Decimal("-12.0000")
    assert broker.fills()[-1].fee == Decimal("0")
    assert broker.account().cash == Decimal("10000") - 10 - 40 * 100 - 12


def test_gap_through_maintenance_liquidates_at_gap_price() -> None:
    broker = _short_spy_book()
    # one bar gaps from 500 to 800: equity 10000 - 40 x 300 = -2000
    broker.update_mark(_iid("SPY"), Decimal("800"), T0)
    (charge,) = broker.accrue(T0)
    assert charge.kind == "liquidation"
    last = broker.fills()[-1]
    assert last.price == Decimal("800")  # the gap price, not the maintenance level
    assert broker.positions() == ()
    snapshot = broker.account()
    assert snapshot.cash == Decimal("-2000")  # negative only by the gap loss, and reported
    assert snapshot.equity == Decimal("-2000")
    assert snapshot.buying_power < 0
    # a book in deficit cannot add exposure
    rejected = broker.submit(
        BrokerOrderRequest(
            client_order_id="again",
            instrument_id=_iid("SPY"),
            side=OrderSide.SELL,
            quantity=Decimal("1"),
        )
    )
    assert rejected.reason is not None


# ---- persistence ---------------------------------------------------------------------
def test_accrual_state_survives_restart(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "trading.unrestricted.db")
    broker = _broker(_spy(), store=store)
    broker.update_mark(_iid("SPY"), Decimal("500"), T0)
    _trade(broker, "b1", "SPY", OrderSide.SELL, "10")
    (first,) = broker.accrue(T0 + DAY)

    again = _broker(_spy(), store=StateStore(store.path))
    assert again.accrue(T0 + DAY + timedelta(hours=5)) == ()  # no double charge after restart
    assert again.carry_charges() == (first,)

    later = _broker(_spy(), store=StateStore(store.path))
    (second,) = later.accrue(T0 + 3 * DAY)  # nothing skipped: two more days
    assert second.amount == Decimal("-0.8219")  # 5000 x 0.03 x 2 / 365 = 0.821917...
    assert later.account().cash == Decimal("100000") - Decimal("0.4110") - Decimal("0.8219")


def test_roll_and_liquidation_survive_restart(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "trading.unrestricted.db")
    broker = _broker(_es(roll=5), cash="1000000", store=store)
    es = _iid("ES")
    broker.update_mark(es, Decimal("5000"), datetime(2027, 3, 10, 21, tzinfo=UTC))
    _trade(broker, "e1", "ES", OrderSide.BUY, "1")
    broker.accrue(datetime(2027, 3, 14, 21, tzinfo=UTC))  # rolls

    reloaded = _broker(_es(roll=5), cash="1000000", store=StateStore(store.path))
    assert reloaded.accrue(datetime(2027, 3, 19, 21, tzinfo=UTC)) == ()  # no second roll
    assert len(reloaded.positions()) == 1
    assert [c.kind for c in reloaded.carry_charges()] == ["roll"]

    liq_store = StateStore(tmp_path / "liq.db")
    liq = _broker(_spy(borrow="0"), cash="10000", store=liq_store)
    liq.update_mark(_iid("SPY"), Decimal("500"), T0)
    _trade(liq, "s1", "SPY", OrderSide.SELL, "40")
    liq.update_mark(_iid("SPY"), Decimal("800"), T0)
    liq.accrue(T0)
    restored = _broker(_spy(borrow="0"), store=StateStore(liq_store.path))
    assert restored.account().cash == Decimal("-2000")
    assert restored.fills()[-1].client_order_id.startswith("LIQ-")
    assert restored.carry_charges()[-1].kind == "liquidation"


# ---- fix round 1: settle on close/flip, cancel orphans, reject expired -----------------
def _resting(
    cid: str, symbol: str, side: OrderSide, qty: str, **extra: object
) -> BrokerOrderRequest:
    return BrokerOrderRequest(
        client_order_id=cid,
        instrument_id=_iid(symbol),
        side=side,
        quantity=Decimal(qty),
        **extra,  # type: ignore[arg-type]
    )


def test_close_before_accrue_settles_last_night() -> None:
    broker = _broker(_spy())
    broker.update_mark(_iid("SPY"), Decimal("500"), T0)
    _trade(broker, "b1", "SPY", OrderSide.SELL, "10")  # short 5000, borrow 3%
    broker.update_mark(_iid("SPY"), Decimal("500"), T0 + DAY)
    _trade(broker, "b2", "SPY", OrderSide.BUY, "10")  # covered at D+1's mark, before accrue
    (charge,) = broker.carry_charges()
    assert charge == CarryCharge("SPY", "borrow", Decimal("-0.4110"), T0 + DAY)  # one night
    assert broker.account().cash == Decimal("100000") - Decimal("0.4110")
    assert broker.accrue(T0 + DAY) == ()  # nothing charged twice


def test_flip_settles_the_old_side() -> None:
    broker = _broker(_perp())
    perp = _iid("BTC-PERP")
    broker.update_mark(perp, Decimal("10000"), T0)
    _trade(broker, "p1", "BTC-PERP", OrderSide.BUY, "1")
    broker.update_mark(perp, Decimal("10000"), T0 + DAY)
    _trade(broker, "p2", "BTC-PERP", OrderSide.SELL, "2")  # long 1 -> short 1
    (settled,) = broker.carry_charges()
    assert (settled.kind, settled.amount) == ("funding", Decimal("-1.0000"))  # the long's night
    (next_night,) = broker.accrue(T0 + 2 * DAY)
    assert next_night.amount == Decimal("1.0000")  # the short receives from the flip day on


def test_liquidation_cancels_resting_orders() -> None:
    broker = _short_spy_book()
    spy = _iid("SPY")
    stop = broker.submit(
        _resting("stop", "SPY", OrderSide.BUY, "40", order_type=OrderType.STOP, stop_price="900")
    )
    target = broker.submit(
        _resting("tgt", "SPY", OrderSide.BUY, "40", order_type=OrderType.LIMIT, limit_price="400")
    )
    assert stop.status is OrderStatus.PENDING and target.status is OrderStatus.PENDING
    broker.update_mark(spy, Decimal("800"), T0)
    broker.accrue(T0)  # liquidated
    assert broker.open_orders() == ()
    for cid in ("stop", "tgt"):
        state = broker.order(cid)
        assert state is not None and state.status is OrderStatus.CANCELLED
        assert state.reason is not None and "liquidated" in state.reason
    broker.update_mark(spy, Decimal("950"), T0)  # would have triggered the stop
    broker.update_mark(spy, Decimal("390"), T0)  # would have filled the target
    assert broker.positions() == ()


def test_expiry_close_cancels_resting_orders() -> None:
    broker = _broker(_es(roll=None), cash="1000000")
    es = _iid("ES")
    broker.update_mark(es, Decimal("5000"), datetime(2027, 3, 10, 21, tzinfo=UTC))
    _trade(broker, "e1", "ES", OrderSide.BUY, "1")
    broker.submit(
        _resting("es-stop", "ES", OrderSide.SELL, "1", order_type=OrderType.STOP, stop_price="4800")
    )
    broker.accrue(datetime(2027, 3, 19, 21, tzinfo=UTC))
    state = broker.order("es-stop")
    assert state is not None and state.status is OrderStatus.CANCELLED
    assert state.reason is not None and "expired" in state.reason


def test_order_after_expiry_rejected() -> None:
    broker = _broker(_es(roll=None), cash="1000000")
    es = _iid("ES")
    broker.update_mark(es, Decimal("5000"), datetime(2027, 3, 18, 21, tzinfo=UTC))
    resting = broker.submit(
        _resting("lim", "ES", OrderSide.BUY, "1", order_type=OrderType.LIMIT, limit_price="4900")
    )
    assert resting.status is OrderStatus.PENDING  # the day before expiry: accepted

    broker.update_mark(es, Decimal("4890"), datetime(2027, 3, 19, 14, tzinfo=UTC))  # mark day
    filled_late = broker.order("lim")
    assert filled_late is not None and filled_late.status is OrderStatus.REJECTED
    assert filled_late.reason == "contract ES expired on 2027-03-19 (not rolled)"

    late = broker.submit(_resting("late", "ES", OrderSide.BUY, "1"))
    assert late.status is OrderStatus.REJECTED
    assert late.reason == "contract ES expired on 2027-03-19 (not rolled)"
    assert broker.positions() == ()


def test_rolled_contract_still_trades_after_old_expiry() -> None:
    broker = _broker(_es(roll=5), cash="1000000")
    es = _iid("ES")
    broker.update_mark(es, Decimal("5000"), datetime(2027, 3, 10, 21, tzinfo=UTC))
    _trade(broker, "e1", "ES", OrderSide.BUY, "1")
    broker.accrue(datetime(2027, 3, 14, 21, tzinfo=UTC))  # rolled
    broker.update_mark(es, Decimal("5000"), datetime(2027, 3, 20, 21, tzinfo=UTC))
    _trade(broker, "e2", "ES", OrderSide.BUY, "1")  # next contract: accepted
    assert broker.positions()[0].quantity == Decimal("2")
