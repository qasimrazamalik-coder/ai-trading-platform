from decimal import Decimal

import pytest

from quant_os_core.instruments import AssetClass, Instrument, InstrumentId, InstrumentType
from quant_os_core.shariah import (
    Destination,
    Madhhab,
    ShariahDecision,
    ShariahGate,
    ShariahOrderContext,
    ShariahProfile,
)

OFF_LIVE = [Destination.BACKTEST, Destination.SIM_PAPER, Destination.BROKER_PAPER]
DERIVATIVES = [
    InstrumentType.FUTURE,
    InstrumentType.OPTION,
    InstrumentType.CFD,
    InstrumentType.PERPETUAL,
    InstrumentType.BINARY,
]


def _instrument(
    asset_class: AssetClass = AssetClass.EQUITY,
    instrument_type: InstrumentType = InstrumentType.SPOT,
) -> Instrument:
    return Instrument(
        instrument_id=InstrumentId(venue="alpaca", symbol="AAPL"),
        asset_class=asset_class,
        instrument_type=instrument_type,
        base_currency="AAPL",
        quote_currency="USD",
        price_precision=2,
        quantity_precision=4,
    )


def _ctx(destination: Destination, **kwargs: object) -> ShariahOrderContext:
    params: dict[str, object] = {
        "owned_quantity": Decimal("0"),
        "free_cash": Decimal("1000"),
        "destination": destination,
    }
    params.update(kwargs)
    return ShariahOrderContext(**params)  # type: ignore[arg-type]


def _cases(destination: Destination) -> list[tuple[str, Instrument, dict[str, object], dict]]:
    """(name, instrument, context overrides, order kwargs) for each relaxed rule."""

    buy = {"is_sell": False, "quantity": Decimal("1"), "notional": Decimal("10")}
    cases: list[tuple[str, Instrument, dict[str, object], dict]] = []
    for kind in DERIVATIVES:
        cases.append((f"type_{kind}", _instrument(instrument_type=kind), {}, buy))
    cases.append(("forex", _instrument(AssetClass.FOREX), {}, buy))
    spot = _instrument()
    short = {"is_sell": True, "quantity": Decimal("5"), "notional": Decimal("50")}
    cases.append(("short", spot, {}, short))
    cases.append(("margin", spot, {"margin_enabled": True}, buy))
    cases.append(("financing", spot, {"financing_charge_rate": Decimal("0.05")}, buy))
    cases.append(("unlicensed", spot, {"venue_licensed": False}, buy))
    over = {"is_sell": False, "quantity": Decimal("1"), "notional": Decimal("5000")}
    cases.append(("over_cash", spot, {}, over))
    return cases


ALL_CASES = [c[0] for c in _cases(Destination.LIVE)]


def _decide(profile: ShariahProfile, destination: Destination, name: str) -> ShariahDecision:
    _, instrument, overrides, order = next(c for c in _cases(destination) if c[0] == name)
    return ShariahGate(profile).check_order(
        instrument, context=_ctx(destination, **overrides), **order
    )


@pytest.mark.parametrize("destination", OFF_LIVE)
@pytest.mark.parametrize("name", ALL_CASES)
def test_unrestricted_allows_everything_off_live(destination: Destination, name: str) -> None:
    decision = _decide(ShariahProfile.unrestricted(), destination, name)
    if name == "unlicensed":  # R14 (licensed venue) stays in every destination
        assert decision.allowed is False and decision.rule_id == "R14"
        return
    assert decision.allowed is True and decision.rule_id == "UNR"
    assert decision.reason == "unrestricted paper/backtest: not halal"


@pytest.mark.parametrize("name", ALL_CASES)
def test_unrestricted_live_blocks_like_conventional(name: str) -> None:
    decision = _decide(ShariahProfile.unrestricted(), Destination.LIVE, name)
    expected = _decide(ShariahProfile.conventional(), Destination.LIVE, name)
    assert decision.allowed is False
    assert decision.rule_id == expected.rule_id


@pytest.mark.parametrize("destination", OFF_LIVE)
def test_unrestricted_instrument_check_is_destination_aware(destination: Destination) -> None:
    gate = ShariahGate(ShariahProfile.unrestricted())
    future = _instrument(AssetClass.FUTURE, InstrumentType.FUTURE)
    assert gate.check_instrument(future, destination).rule_id == "UNR"
    assert gate.check_instrument(future).allowed is False
    assert gate.check_instrument(future, Destination.LIVE).allowed is False


def test_unrestricted_profile_shape() -> None:
    profile = ShariahProfile.unrestricted()
    assert profile.halal is False and profile.simulation_unrestricted is True
    assert profile.madhhab is Madhhab.PERMISSIVE_SPOT_CRYPTO
    assert ShariahProfile().simulation_unrestricted is False
    assert ShariahProfile.conventional().simulation_unrestricted is False


@pytest.mark.parametrize("name", ["type_future", "short"])
@pytest.mark.parametrize(
    "profile", [ShariahProfile(), ShariahProfile.conventional()], ids=["halal", "conventional"]
)
def test_halal_and_conventional_ignore_destination(profile: ShariahProfile, name: str) -> None:
    decisions = {_decide(profile, destination, name) for destination in Destination}
    assert len(decisions) == 1
    assert next(iter(decisions)).allowed is False
