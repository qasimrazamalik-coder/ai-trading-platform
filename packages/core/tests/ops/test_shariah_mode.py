"""Halal (default) and conventional modes: what the switch changes and what it never does."""

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from quant_os_core.agents.exits import OpenPosition
from quant_os_core.agents.trade_plan import TradePlan
from quant_os_core.instruments import AssetClass, Instrument, InstrumentId, InstrumentType
from quant_os_core.ops.dashboard import snapshot
from quant_os_core.ops.run_paper import (
    _profile,
    apply_settings,
    check_account_owner,
    check_mode_switch,
    resolved_state,
    shariah_mode,
    state_path,
)
from quant_os_core.ops.settings_store import SettingsStore
from quant_os_core.ops.state import StateStore
from quant_os_core.shariah import (
    CompanyFinancials,
    CryptoAsset,
    Destination,
    ShariahGate,
    ShariahOrderContext,
    ShariahProfile,
)

T0 = datetime(2026, 11, 23, 15, tzinfo=UTC)


def _instrument(
    symbol: str, asset: AssetClass, kind: InstrumentType = InstrumentType.SPOT
) -> Instrument:
    return Instrument(
        instrument_id=InstrumentId(venue="ALPACA", symbol=symbol),
        asset_class=asset,
        instrument_type=kind,
        base_currency=symbol,
        quote_currency="USD",
        price_precision=2,
        quantity_precision=4,
    )


BANK = CompanyFinancials(
    sector="conventional banking",
    market_cap=Decimal("100"),
    interest_bearing_debt=Decimal("80"),
    interest_bearing_cash_and_securities=Decimal("50"),
    total_revenue=Decimal("10"),
    noncompliant_revenue=Decimal("9"),
    total_assets=Decimal("100"),
    tangible_assets=Decimal("10"),
    shares_outstanding=Decimal("10"),
)
CASH = ShariahOrderContext(
    owned_quantity=Decimal("0"), free_cash=Decimal("1000"), destination=Destination.LIVE
)


def _buy(gate: ShariahGate, instrument: Instrument, **kw: object):  # type: ignore[no-untyped-def]
    return gate.check_order(
        instrument,
        is_sell=False,
        quantity=Decimal("1"),
        notional=Decimal("100"),
        context=CASH,
        **kw,
    )


def test_halal_is_the_default_and_blocks_a_non_compliant_stock() -> None:
    assert ShariahProfile().halal and _profile({}).halal and shariah_mode({}) == "halal"
    gate = ShariahGate(_profile({}))
    assert not _buy(gate, _instrument("BANK", AssetClass.EQUITY), financials=BANK).allowed
    assert not _buy(gate, _instrument("BANK", AssetClass.EQUITY)).allowed  # no data: blocked


def test_conventional_mode_skips_only_the_screens() -> None:
    gate = ShariahGate(_profile({"shariah_mode": "conventional"}))
    assert not gate.profile.halal
    assert _buy(gate, _instrument("BANK", AssetClass.EQUITY), financials=BANK).allowed
    assert _buy(gate, _instrument("BANK", AssetClass.EQUITY)).allowed  # screening data optional
    meme = CryptoAsset("MEME", "meme", has_utility=False)
    assert _buy(gate, _instrument("MEME", AssetClass.CRYPTO), crypto_asset=meme).allowed


def test_conventional_mode_still_blocks_derivatives_margin_shorts_and_leverage() -> None:
    gate = ShariahGate(ShariahProfile.conventional())
    option = _instrument("SPY", AssetClass.EQUITY, InstrumentType.OPTION)
    assert not _buy(gate, option).allowed  # R2
    leveraged = CryptoAsset("BULL", "defi", is_leveraged_token=True)
    assert not _buy(gate, _instrument("BULL", AssetClass.CRYPTO), crypto_asset=leveraged).allowed
    stock = _instrument("BANK", AssetClass.EQUITY)
    margin = ShariahOrderContext(
        owned_quantity=Decimal("0"),
        free_cash=Decimal("1000"),
        margin_enabled=True,
        destination=Destination.LIVE,
    )
    assert (
        gate.check_order(
            stock, is_sell=False, quantity=Decimal("1"), notional=Decimal("1"), context=margin
        ).rule_id
        == "R3"
    )
    assert (
        gate.check_order(
            stock, is_sell=True, quantity=Decimal("1"), notional=Decimal("1"), context=CASH
        ).rule_id
        == "R4"
    )  # no short selling
    assert (
        gate.check_order(
            stock, is_sell=False, quantity=Decimal("1"), notional=Decimal("5000"), context=CASH
        ).rule_id
        == "R3"
    )  # above free cash: no leverage


def test_the_setting_defaults_to_halal_and_maps_into_the_config(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "paper.settings.json")
    assert store.values()["shariah_mode"] == "halal"
    store.save({"shariah_mode": "conventional"})
    config = apply_settings({"state": str(tmp_path / "trading.db")}, store.path)
    assert config["shariah_mode"] == "conventional"
    with pytest.raises(ValueError):
        shariah_mode({"shariah_mode": "anything"})


def test_each_mode_has_its_own_state_file(tmp_path: Path) -> None:
    config = {"state": str(tmp_path / "trading.db")}
    assert state_path(config) == tmp_path / "trading.db"
    assert state_path({**config, "shariah_mode": "conventional"}) == (
        tmp_path / "trading.conventional.db"
    )


def _hold(path: Path) -> None:
    plan = TradePlan(
        symbol="SPUS",
        entry_price=Decimal("100"),
        profit_target=Decimal("110"),
        stop_loss=Decimal("95"),
        invalidation_condition="close below the stop level",
        confidence=Decimal("0.6"),
        justification="test",
    )
    StateStore(path).save_position(OpenPosition(plan, Decimal("1"), T0), "etf")


def test_switching_mode_is_refused_while_the_other_mode_holds_positions(tmp_path: Path) -> None:
    config = {"state": str(tmp_path / "trading.db")}
    _hold(tmp_path / "trading.db")  # halal mode holds SPUS
    with pytest.raises(SystemExit, match="SPUS"):
        check_mode_switch({**config, "shariah_mode": "conventional"})
    check_mode_switch(config)  # staying in halal mode is fine
    StateStore(tmp_path / "trading.db").remove_position("SPUS")
    check_mode_switch({**config, "shariah_mode": "conventional"})  # flat: switch allowed


def test_the_dashboard_shows_the_mode(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "trading.conventional.db")
    assert snapshot(store)["shariah_mode"] == "halal"
    store.set_value("shariah_mode", "conventional")
    assert json.loads(json.dumps(snapshot(store), default=str))["shariah_mode"] == "conventional"


def test_conventional_mode_still_blocks_derivative_tokens_by_category_symbol_or_no_profile() -> (
    None
):
    gate = ShariahGate(ShariahProfile.conventional())
    btc = _instrument("BTC/USD", AssetClass.CRYPTO)
    assert not _buy(gate, btc).allowed  # no token profile: cannot rule out a derivative
    for category in ("leveraged_token", "derivative", "perpetual"):
        token = CryptoAsset("X", category)
        assert _buy(gate, btc, crypto_asset=token).rule_id == "R2"
    named = CryptoAsset("BTC3L", "layer1")
    assert _buy(gate, _instrument("BTC3L/USD", AssetClass.CRYPTO), crypto_asset=named).rule_id == (
        "R2"
    )
    jup = CryptoAsset("JUP", "defi")
    assert _buy(gate, _instrument("JUP/USD", AssetClass.CRYPTO), crypto_asset=jup).allowed


class _Account:
    def __init__(self, symbols: list[str]) -> None:
        self.positions = [
            type("P", (), {"instrument_id": InstrumentId(venue="A", symbol=s)})() for s in symbols
        ]


class _Broker:
    def __init__(self, symbols: list[str], orders: int = 0) -> None:
        self.symbols, self.orders, self.calls = symbols, orders, 0

    def account(self) -> _Account:
        self.calls += 1
        return _Account(self.symbols)

    def open_orders(self) -> list[object]:
        return [object()] * self.orders


def test_a_mode_switch_needs_a_flat_broker_account(tmp_path: Path) -> None:
    halal = {"state": str(tmp_path / "core.db")}
    conventional = {**halal, "shariah_mode": "conventional"}
    staying = _Broker(["SPUS"])
    check_account_owner(halal, staying)  # no record means halal: no switch, broker not asked
    assert staying.calls == 0
    with pytest.raises(SystemExit, match="SPUS"):  # the core holds SPUS only at the broker
        check_account_owner(conventional, _Broker(["SPUS"]))
    with pytest.raises(SystemExit, match="1 open order"):
        check_account_owner(conventional, _Broker([], orders=1))
    check_account_owner(conventional, _Broker([]))  # flat: switch recorded
    assert (tmp_path / "core.mode").read_text("utf-8") == "conventional"
    with pytest.raises(SystemExit, match="from conventional to halal"):
        check_account_owner(halal, _Broker(["AAPL"]))


def test_reports_and_dashboard_follow_the_mode(tmp_path: Path) -> None:
    config = tmp_path / "paper.json"
    config.write_text(json.dumps({"state": str(tmp_path / "trading.db")}), "utf-8")
    assert resolved_state(config) == tmp_path / "trading.db"
    SettingsStore(tmp_path / "paper.settings.json").save({"shariah_mode": "conventional"})
    assert resolved_state(config) == tmp_path / "trading.conventional.db"


def test_crypto_cap_and_weighting_are_checked_at_startup() -> None:
    from quant_os_core.ops.run_paper import _crypto_caps, _weighting

    config = {"universe": [{"symbol": "BTC/USD", "asset_class": "crypto"}, {"symbol": "SPUS"}]}
    assert _crypto_caps(config, 0.1) == {"BTC/USD": 0.1}
    assert _crypto_caps(config, None) == {}
    with pytest.raises(ValueError):
        _crypto_caps(config, 0.5)  # a crypto sleeve above the 20% position cap is refused
    assert _weighting("momentum") == "momentum"
    with pytest.raises(ValueError):
        _weighting("leverage")


# ---- unrestricted simulation mode (owner decision 2026-12-01) ------------------------------


def test_unrestricted_mode_allows_derivatives_margin_shorts_leverage_and_forex() -> None:
    gate = ShariahGate(_profile({"shariah_mode": "unrestricted"}))
    assert not gate.profile.halal and gate.profile.simulation_unrestricted
    sim = ShariahOrderContext(
        owned_quantity=Decimal("0"), free_cash=Decimal("1000"), destination=Destination.SIM_PAPER
    )
    for asset, kind in (
        (AssetClass.EQUITY, InstrumentType.OPTION),
        (AssetClass.CRYPTO, InstrumentType.PERPETUAL),
        (AssetClass.FUTURE, InstrumentType.FUTURE),
        (AssetClass.FOREX, InstrumentType.SPOT),
    ):
        option = _instrument("ESZ6", asset, kind)
        decision = gate.check_order(
            option, is_sell=False, quantity=Decimal("1"), notional=Decimal("100"), context=sim
        )
        assert decision.allowed and decision.rule_id == "UNR"
        # on a live destination the unrestricted profile behaves like conventional mode
        assert not _buy(gate, option).allowed
    stock = _instrument("BANK", AssetClass.EQUITY)
    margin = ShariahOrderContext(
        owned_quantity=Decimal("0"),
        free_cash=Decimal("100"),
        destination=Destination.SIM_PAPER,
        margin_enabled=True,
    )
    for is_sell, notional in ((True, "1"), (False, "5000")):  # short, then above free cash
        decision = gate.check_order(
            stock,
            is_sell=is_sell,
            quantity=Decimal("1"),
            notional=Decimal(notional),
            context=margin,
        )
        assert decision.allowed and decision.rule_id == "UNR"


def test_unrestricted_mode_still_needs_a_licensed_venue() -> None:
    gate = ShariahGate(ShariahProfile.unrestricted())
    offshore = ShariahOrderContext(
        owned_quantity=Decimal("0"),
        free_cash=Decimal("1000"),
        destination=Destination.SIM_PAPER,
        venue_licensed=False,
    )
    decision = gate.check_order(
        _instrument("SPY", AssetClass.ETF),
        is_sell=False,
        quantity=Decimal("1"),
        notional=Decimal("1"),
        context=offshore,
    )
    assert decision.rule_id == "R14"


def test_an_unrestricted_profile_can_never_be_halal() -> None:
    with pytest.raises(ValueError):
        ShariahProfile(simulation_unrestricted=True)


def test_halal_and_conventional_modes_are_unchanged_by_unrestricted_mode() -> None:
    option = _instrument("SPY", AssetClass.EQUITY, InstrumentType.OPTION)
    for mode in ("halal", "conventional"):
        assert not _buy(ShariahGate(_profile({"shariah_mode": mode})), option).allowed


def test_unrestricted_leverage_defaults_to_2x_and_is_capped_at_4x() -> None:
    from quant_os_core.ops.run_paper import _risk_limits

    limits = _risk_limits({"shariah_mode": "unrestricted"})
    assert limits.allow_short and limits.max_gross_leverage == Decimal("2.0")
    assert (
        _risk_limits({"shariah_mode": "unrestricted", "max_leverage": "4"}).max_gross_leverage == 4
    )
    with pytest.raises(ValueError):
        _risk_limits({"shariah_mode": "unrestricted", "max_leverage": "5"})
    tight = _risk_limits(
        {"shariah_mode": "unrestricted", "risk_overrides": {"max_daily_loss_fraction": "0.01"}}
    )
    assert tight.max_daily_loss_fraction == Decimal("0.01")
    assert not _risk_limits({}).allow_short  # halal stays long-only, 1x


def test_unrestricted_mode_is_refused_when_live_trading_is_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from quant_os_core import settings as settings_mod

    class Live:
        live_trading_enabled = True

    monkeypatch.setattr(settings_mod, "get_settings", lambda: Live())
    with pytest.raises(ValueError, match="paper and backtest only"):
        _profile({"shariah_mode": "unrestricted"})


def test_unrestricted_mode_has_its_own_state_file_and_blocks_switches(tmp_path: Path) -> None:
    config = {"state": str(tmp_path / "trading.db")}
    assert state_path({**config, "shariah_mode": "unrestricted"}) == (
        tmp_path / "trading.unrestricted.db"
    )
    _hold(tmp_path / "trading.conventional.db")
    with pytest.raises(SystemExit, match="conventional mode still holds"):
        check_mode_switch({**config, "shariah_mode": "unrestricted"})


def test_the_setting_offers_unrestricted(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "paper.settings.json")
    store.save({"shariah_mode": "unrestricted"})
    config = apply_settings({"state": str(tmp_path / "trading.db")}, store.path)
    assert shariah_mode(config) == "unrestricted"


def test_the_unrestricted_profile_itself_refuses_live_trading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from quant_os_core import settings as settings_mod

    class Live:
        live_trading_enabled = True

    monkeypatch.setattr(settings_mod, "get_settings", lambda: Live())
    with pytest.raises(ValueError, match="paper and backtest only"):
        ShariahProfile.unrestricted()  # any caller, not only the paper runner


def test_unrestricted_stays_refused_live_even_with_the_old_third_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Owner decision, 1 Dec 2026: unrestricted is "not live for now". The third key that main
    briefly accepted (QUANT_OS_LIVE_UNRESTRICTED_ACK) enables nothing."""

    from quant_os_core import settings as settings_mod
    from quant_os_core.ops.run_paper import refuse_unrestricted_if_live

    old_ack = "I_ACCEPT_LEVERAGE_DERIVATIVES_AND_SHORT_SELLING_RISK"

    class LiveWithThirdKey:
        live_trading_enabled = True
        live_unrestricted_ack = old_ack

    monkeypatch.setattr(settings_mod, "get_settings", lambda: LiveWithThirdKey())
    with pytest.raises(ValueError, match="paper and backtest only"):
        ShariahProfile.unrestricted()
    with pytest.raises(ValueError, match="paper and backtest only"):
        _profile({"shariah_mode": "unrestricted"})
    # the real settings object has no third key and the runner refuses before building
    monkeypatch.setenv("QUANT_OS_ENV", "production")
    monkeypatch.setenv("QUANT_OS_LIVE_TRADING_ENABLED", "true")
    monkeypatch.setenv("QUANT_OS_LIVE_TRADING_ACK", "I_UNDERSTAND_REAL_MONEY_RISK")
    monkeypatch.setenv("QUANT_OS_LIVE_UNRESTRICTED_ACK", old_ack)
    assert not hasattr(settings_mod.Settings(), "live_unrestricted_ack")
    with pytest.raises(SystemExit, match="paper and backtest only"):
        refuse_unrestricted_if_live({"shariah_mode": "unrestricted"})
    # and the gate keeps a live destination conventional for an unrestricted profile
    gate = ShariahGate(ShariahProfile(halal=False, simulation_unrestricted=True))
    option = _instrument("SPY", AssetClass.EQUITY, InstrumentType.OPTION)
    assert not _buy(gate, option).allowed
