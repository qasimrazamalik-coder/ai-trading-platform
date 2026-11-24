"""Unrestricted mode plumbing: own state file, start-up refusals, warning alert, destination."""

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from quant_os_core.agents.exits import Bar, OpenPosition
from quant_os_core.agents.pipeline import EntryDecision
from quant_os_core.agents.trade_plan import TradePlan
from quant_os_core.execution.broker import PaperBroker
from quant_os_core.instruments import AssetClass, Instrument, InstrumentId, InstrumentType
from quant_os_core.ops import run_paper
from quant_os_core.ops.alerts import StoreSink
from quant_os_core.ops.core_loop import CoreRebalancer
from quant_os_core.ops.paper_loop import PaperTrader, UniverseItem
from quant_os_core.ops.run_paper import (
    MODES,
    _profile,
    check_account_owner,
    check_mode_switch,
    paper_destination,
    shariah_mode,
    state_path,
)
from quant_os_core.ops.settings_store import SettingsStore
from quant_os_core.ops.state import StateStore
from quant_os_core.risk_engine import ProtectionManager, RiskEngine
from quant_os_core.shariah import (
    CompanyFinancials,
    Destination,
    ShariahGate,
    ShariahOrderContext,
    ShariahProfile,
    halal_risk_limits,
)
from quant_os_core.strategies.diversified_core import CoreMode

T0 = datetime(2026, 1, 2, 21, tzinfo=UTC)
UNR = {"shariah_mode": "unrestricted"}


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


class _Account:
    def __init__(self, symbols: list[str]) -> None:
        self.positions = [
            SimpleNamespace(instrument_id=InstrumentId(venue="A", symbol=s)) for s in symbols
        ]


class _Broker:
    def __init__(self, symbols: list[str]) -> None:
        self.symbols = symbols

    def account(self) -> _Account:
        return _Account(self.symbols)

    def open_orders(self) -> list[object]:
        return []


def test_modes_include_unrestricted() -> None:
    assert MODES == ("halal", "conventional", "unrestricted")
    assert shariah_mode(UNR) == "unrestricted"


def test_unrestricted_state_file_is_separate(tmp_path: Path) -> None:
    config = {"state": str(tmp_path / "trading.db")}
    assert state_path({**config, **UNR}) == tmp_path / "trading.unrestricted.db"
    assert state_path(config, "unrestricted") == tmp_path / "trading.unrestricted.db"
    assert state_path(config) == tmp_path / "trading.db"
    assert state_path({**config, "shariah_mode": "conventional"}) == (
        tmp_path / "trading.conventional.db"
    )


def test_unrestricted_profile_selected() -> None:
    profile = _profile(UNR)
    assert profile.unrestricted and not profile.halal
    assert not _profile({"shariah_mode": "conventional"}).unrestricted


def test_paper_destination_is_sim_only_for_unrestricted() -> None:
    assert paper_destination(UNR) is Destination.SIM_PAPER
    assert paper_destination({}) is Destination.BROKER_PAPER
    assert paper_destination({"shariah_mode": "conventional"}) is Destination.BROKER_PAPER


def test_unrestricted_refuses_when_live_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "paper.json"
    config.write_text(json.dumps({**UNR, "state": str(tmp_path / "trading.db")}), "utf-8")
    built: list[object] = []
    monkeypatch.setattr(run_paper, "build_trader", lambda raw: built.append(raw))
    # live flag set without the production interlock: still counts as live being requested
    monkeypatch.setenv("QUANT_OS_LIVE_TRADING_ENABLED", "true")
    with pytest.raises(SystemExit, match="unrestricted"):
        run_paper.main(["--config", str(config), "--once"])
    # live fully switched on: refused too
    monkeypatch.setenv("QUANT_OS_ENV", "production")
    monkeypatch.setenv("QUANT_OS_LIVE_TRADING_ACK", "I_UNDERSTAND_REAL_MONEY_RISK")
    with pytest.raises(SystemExit, match="unrestricted"):
        run_paper.main(["--config", str(config), "--once"])
    assert built == []  # refused before any trader was built


def test_live_flag_does_not_block_the_other_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUANT_OS_LIVE_TRADING_ENABLED", "true")
    run_paper.refuse_unrestricted_if_live({"shariah_mode": "conventional"})
    run_paper.refuse_unrestricted_if_live({})


def test_switch_out_of_unrestricted_needs_flat_sim_book(tmp_path: Path) -> None:
    config = {"state": str(tmp_path / "trading.db")}
    _hold(tmp_path / "trading.unrestricted.db")
    for mode in ("halal", "conventional"):
        with pytest.raises(SystemExit, match="unrestricted mode still holds"):
            check_mode_switch({**config, "shariah_mode": mode})
    check_mode_switch({**config, **UNR})  # staying is fine
    StateStore(tmp_path / "trading.unrestricted.db").remove_position("SPUS")
    check_mode_switch({**config, "shariah_mode": "conventional"})  # flat: switch allowed


def test_switch_into_unrestricted_needs_flat_other_books(tmp_path: Path) -> None:
    config = {"state": str(tmp_path / "trading.db"), **UNR}
    _hold(tmp_path / "trading.conventional.db")
    with pytest.raises(SystemExit, match="conventional mode still holds"):
        check_mode_switch(config)


def test_switch_into_unrestricted_needs_flat_alpaca(tmp_path: Path) -> None:
    halal = {"state": str(tmp_path / "core.db")}
    unrestricted = {**halal, **UNR}
    with pytest.raises(SystemExit, match="SPUS"):
        check_account_owner(unrestricted, _Broker(["SPUS"]))
    check_account_owner(unrestricted, _Broker([]))
    assert (tmp_path / "core.mode").read_text("utf-8") == "unrestricted"
    with pytest.raises(SystemExit, match="from unrestricted to halal"):
        check_account_owner(halal, _Broker(["AAPL"]))


def test_unrestricted_start_sends_warning_alert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "paper.json"
    config.write_text(json.dumps({**UNR, "state": str(tmp_path / "trading.db")}), "utf-8")
    sent: list[tuple[str, str, str]] = []

    class _Alerts:
        def send(self, level: str, title: str, message: str) -> None:
            sent.append((level, title, message))

    class _Store:
        def log(self, *args: Any) -> None:
            pass

    trader = SimpleNamespace(
        broker=_Broker([]), alerts=_Alerts(), store=_Store(), universe={}, step=None
    )
    monkeypatch.setattr(run_paper, "build_trader", lambda raw: (trader, raw))
    monkeypatch.setattr(run_paper, "fetch_bars", lambda *a, **k: {})
    monkeypatch.delenv("QUANT_OS_LIVE_TRADING_ENABLED", raising=False)
    monkeypatch.setattr(
        trader,
        "step",
        lambda now, bars: SimpleNamespace(
            entries_submitted=[], fills=[], exits=[], blocked={}, issues=[]
        ),
    )
    assert run_paper.main(["--config", str(config), "--once"]) == 0
    level, title, message = sent[0]
    assert level == "warning" and "unrestricted" in title
    assert "NOT halal" in message and "paper only" in message
    assert "trading.unrestricted.db" in message


def test_settings_store_accepts_unrestricted_choice(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "paper.settings.json")
    store.save({"shariah_mode": "unrestricted"})
    assert store.values()["shariah_mode"] == "unrestricted"
    config = run_paper.apply_settings({"state": str(tmp_path / "trading.db")}, store.path)
    assert config["shariah_mode"] == "unrestricted"
    with pytest.raises(ValueError):
        store.save({"shariah_mode": "anything"})


def test_unrestricted_never_writes_halal_state(tmp_path: Path) -> None:
    config = {"state": str(tmp_path / "trading.db"), "board": str(tmp_path / "b.db"), **UNR}
    with pytest.raises(NotImplementedError):  # until SimDerivativesBroker lands (Task 5)
        run_paper.build_trader(config)
    assert not (tmp_path / "trading.db").exists()
    assert state_path(config) != state_path({"state": config["state"]})


# ---- the destination reaches the gate ----
SYMBOLS = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
CLEAN = CompanyFinancials(
    sector="technology",
    market_cap=Decimal("1000"),
    interest_bearing_debt=Decimal("10"),
    interest_bearing_cash_and_securities=Decimal("10"),
    total_revenue=Decimal("100"),
    noncompliant_revenue=Decimal("1"),
    total_assets=Decimal("500"),
    tangible_assets=Decimal("400"),
    shares_outstanding=Decimal("10"),
)


class _SpyGate(ShariahGate):
    seen: list[Destination]

    def check_order(self, *args: Any, **kwargs: Any):  # type: ignore[no-untyped-def]
        context: ShariahOrderContext = kwargs["context"]
        self.seen.append(context.destination)
        return super().check_order(*args, **kwargs)


def _etf(symbol: str) -> Instrument:
    return Instrument(
        instrument_id=InstrumentId(venue="PAPER", symbol=symbol),
        asset_class=AssetClass.ETF,
        instrument_type=InstrumentType.SPOT,
        base_currency=symbol,
        quote_currency="USD",
        price_precision=2,
        quantity_precision=4,
    )


def _bars(i: int) -> list[Bar]:
    return [
        Bar(
            T0 - timedelta(days=260 - n),
            Decimal(100 + i + n * 0.1) * Decimal("1.005"),
            Decimal(100 + i + n * 0.1) * Decimal("0.995"),
            Decimal(100 + i + n * 0.1),
        )
        for n in range(260)
    ]


def _run_core(tmp_path: Path, **extra: Any) -> list[Destination]:
    broker = PaperBroker(
        initial_cash=Decimal("10000"), fee_rate=Decimal("0"), slippage_bps=Decimal("0")
    )
    bars = {s: _bars(i) for i, s in enumerate(SYMBOLS)}
    for symbol, series in bars.items():
        broker.update_mark(InstrumentId(venue="PAPER", symbol=symbol), series[-1].close)
    gate = _SpyGate(ShariahProfile.unrestricted_mode())
    gate.seen = []
    store = StateStore(tmp_path / "core.db")
    core = CoreRebalancer(
        broker=broker,
        store=store,
        universe={s: UniverseItem(_etf(s), financials=CLEAN) for s in SYMBOLS},
        shariah=gate,
        protections=ProtectionManager([]),
        risk=RiskEngine(halal_risk_limits()),
        alerts=StoreSink(store),
        mode=CoreMode.GROWTH,
        **extra,
    )
    core.step(T0, bars)
    return gate.seen


def test_core_rebalancer_passes_its_destination_to_the_gate(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    default = _run_core(tmp_path / "a")
    assert default and set(default) == {Destination.BROKER_PAPER}
    sim = _run_core(tmp_path / "b", destination=Destination.SIM_PAPER)
    assert sim and set(sim) == {Destination.SIM_PAPER}


def test_build_trader_sets_the_destination_from_the_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("APCA_API_KEY_ID", "paper-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "paper-secret")
    example = Path(__file__).resolve().parents[4] / "examples" / "paper.json"
    config = json.loads(example.read_text()) | {
        "state": str(tmp_path / "t.db"),
        "board": str(tmp_path / "b.db"),
    }
    trader, _ = run_paper.build_trader(config)
    assert trader.destination is Destination.BROKER_PAPER


def test_paper_trader_passes_its_destination_to_the_pipeline(tmp_path: Path) -> None:
    seen: list[Destination] = []

    class _Pipeline:
        cost_model = None

        def decide(self, plan: TradePlan, **kwargs: Any) -> EntryDecision:
            seen.append(kwargs["account"].destination)
            return EntryDecision(False, Decimal("0"), None, ())

    def signal(symbol: str, bars: Any) -> TradePlan:
        return TradePlan(
            symbol=symbol,
            entry_price=Decimal("100"),
            profit_target=Decimal("110"),
            stop_loss=Decimal("95"),
            invalidation_condition="close below the stop level",
            confidence=Decimal("0.6"),
            justification="test",
        )

    for name, kwargs, expected in (
        ("a", {}, Destination.BROKER_PAPER),
        ("b", {"destination": Destination.SIM_PAPER}, Destination.SIM_PAPER),
    ):
        broker = PaperBroker(
            initial_cash=Decimal("1000"), fee_rate=Decimal("0"), slippage_bps=Decimal("0")
        )
        store = StateStore(tmp_path / f"{name}.db")
        instrument = _etf("SPUS")
        broker.update_mark(instrument.instrument_id, Decimal("100"))
        trader = PaperTrader(
            broker=broker,
            store=store,
            pipeline=_Pipeline(),  # type: ignore[arg-type]
            universe={"SPUS": UniverseItem(instrument, financials=CLEAN)},
            signal=signal,
            alerts=StoreSink(store),
            **kwargs,
        )
        seen.clear()
        trader.step(T0, {"SPUS": [Bar(T0, Decimal("101"), Decimal("99"), Decimal("100"))]})
        assert seen == [expected]
