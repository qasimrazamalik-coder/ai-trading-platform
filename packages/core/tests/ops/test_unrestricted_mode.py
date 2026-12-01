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
from quant_os_core.backtesting.models import OrderSide, OrderStatus, OrderType
from quant_os_core.execution.broker import PaperBroker
from quant_os_core.execution.contracts import load_contracts
from quant_os_core.execution.models import BrokerOrderRequest
from quant_os_core.execution.sim_derivatives import BOOK_KEY, SimDerivativesBroker
from quant_os_core.instruments import AssetClass, Instrument, InstrumentId, InstrumentType
from quant_os_core.ops import run_paper
from quant_os_core.ops.alerts import StoreSink
from quant_os_core.ops.alpaca_paper import AlpacaPaperBroker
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
    assert profile.simulation_unrestricted and not profile.halal
    assert not _profile({"shariah_mode": "conventional"}).simulation_unrestricted


def test_paper_destination_is_sim_only_for_unrestricted() -> None:
    assert paper_destination(UNR) is Destination.SIM_PAPER
    assert paper_destination({}) is Destination.BROKER_PAPER
    assert paper_destination({"shariah_mode": "conventional"}) is Destination.BROKER_PAPER


def test_unrestricted_refuses_when_live_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "paper.json"
    config.write_text(json.dumps({**UNR, "state": str(tmp_path / "trading.db")}), "utf-8")
    built: list[object] = []
    monkeypatch.setattr(run_paper, "build_trader", lambda raw: built.append(raw))
    # live flag set without the production interlock: still counts as live being requested
    monkeypatch.setenv("QUANT_OS_LIVE_TRADING_ENABLED", "true")
    # main's runner turns a start-up refusal into exit code EXIT_REFUSED plus a message
    assert run_paper.main(["--config", str(config), "--once"]) == run_paper.EXIT_REFUSED
    assert "cannot start in unrestricted mode" in capsys.readouterr().err
    # live fully switched on: refused too
    monkeypatch.setenv("QUANT_OS_ENV", "production")
    monkeypatch.setenv("QUANT_OS_LIVE_TRADING_ACK", "I_UNDERSTAND_REAL_MONEY_RISK")
    assert run_paper.main(["--config", str(config), "--once"]) == run_paper.EXIT_REFUSED
    assert "cannot start in unrestricted mode" in capsys.readouterr().err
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

        def get_value(self, key: str) -> str:  # main's step schedule (loop.last_step_at)
            return ""

        def set_value(self, key: str, value: str) -> None:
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


SEED_CONTRACTS = Path(__file__).resolve().parents[4] / "config" / "contracts.json"


def _unr_config(tmp_path: Path, **extra: Any) -> dict[str, Any]:
    return {
        "state": str(tmp_path / "trading.db"),
        "board": str(tmp_path / "b.db"),
        "contracts_path": str(SEED_CONTRACTS),
        "universe": [
            {"symbol": "SPY", "asset_class": "etf"},
            {"symbol": "BTC-PERP", "asset_class": "crypto", "token_category": "layer1"},
        ],
        **UNR,
        **extra,
    }


def test_unrestricted_never_writes_halal_state(tmp_path: Path) -> None:
    config = _unr_config(tmp_path)
    trader, _ = run_paper.build_trader(config)
    assert isinstance(trader.broker, SimDerivativesBroker)
    assert trader.destination is Destination.SIM_PAPER
    assert not (tmp_path / "trading.db").exists()
    assert (tmp_path / "trading.unrestricted.db").exists()


def test_unrestricted_core_strategy_also_uses_the_sim_broker(tmp_path: Path) -> None:
    trader, _ = run_paper.build_trader(_unr_config(tmp_path, strategy="core"))
    assert isinstance(trader, CoreRebalancer)
    assert isinstance(trader.broker, SimDerivativesBroker)
    assert trader.destination is Destination.SIM_PAPER


def test_unrestricted_leverage_setting_default_and_ceiling(tmp_path: Path) -> None:
    trader, _ = run_paper.build_trader(_unr_config(tmp_path))
    broker = trader.broker
    assert isinstance(broker, SimDerivativesBroker)
    assert broker.account().buying_power == Decimal("200000")  # 100000 x default 2.0
    (tmp_path / "x").mkdir()
    with pytest.raises(ValueError, match="max_leverage"):
        run_paper.build_trader(_unr_config(tmp_path / "x", unrestricted={"max_leverage": "5.5"}))


def test_unrestricted_step_never_writes_halal_state(tmp_path: Path) -> None:
    halal = StateStore(tmp_path / "trading.db")  # an existing, flat halal book
    halal.set_value("shariah_mode", "halal")
    before = (tmp_path / "trading.db").read_bytes()
    trader, _ = run_paper.build_trader(_unr_config(tmp_path))
    bars = {"SPY": _bars(0), "BTC-PERP": _bars(5)}
    run_paper.feed_marks(trader, bars)
    report = trader.step(T0, bars)
    assert not report.unknown_state
    assert (tmp_path / "trading.db").read_bytes() == before
    unrestricted = StateStore(tmp_path / "trading.unrestricted.db")
    assert unrestricted.get_value(BOOK_KEY)  # the sim book (marks included) saved there
    assert {p.instrument_id.symbol for p in trader.broker.account().positions} <= {
        "SPY",
        "BTC-PERP",
    }


def _with_unpriced_contract(tmp_path: Path, config: dict[str, Any]) -> None:
    """Add NODATA: a unit-multiplier contract with data_available=false (no price series)."""

    seed = json.loads(SEED_CONTRACTS.read_text("utf-8"))
    seed["contracts"]["NODATA"] = {**seed["contracts"]["SPY"], "data_available": False}
    path = tmp_path / "contracts_nodata.json"
    path.write_text(json.dumps(seed), "utf-8")
    config["contracts_path"] = str(path)
    config["universe"].append({"symbol": "NODATA", "asset_class": "etf"})


def test_feed_marks_skips_symbols_without_a_tradable_contract(tmp_path: Path) -> None:
    config = _unr_config(tmp_path)
    _with_unpriced_contract(tmp_path, config)
    trader, _ = run_paper.build_trader(config)
    run_paper.feed_marks(trader, {"SPY": _bars(0), "NODATA": _bars(1)})
    broker = trader.broker
    assert isinstance(broker, SimDerivativesBroker)
    spy = InstrumentId(venue="ALPACA", symbol="SPY")
    request = BrokerOrderRequest(
        client_order_id="m1", instrument_id=spy, side=OrderSide.BUY, quantity=Decimal("1")
    )
    assert broker.submit(request).status is OrderStatus.FILLED  # SPY got its mark
    events = trader.store.recent("events")
    assert any("NODATA" in row["message"] and "no price data" in row["message"] for row in events)


def test_switch_out_of_unrestricted_needs_flat_sim_broker(tmp_path: Path) -> None:
    config = {"state": str(tmp_path / "trading.db")}
    store = StateStore(tmp_path / "trading.unrestricted.db")
    broker = SimDerivativesBroker(
        load_contracts(SEED_CONTRACTS),
        Decimal("10000"),
        Decimal("0"),
        Decimal("0"),
        Decimal("2"),
        store=store,
    )
    spy = InstrumentId(venue="SIM", symbol="SPY")
    broker.update_mark(spy, Decimal("100"), T0)
    broker.submit(
        BrokerOrderRequest(
            client_order_id="s1", instrument_id=spy, side=OrderSide.SELL, quantity=Decimal("5")
        )
    )
    with pytest.raises(SystemExit, match=r"unrestricted mode still holds \['SPY'\]"):
        check_mode_switch({**config, "shariah_mode": "halal"})
    broker.submit(
        BrokerOrderRequest(
            client_order_id="s2", instrument_id=spy, side=OrderSide.BUY, quantity=Decimal("5")
        )
    )
    broker.submit(
        BrokerOrderRequest(
            client_order_id="s3",
            instrument_id=spy,
            side=OrderSide.BUY,
            quantity=Decimal("1"),
            order_type=OrderType.LIMIT,
            limit_price=Decimal("50"),
        )
    )
    with pytest.raises(SystemExit, match="simulated order"):
        check_mode_switch({**config, "shariah_mode": "conventional"})
    broker.cancel("s3")
    check_mode_switch({**config, "shariah_mode": "halal"})  # sim book flat: allowed


def test_owner_check_reads_alpaca_when_entering_unrestricted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _unr_config(tmp_path)
    trader, _ = run_paper.build_trader(config)
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)
    with pytest.raises(SystemExit, match="Alpaca paper account"):  # cannot check: fail closed
        run_paper.owner_check_broker(config, trader)
    monkeypatch.setenv("APCA_API_KEY_ID", "paper-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "paper-secret")
    assert isinstance(run_paper.owner_check_broker(config, trader), AlpacaPaperBroker)
    (tmp_path / "trading.mode").write_text("unrestricted", "utf-8")
    assert run_paper.owner_check_broker(config, trader) is trader.broker  # no switch
    halal_trader = SimpleNamespace(broker=_Broker([]))
    assert run_paper.owner_check_broker({}, halal_trader) is halal_trader.broker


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
    gate = _SpyGate(ShariahProfile.unrestricted())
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


# ---- fix round 1: unrestricted contracts are priced from their data_symbol series ----
class _KnownSeriesSource:
    """Fake Alpaca bars source that only has the series it is given (no network)."""

    def __init__(self, known: dict[str, list[Bar]]) -> None:
        self.known = known
        self.calls: list[str] = []

    def bars(self, symbol: str, start: str, stop: str, timeframe: str) -> list[Bar]:
        self.calls.append(symbol)
        if symbol not in self.known:
            raise LookupError(f"no series {symbol}")
        return self.known[symbol]


def _fake_sources(
    monkeypatch: pytest.MonkeyPatch, stocks: dict[str, list[Bar]], crypto: dict[str, list[Bar]]
) -> tuple[_KnownSeriesSource, _KnownSeriesSource]:
    stock_source, crypto_source = _KnownSeriesSource(stocks), _KnownSeriesSource(crypto)
    monkeypatch.setattr(run_paper, "AlpacaBars", lambda key, secret: stock_source)
    monkeypatch.setattr(run_paper, "AlpacaCryptoBars", lambda key, secret: crypto_source)
    monkeypatch.setattr(run_paper, "retry", lambda fn: fn())
    return stock_source, crypto_source


def test_unrestricted_fetches_the_data_symbol_and_keys_by_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quant_os_core.ops.resilience import CircuitBreaker

    trader, _ = run_paper.build_trader(_unr_config(tmp_path))
    btc, spy = _bars(5), _bars(0)
    # BTC-PERP's data_symbol is BTC-USD; Alpaca's crypto feed names that series BTC/USD.
    stocks, crypto = _fake_sources(monkeypatch, {"SPY": spy}, {"BTC/USD": btc})
    out = run_paper.fetch_bars(trader, "1Day", 30, CircuitBreaker("data", failure_threshold=3))
    assert out == {"SPY": spy, "BTC-PERP": btc}  # keyed by the contract symbol
    assert crypto.calls == ["BTC/USD"] and stocks.calls == ["SPY"]
    run_paper.feed_marks(trader, out)
    broker = trader.broker
    assert isinstance(broker, SimDerivativesBroker)
    perp = InstrumentId(venue="ALPACA", symbol="BTC-PERP")
    request = BrokerOrderRequest(
        client_order_id="p1", instrument_id=perp, side=OrderSide.BUY, quantity=Decimal("0.01")
    )
    filled = broker.submit(request)
    assert filled.status is OrderStatus.FILLED  # BTC-PERP got a mark from the BTC-USD series
    assert filled.average_fill_price == btc[-1].close * Decimal("1.0001")  # 1 bp slippage


def test_unrestricted_skips_symbols_without_a_tradable_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quant_os_core.ops.resilience import CircuitBreaker

    config = _unr_config(tmp_path)
    _with_unpriced_contract(tmp_path, config)
    trader, _ = run_paper.build_trader(config)
    stocks, _ = _fake_sources(monkeypatch, {"SPY": _bars(0)}, {"BTC/USD": _bars(5)})
    out = run_paper.fetch_bars(trader, "1Day", 30, CircuitBreaker("data", failure_threshold=3))
    assert "NODATA" not in out and "NODATA" not in stocks.calls  # never priced from a guess
    events = [row["message"] for row in trader.store.recent("events")]
    assert any(m.startswith("NODATA:") and "no price data" in m for m in events)


def test_halal_still_fetches_by_its_own_symbols(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quant_os_core.ops.resilience import CircuitBreaker

    monkeypatch.setenv("APCA_API_KEY_ID", "paper-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "paper-secret")
    example = Path(__file__).resolve().parents[4] / "examples" / "paper.json"
    config = json.loads(example.read_text()) | {
        "state": str(tmp_path / "t.db"),
        "board": str(tmp_path / "b.db"),
    }
    trader, _ = run_paper.build_trader(config)
    stocks, crypto = _fake_sources(monkeypatch, {"AAPL": _bars(0)}, {"BTC/USD": _bars(5)})
    out = run_paper.fetch_bars(trader, "1Day", 30, CircuitBreaker("data", failure_threshold=3))
    assert set(out) == {"AAPL", "BTC/USD"}
    assert stocks.calls == ["AAPL"] and crypto.calls == ["BTC/USD"]


def _core_with_btc_long(
    tmp_path: Path, quantity: str = "0.1"
) -> tuple[CoreRebalancer, SimDerivativesBroker]:
    trader, _ = run_paper.build_trader(_unr_config(tmp_path, strategy="core"))
    assert isinstance(trader, CoreRebalancer)
    broker = trader.broker
    assert isinstance(broker, SimDerivativesBroker)
    perp = trader.universe["BTC-PERP"].instrument
    broker.update_mark(perp.instrument_id, Decimal("50000"), T0)
    request = BrokerOrderRequest(
        client_order_id="seed-btc",
        instrument_id=perp.instrument_id,
        side=OrderSide.BUY,
        quantity=Decimal(quantity),
        order_type=OrderType.MARKET,
    )
    assert broker.submit(request).status is OrderStatus.FILLED
    return trader, broker


def test_core_rebalancer_accrues_carry_in_unrestricted_mode(tmp_path: Path) -> None:
    trader, broker = _core_with_btc_long(tmp_path)
    later = T0 + timedelta(days=1)
    broker.update_mark(
        trader.universe["BTC-PERP"].instrument.instrument_id, Decimal("50000"), later
    )
    cash_before = broker.account().cash
    report = trader.step(later, {})
    funding = [c for c in broker.carry_charges() if c.kind == "funding"]
    assert funding and funding[0].symbol == "BTC-PERP"  # 0.1 x 50000 x 0.03% a day
    assert broker.account().cash == cash_before + sum(c.amount for c in funding)
    assert report.carry and report.carry[0].startswith("funding BTC-PERP")
    assert any(e["kind"] == "carry" for e in trader.store.recent("events"))


def test_core_rebalancer_reports_a_liquidation(tmp_path: Path) -> None:
    trader, broker = _core_with_btc_long(tmp_path, quantity="3")  # 150000 notional, 2x
    later = T0 + timedelta(days=1)
    # a mark of 1 loses about 150000 on 100000 cash: equity falls below maintenance
    broker.update_mark(trader.universe["BTC-PERP"].instrument.instrument_id, Decimal("1"), later)
    report = trader.step(later, {})
    assert broker.positions() == ()  # the broker closed it at accrue
    assert any(c.kind == "liquidation" for c in broker.carry_charges())
    assert any(line.startswith("liquidation BTC-PERP") for line in report.carry)
    assert any("liquidated" in issue and "BTC-PERP" in issue for issue in report.issues)
