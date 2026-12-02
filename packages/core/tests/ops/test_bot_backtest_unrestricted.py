"""Backtests in unrestricted mode: the simulated derivatives book, carry and honest labels."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from quant_os_core.agents.exits import Bar
from quant_os_core.backtesting.models import OrderSide
from quant_os_core.execution.broker import PaperBroker
from quant_os_core.execution.models import BrokerOrderRequest
from quant_os_core.execution.sim_derivatives import SimDerivativesBroker
from quant_os_core.market_data import free_sources
from quant_os_core.ops import paper_loop
from quant_os_core.ops.bot_backtest import (
    load_alpaca_history,
    load_history,
    main,
    replay,
    save,
    unrestricted_series,
)

SEED = Path(__file__).resolve().parents[4] / "config" / "contracts.json"
T0 = datetime(2024, 1, 1, tzinfo=UTC)
BARS = 230  # the warm-up is 200, so 30 steps


def _bars(n: int) -> list[Bar]:
    out, price = [], Decimal("100")
    for i in range(n):
        price *= Decimal("1.001")
        out.append(
            Bar(T0 + timedelta(days=i), price * Decimal("1.01"), price * Decimal("0.99"), price)
        )
    return out


def _config(mode: str, contracts: Path = SEED) -> dict[str, Any]:
    return {
        "dial": "balanced",
        "signal": "donchian",
        "shariah_mode": mode,
        "contracts_path": str(contracts),
        "universe": [{"symbol": "BTC-PERP", "asset_class": "crypto", "token_category": "layer1"}],
    }


HALAL = {
    "dial": "balanced",
    "signal": "donchian",
    "universe": [{"symbol": "BTC/USD", "asset_class": "crypto", "token_category": "layer1"}],
}


def _contracts_without_funding(tmp_path: Path) -> Path:
    raw = json.loads(SEED.read_text("utf-8"))
    raw["contracts"]["BTC-PERP"]["funding_rate_daily"] = "0"
    path = tmp_path / "contracts_no_funding.json"
    path.write_text(json.dumps(raw), "utf-8")
    return path


@pytest.fixture
def go_long(monkeypatch: pytest.MonkeyPatch) -> None:
    """Open one BTC-PERP long on the first step, then run the real step (carry included)."""

    original = paper_loop.PaperTrader.step
    started: list[Any] = []  # one entry per replay, so each run opens its own long

    def step(self: Any, now: datetime, bars: Any) -> Any:
        if not any(self is trader for trader in started):
            started.append(self)
            state = self.broker.submit(
                BrokerOrderRequest(
                    client_order_id="TEST-LONG",
                    instrument_id=self.universe["BTC-PERP"].instrument.instrument_id,
                    side=OrderSide.BUY,
                    quantity=Decimal("1500"),  # about 1.9x of 100000
                )
            )
            assert state.reason is None
        return original(self, now, bars)

    monkeypatch.setattr(paper_loop.PaperTrader, "step", step)


def _brokers(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Record every broker the replay trades through."""

    seen: list[Any] = []
    original = paper_loop.PaperTrader.step

    def step(self: Any, now: datetime, bars: Any) -> Any:
        if not seen or seen[-1] is not self.broker:
            seen.append(self.broker)
        return original(self, now, bars)

    monkeypatch.setattr(paper_loop.PaperTrader, "step", step)
    return seen


def test_unrestricted_backtest_uses_sim_broker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _brokers(monkeypatch)
    monkeypatch.chdir(tmp_path)  # a backtest must not leave state files in the working dir
    replay(_config("unrestricted"), {"BTC-PERP": _bars(BARS)}, Decimal("1000"))
    assert len(seen) == 1 and isinstance(seen[0], SimDerivativesBroker)
    assert seen[0].account().equity == Decimal("1000")  # the requested balance, not 100000
    assert not list(tmp_path.rglob("*.db"))


def test_halal_backtest_keeps_the_paper_broker(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _brokers(monkeypatch)
    replay(HALAL, {"BTC/USD": _bars(BARS)}, Decimal("1000"))
    assert len(seen) == 1 and isinstance(seen[0], PaperBroker)


def test_report_records_mode_and_destination() -> None:
    unr = replay(_config("unrestricted"), {"BTC-PERP": _bars(BARS)}, Decimal("1000")).summary()
    assert unr["shariah_mode"] == "unrestricted" and unr["destination"] == "backtest"
    assert "roll spread and slippage: fees only" in unr["unmodelled_costs"]
    assert "perp marked from spot (basis ignored)" in unr["unmodelled_costs"]
    assert all(isinstance(item, str) for item in unr["unmodelled_costs"])
    assert unr["carry_total"] == "0.0000" and unr["forced_closes"] == 0
    halal = replay(HALAL, {"BTC/USD": _bars(BARS)}, Decimal("1000")).summary()
    assert halal["destination"] == "backtest" and halal["unmodelled_costs"] == ()
    assert "carry_total" not in halal and "forced_closes" not in halal


def test_carry_costs_reduce_backtest_equity(go_long: None, tmp_path: Path) -> None:
    bars = {"BTC-PERP": _bars(BARS)}
    with_funding = replay(_config("unrestricted"), bars, Decimal("100000"))
    free = replay(
        _config("unrestricted", _contracts_without_funding(tmp_path)), bars, Decimal("100000")
    )
    carry = Decimal(with_funding.summary()["carry_total"])
    assert carry < 0 and free.summary()["carry_total"] == "0.0000"
    assert free.final_equity > with_funding.final_equity
    assert free.final_equity - with_funding.final_equity == -carry  # the whole gap is carry


def test_each_bar_accrues_exactly_once(go_long: None, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[datetime] = []
    original = SimDerivativesBroker.accrue

    def counting(self: SimDerivativesBroker, now: datetime) -> Any:
        calls.append(now)
        return original(self, now)

    monkeypatch.setattr(SimDerivativesBroker, "accrue", counting)
    result = replay(_config("unrestricted"), {"BTC-PERP": _bars(BARS)}, Decimal("100000"))
    assert len(result.equity) == BARS - 200
    assert len(calls) == len(result.equity)
    assert len({c.date() for c in calls}) == len(calls)


def test_liquidation_is_counted_as_a_forced_close(go_long: None) -> None:
    crash = _bars(BARS - 5) + [
        Bar(T0 + timedelta(days=BARS - 5 + i), Decimal("90"), Decimal("20"), Decimal("20"))
        for i in range(5)
    ]
    result = replay(_config("unrestricted"), {"BTC-PERP": crash}, Decimal("100000"))
    assert result.summary()["forced_closes"] >= 1


def test_summary_is_saved_with_the_new_fields(tmp_path: Path) -> None:
    result = replay(_config("unrestricted"), {"BTC-PERP": _bars(BARS)}, Decimal("1000"))
    path = save(result, Path("paper.json"), tmp_path, datetime(2026, 11, 24, 12, tzinfo=UTC))
    saved = json.loads(path.read_text("utf-8"))["summary"]
    assert saved["destination"] == "backtest" and saved["unmodelled_costs"]


def _zigzag_bars(n: int) -> list[Bar]:
    """+3% then -0.5%: a breakout-day limit buy fills on the dip; crashes and rallies close it."""

    out, price = [], Decimal("100")
    for i in range(n):
        if i % 50 == 49:
            price *= Decimal("0.85")
        elif i % 70 == 69:
            price *= Decimal("1.12")
        else:
            price *= Decimal("1.03") if i % 2 == 0 else Decimal("0.995")
        out.append(
            Bar(T0 + timedelta(days=i), price * Decimal("1.01"), price * Decimal("0.99"), price)
        )
    return out


def test_halal_backtest_unchanged() -> None:
    """Pinned to the pre-change code (base c0789b7): the same fixture and fee gave these values."""

    result = replay(
        HALAL, {"BTC/USD": _zigzag_bars(400)}, Decimal("1000"), fee_rate=Decimal("0.001")
    )
    assert result.orders > 0 and len(result.closed_trades) >= 1  # it really trades
    summary = result.summary()
    assert summary.pop("destination") == "backtest" and summary.pop("unmodelled_costs") == ()
    summary.pop("period_stats")  # added on main after the pin; not part of the pinned values
    summary.pop("yearly")
    assert summary.pop("fee_rate") == "0.001" and summary.pop("slippage_bps") == "5"
    assert summary == {
        "blocked": {"protections": 12},
        "buy_and_hold": {"BTC/USD": "+662.7%"},
        "cagr": "+9.01%",
        "cash": "1000",
        "cautious_mean_trade": "+6.49%",
        "closed_trades": 16,
        "end": "2025-02-03",
        "final_equity": "1048.12",  # after 0.1% fees per side
        "max_drawdown": "0.81%",
        "orders": 33,
        "shariah_mode": "halal",
        "start": "2024-07-19",
        "strategy": "donchian",
        "total_return": "+4.81%",
        "win_rate": "75%",
        "years": 0.54,
    }


def _write_csv(path: Path, bars: list[Bar]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "high", "low", "close"])
        for bar in bars:
            writer.writerow([bar.time.isoformat(), bar.high, bar.low, bar.close])


def test_cli_loads_bars_from_the_contract_data_symbol(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "ohlc"
    _write_csv(data / "BTC-USD.csv", _bars(BARS))  # BTC-PERP's data_symbol; no BTC-PERP.csv
    config = tmp_path / "paper.json"
    config.write_text(json.dumps({**_config("unrestricted"), "state": str(tmp_path / "s.db")}))
    out = tmp_path / "reports"
    args = ["--config", str(config), "--cash", "1000", "--data", str(data), "--out", str(out)]
    assert main(args) == 0
    printed = json.loads(capsys.readouterr().out.splitlines()[0])
    assert printed["shariah_mode"] == "unrestricted" and printed["cash"] == "1000"


def test_halal_cli_still_loads_by_universe_symbol(tmp_path: Path) -> None:
    _write_csv(tmp_path / "BTC-USD.csv", _bars(BARS))  # BTC/USD -> BTC-USD.csv
    assert list(load_history(["BTC/USD"], tmp_path)) == ["BTC/USD"]
    assert load_history(["BTC-PERP"], tmp_path) == {}  # no mapping outside unrestricted mode


def test_alpaca_loader_asks_for_the_mapped_crypto_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    asked: list[str] = []

    class FakeBars:
        def __init__(self, key: str, secret: str) -> None:
            pass

        def bars(self, symbol: str, start: str, end: str, timeframe: str) -> list[Bar]:
            asked.append(symbol)
            return _bars(5)

    monkeypatch.setenv("APCA_API_KEY_ID", "k")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    monkeypatch.setattr(free_sources, "AlpacaCryptoBars", FakeBars)
    monkeypatch.setattr(free_sources, "AlpacaBars", FakeBars)
    universe = _config("unrestricted")["universe"]
    series = unrestricted_series(_config("unrestricted"))
    history = load_alpaca_history(universe, 30, tmp_path, series)
    assert asked == ["BTC/USD"] and list(history) == ["BTC-PERP"]
    assert (tmp_path / "BTC-USD.csv").exists()  # saved under the series name, loadable later
    asked.clear()
    load_alpaca_history([{"symbol": "BTC/USD", "asset_class": "crypto"}], 30)
    assert asked == ["BTC/USD"]  # halal path unchanged


def test_halal_has_no_series_mapping() -> None:
    assert unrestricted_series(HALAL) is None


def test_naive_bar_times_surface_instead_of_being_swallowed() -> None:
    naive = [Bar(b.time.replace(tzinfo=None), b.high, b.low, b.close) for b in _bars(BARS)]
    with pytest.raises(ValueError, match="timezone-aware"):
        replay(_config("unrestricted"), {"BTC-PERP": naive}, Decimal("1000"))


def test_symbol_without_a_contract_is_skipped_not_fatal(tmp_path: Path) -> None:
    raw = json.loads(SEED.read_text("utf-8"))
    del raw["contracts"]["BTC-PERP"]
    path = tmp_path / "c.json"
    path.write_text(json.dumps(raw), "utf-8")
    config = _config("unrestricted", path)
    result = replay(config, {"BTC-PERP": _bars(BARS)}, Decimal("1000"))
    assert result.orders == 0 and result.final_equity == Decimal("1000")


EXAMPLE = SEED.parents[1] / "examples" / "unrestricted_backtest.example.json"
RUNBOOK = SEED.parents[1] / "docs" / "RUNBOOK.md"


def test_example_unrestricted_config_runs_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The RUNBOOK's unrestricted backtest command works with the shipped example config.

    Bars are written to tmp CSVs (no network); the real run on data/ohlc is in the fix-wave
    report.
    """

    raw = json.loads(EXAMPLE.read_text("utf-8"))
    assert raw["shariah_mode"] == "unrestricted"
    assert [row["symbol"] for row in raw["universe"]] == ["BTC-PERP", "SPY"]
    assert raw["contracts_path"] == "config/contracts.json"
    raw["contracts_path"] = str(SEED)  # the test may run from any directory
    config = tmp_path / "unrestricted.json"
    config.write_text(json.dumps(raw), "utf-8")
    data = tmp_path / "ohlc"
    _write_csv(data / "BTC-USD.csv", _bars(BARS))  # BTC-PERP's data_symbol
    _write_csv(data / "SPY.csv", _bars(BARS))
    args = ["--config", str(config), "--cash", "1000", "--data", str(data)]
    assert main([*args, "--out", str(tmp_path / "reports")]) == 0
    captured = capsys.readouterr()
    assert "left out" not in captured.err  # both universe symbols found their series
    printed = json.loads(captured.out.splitlines()[0])
    assert printed["shariah_mode"] == "unrestricted" and printed["destination"] == "backtest"
    assert "examples/unrestricted_backtest.example.json" in RUNBOOK.read_text("utf-8")


def test_unrestricted_backtest_fee_defaults_to_the_paper_sim_fee() -> None:
    from quant_os_core.ops.run_paper import SIM_FEE_RATE

    default = replay(_config("unrestricted"), {"BTC-PERP": _bars(BARS)}, Decimal("1000"))
    assert default.summary()["fee_rate"] == str(SIM_FEE_RATE) == "0.0005"
    assert default.summary()["slippage_bps"] == "5"
    explicit = replay(
        _config("unrestricted"), {"BTC-PERP": _bars(BARS)}, Decimal("1000"), fee_rate=Decimal(0)
    )
    assert explicit.summary()["fee_rate"] == "0"  # an explicit fee always wins


def test_fee_and_slippage_are_in_every_mode_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    halal = replay(HALAL, {"BTC/USD": _bars(BARS)}, Decimal("1000"), slippage_bps=Decimal("7"))
    assert halal.summary()["fee_rate"] == "0" and halal.summary()["slippage_bps"] == "7"
    data = tmp_path / "ohlc"
    _write_csv(data / "BTC-USD.csv", _bars(BARS))
    config = tmp_path / "paper.json"
    config.write_text(json.dumps({**_config("unrestricted"), "state": str(tmp_path / "s.db")}))
    args = ["--config", str(config), "--cash", "1000", "--data", str(data)]
    assert main([*args, "--out", str(tmp_path / "reports")]) == 0  # no --fee-rate given
    printed = json.loads(capsys.readouterr().out.splitlines()[0])
    assert printed["fee_rate"] == "0.0005" and printed["slippage_bps"] == "5"
