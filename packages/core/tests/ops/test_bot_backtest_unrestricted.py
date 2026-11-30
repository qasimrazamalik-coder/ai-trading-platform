"""Backtests in unrestricted mode: the simulated derivatives book, carry and honest labels."""

from __future__ import annotations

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
from quant_os_core.ops import paper_loop
from quant_os_core.ops.bot_backtest import replay, save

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


def _pullback_bars(n: int) -> list[Bar]:
    """The fixture of test_bot_backtest: an uptrend with a pullback every 40 days."""

    out, price = [], Decimal("100")
    for i in range(n):
        price *= Decimal("0.97") if i % 40 == 39 else Decimal("1.004")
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


def test_halal_backtest_unchanged() -> None:
    result = replay(HALAL, {"BTC/USD": _pullback_bars(420)}, Decimal("100"))
    summary = result.summary()
    assert summary.pop("destination") == "backtest" and summary.pop("unmodelled_costs") == ()
    assert summary == {
        "blocked": {},
        "buy_and_hold": {"BTC/USD": "+101.8%"},
        "cagr": "+0.00%",
        "cash": "100",
        "cautious_mean_trade": "n/a",
        "closed_trades": 0,
        "end": "2025-02-23",
        "final_equity": "100.00",
        "max_drawdown": "0.00%",
        "orders": 0,
        "shariah_mode": "halal",
        "start": "2024-07-19",
        "strategy": "donchian",
        "total_return": "+0.00%",
        "win_rate": "n/a",
        "years": 0.6,
    }
