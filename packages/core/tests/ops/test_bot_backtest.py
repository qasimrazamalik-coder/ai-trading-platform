import csv
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from quant_os_core.agents.exits import Bar
from quant_os_core.ops.bot_backtest import main, replay, save

T0 = datetime(2024, 1, 1, tzinfo=UTC)


def _bars(n: int) -> list[Bar]:
    """A steady uptrend with a pullback every 40 days: enough for breakouts to fire."""

    out, price = [], Decimal("100")
    for i in range(n):
        price *= Decimal("0.97") if i % 40 == 39 else Decimal("1.004")
        out.append(
            Bar(T0 + timedelta(days=i), price * Decimal("1.01"), price * Decimal("0.99"), price)
        )
    return out


CONFIG = {
    "dial": "balanced",
    "signal": "donchian",
    "universe": [{"symbol": "BTC/USD", "asset_class": "crypto", "token_category": "layer1"}],
}


@pytest.mark.parametrize("cash", ["50", "100"])
def test_replay_runs_the_bot_from_a_small_balance(cash: str) -> None:
    result = replay(CONFIG, {"BTC/USD": _bars(420)}, Decimal(cash))
    assert result.cash == Decimal(cash) and result.final_equity > 0
    assert result.start >= T0 + timedelta(days=200)  # after the warm-up
    assert len(result.equity) == 420 - 200
    assert result.strategy == "donchian" and result.shariah_mode == "halal"
    assert "BTC/USD" in result.buy_and_hold


def test_runs_are_saved_for_later_comparison(tmp_path: Path) -> None:
    result = replay(CONFIG, {"BTC/USD": _bars(300)}, Decimal("50"))
    run_at = datetime(2026, 11, 23, 12, tzinfo=UTC)
    summary = save(result, Path("paper.json"), tmp_path, run_at)
    saved = json.loads(summary.read_text("utf-8"))
    assert saved["summary"]["cash"] == "50" and "closed_trades" in saved
    assert (summary.parent / "donchian_50_equity.csv").exists()
    save(result, Path("paper.json"), tmp_path, run_at + timedelta(minutes=1))
    with (tmp_path / "history.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2 and rows[0]["cash"] == "50" and rows[0]["strategy"] == "donchian"


def test_cli_backtests_each_balance(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = tmp_path / "ohlc"
    data.mkdir()
    with (data / "BTC-USD.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "high", "low", "close"])
        for bar in _bars(260):
            writer.writerow([bar.time.isoformat(), bar.high, bar.low, bar.close])
    config = tmp_path / "paper.json"
    config.write_text(json.dumps({**CONFIG, "state": str(tmp_path / "s.db")}), "utf-8")
    out = tmp_path / "reports"
    assert (
        main(
            ["--config", str(config), "--cash", "50", "100", "--data", str(data), "--out", str(out)]
        )
        == 0
    )
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [p["cash"] for p in printed] == ["50", "100"]
    assert len(list(out.glob("*/donchian_*.json"))) == 2
