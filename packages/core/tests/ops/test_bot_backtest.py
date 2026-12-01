import csv
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from quant_os_core.agents.exits import Bar
from quant_os_core.ops.bot_backtest import (
    blend_curves,
    blend_report,
    compare,
    curve_stats,
    main,
    period_returns,
    period_stats,
    replay,
    save,
)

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


def test_period_returns_cover_day_week_month_and_year() -> None:
    curve = [
        (datetime(2025, 12, 30, tzinfo=UTC), Decimal("100")),
        (datetime(2025, 12, 31, tzinfo=UTC), Decimal("110")),
        (datetime(2026, 1, 2, tzinfo=UTC), Decimal("99")),
    ]
    periods = period_returns(curve)
    assert [r["period"] for r in periods["yearly"]] == ["2025", "2026"]
    assert Decimal(periods["yearly"][0]["return"]) == Decimal("0.1")  # 100 -> 110
    assert Decimal(periods["yearly"][1]["return"]) == Decimal("-0.1")  # 110 -> 99
    assert [r["period"] for r in periods["monthly"]] == ["2025-12", "2026-01"]
    assert len(periods["daily"]) == 3 and len(periods["weekly"]) == 1  # one ISO week
    stats = period_stats(periods["daily"])
    assert stats["periods"] == "3" and stats["best"] == "+10.00%" and stats["up_share"] == "33%"


def test_compare_ranks_the_latest_run_per_label(tmp_path: Path) -> None:
    result = replay(CONFIG, {"BTC/USD": _bars(300)}, Decimal("50"))
    t = datetime(2026, 11, 23, 12, tzinfo=UTC)
    save(result, Path("p.json"), tmp_path, t)
    result.strategy = "variant-b"
    save(result, Path("p.json"), tmp_path, t + timedelta(minutes=1))
    table = compare(tmp_path / "history.csv", tmp_path / "comparison.md")
    assert "donchian" in table and "variant-b" in table
    assert "2 runs saved" in (tmp_path / "comparison.md").read_text("utf-8")


def _curve(daily: list[float], start: Decimal = Decimal("100")) -> list[tuple[datetime, Decimal]]:
    out, value = [], start
    for i, step in enumerate(daily):
        value *= Decimal(str(1 + step))
        out.append((T0 + timedelta(days=i), value))
    return out


def test_curve_stats_give_cagr_drawdown_sharpe_and_calmar() -> None:
    curve = _curve([0.002, -0.001] * 200)
    stats = curve_stats([(d, float(v)) for d, v in curve])
    assert stats["cagr"] > 0 and 0 < stats["max_drawdown"] < 0.01
    assert stats["sharpe"] > 1 and stats["calmar"] == pytest.approx(
        stats["cagr"] / stats["max_drawdown"]
    )
    assert curve_stats([(T0, 100.0)]) == {}  # too short to judge


def test_compare_adds_risk_adjusted_stats_and_the_benchmark(tmp_path: Path) -> None:
    result = replay(CONFIG, {"BTC/USD": _bars(420)}, Decimal("50"))
    t = datetime(2026, 11, 23, 12, tzinfo=UTC)
    smooth = replace(result, strategy="smooth", equity=_curve([0.001] * 150 + [-0.0005] * 70))
    noisy = replace(result, strategy="noisy", equity=_curve([0.02, -0.019] * 110))
    save(noisy, Path("p.json"), tmp_path, t)
    save(smooth, Path("p.json"), tmp_path, t + timedelta(minutes=1))
    benchmark = [Bar(d, v, v, v) for d, v in _curve([0.0005] * 400)]
    table = compare(tmp_path / "history.csv", tmp_path / "comparison.md", benchmark, "SPUS")
    header, _, first, second = table.splitlines()[:4]
    assert "Sharpe" in header and "Calmar" in header and "Deflated Sharpe" in header
    assert "SPUS per year" in header and "vs SPUS" in header
    assert first.startswith("| smooth") and second.startswith("| noisy")  # ranked by Sharpe
    assert "n/a" not in first
    assert "SPUS buy-and-hold" in (tmp_path / "comparison.md").read_text("utf-8")


def test_compare_still_works_without_equity_files_or_benchmark(tmp_path: Path) -> None:
    result = replay(CONFIG, {"BTC/USD": _bars(300)}, Decimal("50"))
    summary = save(result, Path("p.json"), tmp_path, datetime(2026, 11, 23, tzinfo=UTC))
    (summary.parent / "donchian_50_equity.csv").unlink()
    table = compare(tmp_path / "history.csv")
    assert "donchian" in table and "n/a" in table


def test_blend_holds_two_accounts_without_rebalancing() -> None:
    days = [T0 + timedelta(days=i) for i in range(3)]
    core = [(days[0], 100.0), (days[1], 110.0), (days[2], 121.0)]
    bots = [(days[0], 50.0), (days[1], 50.0), (days[2], 45.0)]
    mixed = blend_curves(core, bots, 0.8)
    assert [d for d, _ in mixed] == days
    assert mixed[0][1] == pytest.approx(1.0)
    assert mixed[1][1] == pytest.approx(0.8 * 1.1 + 0.2 * 1.0)
    assert mixed[2][1] == pytest.approx(0.8 * 1.21 + 0.2 * 0.9)
    gap = [(days[0], 1.0), (days[2], 2.0)]  # only days both accounts have count
    assert [d for d, _ in blend_curves(core, gap, 0.5)] == [days[0], days[2]]


def test_blend_report_scores_each_split(tmp_path: Path) -> None:
    result = replay(CONFIG, {"BTC/USD": _bars(420)}, Decimal("100"))
    t = datetime(2026, 11, 23, 12, tzinfo=UTC)
    save(
        replace(result, strategy="core", equity=_curve([0.001] * 150 + [-0.0005] * 70)),
        Path("p"),
        tmp_path,
        t,
    )
    save(
        replace(result, strategy="bots", equity=_curve([0.02, -0.019] * 110)),
        Path("p"),
        tmp_path,
        t,
    )
    benchmark = [Bar(d, v, v, v) for d, v in _curve([0.0005] * 400)]
    out = tmp_path / "blend.md"
    table = blend_report(
        tmp_path / "history.csv", "core", "bots", "100", (1.0, 0.8, 0.5), benchmark, "SPUS", out
    )
    rows = table.splitlines()[2:]
    assert [r.split("|")[1].strip() for r in rows] == ["100% / 0%", "80% / 20%", "50% / 50%"]
    assert "n/a" not in table and "SPUS" in out.read_text("utf-8")
    with pytest.raises(ValueError, match="no saved run"):
        blend_report(tmp_path / "history.csv", "core", "missing", "100", (0.8,))
