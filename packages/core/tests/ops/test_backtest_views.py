import json
import threading
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from quant_os_core.ops import backtest_views
from quant_os_core.ops.dashboard import make_handler, snapshot
from quant_os_core.ops.state import StateStore


def _trade(
    symbol: str, ratio: str, reason: str, entry: str, exit_: str, *, fees: str = "0.01"
) -> dict[str, str]:
    return {
        "symbol": symbol,
        "exit_time": "2024-02-01T00:00:00+00:00",
        "profit_ratio": ratio,
        "exit_reason": reason,
        "quantity": "2",
        "entry_price": entry,
        "exit_price": exit_,
        "fees": fees,
    }


def _save_run(root: Path, folder: str, stem: str, trades: list[dict[str, str]]) -> None:
    run = root / folder
    run.mkdir(parents=True)
    summary = {
        "strategy": stem.rsplit("_", 1)[0],
        "shariah_mode": "halal",
        "cash": stem.rsplit("_", 1)[1],
        "start": "2024-01-01",
        "end": "2024-03-31",
        "final_equity": "103.00",
        "total_return": "+3.00%",
        "cagr": "+12.50%",
        "max_drawdown": "2.00%",
        "closed_trades": len(trades),
        "win_rate": "67%",
        "blocked": {"shariah": 2},
        "buy_and_hold": {"SPUS": "+4.0%"},
    }
    periods = {
        "monthly": [{"period": "2024-01", "return": "0.01", "equity": "101.00"}],
        "yearly": [{"period": "2024", "return": "0.03", "equity": "103.00"}],
    }
    payload = {"run_at": f"{folder}Z", "config": "c.json", "summary": summary}
    payload |= {"periods": periods, "closed_trades": trades}
    (run / f"{stem}.json").write_text(json.dumps(payload), "utf-8")
    day = datetime(2024, 1, 1, tzinfo=UTC)
    rows = ["date,equity"] + [
        f"{(day + timedelta(days=i)).date()},{100 + i * 0.05:.2f}" for i in range(61)
    ]
    (run / f"{stem}_equity.csv").write_text("\n".join(rows), "utf-8")


def test_breakdown_groups_by_symbol_reason_and_bucket() -> None:
    trades = [
        _trade("SPUS", "0.03", "take_profit", "100", "103"),
        _trade("SPUS", "-0.015", "stop_loss", "100", "98.5"),
        _trade("HLAL", "0.06", "take_profit", "50", "53"),
        {"symbol": "X", "profit_ratio": "not a number"},  # skipped, not a crash
    ]
    b = backtest_views.trade_breakdown(trades)
    assert (b["trades"], b["wins"], b["losses"]) == (3, 2, 1)
    spus = next(r for r in b["by_symbol"] if r["symbol"] == "SPUS")
    assert spus["trades"] == 2 and spus["win_rate"] == 0.5
    assert Decimal(spus["pnl"]) == Decimal("2") * 3 + Decimal("2") * Decimal("-1.5") - Decimal(
        "0.02"
    )
    assert b["by_reason"] == {"take_profit": 2, "stop_loss": 1}
    counts = {(d["lo"], d["hi"]): d["count"] for d in b["distribution"]}
    assert counts[(-2.0, -1.0)] == 1 and counts[(2.0, 5.0)] == 1 and counts[(5.0, None)] == 1
    assert sum(counts.values()) == 3
    assert b["profit_factor"] == pytest.approx((5.99 + 5.99) / 3.01)  # after 0.01 fees each
    assert backtest_views.trade_breakdown([])["win_rate"] is None


def test_list_and_load_runs_and_reject_bad_ids(tmp_path: Path) -> None:
    _save_run(tmp_path, "2026-11-22_100000", "core-cost_guard_50", [])
    trades = [_trade("SPUS", "0.03", "take_profit", "100", "103")]
    _save_run(tmp_path, "2026-11-23_100000", "core-cost_guard_100", trades)
    (tmp_path / "history.csv").write_text("run_at\n", "utf-8")  # not a run folder
    (tmp_path / "2026-11-24_100000").mkdir()
    (tmp_path / "2026-11-24_100000" / "broken.json").write_text("{", "utf-8")

    runs = backtest_views.list_runs(tmp_path)
    assert [r["id"] for r in runs] == [
        "2026-11-23_100000/core-cost_guard_100",
        "2026-11-22_100000/core-cost_guard_50",
    ]
    run = backtest_views.load_run(tmp_path, runs[0]["id"])
    assert len(run["equity"]) == 61 and run["drawdown"][0] == 0.0
    assert run["metrics"]["total_return"] == pytest.approx(3.0 / 100)
    assert run["breakdown"]["trades"] == 1 and run["trades_total"] == 1
    assert run["monthly"][0]["period"] == "2024-01"
    for bad in ("../secret", "2026-11-23_100000/../../x", "nope", "2026-11-23_100000/missing"):
        with pytest.raises(backtest_views.RunNotFound):
            backtest_views.load_run(tmp_path, bad)
    assert backtest_views.list_runs(tmp_path / "absent") == []


def test_dashboard_serves_backtests_and_paper_breakdown(tmp_path: Path) -> None:
    from quant_os_core.risk_engine import ClosedTrade, ExitReason

    reports = tmp_path / "reports"
    _save_run(reports, "2026-11-23_100000", "core-cost_guard_100", [])
    store = StateStore(tmp_path / "t.db")
    store.record_close(
        ClosedTrade("SPUS", datetime(2026, 3, 2, tzinfo=UTC), Decimal("0.02"), ExitReason.SIGNAL),
        Decimal("1"),
        Decimal("100"),
        Decimal("102"),
    )
    assert snapshot(store)["breakdown"]["by_reason"] == {"signal": 1}

    handler = make_handler(store, "x" * 20, ask=lambda q, lang: {}, backtests_dir=reports)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def get(path: str) -> Any:
        return json.loads(urllib.request.urlopen(base + path, timeout=5).read())

    try:
        runs = get("/api/backtests")
        assert runs[0]["strategy"] == "core-cost_guard"
        run = get("/api/backtests/run?id=" + runs[0]["id"])
        assert run["summary"]["total_return"] == "+3.00%" and run["equity"]
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(base + "/api/backtests/run?id=..%2F..%2Fetc", timeout=5)
        assert err.value.code == 404
        page = urllib.request.urlopen(base + "/", timeout=5).read().decode()
        assert 'id="backtests"' in page and 'id="pclosed"' in page
    finally:
        httpd.shutdown()
        httpd.server_close()
