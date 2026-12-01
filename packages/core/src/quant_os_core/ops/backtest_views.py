"""Read saved bot backtests for the dashboard, and break closed trades down by symbol, exit
reason and size of result (used for both backtests and paper trading).

``ops.bot_backtest`` saves each run as ``<out>/<YYYY-MM-DD_HHMMSS>/<strategy>_<cash>.json`` with
``<strategy>_<cash>_equity.csv`` beside it. Nothing here writes: the dashboard only reads.
A run id is ``<folder>/<stem>``; ids are checked against a strict pattern and must resolve
inside the reports folder, so a request cannot read any other file.
"""

from __future__ import annotations

import csv
import json
import re
import threading
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from quant_os_core.ops import analytics

RUN_ID = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{6}/[A-Za-z0-9@._+\-]{1,120}$")
MAX_FILE = 20_000_000  # bytes; larger summaries are skipped rather than loaded
MAX_RUNS = 500
MAX_TRADES = 300  # newest closed trades sent to the page
# Edges of the trade-result buckets, in percent.
BUCKETS: tuple[float, ...] = (-5.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0)

_lock = threading.Lock()
_cache: dict[Path, tuple[float, dict[str, Any]]] = {}


class RunNotFound(LookupError):
    """The run id is malformed or no such run is saved."""


def _dec(raw: Any) -> Decimal | None:
    if raw is None or raw == "":
        return None
    try:
        value = Decimal(str(raw))
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def _read_json(path: Path) -> dict[str, Any] | None:
    """Parsed summary file; None when unreadable, too large or not a run summary."""

    try:
        if path.stat().st_size > MAX_FILE:
            return None
        data = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("summary"), dict):
        return None
    return data


def _entry(path: Path) -> dict[str, Any] | None:
    """The run's row for the picker, cached by modification time (only the small row is
    kept, not the whole file, so many runs stay cheap in memory)."""

    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    with _lock:
        hit = _cache.get(path)
        if hit is not None and hit[0] == mtime:
            return hit[1]
    if not RUN_ID.fullmatch(f"{path.parent.name}/{path.stem}"):
        return None  # the run endpoint would refuse this id, so do not offer it
    data = _read_json(path)
    if data is None:
        return None
    s = data["summary"]
    row = {
        "id": f"{path.parent.name}/{path.stem}",
        "run_at": str(data.get("run_at", "")),
        "strategy": str(s.get("strategy", "")),
        "shariah_mode": str(s.get("shariah_mode", "")),
        "cash": str(s.get("cash", "")),
        "start": str(s.get("start", "")),
        "end": str(s.get("end", "")),
        "final_equity": str(s.get("final_equity", "")),
        "total_return": str(s.get("total_return", "")),
        "cagr": str(s.get("cagr", "")),
        "max_drawdown": str(s.get("max_drawdown", "")),
        "closed_trades": s.get("closed_trades", 0),
        "win_rate": str(s.get("win_rate", "")),
    }
    with _lock:
        _cache[path] = (mtime, row)
    return row


def _summary_files(root: Path) -> Iterable[Path]:
    if not root.is_dir():
        return []
    files: list[Path] = []
    for folder in root.iterdir():
        if folder.is_dir() and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{6}", folder.name):
            files.extend(p for p in folder.glob("*.json") if p.is_file())
    return files


def list_runs(root: Path) -> list[dict[str, Any]]:
    """Saved runs, newest first: what the run picker and the runs table show."""

    runs = [row for row in map(_entry, _summary_files(root)) if row is not None]
    runs.sort(key=lambda r: (r["run_at"], r["id"]), reverse=True)
    return runs[:MAX_RUNS]


def _resolve(root: Path, run_id: str) -> Path:
    if not RUN_ID.fullmatch(run_id):
        raise RunNotFound(run_id)
    base = root.resolve()
    path = (base / f"{run_id}.json").resolve()
    if base not in path.parents or not path.is_file():
        raise RunNotFound(run_id)
    return path


def _equity(path: Path) -> list[tuple[str, float]]:
    curve = path.with_name(f"{path.stem}_equity.csv")
    try:
        if curve.stat().st_size > MAX_FILE:
            return []
        with curve.open(encoding="utf-8", newline="") as handle:
            rows = []
            for row in csv.DictReader(handle):
                value = _dec(row.get("equity"))
                if value is not None and row.get("date"):
                    rows.append((str(row["date"])[:10], float(value)))
            return rows
    except (OSError, csv.Error):
        return []


def drawdown(curve: Sequence[tuple[str, float]]) -> list[float]:
    peak, out = 0.0, []
    for _, value in curve:
        peak = max(peak, value)
        out.append(value / peak - 1 if peak > 0 else 0.0)
    return out


def _pnl(trade: Mapping[str, Any]) -> Decimal | None:
    qty, entry, exit_ = (_dec(trade.get(k)) for k in ("quantity", "entry_price", "exit_price"))
    if qty is None or entry is None or exit_ is None:
        return None
    return qty * (exit_ - entry) - (_dec(trade.get("fees")) or Decimal(0))


def _bucket_edges() -> list[tuple[float | None, float | None]]:
    """(low, high) percent edges of each bucket; None is open-ended."""

    lows: list[float | None] = [None, *BUCKETS]
    highs: list[float | None] = [*BUCKETS, None]
    return list(zip(lows, highs, strict=True))


def trade_breakdown(trades: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Closed trades by symbol and exit reason, a histogram of results and win/loss totals.

    Money is the trade's own profit after fees (quantity x price move - fees) as a string;
    ratios are floats. Trades without prices count in the tallies but not in profit.
    """

    by_symbol: dict[str, dict[str, Any]] = {}
    by_reason: dict[str, int] = {}
    counts = [0] * (len(BUCKETS) + 1)
    wins: list[Decimal] = []
    losses: list[Decimal] = []
    gains = Decimal(0)
    pains = Decimal(0)
    fees = Decimal(0)
    for t in trades:
        ratio = _dec(t.get("profit_ratio"))
        if ratio is None:
            continue
        symbol = str(t.get("symbol", "?"))
        reason = str(t.get("exit_reason", "") or "unknown")
        pnl = _pnl(t)
        fees += _dec(t.get("fees")) or Decimal(0)
        row = by_symbol.setdefault(
            symbol, {"trades": 0, "wins": 0, "pnl": Decimal(0), "ratio_sum": Decimal(0)}
        )
        row["trades"] += 1
        row["ratio_sum"] += ratio
        if ratio > 0:
            row["wins"] += 1
            wins.append(ratio)
        else:
            losses.append(ratio)
        if pnl is not None:
            row["pnl"] += pnl
            if pnl > 0:
                gains += pnl
            else:
                pains += pnl
        by_reason[reason] = by_reason.get(reason, 0) + 1
        pct = float(ratio * 100)
        counts[sum(1 for edge in BUCKETS if pct >= edge)] += 1
    total = len(wins) + len(losses)
    symbols = [
        {
            "symbol": s,
            "trades": r["trades"],
            "wins": r["wins"],
            "win_rate": r["wins"] / r["trades"],
            "pnl": f"{r['pnl']:.2f}",
            "mean_return": float(r["ratio_sum"] / r["trades"]),
        }
        for s, r in by_symbol.items()
    ]
    symbols.sort(key=lambda r: (-r["trades"], r["symbol"]))
    return {
        "trades": total,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": len(wins) / total if total else None,
        "avg_win": float(sum(wins) / len(wins)) if wins else None,
        "avg_loss": float(sum(losses) / len(losses)) if losses else None,
        "best": float(max(wins + losses)) if total else None,
        "worst": float(min(wins + losses)) if total else None,
        "net_pnl": f"{gains + pains:.2f}",
        "fees": f"{fees:.2f}",
        "profit_factor": float(gains / -pains) if pains < 0 else None,
        "by_symbol": symbols,
        "by_reason": dict(sorted(by_reason.items(), key=lambda kv: (-kv[1], kv[0]))),
        "distribution": [
            {"lo": lo, "hi": hi, "count": n}
            for (lo, hi), n in zip(_bucket_edges(), counts, strict=True)
        ],
    }


def load_run(root: Path, run_id: str) -> dict[str, Any]:
    """One run in full: summary, equity and drawdown, metrics, period returns, breakdowns
    and the newest closed trades. Raises :class:`RunNotFound`."""

    path = _resolve(root, run_id)
    data = _read_json(path)
    if data is None:
        raise RunNotFound(run_id)
    curve = _equity(path)
    trades = [t for t in data.get("closed_trades") or [] if isinstance(t, dict)]
    ratios = [float(r) for r in (_dec(t.get("profit_ratio")) for t in trades) if r is not None]
    raw_periods = data.get("periods")
    periods: dict[str, Any] = raw_periods if isinstance(raw_periods, dict) else {}
    newest = sorted(trades, key=lambda t: str(t.get("exit_time", "")), reverse=True)
    return {
        "id": run_id,
        "run_at": str(data.get("run_at", "")),
        "config": str(data.get("config", "")),
        "summary": data["summary"],
        "metrics": analytics.metrics(list(curve), ratios),
        "equity": [[d, v] for d, v in curve],
        "drawdown": drawdown(curve),
        "monthly": list(periods.get("monthly") or []),
        "yearly": list(periods.get("yearly") or []),
        "breakdown": trade_breakdown(trades),
        "trades": newest[:MAX_TRADES],
        "trades_total": len(trades),
    }
