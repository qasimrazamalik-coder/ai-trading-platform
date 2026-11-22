"""Weekly paper-trading report, sent through the configured alert sinks.

    python -m quant_os_core.ops.report --config paper_core.json          # build and send
    python -m quant_os_core.ops.report --config paper_core.json --dry-run  # print only

Reads the state store only (no broker or market-data calls): equity change over 7 and 30
days, worst drawdown, orders approved and blocked (with blocked-by counts), the week's profit
after fees next to the cautious profit, how far paper fills landed from the planned prices the
simulator assumes (a round trip worse than ``SLIPPAGE_ALERT_BPS`` means the cost model is too
kind), the hit rate by confidence band (calibration), the core's drift
from its last target weights when the core loop stored them, and a warning when a fund's
``financials_source`` date in the config is older than 120 days (re-run the fund screen).
Alerts go through ntfy, webhooks or the state log (``QUANT_OS_NTFY_TOPIC``,
``QUANT_OS_WEBHOOK_URL``); Telegram is not used.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from itertools import pairwise
from pathlib import Path
from typing import Any

from quant_os_core.ops.alerts import AlertSink
from quant_os_core.ops.core_loop import TARGETS_KEY, WEIGHTS_KEY
from quant_os_core.ops.fills import fill_slippage
from quant_os_core.ops.state import StateStore

SCREEN_MAX_AGE_DAYS = 120
SLIPPAGE_ALERT_BPS = Decimal(20)  # round-trip gap between paper fills and planned prices
MIN_SLIPPAGE_TRADES = 5  # fewer trades than this say nothing about the cost model
CALIBRATION_TRADES = 30  # graded trades before confidence bands (or analysts) mean much
CONFIDENCE_BANDS = (Decimal("0.5"), Decimal("0.6"), Decimal("0.7"))  # band edges
_DATE = re.compile(r"(\d{4}-\d{2}-\d{2})")


@dataclass(frozen=True, slots=True)
class CalibrationBand:
    label: str  # e.g. "0.60-0.70"
    trades: int
    hit_rate: Decimal  # share of trades that made money after fees
    mean_confidence: Decimal


@dataclass(slots=True)
class WeeklyReport:
    now: datetime
    equity: Decimal | None = None
    change_week: Decimal | None = None  # fraction, e.g. 0.012 = +1.2%
    change_month: Decimal | None = None
    worst_drawdown_month: Decimal = Decimal(0)  # fraction below the running peak, >= 0
    worst_drawdown_all: Decimal = Decimal(0)
    approved: int = 0
    blocked: Counter[str] = field(default_factory=Counter)
    closed_trades: int = 0
    drift: dict[str, Decimal] = field(default_factory=dict)  # weight - target
    mean_profit: Decimal | None = None  # this week's trades, after fees
    mean_cautious_profit: Decimal | None = None  # same trades after spread + slippage
    entry_slippage_bps: Decimal | None = None  # mean; positive = filled worse than planned
    exit_slippage_bps: Decimal | None = None
    slippage_trades: int = 0
    calibration: list[CalibrationBand] = field(default_factory=list)
    graded_trades: int = 0  # all closed trades with a stored confidence
    warnings: list[str] = field(default_factory=list)

    @property
    def level(self) -> str:
        return "warning" if self.warnings else "info"

    def text(self) -> str:
        def pct(value: Decimal | None) -> str:
            return "n/a" if value is None else f"{value:+.2%}"

        lines = [
            f"Week to {self.now:%Y-%m-%d}",
            f"Equity: {'n/a' if self.equity is None else f'${self.equity:,.2f}'}",
            f"Change: week {pct(self.change_week)}, month {pct(self.change_month)}",
            f"Worst drawdown: 30 days {self.worst_drawdown_month:.2%}, "
            f"all time {self.worst_drawdown_all:.2%}",
            f"Orders this week: {self.approved} approved, {sum(self.blocked.values())} blocked; "
            f"closed trades {self.closed_trades}",
        ]
        if self.blocked:
            lines.append(
                "Blocked by: " + ", ".join(f"{k} {v}" for k, v in self.blocked.most_common())
            )
        if self.mean_profit is not None and self.mean_cautious_profit is not None:
            lines.append(
                f"Mean trade this week: {self.mean_profit:+.2%} after fees, "
                f"{self.mean_cautious_profit:+.2%} cautious (judge the strategy on this one)"
            )
        if self.entry_slippage_bps is not None and self.exit_slippage_bps is not None:
            lines.append(
                f"Fills vs plan ({self.slippage_trades} trades): entry "
                f"{self.entry_slippage_bps:+.1f} bp, exit {self.exit_slippage_bps:+.1f} bp "
                "(positive = worse than the simulator assumes)"
            )
        if self.calibration:
            lines.append(
                f"Calibration ({self.graded_trades} graded trades"
                + (
                    f"; under {CALIBRATION_TRADES}, read as noise"
                    if self.graded_trades < CALIBRATION_TRADES
                    else ""
                )
                + "): "
                + ", ".join(
                    f"{b.label} {b.hit_rate:.0%} hit of {b.trades} (said {b.mean_confidence:.0%})"
                    for b in self.calibration
                )
            )
        if self.drift:
            lines.append(
                "Core drift vs target: "
                + ", ".join(f"{s} {d:+.1%}" for s, d in sorted(self.drift.items()))
            )
        lines.extend(f"WARNING: {w}" for w in self.warnings)
        return "\n".join(lines)


def _value_at(curve: Sequence[tuple[datetime, Decimal]], when: datetime) -> Decimal | None:
    """Last equity at or before ``when`` (None when the curve starts later)."""

    before = [e for t, e in curve if t <= when]
    return before[-1] if before else None


def _drawdown(values: Sequence[Decimal]) -> Decimal:
    peak, worst = Decimal(0), Decimal(0)
    for value in values:
        peak = max(peak, value)
        if peak > 0:
            worst = max(worst, (peak - value) / peak)
    return worst


def _change(now_value: Decimal, then: Decimal | None) -> Decimal | None:
    return None if then is None or then <= 0 else now_value / then - 1


def _decimal(raw: object) -> Decimal | None:
    try:
        value = Decimal(str(raw))
    except ArithmeticError:
        return None
    return value if value.is_finite() else None


def _band(confidence: Decimal) -> str:
    edges = (Decimal(0), *CONFIDENCE_BANDS, Decimal(1))
    low, high = edges[-2], edges[-1]  # the top band also holds a confidence of exactly 1
    for lower, upper in pairwise(edges):
        if confidence < upper:
            low, high = lower, upper
            break
    return f"{low:.2f}-{high:.2f}"


def calibration_bands(rows: Sequence[Mapping[str, Any]]) -> list[CalibrationBand]:
    """Hit rate by stated confidence: a well-calibrated 0.6 wins about 60% of the time.

    Rows are ``closed_trades`` rows; trades stored before confidence was recorded are skipped.
    A position sold in parts counts once, by the quantity-weighted profit of its parts.
    """

    positions: dict[str, tuple[Decimal, Decimal, Decimal]] = {}  # id -> confidence, sum, qty
    for index, row in enumerate(rows):
        confidence, profit = _decimal(row.get("confidence")), _decimal(row.get("profit_ratio"))
        if confidence is None or profit is None:
            continue
        quantity = _decimal(row.get("quantity")) or Decimal(1)
        key = str(row.get("position_id") or f"row:{index}")
        _, weighted, total = positions.get(key, (confidence, Decimal(0), Decimal(0)))
        positions[key] = (confidence, weighted + profit * quantity, total + quantity)
    groups: dict[str, list[tuple[Decimal, bool]]] = {}
    for confidence, weighted, total in positions.values():
        groups.setdefault(_band(confidence), []).append((confidence, weighted / total > 0))
    return [
        CalibrationBand(
            label,
            len(items),
            Decimal(sum(1 for _, won in items if won)) / len(items),
            sum((c for c, _ in items), Decimal(0)) / len(items),
        )
        for label, items in sorted(groups.items())
    ]


def screening_warnings(config: Mapping[str, Any], today: date) -> list[str]:
    """Funds whose screening data is missing or older than ``SCREEN_MAX_AGE_DAYS``."""

    out: list[str] = []
    for row in config.get("universe") or []:
        symbol = str(row.get("symbol", "?")).upper()
        if row.get("asset_class") not in ("etf", "equity"):  # crypto uses token screens
            continue
        if not row.get("financials"):
            out.append(f"{symbol} has no financials: the Shariah gate blocks it (R6)")
            continue
        match = _DATE.search(str(row.get("financials_source") or ""))
        if not match:
            out.append(f"{symbol} financials have no dated source; re-run the fund screen")
            continue
        age = (today - date.fromisoformat(match.group(1))).days
        if age > SCREEN_MAX_AGE_DAYS:
            out.append(
                f"{symbol} screening data is {age} days old (> {SCREEN_MAX_AGE_DAYS}); "
                "re-run the fund screen"
            )
    return out


def build_report(
    store: StateStore, config: Mapping[str, Any], now: datetime | None = None
) -> WeeklyReport:
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    report = WeeklyReport(now)
    week_ago, month_ago = now - timedelta(days=7), now - timedelta(days=30)
    curve = [(t, e) for t, e in store.equity_curve(100_000) if t <= now]
    if curve:
        report.equity = curve[-1][1]
        report.change_week = _change(report.equity, _value_at(curve, week_ago))
        report.change_month = _change(report.equity, _value_at(curve, month_ago))
        report.worst_drawdown_all = _drawdown([e for _, e in curve])
        report.worst_drawdown_month = _drawdown([e for t, e in curve if t >= month_ago])
    else:
        report.warnings.append("no equity snapshots yet: is the paper loop running?")
    for row in store.recent("decisions", 100_000):
        if not week_ago <= datetime.fromisoformat(row["time"]) <= now:
            continue
        if row["approved"]:
            report.approved += 1
        else:
            report.blocked[str(row["blocked_by"] or "unknown")] += 1
    report.closed_trades = sum(
        1 for t in store.closed_trades(100_000) if week_ago <= t.exit_time <= now
    )
    _execution_quality(report, store.recent("closed_trades", 100_000), week_ago, now)
    targets_raw, weights_raw = store.get_value(TARGETS_KEY), store.get_value(WEIGHTS_KEY)
    if targets_raw:
        targets = {s: Decimal(w) for s, w in json.loads(targets_raw).items()}
        weights = {s: Decimal(w) for s, w in json.loads(weights_raw or "{}").items()}
        report.drift = {s: weights.get(s, Decimal(0)) - t for s, t in targets.items()}
    report.warnings.extend(screening_warnings(config, now.date()))
    if store.kill_switch_on():
        report.warnings.append("kill switch is ON: no new trades")
    return report


def _execution_quality(
    report: WeeklyReport, rows: Sequence[Mapping[str, Any]], since: datetime, now: datetime
) -> None:
    """Profit after fees vs cautious, fill slippage vs plan, and calibration bands."""

    week = [r for r in rows if since <= datetime.fromisoformat(r["exit_time"]) <= now]
    pairs = [
        (net, cautious)
        for r in week
        if (net := _decimal(r.get("profit_ratio"))) is not None
        and (cautious := _decimal(r.get("cautious_profit_ratio"))) is not None
    ]
    if pairs:
        report.mean_profit = sum((n for n, _ in pairs), Decimal(0)) / len(pairs)
        report.mean_cautious_profit = sum((c for _, c in pairs), Decimal(0)) / len(pairs)
    slippage = fill_slippage(week)
    if slippage is not None:
        report.slippage_trades = slippage.trades
        report.entry_slippage_bps = slippage.entry_bps
        report.exit_slippage_bps = slippage.exit_bps
        gap = slippage.round_trip_bps
        if slippage.trades >= MIN_SLIPPAGE_TRADES and gap > SLIPPAGE_ALERT_BPS:
            report.warnings.append(
                f"paper fills were {gap:.1f} bp worse per round trip than planned (over "
                f"{SLIPPAGE_ALERT_BPS} bp): raise the spread and slippage in the cost model"
            )
    report.calibration = calibration_bands(rows)
    report.graded_trades = sum(b.trades for b in report.calibration)
    if report.graded_trades >= CALIBRATION_TRADES:
        for band in report.calibration:
            if band.trades >= 10 and band.hit_rate < band.mean_confidence - Decimal("0.15"):
                report.warnings.append(
                    f"confidence band {band.label} wins {band.hit_rate:.0%} but claims "
                    f"{band.mean_confidence:.0%}: the confidence layer is over-confident"
                )


def send_report(report: WeeklyReport, sink: AlertSink) -> None:
    sink.send(report.level, "weekly paper report", report.text())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Weekly paper-trading report")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--state", type=Path, help="state file (default: the config's)")
    parser.add_argument("--dry-run", action="store_true", help="print, do not send")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text("utf-8"))
    from quant_os_core.ops.run_paper import resolved_state

    store = StateStore(args.state or resolved_state(args.config))
    report = build_report(store, config)
    print(report.text(), file=sys.stdout)
    if not args.dry_run:
        from quant_os_core.ops.run_paper import _alerts

        send_report(report, _alerts(config, store))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
