"""Backtest the bot itself at a given starting balance, and keep every run for learning.

    python -m quant_os_core.ops.bot_backtest --config paper_core.json --cash 50 100

It replays the real decision path that paper trading uses (``run_paper.build_trader``: the
signal or the diversified core, the Shariah gate in the configured mode, protections, the
risk engine, the edge-over-cost filter, exits and fees) over the daily bars in ``data/ohlc``,
with the in-memory :class:`~quant_os_core.execution.broker.PaperBroker` in place of Alpaca (in
unrestricted mode, an in-memory ``SimDerivativesBroker`` with carry costs, never a state file).
It is offline: no broker or market-data calls, and no keys are needed.

Execution model, kept cautious: every fund is marked at the day's close, orders fill at that
close moved 5 bp against the trade, and stops are checked on closes (a stop hit during the
day exits at the close, not at the stop). Analyst seats on the agent board are empty, so the
council gives no opinion.

Every run is saved under ``--out`` (default ``reports/backtests``):

* ``<run>/<strategy>_<cash>.json`` - the summary, the settings used and the closed trades;
* ``<run>/<strategy>_<cash>_equity.csv`` - the daily equity curve;
* ``history.csv`` - one row per run, appended, so runs can be compared over time and against
  paper trading (``ops.report`` reads the paper side from the state file).

``--compare`` ranks the latest run of every strategy by Sharpe and sets each one beside a
buy-and-hold benchmark (``--benchmark``, default SPUS) over that run's own window, with Calmar
and a deflated Sharpe that discounts for how many strategies were tried. The stats come from
each run's saved equity curve, so older runs are scored too.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from itertools import pairwise
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

from quant_os_core.agents.exits import Bar
from quant_os_core.execution.broker import PaperBroker
from quant_os_core.execution.contracts import load_contracts
from quant_os_core.execution.sim_derivatives import SimDerivativesBroker

# What an unrestricted backtest does not price. Short, stable strings: reports are compared.
UNMODELLED_COSTS = (
    "roll spread and slippage: fees only",
    "next-contract expiry after a roll",
    "financing charged as a flat rate on both sides",
    "funding at the spec's fixed rate, not the historical one",
    "margin calls checked at the daily close only",
    "perp marked from spot (basis ignored)",
)
_FORCED_PREFIXES = ("LIQ-", "EXPIRY-")

WARMUP = 200  # bars before the first step: indicators need history
LOOKBACK = 300  # bars handed to the bot each step; vol_target needs 272
HISTORY_FIELDS = (
    "run_at",
    "config",
    "strategy",
    "shariah_mode",
    "cash",
    "start",
    "end",
    "years",
    "final_equity",
    "total_return",
    "cagr",
    "max_drawdown",
    "orders",
    "closed_trades",
    "win_rate",
    "cautious_mean_trade",
)


@dataclass(slots=True)
class BacktestResult:
    strategy: str
    shariah_mode: str
    cash: Decimal
    start: datetime
    end: datetime
    final_equity: Decimal
    max_drawdown: Decimal
    orders: int
    blocked: dict[str, int]
    closed_trades: list[dict[str, Any]]
    equity: list[tuple[datetime, Decimal]] = field(repr=False)
    buy_and_hold: dict[str, float]
    unmodelled_costs: tuple[str, ...] = ()
    carry_total: Decimal | None = None  # unrestricted only: funding, financing, borrow, fees
    forced_closes: int | None = None  # unrestricted only: liquidations and expiry closes
    fee_rate: Decimal = Decimal("0")  # per side, as charged in this run
    slippage_bps: Decimal = Decimal("5")

    @property
    def years(self) -> float:
        return (self.end - self.start).days / 365.25

    @property
    def total_return(self) -> Decimal:
        return self.final_equity / self.cash - 1

    @property
    def cagr(self) -> float:
        if self.years <= 0 or self.final_equity <= 0:
            return 0.0
        growth: float = float(self.final_equity / self.cash) ** (1 / self.years)
        return growth - 1

    @property
    def win_rate(self) -> float | None:
        if not self.closed_trades:
            return None
        wins = sum(1 for t in self.closed_trades if Decimal(t["profit_ratio"]) > 0)
        return wins / len(self.closed_trades)

    @property
    def cautious_mean_trade(self) -> Decimal | None:
        values = [
            Decimal(t["cautious_profit_ratio"])
            for t in self.closed_trades
            if t.get("cautious_profit_ratio")
        ]
        return sum(values, Decimal(0)) / len(values) if values else None

    def summary(self) -> dict[str, Any]:
        def pct(value: float | Decimal | None) -> str:
            return "n/a" if value is None else f"{float(value):+.2%}"

        carry: dict[str, Any] = {}
        if self.carry_total is not None:
            carry = {"carry_total": f"{self.carry_total:.4f}", "forced_closes": self.forced_closes}
        return {
            "strategy": self.strategy,
            "shariah_mode": self.shariah_mode,
            "destination": "backtest",
            "unmodelled_costs": self.unmodelled_costs,
            **carry,
            "fee_rate": str(self.fee_rate),
            "slippage_bps": str(self.slippage_bps),
            "cash": str(self.cash),
            "start": self.start.date().isoformat(),
            "end": self.end.date().isoformat(),
            "years": round(self.years, 2),
            "final_equity": f"{self.final_equity:.2f}",
            "total_return": pct(self.total_return),
            "cagr": pct(self.cagr),
            "max_drawdown": f"{float(self.max_drawdown):.2%}",
            "orders": self.orders,
            "closed_trades": len(self.closed_trades),
            "win_rate": "n/a" if self.win_rate is None else f"{self.win_rate:.0%}",
            "cautious_mean_trade": pct(self.cautious_mean_trade),
            "blocked": self.blocked,
            "buy_and_hold": {s: f"{v:+.1%}" for s, v in self.buy_and_hold.items()},
            "period_stats": {
                period: period_stats(rows) for period, rows in period_returns(self.equity).items()
            },
            "yearly": {
                r["period"]: f"{float(r['return']):+.1%}"
                for r in period_returns(self.equity)["yearly"]
            },
        }


PERIODS = ("daily", "weekly", "monthly", "yearly")


def _period_key(day: datetime, period: str) -> str:
    if period == "daily":
        return day.date().isoformat()
    if period == "weekly":
        year, week, _ = day.isocalendar()
        return f"{year}-W{week:02d}"
    if period == "monthly":
        return f"{day:%Y-%m}"
    return f"{day:%Y}"


def period_returns(equity: Sequence[tuple[datetime, Decimal]]) -> dict[str, list[dict[str, str]]]:
    """Return per day, ISO week, month and year: each period's last equity against the last
    equity before it (the first period against the starting equity)."""

    out: dict[str, list[dict[str, str]]] = {}
    for period in PERIODS:
        closes: dict[str, Decimal] = {}
        for day, value in equity:
            closes[_period_key(day, period)] = value  # the last value in the period wins
        rows, previous = [], equity[0][1] if equity else Decimal(0)
        for key, value in closes.items():
            change = value / previous - 1 if previous > 0 else Decimal(0)
            rows.append({"period": key, "return": f"{change:.6f}", "equity": f"{value:.2f}"})
            previous = value
        out[period] = rows
    return out


def period_stats(rows: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Count, mean, best, worst and share of up periods."""

    values = [Decimal(r["return"]) for r in rows]
    if not values:
        return {"periods": "0"}
    return {
        "periods": str(len(values)),
        "mean": f"{sum(values, Decimal(0)) / len(values):+.3%}",
        "best": f"{max(values):+.2%}",
        "worst": f"{min(values):+.2%}",
        "up_share": f"{sum(1 for v in values if v > 0) / len(values):.0%}",
    }


def _strategy_name(config: Mapping[str, Any]) -> str:
    if config.get("strategy") == "core":
        return f"core-{(config.get('core') or {}).get('gate', 'cost_guard')}"
    if config.get("agents"):
        return "agents-" + "-".join(config["agents"])
    return str(config.get("signal") or "donchian")


def replay(
    config: Mapping[str, Any],
    history: Mapping[str, Sequence[Bar]],
    cash: Decimal,
    *,
    fee_rate: Decimal | None = None,
    slippage_bps: Decimal = Decimal("5"),
    start: datetime | None = None,
    end: datetime | None = None,
) -> BacktestResult:
    """Run the bot over ``history`` (symbol -> daily bars, oldest first) from ``cash``.

    ``fee_rate`` (per side) defaults to 0 in halal and conventional mode (Alpaca stocks) and to
    the paper simulator's ``SIM_FEE_RATE`` in unrestricted mode, so a backtest is not cheaper
    than the paper book it stands for. An explicit value always wins.
    """

    from quant_os_core.ops.run_paper import (
        SIM_FEE_RATE,
        _require_unit_contracts,
        build_trader,
        shariah_mode,
        unrestricted_max_leverage,
    )

    # build_trader constructs its Alpaca adapter, which wants keys. The adapter is replaced
    # by the in-memory broker below before any call, so placeholders are enough and nothing
    # reaches the network; real keys, if set, are left untouched and unused.
    names = ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY")
    saved = {name: os.environ.get(name) for name in names}
    for name in names:
        os.environ.setdefault(name, "offline-backtest")
    scratch = Path(tempfile.mkdtemp(prefix="bot-backtest-"))
    run_config = {
        **config,
        "alerts": {},
        "state": str(scratch / "state.db"),
        "board": str(scratch / "board.db"),
    }
    try:
        trader, _ = build_trader(run_config)
    finally:  # the placeholders never outlive the build
        for name, prior in saved.items():
            if prior is None:
                os.environ.pop(name, None)
    unrestricted = shariah_mode(dict(config)) == "unrestricted"
    if fee_rate is None:
        fee_rate = SIM_FEE_RATE if unrestricted else Decimal("0")
    broker: PaperBroker | SimDerivativesBroker
    if unrestricted:
        # In memory, same contract specs and leverage as the paper path; no state file, so
        # nothing reaches the unrestricted paper book or trading.db. PaperTrader.step runs
        # ``accrue`` once per bar, so it is not called again here.
        contracts = load_contracts(Path(config.get("contracts_path", "config/contracts.json")))
        _require_unit_contracts(dict(config), contracts)
        broker = SimDerivativesBroker(
            contracts, cash, fee_rate, slippage_bps, unrestricted_max_leverage(dict(config))
        )
    else:
        broker = PaperBroker(initial_cash=cash, fee_rate=fee_rate, slippage_bps=slippage_bps)
    trader.broker = broker
    # Alerts go to the scratch state log only: a backtest must not message your phone or
    # webhooks (and waiting on them would make it crawl).
    from quant_os_core.ops.alerts import StoreSink

    trader.alerts = StoreSink(trader.store)
    for s, series in history.items():  # a naive bar time must surface, not become UTC
        if any(b.time.tzinfo is None for b in series):
            raise ValueError(f"{s}: bar times must be timezone-aware")
    # One step per calendar day: Alpaca stamps crypto bars at midnight UTC and stock bars at
    # the New York open, so the same day would otherwise step twice in a mixed universe.
    history = {
        s: [
            Bar(datetime(b.time.year, b.time.month, b.time.day, tzinfo=UTC), b.high, b.low, b.close)
            for b in series
        ]
        for s, series in history.items()
    }
    symbols = [s for s in trader.universe if history.get(s)]
    if not symbols:
        raise ValueError("no bars for any symbol in the config's universe")
    first_common = max(history[s][0].time for s in symbols)
    dates = sorted({b.time for s in symbols for b in history[s] if b.time >= first_common})
    position = {s: 0 for s in symbols}
    equity: list[tuple[datetime, Decimal]] = []
    blocked: Counter[str] = Counter()
    orders = 0
    for i, day in enumerate(dates):
        bars: dict[str, Sequence[Bar]] = {}
        for s in symbols:
            series = history[s]
            while position[s] + 1 < len(series) and series[position[s] + 1].time <= day:
                position[s] += 1
            if series[position[s]].time > day:
                continue
            bars[s] = series[max(0, position[s] - LOOKBACK + 1) : position[s] + 1]
            instrument_id = trader.universe[s].instrument.instrument_id
            if isinstance(broker, SimDerivativesBroker):
                # no tradable contract: its orders are rejected, never priced from a guess.
                # Only that case is skipped; a bad price or a naive timestamp must surface.
                try:
                    broker.data_symbol(instrument_id.symbol)
                except ValueError:
                    continue
                broker.update_mark(instrument_id, bars[s][-1].close, bars[s][-1].time)
            else:
                broker.update_mark(instrument_id, bars[s][-1].close)
        if end is not None and day > end:
            break
        if i < WARMUP or (start is not None and day < start):
            continue
        report = trader.step(day + timedelta(hours=21), bars)  # after the US close
        orders += len(report.entries_submitted) + len(report.exits)
        for reason in report.blocked.values():
            blocked[str(reason)] += 1
        equity.append((day, broker.account().equity))
    if not equity:
        raise ValueError("not enough history: need more than the warm-up of daily bars")
    peak, worst = Decimal(0), Decimal(0)
    for _, value in equity:
        peak = max(peak, value)
        if peak > 0:
            worst = max(worst, (peak - value) / peak)
    first, last = equity[0][0], equity[-1][0]
    held = {}
    for s in symbols:
        window = [b for b in history[s] if first <= b.time <= last]
        if window:
            held[s] = float(window[-1].close / window[0].close - 1)
    carry_total: Decimal | None = None
    forced_closes: int | None = None
    if isinstance(broker, SimDerivativesBroker):
        carry_total = sum((c.amount for c in broker.carry_charges()), Decimal(0))
        forced_closes = sum(
            1 for f in broker.fills() if f.client_order_id.startswith(_FORCED_PREFIXES)
        )
    return BacktestResult(
        strategy=_strategy_name(config),
        shariah_mode=shariah_mode(dict(config)),
        cash=cash,
        start=first,
        end=last,
        final_equity=equity[-1][1],
        max_drawdown=worst,
        orders=orders,
        blocked=dict(blocked.most_common()),
        closed_trades=list(reversed(trader.store.recent("closed_trades", 100_000))),
        equity=equity,
        buy_and_hold=held,
        unmodelled_costs=UNMODELLED_COSTS if unrestricted else (),
        carry_total=carry_total,
        forced_closes=forced_closes,
        fee_rate=fee_rate,
        slippage_bps=slippage_bps,
    )


def unrestricted_series(config: Mapping[str, Any]) -> dict[str, str] | None:
    """Universe symbol -> the contract's price series, in unrestricted mode (else ``None``).

    Same mapping as the paper path (``SimDerivativesBroker.data_symbol``); a symbol with no
    tradable contract is absent, so it gets no bars and is reported as missing.
    """

    from quant_os_core.ops.run_paper import shariah_mode, unrestricted_max_leverage

    if shariah_mode(dict(config)) != "unrestricted":
        return None
    contracts = load_contracts(Path(config.get("contracts_path", "config/contracts.json")))
    probe = SimDerivativesBroker(
        contracts, Decimal(1), Decimal(0), Decimal(0), unrestricted_max_leverage(dict(config))
    )
    out: dict[str, str] = {}
    for row in config.get("universe") or []:
        symbol = str(row["symbol"])
        try:
            out[symbol] = probe.data_symbol(symbol)
        except ValueError:
            continue
    return out


def load_history(
    symbols: Sequence[str], data: Path, series: Mapping[str, str] | None = None
) -> dict[str, list[Bar]]:
    """Daily bars per universe symbol; ``series`` maps a symbol to the file it is priced from."""

    from quant_os_core.ops.run_paper import load_csv_bars

    out: dict[str, list[Bar]] = {}
    for symbol in symbols:
        if series is not None and symbol not in series:
            continue
        name = series[symbol] if series is not None else symbol
        path = data / f"{name.replace('/', '-')}.csv"
        if path.exists():
            out[symbol] = load_csv_bars(path)
    return out


def load_alpaca_history(
    universe: Sequence[Mapping[str, Any]],
    days: int,
    save_to: Path | None = None,
    series: Mapping[str, str] | None = None,
) -> dict[str, list[Bar]]:
    """Daily bars from Alpaca market data (needs the paper keys in the environment).

    Stocks and ETFs use the free IEX feed, adjusted for splits and dividends; crypto uses the
    crypto endpoint. With ``save_to`` the bars are also written as CSVs (``data/ohlc`` format),
    so the run can be repeated offline later. ``series`` (unrestricted mode) maps a universe
    symbol to the contract's price series; bars come back keyed by the universe symbol.
    """

    from quant_os_core.market_data.free_sources import AlpacaBars, AlpacaCryptoBars

    key, secret = os.environ.get("APCA_API_KEY_ID", ""), os.environ.get("APCA_API_SECRET_KEY", "")
    if not key or not secret:
        raise SystemExit("Alpaca keys are not set: run scripts/setup_alpaca.ps1 first")
    end = datetime.now(UTC)
    start, stop = (end - timedelta(days=days)).date().isoformat(), end.date().isoformat()
    stocks, crypto = AlpacaBars(key, secret), AlpacaCryptoBars(key, secret)
    out: dict[str, list[Bar]] = {}
    for row in universe:
        symbol = str(row["symbol"])
        is_crypto = row.get("asset_class") == "crypto"
        source = crypto if is_crypto else stocks
        name = symbol
        if series is not None:
            if symbol not in series:
                continue
            name = series[symbol].replace("-", "/") if is_crypto else series[symbol]
        bars = source.bars(name, start, stop, "1Day")
        if not bars:
            continue
        out[symbol] = bars
        if save_to is not None:
            save_to.mkdir(parents=True, exist_ok=True)
            path = save_to / f"{name.replace('/', '-')}.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["time", "high", "low", "close"])
                writer.writerows((b.time.isoformat(), b.high, b.low, b.close) for b in bars)
    return out


def save(result: BacktestResult, config_path: Path, out: Path, run_at: datetime) -> Path:
    """Write the run's files and append it to ``history.csv``; returns the summary path."""

    folder = out / run_at.strftime("%Y-%m-%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{result.strategy}_{result.cash}"
    summary = folder / f"{stem}.json"
    summary.write_text(
        json.dumps(
            {
                "run_at": run_at.isoformat(),
                "config": str(config_path),
                "summary": result.summary(),
                "periods": period_returns(result.equity),
                "closed_trades": result.closed_trades,
            },
            indent=2,
            default=str,
        ),
        "utf-8",
    )
    with (folder / f"{stem}_equity.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "equity"])
        writer.writerows((d.date().isoformat(), f"{v:.2f}") for d, v in result.equity)
    history = out / "history.csv"
    new = not history.exists()
    row = result.summary()
    with history.open("a", newline="", encoding="utf-8") as handle:
        rows = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS, extrasaction="ignore")
        if new:
            rows.writeheader()
        rows.writerow({**row, "run_at": run_at.isoformat(), "config": str(config_path)})
    return summary


def curve_stats(curve: Sequence[tuple[datetime, float]]) -> dict[str, float]:
    """CAGR, worst drawdown, annualised Sharpe and Calmar of an equity or price curve.

    Sharpe uses simple point-to-point returns at a zero risk-free rate, annualised by the
    curve's own points per year (about 252 for stocks, 365 when crypto trades every day).
    Returns ``{}`` when the curve is too short or never positive.
    """

    values = [v for _, v in curve]
    years = (curve[-1][0] - curve[0][0]).days / 365.25 if len(curve) >= 3 else 0.0
    if years <= 0 or values[0] <= 0 or values[-1] <= 0:
        return {}
    peak, worst = values[0], 0.0
    for value in values:
        peak = max(peak, value)
        worst = max(worst, (peak - value) / peak)
    cagr: float = (values[-1] / values[0]) ** (1 / years) - 1
    out = {"cagr": cagr, "max_drawdown": worst}
    returns = _returns(values)
    volatility = stdev(returns)
    if volatility > 0:
        out["sharpe"] = fmean(returns) / volatility * ((len(values) - 1) / years) ** 0.5
    if worst > 0:
        out["calmar"] = cagr / worst
    return out


def _returns(values: Sequence[float]) -> list[float]:
    return [b / a - 1 for a, b in pairwise(values) if a > 0]


def _saved_curve(history: Path, row: Mapping[str, str]) -> list[tuple[datetime, float]]:
    """The equity curve ``save`` wrote for a ``history.csv`` row; empty if it is missing."""

    folder = datetime.fromisoformat(row["run_at"]).strftime("%Y-%m-%d_%H%M%S")
    path = history.parent / folder / f"{row['strategy']}_{row['cash']}_equity.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [
            (datetime.fromisoformat(r["date"]).replace(tzinfo=UTC), float(r["equity"]))
            for r in csv.DictReader(handle)
        ]


def compare(
    history: Path,
    out: Path | None = None,
    benchmark: Sequence[Bar] | None = None,
    benchmark_name: str = "SPUS",
) -> str:
    """Rank the latest run of every strategy label and balance in ``history.csv`` by Sharpe.

    Each row shows Sharpe, Calmar and a deflated Sharpe (the probability the Sharpe is real
    once every strategy label tried counts as a trial; 0.95 or more passes) and, with
    ``benchmark`` bars, the benchmark's buy-and-hold CAGR over the same window. Stats come
    from the run's saved equity curve; rows without one show ``n/a``.

    Returns the table as Markdown and writes it to ``out`` when given. Every earlier run stays
    in ``history.csv``, so results can be compared over time.
    """

    from quant_os_core.right_fit.multiple_testing import deflated_sharpe_ratio

    with history.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    latest: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        latest[(row["strategy"], row["cash"])] = row  # later runs replace earlier ones
    curves = {key: _saved_curve(history, row) for key, row in latest.items()}
    stats = {key: curve_stats(curve) for key, curve in curves.items()}

    trials: dict[str, float] = {}  # one periodic Sharpe per strategy label
    for (label, _), curve in curves.items():
        returns = _returns([v for _, v in curve])
        if label not in trials and len(returns) >= 3 and stdev(returns) > 0:
            trials[label] = fmean(returns) / stdev(returns)

    def deflated(curve: Sequence[tuple[datetime, float]]) -> float | None:
        if len(trials) < 2:
            return None
        try:
            return deflated_sharpe_ratio(
                _returns([v for _, v in curve]), trial_sharpes=list(trials.values())
            ).probability
        except ValueError:  # too short, flat, or a degenerate distribution
            return None

    def bench(row: Mapping[str, str]) -> dict[str, float]:
        if not benchmark:
            return {}
        window = [
            (b.time, float(b.close))
            for b in benchmark
            if row["start"] <= b.time.date().isoformat() <= row["end"]
        ]
        return curve_stats(window)

    def pct(raw: str) -> float:
        try:
            return float(raw.rstrip("%"))
        except ValueError:
            return float("-inf")

    def num(value: float | None, fmt: str) -> str:
        return "n/a" if value is None else format(value, fmt)

    ordered = sorted(
        latest,
        key=lambda k: (stats[k].get("sharpe", float("-inf")), pct(latest[k]["total_return"])),
        reverse=True,
    )
    name = benchmark_name
    lines = [
        f"| Strategy | Start | End | Return | Per year | {name} per year | vs {name} | "
        "Worst drawdown | Sharpe | Calmar | Deflated Sharpe | Trades | Period |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key in ordered:
        r, s, b = latest[key], stats[key], bench(latest[key])
        edge = f"{(s['cagr'] - b['cagr']) * 100:+.2f} pts" if "cagr" in s and "cagr" in b else "n/a"
        lines.append(
            f"| {r['strategy']} | ${r['cash']} | ${r['final_equity']} | {r['total_return']} | "
            f"{r['cagr']} | {num(b.get('cagr'), '+.2%')} | {edge} | {r['max_drawdown']} | "
            f"{num(s.get('sharpe'), '.2f')} | {num(s.get('calmar'), '.2f')} | "
            f"{num(deflated(curves[key]), '.2f')} | {r['closed_trades']} | "
            f"{r['start']} to {r['end']} |"
        )
    table = "\n".join(lines)
    if out is not None:
        notes = []
        if benchmark:
            longest = {
                "start": min(r["start"] for r in latest.values()),
                "end": max(r["end"] for r in latest.values()),
            }
            whole = bench(longest)
            span = f"{longest['start']} to {longest['end']}"
            notes.append(
                f"{name} buy-and-hold, {span}: {num(whole.get('cagr'), '+.2%')} per year, worst "
                f"drawdown {num(whole.get('max_drawdown'), '.2%')}, Sharpe "
                f"{num(whole.get('sharpe'), '.2f')}. Each row's {name} column covers that "
                "row's own window."
            )
        notes.append(
            f"Ranked by Sharpe. Deflated Sharpe counts {len(trials)} strategy labels as trials; "
            "0.95 or more means the Sharpe is unlikely to be luck from trying many variants."
        )
        out.write_text(
            f"# Backtest comparison ({len(rows)} runs saved)\n\n"
            + "\n\n".join(notes)
            + f"\n\n{table}\n\nLatest run per strategy and balance. Past and simulated results "
            "do not predict future returns.\n",
            "utf-8",
        )
    return table


def blend_curves(
    core: Sequence[tuple[datetime, float]],
    bots: Sequence[tuple[datetime, float]],
    core_weight: float,
) -> list[tuple[datetime, float]]:
    """Two separate accounts funded ``core_weight`` / ``1 - core_weight`` on the first common
    day and never rebalanced, as one curve starting at 1.0. Only days both curves have count.
    """

    other = dict(bots)
    common = [(d, v, other[d]) for d, v in core if d in other]
    if not common or common[0][1] <= 0 or common[0][2] <= 0:
        return []
    _, core0, bots0 = common[0]
    return [(d, core_weight * c / core0 + (1 - core_weight) * b / bots0) for d, c, b in common]


BLEND_WEIGHTS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.0)


def blend_report(
    history: Path,
    core_label: str,
    bots_label: str,
    cash: str,
    weights: Sequence[float] = BLEND_WEIGHTS,
    benchmark: Sequence[Bar] | None = None,
    benchmark_name: str = "SPUS",
    out: Path | None = None,
) -> str:
    """Score the latest saved ``core_label`` and ``bots_label`` runs at ``cash`` held as two
    accounts split by each weight in ``weights`` (core share). Returns Markdown; writes ``out``.

    This answers whether the trading bots add anything next to the core before any rule that
    keeps them in separate accounts is changed.
    """

    with history.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    curves = {}
    for label in (core_label, bots_label):
        matches = [r for r in rows if r["strategy"] == label and r["cash"] == cash]
        curve = _saved_curve(history, matches[-1]) if matches else []
        if not curve:
            raise ValueError(f"no saved run with an equity curve for {label} at ${cash}")
        curves[label] = curve

    def num(value: float | None, fmt: str) -> str:
        return "n/a" if value is None else format(value, fmt)

    lines = [
        f"| Core / bots | Per year | Worst drawdown | Sharpe | Calmar | vs {benchmark_name} |",
        "|---|---|---|---|---|---|",
    ]
    bench_cagr = None
    for weight in weights:
        mixed = blend_curves(curves[core_label], curves[bots_label], weight)
        s = curve_stats(mixed)
        if benchmark and bench_cagr is None and mixed:
            first, last = mixed[0][0].date(), mixed[-1][0].date()
            window = [(b.time, float(b.close)) for b in benchmark if first <= b.time.date() <= last]
            bench_cagr = curve_stats(window).get("cagr")
        edge = (
            f"{(s['cagr'] - bench_cagr) * 100:+.2f} pts"
            if "cagr" in s and bench_cagr is not None
            else "n/a"
        )
        lines.append(
            f"| {weight:.0%} / {1 - weight:.0%} | {num(s.get('cagr'), '+.2%')} | "
            f"{num(s.get('max_drawdown'), '.2%')} | {num(s.get('sharpe'), '.2f')} | "
            f"{num(s.get('calmar'), '.2f')} | {edge} |"
        )
    table = "\n".join(lines)
    if out is not None:
        out.write_text(
            f"# Blend: {core_label} (core) with {bots_label} (bots), ${cash}\n\n"
            "Two separate accounts funded at the split on the first common day and never "
            f"rebalanced. {benchmark_name} buy-and-hold over the same days: "
            f"{num(bench_cagr, '+.2%')} per year.\n\n{table}\n\n"
            "Past and simulated results do not predict future returns.\n",
            "utf-8",
        )
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest the bot at a starting balance")
    parser.add_argument("--config", type=Path, default=Path("paper_core.json"))
    parser.add_argument("--cash", nargs="+", default=["50", "100"], help="starting balances")
    parser.add_argument("--data", type=Path, default=Path("data/ohlc"), help="daily bar CSVs")
    parser.add_argument("--out", type=Path, default=Path("reports/backtests"))
    parser.add_argument("--signal", choices=("donchian", "forecast"), help="override the signal")
    parser.add_argument(
        "--breakout", action="store_true", help="run the trade-plan loop instead of the core"
    )
    parser.add_argument(
        "--alpaca-days",
        type=int,
        help="use this many days of Alpaca daily bars (saved to data/alpaca) instead of --data",
    )
    parser.add_argument(
        "--start", help="measure from this date (YYYY-MM-DD), for equal windows across runs"
    )
    parser.add_argument("--end", help="stop after this date (YYYY-MM-DD)")
    parser.add_argument("--label", help="name this variant in history.csv (default: strategy)")
    parser.add_argument(
        "--compare", action="store_true", help="only rank the saved runs and write comparison.md"
    )
    parser.add_argument(
        "--benchmark", default="SPUS", help="buy-and-hold symbol --compare measures against"
    )
    parser.add_argument(
        "--blend",
        nargs=2,
        metavar=("CORE", "BOTS"),
        help="score two saved labels as separate accounts at several splits (first --cash)",
    )
    parser.add_argument("--slippage-bps", default="5")
    parser.add_argument(
        "--fee-rate",
        help="per side; default 0 (Alpaca stocks), or the simulator's 0.0005 in unrestricted mode",
    )
    args = parser.parse_args(argv)
    if args.blend:
        bench = load_history([args.benchmark], args.data).get(args.benchmark)
        core, bots = args.blend
        out = args.out / f"blend_{core}_{bots}_{args.cash[0]}.md"
        print(
            blend_report(
                args.out / "history.csv",
                core,
                bots,
                args.cash[0],
                benchmark=bench,
                benchmark_name=args.benchmark,
                out=out,
            )
        )
        return 0
    if args.compare:
        bench = load_history([args.benchmark], args.data).get(args.benchmark)
        if not bench:
            print(f"no {args.benchmark} bars in {args.data}; no benchmark", file=sys.stderr)
        table = compare(args.out / "history.csv", args.out / "comparison.md", bench, args.benchmark)
        print(table)
        return 0
    from quant_os_core.ops.run_paper import apply_settings
    from quant_os_core.ops.settings_store import settings_path_for

    raw = json.loads(args.config.read_text("utf-8"))
    config = apply_settings(
        raw, settings_path_for(args.config, Path(raw.get("state", "state/trading.db")))
    )
    if args.breakout:
        config = {k: v for k, v in config.items() if k not in ("strategy", "core")}
    if args.signal:
        config["signal"] = args.signal
    symbols = [str(row["symbol"]) for row in config.get("universe") or []]
    series = unrestricted_series(config)
    if args.alpaca_days:
        history = load_alpaca_history(
            config.get("universe") or [], args.alpaca_days, Path("data/alpaca"), series
        )
        source = "Alpaca"
    else:
        history = load_history(symbols, args.data, series)
        source = str(args.data)
    missing = sorted(set(symbols) - set(history))
    if missing:
        print(f"no bars from {source} for {missing}; they are left out", file=sys.stderr)
    run_at = datetime.now(UTC)
    for raw_cash in args.cash:
        result = replay(
            config,
            history,
            Decimal(raw_cash),
            fee_rate=None if args.fee_rate is None else Decimal(args.fee_rate),
            slippage_bps=Decimal(args.slippage_bps),
            start=(datetime.fromisoformat(args.start).replace(tzinfo=UTC) if args.start else None),
            end=datetime.fromisoformat(args.end).replace(tzinfo=UTC) if args.end else None,
        )
        if args.label:
            result.strategy = args.label
        path = save(result, args.config, args.out, run_at)
        print(json.dumps(result.summary(), default=str))
        print(f"saved {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
