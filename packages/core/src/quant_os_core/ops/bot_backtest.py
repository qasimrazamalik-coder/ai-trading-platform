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
from pathlib import Path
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
)
_FORCED_PREFIXES = ("LIQ-", "EXPIRY-")

WARMUP = 200  # bars before the first step: indicators need history
LOOKBACK = 260  # bars handed to the bot each step (about the live 320 calendar days)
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
    fee_rate: Decimal = Decimal("0"),
    slippage_bps: Decimal = Decimal("5"),
    start: datetime | None = None,
) -> BacktestResult:
    """Run the bot over ``history`` (symbol -> daily bars, oldest first) from ``cash``."""

    from quant_os_core.ops.run_paper import (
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
    parser.add_argument("--slippage-bps", default="5")
    parser.add_argument("--fee-rate", default="0", help="per side; Alpaca stocks are 0")
    args = parser.parse_args(argv)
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
            fee_rate=Decimal(args.fee_rate),
            slippage_bps=Decimal(args.slippage_bps),
        )
        path = save(result, args.config, args.out, run_at)
        print(json.dumps(result.summary(), default=str))
        print(f"saved {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
