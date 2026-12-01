"""Ten strategies x five timeframes x seven account sizes, halal and conventional, tested honestly.

    python research/backtests/fetch_intraday.py            # once, needs internet
    python research/backtests/strategy_matrix.py --out data/reports/strategy_matrix

Universes (each a separate basket, so 24/7 crypto never shares a clock with ETFs):

* ``halal_etf``  SPUS, HLAL, AAAU, UMMA        (shariah_mode = halal)
* ``conv_etf``   SPY, QQQ, XLK, XLE, GLD       (shariah_mode = conventional: not halal)
* ``crypto``     BTC-USD, ETH-USD              (spot; both modes, halal needs the token profile)

Timeframes: 1m and 1h from ``data/intraday``, 1d from ``data/ohlc``, 1w and 1mo resampled
from 1d. Every strategy is long-only, unlevered spot: derivatives, margin and shorting are
blocked in both modes (GUARDRAILS rules 1-3) and are not simulated.

Bot rules the simulator keeps: each position is capped at min(1/n, 20%) of equity (rule 10),
buys never exceed cash (rule 8), orders under $1 are skipped, and a position is only
re-sized when it is more than 2 points of equity off target (the cost guard). Signals are
decided on the close of bar t and filled at that close plus cost; costs per side are 0.25%
crypto, 0.02% liquid ETFs, 0.10% thin halal ETFs. Each account size runs with fractional
shares; ETF baskets also run with whole shares only, which is what limits small accounts.

Discipline: the first 70% of bars (after warm-up) pick the strategy on Sharpe; the last 30%
is a holdout. The deflated Sharpe counts all ten strategies as trials and PBO is computed
across them. GATE PASS needs DSR >= 0.95, PBO < 0.5 and the pick beating capped buy-and-hold
on holdout Sharpe. Simulation only: not financial advice; past results do not predict.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference_strategies import (
    bb_rsi_revert,
    golden_cross,
    macd_cross,
    rsi2_connors,
    sma,
    sma_offset,
    supertrend,
    turtle_20_10,
)

from quant_os_core.right_fit.multiple_testing import deflated_sharpe_ratio
from quant_os_core.right_fit.pbo import probability_backtest_overfitting

Arr = np.ndarray
Signal = Callable[[Arr, Arr, Arr], Arr]

UNIVERSES: dict[str, tuple[str, ...]] = {
    "halal_etf": ("SPUS", "HLAL", "AAAU", "UMMA"),
    "conv_etf": ("SPY", "QQQ", "XLK", "XLE", "GLD"),
    "crypto": ("BTC-USD", "ETH-USD"),
}
MODE = {"halal_etf": "halal", "conv_etf": "conventional", "crypto": "both"}
COST = {
    "BTC-USD": 0.0025,
    "ETH-USD": 0.0025,
    "SPUS": 0.001,
    "HLAL": 0.001,
    "AAAU": 0.001,
    "UMMA": 0.001,
}
LIQUID_COST = 0.0002
CAPITALS = (50, 100, 200, 500, 1_000, 10_000, 100_000)  # 100k = Alpaca paper default
TIMEFRAMES = ("1m", "1h", "1d", "1w", "1mo")
PERIODS = {
    "crypto": {"1m": 525_600, "1h": 8_760, "1d": 365, "1w": 52, "1mo": 12},
    "etf": {"1m": 98_280, "1h": 1_764, "1d": 252, "1w": 52, "1mo": 12},
}
POSITION_CAP = 0.20
REBALANCE_BAND = 0.02
MIN_ORDER = 1.0


# ---------------------------------------------------------------- extra strategies


def ts_momentum(h: Arr, lo: Arr, c: Arr, n: int = 50) -> Arr:
    past = np.concatenate([np.full(n, np.nan), c[:-n]])
    return (c > past).astype(float)


def vol_target_trend(h: Arr, lo: Arr, c: Arr) -> Arr:
    r = np.diff(np.log(c), prepend=np.log(c[0]))
    vol = np.array([r[max(0, i - 19) : i + 1].std() for i in range(c.size)])
    ref = np.array([np.median(vol[max(0, i - 249) : i + 1]) for i in range(c.size)])
    scale = np.clip(ref / np.maximum(vol, 1e-12), 0.0, 1.0)
    return np.where(c > sma(c, 100), scale, 0.0)


def ensemble_vote(h: Arr, lo: Arr, c: Arr) -> Arr:
    votes = [
        golden_cross(h, lo, c),
        supertrend(h, lo, c),
        macd_cross(h, lo, c),
        ts_momentum(h, lo, c),
    ]
    return np.mean(votes, axis=0)


BOOK: dict[str, Signal] = {
    "golden_cross": golden_cross,
    "turtle_20_10": turtle_20_10,
    "supertrend": supertrend,
    "macd_cross": macd_cross,
    "bb_rsi_revert": bb_rsi_revert,
    "sma_offset": sma_offset,
    "rsi2_connors": rsi2_connors,
    "ts_momentum": ts_momentum,
    "vol_target_trend": vol_target_trend,
    "ensemble_vote": ensemble_vote,
}


# ---------------------------------------------------------------- data


@dataclass(frozen=True)
class Basket:
    times: list[str]
    high: Arr  # shape (assets, bars)
    low: Arr
    close: Arr
    symbols: tuple[str, ...]


def _read(path: Path) -> dict[str, tuple[float, float, float]]:
    with path.open(newline="") as handle:
        return {
            r["time"]: (float(r["high"]), float(r["low"]), float(r["close"]))
            for r in csv.DictReader(handle)
            if r["close"] not in ("", "nan")
        }


def _resample(series: dict[str, tuple[float, float, float]], tf: str) -> dict:
    out: dict[str, list[float]] = {}
    for t in sorted(series):
        from datetime import date

        d = date.fromisoformat(t[:10])
        key = f"{d.isocalendar()[0]}-W{d.isocalendar()[1]:02d}" if tf == "1w" else t[:7]
        h, lo, c = series[t]
        if key in out:
            out[key] = [max(out[key][0], h), min(out[key][1], lo), c]
        else:
            out[key] = [h, lo, c]
    return {k: tuple(v) for k, v in out.items()}


def load_basket(universe: str, tf: str, daily: Path, intraday: Path) -> Basket | None:
    series = []
    for sym in UNIVERSES[universe]:
        path = (intraday / tf if tf in ("1m", "1h") else daily) / f"{sym}.csv"
        if not path.exists():
            return None
        s = _read(path)
        series.append(_resample(s, tf) if tf in ("1w", "1mo") else s)
    common = sorted(set.intersection(*(set(s) for s in series)))
    if tf in ("1w", "1mo") and common:
        common = common[:-1]  # the last week/month is still forming
    if len(common) < 60:
        return None
    arr = np.array([[s[t] for t in common] for s in series])  # (assets, bars, 3)
    return Basket(common, arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], UNIVERSES[universe])


# ---------------------------------------------------------------- simulator


@dataclass(frozen=True)
class Run:
    equity: Arr  # one value per bar from warm-up on
    trades: int
    fees: float
    exposure: float


def simulate(b: Basket, weights: Arr, capital: float, whole: bool, warm: int) -> Run:
    n, bars = b.close.shape
    cap = min(1.0 / n, POSITION_CAP)
    costs = [COST.get(s, LIQUID_COST) for s in b.symbols]
    cash, shares = float(capital), [0.0] * n
    curve, trades, fees, invested = [], 0, 0.0, 0.0
    w = np.nan_to_num(weights)
    for t in range(warm, bars):
        px = b.close[:, t]
        values = [shares[i] * px[i] for i in range(n)]
        equity = cash + sum(values)
        curve.append(equity)
        invested += sum(values) / equity if equity > 0 else 0.0
        if t == bars - 1:
            break
        targets = [w[i, t] * cap * equity for i in range(n)]
        order = sorted(range(n), key=lambda i: targets[i] - values[i])  # sells first
        for i in order:
            delta = targets[i] - values[i]
            closing = targets[i] == 0 and shares[i] > 0
            if not closing and abs(delta) <= REBALANCE_BAND * equity:
                continue
            if delta < 0:
                qty = shares[i] if closing else min(shares[i], -delta / px[i])
                if whole and not closing:
                    qty = float(np.floor(qty))
                if qty * px[i] < MIN_ORDER and not closing:
                    continue
                proceeds = qty * px[i] * (1 - costs[i])
                fees += qty * px[i] * costs[i]
                shares[i] -= qty
                cash += proceeds
            else:
                spend = min(delta, cash)
                qty = spend / (px[i] * (1 + costs[i]))
                if whole:
                    qty = float(np.floor(qty))
                if qty <= 0 or qty * px[i] < MIN_ORDER:
                    continue
                cash -= qty * px[i] * (1 + costs[i])
                fees += qty * px[i] * costs[i]
                shares[i] += qty
            trades += 1
    eq = np.array(curve)
    return Run(eq, trades, fees, invested / max(len(curve), 1))


def stats(eq: Arr, periods: int) -> dict[str, float]:
    r = np.diff(eq) / eq[:-1]
    if r.size < 2:
        return {"ret": 0.0, "cagr": 0.0, "sharpe": 0.0, "maxdd": 0.0}
    sd = float(r.std(ddof=1))
    total = float(eq[-1] / eq[0] - 1)
    years = r.size / periods
    cagr = float((1 + total) ** (1 / years) - 1) if years >= 1 and total > -1 else float("nan")
    return {
        "ret": total,
        "cagr": cagr,
        "sharpe": float(r.mean() / sd * np.sqrt(periods)) if sd > 0 else 0.0,
        "maxdd": float((eq / np.maximum.accumulate(eq) - 1).min()),
    }


# ---------------------------------------------------------------- matrix


def run_cell(universe: str, tf: str, b: Basket, writer: csv.DictWriter) -> dict:
    kind = "crypto" if universe == "crypto" else "etf"
    periods = PERIODS[kind][tf]
    bars = b.close.shape[1]
    warm = min(210, bars // 4)
    signals = {
        name: np.array([fn(b.high[i], b.low[i], b.close[i]) for i in range(len(b.symbols))])
        for name, fn in BOOK.items()
    }
    from cross_asset import LONG_ONLY  # research-sourced rotation and calendar rules (v2)

    for name, basket_fn in LONG_ONLY.items():
        signals[name] = basket_fn(b, tf)
    names = [k for k in signals]  # every strategy counts as a trial
    signals["buy_hold_capped"] = np.ones_like(b.close)
    share_modes = (False, True) if kind == "etf" else (False,)
    ref: dict[str, Arr] = {}
    for name, w in signals.items():
        for whole in share_modes:
            for capital in CAPITALS:
                run = simulate(b, w, capital, whole, warm)
                cut = int(len(run.equity) * 0.7)
                full, ins, oos = (
                    stats(run.equity, periods),
                    stats(run.equity[:cut], periods),
                    stats(run.equity[cut:], periods),
                )
                if capital == 1_000 and not whole:
                    ref[name] = run.equity
                writer.writerow(
                    {
                        "universe": universe,
                        "mode": MODE[universe],
                        "timeframe": tf,
                        "strategy": name,
                        "shares": "whole" if whole else "fractional",
                        "capital": capital,
                        "start": b.times[warm][:16],
                        "end": b.times[-1][:16],
                        "bars": len(run.equity),
                        "final_equity": round(float(run.equity[-1]), 2),
                        "total_return": round(full["ret"], 4),
                        "cagr": round(full["cagr"], 4),
                        "sharpe": round(full["sharpe"], 3),
                        "max_drawdown": round(full["maxdd"], 4),
                        "is_sharpe": round(ins["sharpe"], 3),
                        "oos_sharpe": round(oos["sharpe"], 3),
                        "oos_return": round(oos["ret"], 4),
                        "trades": run.trades,
                        "fees": round(run.fees, 2),
                        "avg_invested": round(run.exposure, 3),
                    }
                )
    # selection + overfitting checks on the $1,000 fractional curves
    rets = {k: np.diff(v) / v[:-1] for k, v in ref.items()}
    cut = int(len(ref["buy_hold_capped"]) * 0.7)
    is_sh = {k: stats(ref[k][:cut], periods)["sharpe"] for k in names}
    pick = max(is_sh, key=lambda k: is_sh[k])
    trial = np.array([rets[k].mean() / max(rets[k].std(ddof=1), 1e-12) for k in names])
    try:
        dsr = deflated_sharpe_ratio(rets[pick], trial_sharpes=trial).probability
    except ValueError:  # the pick never traded: no edge to measure
        dsr = 0.0
    try:
        matrix = np.column_stack([rets[k] for k in names])
        pbo = probability_backtest_overfitting(matrix).probability
    except ValueError:
        pbo = float("nan")
    oos_pick = stats(ref[pick][cut:], periods)["sharpe"]
    oos_hold = stats(ref["buy_hold_capped"][cut:], periods)["sharpe"]
    ok = dsr >= 0.95 and pbo < 0.5 and oos_pick > oos_hold
    return {
        "universe": universe,
        "timeframe": tf,
        "pick": pick,
        "dsr": dsr,
        "pbo": pbo,
        "oos_pick": oos_pick,
        "oos_hold": oos_hold,
        "gate": "PASS" if ok else "FAIL",
        "span": f"{b.times[warm][:10]} to {b.times[-1][:10]}",
        "bars": bars - warm,
    }


FIELDS = [
    "universe",
    "mode",
    "timeframe",
    "strategy",
    "shares",
    "capital",
    "start",
    "end",
    "bars",
    "final_equity",
    "total_return",
    "cagr",
    "sharpe",
    "max_drawdown",
    "is_sharpe",
    "oos_sharpe",
    "oos_return",
    "trades",
    "fees",
    "avg_invested",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--daily", type=Path, default=Path("data/ohlc"))
    parser.add_argument("--intraday", type=Path, default=Path("data/intraday"))
    parser.add_argument("--out", type=Path, default=Path("data/reports/strategy_matrix"))
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    gates = []
    with (args.out / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for universe in UNIVERSES:
            for tf in TIMEFRAMES:
                b = load_basket(universe, tf, args.daily, args.intraday)
                if b is None:
                    print(f"skip {universe} {tf}: no data")
                    continue
                g = run_cell(universe, tf, b, writer)
                handle.flush()
                gates.append(g)
                print(
                    f"{universe:10s}{tf:>4s} {g['span']}  pick {g['pick']:16s} "
                    f"DSR {g['dsr']:.2f} PBO {g['pbo']:.2f} OOS {g['oos_pick']:.2f} vs hold "
                    f"{g['oos_hold']:.2f}  {g['gate']}",
                    flush=True,
                )
    with (args.out / "gates.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(gates[0]))
        writer.writeheader()
        writer.writerows(gates)
    return 0


if __name__ == "__main__":
    sys.exit(main())
