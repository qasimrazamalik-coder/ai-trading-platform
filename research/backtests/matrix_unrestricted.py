"""Unrestricted-mode matrix: long/short, leverage, futures-style funding and option overlays.

    python research/backtests/matrix_unrestricted.py --out data/reports/strategy_matrix

Companion to ``strategy_matrix.py`` (same data, baskets, timeframes, account sizes, holdout,
DSR and PBO gate) for ``shariah_mode: "unrestricted"`` (GUARDRAILS, 1 Dec 2026): NOT halal,
backtesting and paper trading only. Every row here is also tagged with its halal status.

What the simulator adds over the long-only one:

* weights in [-1, 1] per asset (negative = short), gross exposure up to ``LEVERAGE`` (2x);
* borrowed cash pays margin interest (6%/yr ETFs, 10%/yr crypto, roughly Alpaca margin and
  average perpetual funding); short notional pays a borrow fee (0.5%/yr ETFs, 3%/yr crypto);
* two position caps: ``bot`` keeps rule 10 (each position <= 20% of equity), ``max`` lets
  each asset use LEVERAGE / n of equity so the whole 2x can be deployed;
* ruin: if equity reaches zero the run stops at zero.

Option overlays (covered call, cash-secured put, collar) are priced with Black-Scholes on
20-day realized volatility plus 4 vol points (5 for crypto) as implied volatility (the
volatility risk premium behind Cboe's PUT and BXM indexes), 4% rate, at the money (collar:
3% wings), rolled monthly on daily closes. That is an approximation: real option fills,
skew and early assignment are not modelled. Cash earns nothing in every suite so results
compare with the long-only matrix.
Simulation only: not financial advice; past results do not predict.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference_strategies import macd_cross, sma, supertrend
from strategy_matrix import (
    CAPITALS,
    COST,
    LIQUID_COST,
    PERIODS,
    REBALANCE_BAND,
    TIMEFRAMES,
    UNIVERSES,
    Basket,
    ensemble_vote,
    load_basket,
    stats,
    ts_momentum,
)

from quant_os_core.right_fit.multiple_testing import deflated_sharpe_ratio
from quant_os_core.right_fit.pbo import probability_backtest_overfitting

Arr = np.ndarray
LEVERAGE = 2.0
MARGIN_RATE = {"crypto": 0.10, "etf": 0.06}
BORROW_RATE = {"crypto": 0.03, "etf": 0.005}
HALAL_UNIVERSE = {"halal_etf"}


# ---------------------------------------------------------------- per-asset signals in [-1, 1]


def ls_supertrend(h: Arr, lo: Arr, c: Arr) -> Arr:
    return 2 * supertrend(h, lo, c) - 1


def ls_ts_momentum(h: Arr, lo: Arr, c: Arr) -> Arr:
    w = 2 * ts_momentum(h, lo, c) - 1
    w[:50] = 0
    return w


def ls_ensemble(h: Arr, lo: Arr, c: Arr) -> Arr:
    return 2 * ensemble_vote(h, lo, c) - 1


def ls_macd(h: Arr, lo: Arr, c: Arr) -> Arr:
    return 2 * macd_cross(h, lo, c) - 1


def _realized_vol(c: Arr, n: int = 20) -> Arr:
    r = np.diff(np.log(c), prepend=np.log(c[0]))
    return np.array([r[max(0, i - n + 1) : i + 1].std() for i in range(c.size)])


def short_term_reversal(h: Arr, lo: Arr, c: Arr) -> Arr:
    past = np.concatenate([np.full(5, np.nan), c[:-5]])
    return np.where(np.isnan(past), 0.0, -np.sign(c - np.nan_to_num(past, nan=1.0)))


def long_trend_filtered(h: Arr, lo: Arr, c: Arr) -> Arr:
    """Long above SMA200, short below it only while MACD agrees (fewer whipsaw shorts)."""

    above = c > sma(c, 200)
    return np.where(above, 1.0, np.where(macd_cross(h, lo, c) == 0, -1.0, 0.0))


def buy_hold(h: Arr, lo: Arr, c: Arr) -> Arr:
    return np.ones(c.size)


PER_ASSET: dict[str, Callable[[Arr, Arr, Arr], Arr]] = {
    "ls_supertrend": ls_supertrend,
    "ls_ts_momentum": ls_ts_momentum,
    "ls_ensemble": ls_ensemble,
    "ls_macd": ls_macd,
    "short_term_reversal": short_term_reversal,
    "long_trend_filtered": long_trend_filtered,
    "lev_ensemble_long": ensemble_vote,  # long-only, but runs with the 2x cap
    "lev_buy_hold": buy_hold,
}


# ---------------------------------------------------------------- simulator


def simulate_ls(
    b: Basket, w: Arr, capital: float, warm: int, kind: str, periods: int, cap_mode: str
) -> tuple[Arr, int, float]:
    n, bars = b.close.shape
    cap = LEVERAGE / n if cap_mode == "max" else 0.20  # "bot" keeps rule 10
    costs = np.array([COST.get(s, LIQUID_COST) for s in b.symbols])
    margin, borrow = MARGIN_RATE[kind] / periods, BORROW_RATE[kind] / periods
    cash, shares = float(capital), np.zeros(n)
    curve, trades, fees = [], 0, 0.0
    w = np.clip(np.nan_to_num(w), -1.0, 1.0)
    for t in range(warm, bars):
        px = b.close[:, t]
        values = shares * px
        equity = cash + float(values.sum())
        if equity <= 0:  # ruined: stays at zero
            curve.extend([0.0] * (bars - t))
            break
        curve.append(equity)
        if t == bars - 1:
            break
        # carry costs for the bar just held
        if cash < 0:
            cash -= -cash * margin
        cash -= float(-values[values < 0].sum()) * borrow
        targets = w[:, t] * cap * equity
        gross_target = float(np.abs(targets).sum())
        if gross_target > LEVERAGE * equity:
            targets *= LEVERAGE * equity / gross_target
        for i in np.argsort(np.abs(targets) - np.abs(values)):  # shrink positions first
            delta = targets[i] - values[i]
            closing = targets[i] == 0 and shares[i] != 0
            if not closing and abs(delta) <= REBALANCE_BAND * equity:
                continue
            if abs(delta) < 1.0 and not closing:
                continue
            qty = -shares[i] if closing else delta / px[i]
            cash -= qty * px[i] + abs(qty) * px[i] * costs[i]
            fees += abs(qty) * px[i] * costs[i]
            shares[i] += qty
            trades += 1
    return np.array(curve), trades, fees


# ---------------------------------------------------------------- option overlays


def _bs_call(s: float, k: float, vol: float, t: float, r: float = 0.04) -> float:
    if vol <= 0 or t <= 0:
        return max(s - k, 0.0)
    d1 = (math.log(s / k) + (r + vol * vol / 2) * t) / (vol * math.sqrt(t))
    d2 = d1 - vol * math.sqrt(t)
    nd = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))  # noqa: E731
    return s * nd(d1) - k * math.exp(-r * t) * nd(d2)


def _bs_put(s: float, k: float, vol: float, t: float, r: float = 0.04) -> float:
    return _bs_call(s, k, vol, t, r) - s + k * math.exp(-r * t)


def option_overlay(c: Arr, times: list[str], style: str, ann: int, cost: float) -> Arr:
    """Monthly-rolled overlay on one asset; returns one equity value per daily bar."""

    # volatility risk premium: implied ~ realized + 4 vol points (Cboe PUT/BXM evidence)
    vol = _realized_vol(c) * math.sqrt(ann) + (0.05 if ann > 300 else 0.04)
    eq, curve = 1.0, [1.0]
    s0, k_call, k_put, prem = c[0], 0.0, 0.0, 0.0
    for t in range(1, c.size):
        new_month = times[t][:7] != times[t - 1][:7] or t == 1
        if new_month:  # settle the old month, open the next
            if t > 1:
                s1 = c[t - 1]
                payoff = {
                    "covered_call": s1 - max(s1 - k_call, 0.0) + prem,
                    "cash_secured_put": k_put - max(k_put - s1, 0.0) + prem,
                    "collar": s1 - max(s1 - k_call, 0.0) + max(k_put - s1, 0.0) + prem,
                }[style]
                base = s0 if style != "cash_secured_put" else k_put
                eq *= payoff / base - 2 * cost
            s0 = c[t - 1]
            v, tt = max(vol[t - 1], 0.05), 21 / ann if ann < 300 else 30 / 365
            # BXM and PUT sell at the money; the collar uses 3% wings
            k_call = s0 * (1.03 if style == "collar" else 1.0)
            k_put = s0 * (0.97 if style == "collar" else 1.0)
            prem = {
                "covered_call": _bs_call(s0, k_call, v, tt),
                "cash_secured_put": _bs_put(s0, k_put, v, tt),
                "collar": _bs_call(s0, k_call, v, tt) - _bs_put(s0, k_put, v, tt),
            }[style]
        # mark to market approximately: underlying move capped by the strikes
        st = c[t]
        mtm = {
            "covered_call": min(st, k_call) + prem,
            "cash_secured_put": min(st, k_put) + prem,
            "collar": min(max(st, k_put), k_call) + prem,
        }[style]
        base = s0 if style != "cash_secured_put" else k_put
        curve.append(eq * mtm / base)
    return np.array(curve)


# ---------------------------------------------------------------- matrix


FIELDS = [
    "suite",
    "universe",
    "halal",
    "timeframe",
    "strategy",
    "cap_mode",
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
    "ruined",
]


def run_cell(
    universe: str,
    tf: str,
    b: Basket,
    writer: csv.DictWriter,
    extra: dict[str, Callable[[Basket, str], Arr]],
) -> dict:
    kind = "crypto" if universe == "crypto" else "etf"
    periods = PERIODS[kind][tf]
    bars = b.close.shape[1]
    warm = min(260, bars // 4)
    weights = {
        name: np.array([fn(b.high[i], b.low[i], b.close[i]) for i in range(len(b.symbols))])
        for name, fn in PER_ASSET.items()
    }
    for name, fn in extra.items():  # cross-asset strategies see the whole basket
        weights[name] = fn(b, tf)
    ref: dict[str, Arr] = {}
    for name, w in weights.items():
        for cap_mode in ("bot", "max"):
            for capital in CAPITALS:
                eq, trades, fees = simulate_ls(b, w, capital, warm, kind, periods, cap_mode)
                cut = int(len(eq) * 0.7)
                full, ins, oos = (
                    stats(np.maximum(eq, 1e-9), periods),
                    stats(np.maximum(eq[:cut], 1e-9), periods),
                    stats(np.maximum(eq[cut:], 1e-9), periods),
                )
                if capital == 1_000 and cap_mode == "max":
                    ref[name] = np.maximum(eq, 1e-9)
                writer.writerow(
                    {
                        "suite": "unrestricted",
                        "universe": universe,
                        "halal": "no",
                        "timeframe": tf,
                        "strategy": name,
                        "cap_mode": cap_mode,
                        "capital": capital,
                        "start": b.times[warm][:16],
                        "end": b.times[-1][:16],
                        "bars": len(eq),
                        "final_equity": round(float(eq[-1]), 2),
                        "total_return": round(full["ret"], 4),
                        "cagr": round(full["cagr"], 4),
                        "sharpe": round(full["sharpe"], 3),
                        "max_drawdown": round(full["maxdd"], 4),
                        "is_sharpe": round(ins["sharpe"], 3),
                        "oos_sharpe": round(oos["sharpe"], 3),
                        "oos_return": round(oos["ret"], 4),
                        "trades": trades,
                        "fees": round(fees, 2),
                        "ruined": bool(eq[-1] <= 0),
                    }
                )
    names = [k for k in ref if k != "lev_buy_hold"]
    rets = {k: np.diff(v) / v[:-1] for k, v in ref.items()}
    cut = int(len(ref["lev_buy_hold"]) * 0.7)
    is_sh = {k: stats(ref[k][:cut], periods)["sharpe"] for k in names}
    pick = max(is_sh, key=lambda k: is_sh[k])
    trial = np.array([rets[k].mean() / max(rets[k].std(ddof=1), 1e-12) for k in names])
    try:
        dsr = deflated_sharpe_ratio(rets[pick], trial_sharpes=trial).probability
    except ValueError:
        dsr = 0.0
    try:
        pbo = probability_backtest_overfitting(
            np.column_stack([rets[k] for k in names])
        ).probability
    except ValueError:
        pbo = float("nan")
    # benchmark: the long-only matrix's capped buy-and-hold is unlevered; use 1x hold here
    hold = simulate_ls(b, np.ones_like(b.close), 1_000, warm, kind, periods, "bot")[0]
    oos_pick = stats(ref[pick][cut:], periods)["sharpe"]
    oos_hold = stats(np.maximum(hold[cut:], 1e-9), periods)["sharpe"]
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


OPTIONABLE = ("SPY", "QQQ", "XLK", "XLE", "GLD", "BTC-USD", "ETH-USD")  # listed options exist


def options_rows(daily: Path, writer: csv.DictWriter) -> None:
    for universe in UNIVERSES:
        for sym in UNIVERSES[universe]:
            if sym not in OPTIONABLE:  # SPUS, HLAL, UMMA, AAAU have no listed options
                continue
            path = daily / f"{sym}.csv"
            if not path.exists():
                continue
            with path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            times = [r["time"][:10] for r in rows]
            c = np.array([float(r["close"]) for r in rows])
            ann = 365 if universe == "crypto" else 252
            cost = 0.003 if universe == "crypto" else 0.0005  # option spread, of notional
            hold = c / c[0]
            for style in ("covered_call", "cash_secured_put", "collar", "buy_hold"):
                eq = hold if style == "buy_hold" else option_overlay(c, times, style, ann, cost)
                s = stats(np.maximum(eq, 1e-9), ann)
                cut = int(len(eq) * 0.7)
                writer.writerow(
                    {
                        "suite": "options",
                        "universe": universe,
                        "halal": "no" if style != "buy_hold" else "n/a",
                        "timeframe": "1d",
                        "strategy": f"{style}:{sym}",
                        "cap_mode": "1x",
                        "capital": 1000,
                        "start": times[0],
                        "end": times[-1],
                        "bars": len(eq),
                        "final_equity": round(1000 * float(eq[-1]), 2),
                        "total_return": round(s["ret"], 4),
                        "cagr": round(s["cagr"], 4),
                        "sharpe": round(s["sharpe"], 3),
                        "max_drawdown": round(s["maxdd"], 4),
                        "is_sharpe": round(stats(np.maximum(eq[:cut], 1e-9), ann)["sharpe"], 3),
                        "oos_sharpe": round(stats(np.maximum(eq[cut:], 1e-9), ann)["sharpe"], 3),
                        "oos_return": round(float(eq[-1] / eq[cut] - 1), 4),
                        "trades": "",
                        "fees": "",
                        "ruined": False,
                    }
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--daily", type=Path, default=Path("data/ohlc"))
    parser.add_argument("--intraday", type=Path, default=Path("data/intraday"))
    parser.add_argument("--out", type=Path, default=Path("data/reports/strategy_matrix"))
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    from cross_asset import CROSS_ASSET  # research-sourced rotation strategies

    gates = []
    with (args.out / "results_unrestricted.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for universe in UNIVERSES:
            for tf in TIMEFRAMES:
                b = load_basket(universe, tf, args.daily, args.intraday)
                if b is None:
                    print(f"skip {universe} {tf}: no data")
                    continue
                g = run_cell(universe, tf, b, writer, CROSS_ASSET)
                handle.flush()
                gates.append(g)
                print(
                    f"{universe:10s}{tf:>4s} {g['span']}  pick {g['pick']:20s} "
                    f"DSR {g['dsr']:.2f} PBO {g['pbo']:.2f} OOS {g['oos_pick']:.2f} vs hold "
                    f"{g['oos_hold']:.2f}  {g['gate']}",
                    flush=True,
                )
        options_rows(args.daily, writer)
    with (args.out / "gates_unrestricted.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(gates[0]))
        writer.writeheader()
        writer.writerows(gates)
    return 0


if __name__ == "__main__":
    sys.exit(main())
