"""Weekly learning loop for the diversified core: re-test its settings, change only on proof.

Each run replays every candidate setting (mode x volatility target) over the price history
with next-bar execution and turnover costs, scores each one on consecutive out-of-sample
folds, and puts the best one through the champion/challenger gate (``ml.champion``)
against the setting the bot runs today. The candidates are fixed rules with no fitted
parameters, so picking the best of them is the only selection step. The deflated Sharpe is
taken on the challenger's daily excess return over the champion, deflated by the excess
returns of every other candidate, so it tests the edge rather than the book; PBO is a
second check on the same choice. Before the gate, the challenger's historical worst
drawdown and its Monte Carlo 95th-percentile one-year drawdown must sit inside the risk
budget (15% by default, the balanced live-readiness threshold in ``GUARDRAILS.md``).

The owner's mode (defensive or growth) is kept unless ``--allow-mode-change`` is given, so
by default only the volatility target is tuned. The run never trades. It writes a report
and a registry entry, and only with ``--apply`` does it change ``core.mode`` and
``core.target_vol`` in the config, and only when the challenger was promoted. Usage::

    python -m quant_os_core.ml.core_tuner --csv data/halal_prices.csv --config paper_core.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from itertools import pairwise
from pathlib import Path

import numpy as np
import numpy.typing as npt

from quant_os_core.ml.champion import GateResult, run_gate
from quant_os_core.ops.state import StateStore
from quant_os_core.right_fit.multiple_testing import deflated_sharpe_ratio
from quant_os_core.right_fit.pbo import probability_backtest_overfitting
from quant_os_core.strategies.diversified_core import (
    TRADING_DAYS,
    TREND_WINDOW,
    CoreMode,
    target_weights,
)

FloatArray = npt.NDArray[np.float64]
WARMUP = TREND_WINDOW  # closes needed before the first rebalance
MODEL_NAME = "core_config"
LAST_KEY = "core_tuner:last"
DRAWDOWN_BUDGET = 0.15  # balanced live-readiness worst drawdown (GUARDRAILS.md)


@dataclass(frozen=True, slots=True)
class CoreCandidate:
    mode: CoreMode
    target_vol: float | None

    @property
    def label(self) -> str:
        vol = "off" if self.target_vol is None else f"{self.target_vol:.1%}"
        return f"{self.mode.value}/vol-{vol}"


DEFAULT_CANDIDATES: tuple[CoreCandidate, ...] = tuple(
    CoreCandidate(mode, vol) for mode in CoreMode for vol in (None, 0.08, 0.10, 0.12)
)


@dataclass(frozen=True, slots=True)
class TuneResult:
    champion: CoreCandidate
    challenger: CoreCandidate
    gate: GateResult | None  # None when the champion is already the best candidate
    reason: str
    scores: dict[str, list[float]]  # label -> annualised Sharpe per out-of-sample fold
    stats: dict[str, dict[str, float]]  # label -> CAGR, volatility, max drawdown


def load_prices(path: Path) -> tuple[list[date], dict[str, list[float]]]:
    """Read ``date,SYM1,SYM2,...`` daily closes; rows with a missing price are skipped."""

    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        symbols = header[1:]
        days: list[date] = []
        prices: dict[str, list[float]] = {s: [] for s in symbols}
        for row in reader:
            if len(row) != len(header) or any(not cell.strip() for cell in row):
                continue
            days.append(date.fromisoformat(row[0]))
            for symbol, cell in zip(symbols, row[1:], strict=True):
                prices[symbol].append(float(cell))
    if len(days) <= WARMUP:
        raise ValueError(f"{path}: need more than {WARMUP} complete rows, got {len(days)}")
    if any(b <= a for a, b in pairwise(days)):
        raise ValueError(f"{path}: dates must be unique and in increasing order")
    return days, prices


def simulate(
    days: Sequence[date],
    prices: Mapping[str, Sequence[float]],
    candidate: CoreCandidate,
    *,
    cost: float = 0.001,
) -> FloatArray:
    """Daily book returns, net of ``cost`` per unit of turnover.

    Rebalances on the first trading day of each month at that day's close, using closes
    up to the previous day only, so no decision sees the price it trades at.
    """

    symbols = sorted(prices)
    matrix = np.array([prices[s] for s in symbols], dtype=np.float64).T
    if matrix.shape[0] != len(days):
        raise ValueError("every price series must have one close per day")
    asset_returns = matrix[1:] / matrix[:-1] - 1.0
    weights = np.zeros(len(symbols))
    out = np.zeros(len(days) - 1)
    started = False
    for t in range(1, len(days)):
        r = asset_returns[t - 1]
        book = float(weights @ r)
        out[t - 1] = book
        if book > -1.0:
            weights = weights * (1.0 + r) / (1.0 + book)
        new_month = (days[t].year, days[t].month) != (days[t - 1].year, days[t - 1].month)
        if t >= WARMUP and (new_month or not started):
            window = {s: list(matrix[t - WARMUP : t, i]) for i, s in enumerate(symbols)}
            goal = target_weights(window, candidate.mode, target_vol=candidate.target_vol)
            target = np.array([float(goal[s]) for s in symbols])
            out[t - 1] -= cost * float(np.abs(target - weights).sum())
            weights = target
            started = True
    return out


def _annual_sharpe(returns: FloatArray) -> float:
    std = float(np.std(returns, ddof=1)) if returns.size > 1 else 0.0
    return 0.0 if std <= 1e-12 else float(np.mean(returns) / std * math.sqrt(TRADING_DAYS))


def fold_scores(returns: FloatArray, *, warmup: int = WARMUP, fold_days: int = 252) -> list[float]:
    """Annualised Sharpe of each full ``fold_days`` block after the warm-up."""

    oos = returns[warmup:]
    count = oos.size // fold_days
    return [_annual_sharpe(oos[i * fold_days : (i + 1) * fold_days]) for i in range(count)]


def _periodic_sharpe(returns: FloatArray) -> float:
    std = float(np.std(returns, ddof=1)) if returns.size > 1 else 0.0
    return 0.0 if std <= 1e-12 else float(np.mean(returns) / std)


def mc_drawdown_95(
    returns: FloatArray,
    *,
    horizon: int = TRADING_DAYS,
    block: int = 21,
    paths: int = 2000,
    seed: int = 7,
) -> float:
    """95th-percentile worst drawdown over ``horizon`` days, by block bootstrap (negative)."""

    if returns.size < block:
        return -1.0  # fail closed: too little history to bound the risk
    rng = np.random.default_rng(seed)
    blocks = math.ceil(horizon / block)
    starts = rng.integers(0, returns.size - block + 1, size=(paths, blocks))
    index = (starts[:, :, None] + np.arange(block)).reshape(paths, -1)[:, :horizon]
    equity = np.cumprod(1.0 + returns[index], axis=1)
    worst = (equity / np.maximum.accumulate(equity, axis=1) - 1.0).min(axis=1)
    return float(np.percentile(worst, 5))


def _stats(returns: FloatArray) -> dict[str, float]:
    equity = np.cumprod(1.0 + returns)
    years = max(returns.size / TRADING_DAYS, 1e-9)
    peak = np.maximum.accumulate(equity)
    return {
        "cagr": float(equity[-1] ** (1.0 / years) - 1.0) if equity[-1] > 0 else -1.0,
        "vol": float(np.std(returns) * math.sqrt(TRADING_DAYS)),
        "max_dd": float((equity / peak - 1.0).min()),
    }


def tune(
    days: Sequence[date],
    prices: Mapping[str, Sequence[float]],
    champion: CoreCandidate,
    candidates: Sequence[CoreCandidate],
    store: StateStore,
    *,
    cost: float = 0.001,
    fold_days: int = 252,
    max_drawdown: float = DRAWDOWN_BUDGET,
    allow_mode_change: bool = False,
) -> TuneResult:
    pool = list(dict.fromkeys([*candidates, champion]))
    returns = {c: simulate(days, prices, c, cost=cost) for c in pool}
    scores = {c: fold_scores(r, fold_days=fold_days) for c, r in returns.items()}
    oos = {c: r[WARMUP:] for c, r in returns.items()}
    stats = {c.label: _stats(r) for c, r in oos.items()}
    eligible = [c for c in pool if allow_mode_change or c.mode is champion.mode]
    challenger = max(eligible, key=lambda c: float(np.mean(scores[c])) if scores[c] else -math.inf)
    version = f"{challenger.label}@{days[-1].isoformat()}"
    gate: GateResult | None = None
    if challenger == champion:
        reason = f"current setting {champion.label} is already best; no change"
    else:
        history_dd = stats[challenger.label]["max_dd"]
        mc_dd = mc_drawdown_95(oos[challenger])
        if min(history_dd, mc_dd) < -max_drawdown:
            reason = (
                f"drawdown over budget {max_drawdown:.0%}: worst {history_dd:.1%}, "
                f"Monte Carlo 95th percentile one-year {mc_dd:.1%}"
            )
            metrics = {"max_dd": history_dd, "mc_dd_95": mc_dd}
            store.register_model(MODEL_NAME, version, "rejected", metrics, reason)
            store.log("info", "model", f"{MODEL_NAME} {version}: {reason}")
        else:
            excess = {c: oos[c] - oos[champion] for c in eligible if c != champion}
            try:
                dsr = deflated_sharpe_ratio(
                    excess[challenger],
                    trial_sharpes=[_periodic_sharpe(r) for r in excess.values()],
                ).probability
            except ValueError:
                dsr = 0.0  # fail closed: an untestable challenger cannot pass the gate
            try:
                matrix = np.column_stack([oos[c] for c in eligible])
                pbo = probability_backtest_overfitting(matrix).probability
            except ValueError:
                pbo = 1.0
            gate = run_gate(
                store,
                MODEL_NAME,
                version,
                scores[champion],
                scores[challenger],
                deflated_sharpe=dsr,
                pbo=pbo,
            )
            reason = gate.reason
    store.set_value(
        LAST_KEY,
        json.dumps(
            {
                "date": days[-1].isoformat(),
                "champion": champion.label,
                "challenger": challenger.label,
                "promote": bool(gate and gate.promote),
                "reason": reason,
            }
        ),
    )
    return TuneResult(
        champion,
        challenger,
        gate,
        reason,
        {c.label: s for c, s in scores.items()},
        stats,
    )


def apply_to_config(path: Path, candidate: CoreCandidate) -> None:
    """Set ``core.mode`` and ``core.target_vol``; every other key is left as it was."""

    config = json.loads(path.read_text(encoding="utf-8"))
    core = dict(config.get("core") or {})
    core["mode"] = candidate.mode.value
    core["target_vol"] = candidate.target_vol
    config["core"] = core
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)  # atomic: a crash never leaves a half-written config


def report_markdown(result: TuneResult, symbols: Sequence[str], applied: bool) -> str:
    lines = [
        "# Core learning loop",
        "",
        f"Universe tested: {', '.join(symbols)}",
        f"Champion (running now): **{result.champion.label}**",
        f"Best candidate: **{result.challenger.label}**",
        f"Decision: {result.reason}",
        f"Config changed: {'yes' if applied else 'no'}",
        "",
        "| Setting | Mean fold Sharpe | Folds won vs champion | CAGR | Volatility | Max drawdown |",
        "|---|---|---|---|---|---|",
    ]
    base = result.scores[result.champion.label]
    for label, folds in sorted(result.scores.items(), key=lambda kv: -float(np.mean(kv[1]))):
        won = sum(1 for a, b in zip(base, folds, strict=True) if b > a)
        s = result.stats[label]
        lines.append(
            f"| {label} | {np.mean(folds):.2f} | {won}/{len(folds)} | {s['cagr']:.1%} "
            f"| {s['vol']:.1%} | {s['max_dd']:.1%} |"
        )
    lines += ["", "Past results do not predict future returns. Paper trading only."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Re-test the diversified core settings")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("paper_core.json"))
    parser.add_argument("--state", type=Path, default=Path("state/trading.db"))
    parser.add_argument("--report", type=Path, default=Path("reports/core_tuner.md"))
    parser.add_argument("--cost", type=float, default=0.001, help="cost per unit of turnover")
    parser.add_argument("--fold-days", type=int, default=252)
    parser.add_argument("--apply", action="store_true", help="write a promoted setting")
    parser.add_argument("--max-drawdown", type=float, default=DRAWDOWN_BUDGET)
    parser.add_argument(
        "--allow-mode-change", action="store_true", help="also consider the other core mode"
    )
    args = parser.parse_args(argv)

    config = json.loads(args.config.read_text(encoding="utf-8"))
    core = config.get("core") or {}
    vol = core.get("target_vol")
    champion = CoreCandidate(
        CoreMode(core.get("mode", "defensive")), None if vol is None else float(vol)
    )
    days, prices = load_prices(args.csv)
    result = tune(
        days,
        prices,
        champion,
        DEFAULT_CANDIDATES,
        StateStore(args.state),
        cost=args.cost,
        fold_days=args.fold_days,
        max_drawdown=args.max_drawdown,
        allow_mode_change=args.allow_mode_change,
    )
    applied = bool(args.apply and result.gate and result.gate.promote)
    if applied:
        apply_to_config(args.config, result.challenger)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report_markdown(result, sorted(prices), applied), encoding="utf-8")
    print(f"{result.champion.label} -> {result.challenger.label}: {result.reason}")
    print(f"report: {args.report}{' (config updated)' if applied else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
