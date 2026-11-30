"""Breaker: tries to kill a hypothesis before money ever sees it (docs/AGENT_ORG.md 4.4).

The breaker runs a fixed battery through an injected backtest function, in two stages:

* :meth:`Breaker.screen` (repeatable): in-sample (the first 70% by default), in-sample at 2x
  costs, every named stress window (for example 2008, 2020, 2022), minimum trade count. The
  critic may rewrite a spec that fails screening.
* :meth:`Breaker.final` (once per hypothesis, ever): opens the **sealed holdout** (the last
  30%) through the ledger, then the holdout at 2x costs, the deflated Sharpe ratio over every
  logged trial and a block-bootstrap Monte Carlo of the holdout returns. No rewrites after it.

Every run is logged as a trial in the ledger, so the deflated Sharpe ratio counts every
variant the desk ever tried for this idea, rewrites included. The breaker decides
pass/fail; it never changes a risk limit and never sends an order.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from quant_os_core.desk.ledger import DeathReason, HypothesisLedger
from quant_os_core.right_fit.multiple_testing import (
    deflated_sharpe_ratio,
    probabilistic_sharpe_ratio,
)
from quant_os_core.right_fit.robustness import monte_carlo_robustness


class Segment(StrEnum):
    IN_SAMPLE = "in_sample"
    HOLDOUT = "holdout"
    STRESS = "stress"


@dataclass(frozen=True, slots=True)
class BacktestRequest:
    segment: Segment
    cost_multiplier: float = 1.0
    window: str | None = None  # stress window label, e.g. "2008"
    holdout_fraction: float = 0.3


@dataclass(frozen=True, slots=True)
class BacktestResult:
    returns: tuple[float, ...]  # per-bar or per-trade net returns
    trades: int


Backtest = Callable[[BacktestRequest], BacktestResult]


@dataclass(frozen=True, slots=True)
class BreakerPolicy:
    holdout_fraction: float = 0.3
    cost_multiplier: float = 2.0
    stress_windows: tuple[str, ...] = ("2008", "2020", "2022")
    # First calendar year of the sealed holdout. Required whenever stress windows are set:
    # a stress window inside the holdout would let every screen and rewrite see it.
    holdout_start_year: int | None = None
    min_dsr: float = 0.95
    min_trades: int = 100
    min_holdout_sharpe: float = 0.0
    max_stress_loss: float = -0.25  # worst cumulative return allowed in any stress window
    max_mc_drawdown: float = -0.25  # 5th-percentile Monte Carlo max drawdown floor
    mc_resamples: int = 500
    seed: int = 7

    def __post_init__(self) -> None:
        if not 0.1 <= self.holdout_fraction <= 0.5:
            raise ValueError("holdout_fraction must be between 0.1 and 0.5")
        if self.cost_multiplier < 1.0:
            raise ValueError("cost_multiplier must be at least 1")
        for label in self.stress_windows:
            if not (len(label) == 4 and label.isdigit()):
                raise ValueError(f"stress window {label!r} must be a calendar year")

    def screen_windows(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Split stress windows into (usable, skipped because they overlap the holdout)."""
        if not self.stress_windows:
            return (), ()
        if self.holdout_start_year is None:
            raise ValueError("set holdout_start_year so stress windows cannot see the holdout")
        usable = tuple(w for w in self.stress_windows if int(w) < self.holdout_start_year)
        skipped = tuple(w for w in self.stress_windows if int(w) >= self.holdout_start_year)
        return usable, skipped


@dataclass(frozen=True, slots=True)
class BreakerReport:
    hypothesis_id: str
    checks: dict[str, bool]
    metrics: dict[str, float]
    reasons: tuple[str, ...] = field(default=())

    @property
    def passed(self) -> bool:
        return all(self.checks.values())

    @property
    def death_reason(self) -> DeathReason | None:
        if self.passed:
            return None
        if not self.checks.get("costs_2x", True):
            return DeathReason.COSTS_BEAT_EDGE
        if not self.checks.get("stress", True):
            return DeathReason.FAILS_WORST_REGIME
        return DeathReason.OVERFIT


def sharpe(returns: Sequence[float]) -> float:
    arr = np.asarray(returns, dtype=np.float64)
    if arr.size < 2:
        return 0.0
    sd = float(arr.std(ddof=1))
    return 0.0 if sd == 0.0 else float(arr.mean() / sd)


def _cumulative(returns: Sequence[float]) -> float:
    return float(np.prod(1.0 + np.asarray(returns, dtype=np.float64)) - 1.0)


class Breaker:
    """Two stages: :meth:`screen` (repeatable, in-sample) and :meth:`final` (holdout, once)."""

    def __init__(self, ledger: HypothesisLedger, policy: BreakerPolicy | None = None) -> None:
        self._ledger = ledger
        self._policy = policy or BreakerPolicy()

    @property
    def policy(self) -> BreakerPolicy:
        return self._policy

    def screen(self, hyp_id: str, backtest: Backtest) -> BreakerReport:
        """In-sample, 2x costs and stress windows. Safe to repeat after a critic rewrite.

        Every run is a logged trial, so repeated screening raises the deflated Sharpe bar
        that :meth:`final` must clear.
        """
        p = self._policy
        checks: dict[str, bool] = {}
        metrics: dict[str, float] = {}
        reasons: list[str] = []

        insample = backtest(BacktestRequest(Segment.IN_SAMPLE, holdout_fraction=p.holdout_fraction))
        metrics["in_sample_sharpe"] = sharpe(insample.returns)
        self._ledger.record_trial(hyp_id, "in_sample", metrics["in_sample_sharpe"])
        checks["in_sample"] = metrics["in_sample_sharpe"] > 0.0
        if not checks["in_sample"]:
            reasons.append("no in-sample edge")
        metrics["trades"] = float(insample.trades)
        checks["trades"] = insample.trades >= p.min_trades
        if not checks["trades"]:
            reasons.append(f"only {insample.trades} trades (need {p.min_trades})")

        costly = backtest(
            BacktestRequest(
                Segment.IN_SAMPLE,
                cost_multiplier=p.cost_multiplier,
                holdout_fraction=p.holdout_fraction,
            )
        )
        metrics["costs_2x_return"] = _cumulative(costly.returns)
        checks["costs_2x"] = metrics["costs_2x_return"] > 0.0
        if not checks["costs_2x"]:
            reasons.append(f"edge does not survive {p.cost_multiplier:g}x costs")

        usable, skipped = p.screen_windows()
        metrics["stress_skipped"] = float(len(skipped))
        worst = 0.0
        for label in usable:
            stressed = backtest(
                BacktestRequest(Segment.STRESS, window=label, holdout_fraction=p.holdout_fraction)
            )
            loss = _cumulative(stressed.returns) if stressed.returns else 0.0
            metrics[f"stress_{label}"] = loss
            worst = min(worst, loss)
            if loss < p.max_stress_loss:
                reasons.append(f"loses {loss:.1%} in {label}")
        checks["stress"] = worst >= p.max_stress_loss

        return self._finish(hyp_id, "screen", checks, metrics, reasons)

    def final(self, hyp_id: str, backtest: Backtest) -> BreakerReport:
        """Open the sealed holdout (once, ever) and apply DSR and Monte Carlo gates.

        Raises :class:`~quant_os_core.desk.ledger.HoldoutAlreadyOpened` on a second call.
        A failure here is final: no rewrites after the holdout has been seen.
        """
        checks: dict[str, bool] = {}
        metrics: dict[str, float] = {}
        reasons: list[str] = []

        self._ledger.open_holdout(hyp_id)
        # The seal is burned from here on: whatever happens, write a report and evidence.
        try:
            self._final_checks(hyp_id, backtest, checks, metrics, reasons)
        except Exception as exc:  # a crash after opening the holdout is a fail
            checks["final_ran"] = False
            reasons.append(f"final crashed: {type(exc).__name__}: {exc}")
        report = self._finish(hyp_id, "final", checks, metrics, reasons)
        if report.passed:
            self._ledger.record_final_pass(hyp_id)
        return report

    def _final_checks(
        self,
        hyp_id: str,
        backtest: Backtest,
        checks: dict[str, bool],
        metrics: dict[str, float],
        reasons: list[str],
    ) -> None:
        p = self._policy
        holdout = backtest(BacktestRequest(Segment.HOLDOUT, holdout_fraction=p.holdout_fraction))
        metrics["holdout_sharpe"] = sharpe(holdout.returns)
        self._ledger.record_trial(hyp_id, "holdout", metrics["holdout_sharpe"])
        checks["holdout"] = metrics["holdout_sharpe"] > p.min_holdout_sharpe
        if not checks["holdout"]:
            reasons.append("no edge on the sealed holdout")

        costly = backtest(
            BacktestRequest(
                Segment.HOLDOUT,
                cost_multiplier=p.cost_multiplier,
                holdout_fraction=p.holdout_fraction,
            )
        )
        metrics["costs_2x_return"] = _cumulative(costly.returns)
        checks["costs_2x"] = metrics["costs_2x_return"] > 0.0
        if not checks["costs_2x"]:
            reasons.append(f"holdout edge does not survive {p.cost_multiplier:g}x costs")

        trials = self._ledger.trial_sharpes(hyp_id)
        dsr = 0.0
        if len(holdout.returns) >= 3:
            try:
                metrics["psr"] = probabilistic_sharpe_ratio(holdout.returns)
                dsr = (
                    deflated_sharpe_ratio(holdout.returns, trial_sharpes=trials).probability
                    if len(trials) >= 2
                    else metrics["psr"]
                )
            except ValueError as exc:  # zero variance, e.g. a strategy that never trades
                reasons.append(f"deflated Sharpe undefined: {exc}")
                dsr = 0.0
        metrics["dsr"] = dsr
        metrics["trial_count"] = float(len(trials))
        checks["dsr"] = dsr >= p.min_dsr
        if not checks["dsr"]:
            reasons.append(f"deflated Sharpe {dsr:.2f} < {p.min_dsr} over {len(trials)} trials")

        if len(holdout.returns) >= 10:
            mc = monte_carlo_robustness(holdout.returns, n_resamples=p.mc_resamples, seed=p.seed)
            metrics["mc_drawdown_p05"] = mc.drawdown_p05
            checks["monte_carlo"] = mc.drawdown_p05 >= p.max_mc_drawdown
            if not checks["monte_carlo"]:
                reasons.append(f"Monte Carlo 5th-percentile drawdown {mc.drawdown_p05:.1%}")
        else:
            checks["monte_carlo"] = False
            reasons.append("too few holdout returns for Monte Carlo")

    def _finish(
        self,
        hyp_id: str,
        stage: str,
        checks: dict[str, bool],
        metrics: dict[str, float],
        reasons: list[str],
    ) -> BreakerReport:
        report = BreakerReport(hyp_id, checks, metrics, tuple(reasons))
        verdict = "pass" if report.passed else "fail; " + "; ".join(reasons)
        self._ledger.add_evidence(hyp_id, f"breaker {stage}: {verdict}")
        return report
