from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import numpy as np
import pytest

from quant_os_core.desk.breaker import (
    BacktestRequest,
    BacktestResult,
    Breaker,
    BreakerPolicy,
    Segment,
)
from quant_os_core.desk.critic import (
    ClosedTrade,
    Critic,
    RewriteRejected,
    cluster_losses,
    validate_rewrite,
)
from quant_os_core.desk.ledger import (
    MAX_REWRITES,
    DeathReason,
    HoldoutAlreadyOpened,
    HypothesisLedger,
    InvalidTransition,
    PromotionRefused,
    Status,
)
from quant_os_core.desk.spec import Filter, parse_spec


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


POLICY = BreakerPolicy(holdout_start_year=2023)

SPEC = parse_spec(
    {
        "name": "breakout",
        "entry": {"kind": "breakout", "window": 20},
        "stop_atr": 2,
        "reward_to_risk": 2,
        "confidence": 0.6,
        "invalidation": "close below the 20-day low",
        "universe": "us_halal",
        "horizon": "1d",
    }
)


def validating(ledger: HypothesisLedger) -> str:
    h = ledger.propose("breakout", SPEC.canonical_text(), SPEC.fingerprint())
    for status in (Status.RESEARCHING, Status.BUILDING, Status.VALIDATING):
        ledger.transition(h.id, status, "test")
    return h.id


def good_backtest(request: BacktestRequest) -> BacktestResult:
    rng = np.random.default_rng(1 if request.segment is Segment.HOLDOUT else 2)
    drift = 0.004 / request.cost_multiplier
    returns = rng.normal(drift, 0.004, 300)
    if request.segment is Segment.STRESS:
        returns = rng.normal(0.0, 0.004, 60)
    return BacktestResult(tuple(float(r) for r in returns), trades=150)


def costly_backtest(request: BacktestRequest) -> BacktestResult:
    edge = 0.001 if request.cost_multiplier == 1.0 else -0.002
    return BacktestResult(tuple([edge, edge * 0.5, edge * 1.5] * 50), trades=150)


def test_screen_is_repeatable_and_counts_trials() -> None:
    ledger = HypothesisLedger(clock=Clock())
    hid = validating(ledger)
    breaker = Breaker(ledger, POLICY)
    assert breaker.screen(hid, good_backtest).passed
    breaker.screen(hid, good_backtest)
    assert ledger.get(hid).trials == 2


def test_costly_strategy_dies_of_costs() -> None:
    ledger = HypothesisLedger(clock=Clock())
    report = Breaker(ledger, POLICY).screen(validating(ledger), costly_backtest)
    assert not report.checks["costs_2x"]
    assert report.death_reason is DeathReason.COSTS_BEAT_EDGE


def test_stress_loss_fails_screen() -> None:
    def crash(request: BacktestRequest) -> BacktestResult:
        if request.segment is Segment.STRESS and request.window == "2008":
            return BacktestResult(tuple([-0.02] * 30), trades=30)
        return good_backtest(request)

    ledger = HypothesisLedger(clock=Clock())
    report = Breaker(ledger, POLICY).screen(validating(ledger), crash)
    assert report.death_reason is DeathReason.FAILS_WORST_REGIME


def test_final_opens_holdout_once() -> None:
    ledger = HypothesisLedger(clock=Clock())
    hid = validating(ledger)
    breaker = Breaker(ledger, POLICY)
    breaker.screen(hid, good_backtest)
    report = breaker.final(hid, good_backtest)
    assert report.passed, report.reasons
    assert report.metrics["trial_count"] == 2
    with pytest.raises(HoldoutAlreadyOpened):
        breaker.final(hid, good_backtest)


def test_many_trials_raise_the_dsr_bar() -> None:
    ledger = HypothesisLedger(clock=Clock())
    hid = validating(ledger)
    for i in range(200):
        ledger.record_trial(hid, f"t{i}", 0.3 * ((i % 7) - 3))
    report = Breaker(ledger, POLICY).final(hid, good_backtest)
    few = HypothesisLedger(clock=Clock())
    fid = validating(few)
    few.record_trial(fid, "t", 0.1)
    report_few = Breaker(few, POLICY).final(fid, good_backtest)
    assert report.metrics["dsr"] < report_few.metrics["dsr"]


def test_cluster_losses_groups_by_cause() -> None:
    trades = [ClosedTrade("A", Decimal(-5), "gap_down") for _ in range(9)]
    trades += [ClosedTrade("B", Decimal(-3), "time_exit") for _ in range(3)]
    trades += [ClosedTrade("C", Decimal(4), "target")]
    clusters = cluster_losses(trades, worst_n=12)
    assert clusters[0].cause == "gap_down" and clusters[0].count == 9
    assert clusters[0].share_of_worst == pytest.approx(0.75)
    assert cluster_losses([ClosedTrade("C", Decimal(4), "target")]) == []


def test_rewrite_may_only_narrow() -> None:
    tighter = SPEC.model_copy(
        update={"stop_atr": Decimal("1.5"), "filters": (Filter(kind="above_sma", window=50),)}
    )
    assert validate_rewrite(SPEC, tighter) == []
    wider = SPEC.model_copy(update={"stop_atr": Decimal(3)})
    assert "stop widened" in validate_rewrite(SPEC, wider)
    bolder = SPEC.model_copy(update={"confidence": Decimal("0.7")})
    assert "confidence raised" in validate_rewrite(SPEC, bolder)
    assert "no change" in validate_rewrite(SPEC, SPEC.model_copy(update={"name": "same idea"}))
    dropped = validate_rewrite(tighter, SPEC.model_copy(update={"stop_atr": Decimal("1.5")}))
    assert "removed 1 filter(s)" in dropped


def test_critic_budget_ends_in_death() -> None:
    ledger = HypothesisLedger(clock=Clock())
    hid = validating(ledger)
    critic = Critic(ledger)
    spec = SPEC
    for n in range(MAX_REWRITES):
        new = spec.model_copy(update={"stop_atr": spec.stop_atr - Decimal("0.25")})
        outcome = critic.apply(hid, spec, new, f"autopsy {n}: gap-downs had no stop")
        assert outcome.accepted and outcome.hypothesis.status is Status.VALIDATING
        spec = new
    final = critic.apply(hid, spec, spec.model_copy(update={"stop_atr": Decimal(1)}), "again")
    assert not final.accepted
    assert final.hypothesis.status is Status.DEAD
    assert final.hypothesis.death_reason == "rewrite_budget_spent"


def test_rejected_rewrite_spends_budget_and_no_rewrite_after_holdout() -> None:
    ledger = HypothesisLedger(clock=Clock())
    hid = validating(ledger)
    critic = Critic(ledger)
    outcome = critic.apply(hid, SPEC, SPEC.model_copy(update={"stop_atr": Decimal(4)}), "x")
    assert not outcome.accepted and ledger.get(hid).rewrites_used == 1
    ledger.open_holdout(hid)
    with pytest.raises(RewriteRejected):
        critic.apply(hid, SPEC, SPEC, "x")


def test_stress_windows_inside_the_holdout_are_skipped() -> None:
    seen: list[str | None] = []

    def spy(request: BacktestRequest) -> BacktestResult:
        if request.segment is Segment.STRESS:
            seen.append(request.window)
        return good_backtest(request)

    ledger = HypothesisLedger(clock=Clock())
    report = Breaker(ledger, BreakerPolicy(holdout_start_year=2019)).screen(validating(ledger), spy)
    assert seen == ["2008"]
    assert report.metrics["stress_skipped"] == 2


def test_stress_windows_need_a_holdout_year() -> None:
    ledger = HypothesisLedger(clock=Clock())
    with pytest.raises(ValueError, match="holdout_start_year"):
        Breaker(ledger, BreakerPolicy()).screen(validating(ledger), good_backtest)
    with pytest.raises(ValueError, match="calendar year"):
        BreakerPolicy(stress_windows=("covid",), holdout_start_year=2023)


def test_promotion_needs_a_passed_final() -> None:
    ledger = HypothesisLedger(clock=Clock())
    hid = validating(ledger)
    with pytest.raises(PromotionRefused):
        ledger.transition(hid, Status.PAPER_CHALLENGER, "skip the holdout")
    report = Breaker(ledger, POLICY).final(hid, good_backtest)
    assert report.passed and ledger.get(hid).final_passed
    ledger.transition(hid, Status.PAPER_CHALLENGER, "earned")


def test_failed_final_blocks_promotion() -> None:
    ledger = HypothesisLedger(clock=Clock())
    hid = validating(ledger)
    assert not Breaker(ledger, POLICY).final(hid, costly_backtest).passed
    with pytest.raises(PromotionRefused):
        ledger.transition(hid, Status.PAPER_CHALLENGER, "try anyway")


def test_rewriting_needs_budget_and_a_sealed_holdout() -> None:
    ledger = HypothesisLedger(clock=Clock())
    hid = validating(ledger)
    with pytest.raises(InvalidTransition):
        ledger.transition(hid, Status.REWRITING, "free loop")
    assert ledger.begin_rewrite(hid, "autopsy").rewrites_used == 1
    ledger.transition(hid, Status.VALIDATING, "back")
    ledger.open_holdout(hid)
    with pytest.raises(InvalidTransition):
        ledger.begin_rewrite(hid, "after holdout")


def test_zero_variance_holdout_fails_cleanly() -> None:
    def flat(request: BacktestRequest) -> BacktestResult:
        return BacktestResult(tuple([0.0] * 50), trades=0)

    ledger = HypothesisLedger(clock=Clock())
    hid = validating(ledger)
    report = Breaker(ledger, POLICY).final(hid, flat)
    assert not report.passed
    assert ledger.get(hid).evidence[-1].startswith("breaker final: fail")


def test_crash_after_opening_holdout_still_reports() -> None:
    def broken(request: BacktestRequest) -> BacktestResult:
        raise RuntimeError("data gap")

    ledger = HypothesisLedger(clock=Clock())
    hid = validating(ledger)
    report = Breaker(ledger, POLICY).final(hid, broken)
    assert not report.passed and "final crashed: RuntimeError: data gap" in report.reasons
    assert ledger.get(hid).holdout_opened
