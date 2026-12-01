from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest

from quant_os_core.desk.ledger import DeathReason, Fingerprint, HypothesisLedger, Status
from quant_os_core.desk.orchestrator import (
    Budget,
    Budgeter,
    BudgetExceeded,
    Job,
    Orchestrator,
    Schedule,
    Task,
    route,
)
from quant_os_core.desk.reporter import (
    DeskSnapshot,
    morning_report,
    send_report,
    weekly_scorecard,
)
from quant_os_core.desk.traders import ExecutionTimer, RegimeSwitcher, TimerAction
from quant_os_core.regimes.base import RiskRegime

NY = ZoneInfo("America/New_York")


class Clock:
    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 12, 1, 12, tzinfo=UTC)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


def fp(name: str) -> Fingerprint:
    return Fingerprint(name, (name,), "1d", "us_halal")


# -- schedule ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("local", "jobs"),
    [
        (datetime(2026, 12, 1, 8, 30, tzinfo=NY), [Job.DISCOVERY, Job.RESEARCH_SHIFT]),
        (datetime(2026, 12, 1, 10, 0, tzinfo=NY), [Job.TRADING_TICK]),
        (datetime(2026, 12, 1, 17, 0, tzinfo=NY), [Job.BUILD_VALIDATE, Job.MEMORY_REPORT]),
        (datetime(2026, 12, 1, 23, 0, tzinfo=NY), []),
        (datetime(2026, 12, 5, 10, 0, tzinfo=NY), []),  # Saturday
        (datetime(2026, 12, 6, 10, 0, tzinfo=NY), [Job.WEEKLY_RETRAIN]),  # Sunday
    ],
)
def test_schedule(local: datetime, jobs: list[Job]) -> None:
    assert Schedule().jobs_at(local.astimezone(UTC)) == jobs


def test_schedule_needs_aware_time() -> None:
    with pytest.raises(ValueError):
        Schedule().jobs_at(datetime(2026, 12, 1, 10))


# -- router and admission -----------------------------------------------------------------


def test_route() -> None:
    assert route(Status.VALIDATING) is Task.VALIDATE
    assert route(Status.DEAD) is None and route(Status.PROPOSED) is None


def test_admission_respects_in_flight_cap_and_plan_is_deterministic() -> None:
    ledger = HypothesisLedger(clock=Clock())
    for i in range(7):
        ledger.propose(f"idea {i}", f"distinct idea number {i} text", fp(f"f{i}"))
    orch = Orchestrator(ledger, Budget(max_in_flight=5))
    assert orch.admit() == ["H-001", "H-002", "H-003", "H-004", "H-005"]
    assert orch.admit() == []
    ledger.transition("H-001", Status.BUILDING, "researched")
    ledger.mark_dead("H-002", DeathReason.SKEPTIC_VETO)
    assert orch.admit() == ["H-006"]
    plan = orch.plan()
    assert plan == orch.plan()
    assert plan[0].hypothesis_id == "H-001" and plan[0].task is Task.BUILD
    assert all(a.hypothesis_id != "H-002" for a in plan)


# -- budget --------------------------------------------------------------------------------


def test_budgeter_caps_and_resets_daily() -> None:
    clock = Clock()
    budgeter = Budgeter(Budget(llm_tokens_per_day=1000), clock)
    assert budgeter.spend("llm_tokens", 600) == 400
    with pytest.raises(BudgetExceeded):
        budgeter.spend("llm_tokens", 500)
    assert budgeter.remaining("llm_tokens") == 400
    clock.now += timedelta(days=1)
    assert budgeter.remaining("llm_tokens") == 1000
    with pytest.raises(ValueError):
        budgeter.spend("gpu_hours", 1)


# -- reporter ------------------------------------------------------------------------------


class Sink:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str, str]] = []

    def send(self, level: str, title: str, message: str) -> None:
        self.sent.append((level, title, message))


def test_morning_report_and_scorecard() -> None:
    clock = Clock()
    ledger = HypothesisLedger(clock=clock)
    a = ledger.propose("a", "first idea text", fp("a"))
    b = ledger.propose("b", "second idea text", fp("b"))
    since = clock.now
    ledger.mark_dead(a.id, DeathReason.COSTS_BEAT_EDGE)
    for status in (Status.RESEARCHING, Status.BUILDING, Status.VALIDATING):
        ledger.transition(b.id, status, "ok")
    ledger.open_holdout(b.id)
    ledger.record_final_pass(b.id)
    ledger.transition(b.id, Status.PAPER_CHALLENGER, "final passed")
    ledger.record_trial(b.id, "is", 0.4)
    text = morning_report(ledger, DeskSnapshot(Decimal("0.019"), 8, False, 2), since)
    assert text.startswith("Paper equity +1.9% over 8 weeks.")
    assert "1 idea died (H-001 costs_beat_edge)" in text
    assert "H-002 to paper_challenger" in text
    assert "2 sources quarantined" in text
    assert "Kill switch not hit." in text and "not financial advice" in text

    card = weekly_scorecard(ledger)
    assert card.death_reasons == {"costs_beat_edge": 1}
    assert card.total_trials == 1
    sink = Sink()
    send_report(sink, "Desk", card.text())
    assert sink.sent[0][0] == "info"


# -- traders -------------------------------------------------------------------------------


def test_regime_switcher_only_shrinks() -> None:
    weights = {"us_stocks": Decimal("0.5"), "crypto": Decimal("0.1"), "gold": Decimal("0.2")}
    switcher = RegimeSwitcher()
    off = switcher.apply(weights, RiskRegime.RISK_OFF)
    assert off == {"us_stocks": Decimal("0.25"), "crypto": Decimal("0.05"), "gold": Decimal("0.2")}
    assert switcher.apply(weights, RiskRegime.RISK_ON) == weights
    with pytest.raises(ValueError):
        switcher.apply({"a": Decimal("0.8"), "b": Decimal("0.5")}, RiskRegime.RISK_ON)
    with pytest.raises(ValueError):
        switcher.apply({"a": Decimal("-0.1")}, RiskRegime.RISK_ON)
    with pytest.raises(ValueError):
        RegimeSwitcher(scale={RiskRegime.RISK_ON: Decimal(2)})


@pytest.mark.parametrize(
    ("hm", "bid", "ask", "action"),
    [
        ((9, 35), "100.00", "100.02", TimerAction.WAIT),  # opening minutes
        ((15, 55), "100.00", "100.02", TimerAction.SKIP),  # closing minutes
        ((8, 0), "100.00", "100.02", TimerAction.WAIT),  # closed
        ((11, 0), "100.00", "100.50", TimerAction.WAIT),  # wide spread
        ((11, 0), "101.00", "101.02", TimerAction.SKIP),  # ran away from entry 100
        ((11, 0), "100.00", "100.03", TimerAction.LIMIT),
    ],
)
def test_execution_timer(hm: tuple[int, int], bid: str, ask: str, action: TimerAction) -> None:
    advice = ExecutionTimer().advise(
        now=datetime(2026, 12, 1, *hm, tzinfo=NY),
        bid=Decimal(bid),
        ask=Decimal(ask),
        plan_entry=Decimal(100),
    )
    assert advice.action is action


def test_execution_timer_quotes_maker_first() -> None:
    timer = ExecutionTimer()
    now = datetime(2026, 12, 1, 11, tzinfo=NY)
    improved = timer.advise(
        now=now, bid=Decimal("100.00"), ask=Decimal("100.03"), plan_entry=Decimal(100)
    )
    assert improved.limit_price == Decimal("100.01")
    joined = timer.advise(
        now=now, bid=Decimal("100.00"), ask=Decimal("100.01"), plan_entry=Decimal(100)
    )
    assert joined.limit_price == Decimal("100.00")


def test_execution_timer_converts_utc_and_skips_weekends() -> None:
    timer = ExecutionTimer()
    utc_open_plus_hour = datetime(2026, 12, 1, 15, 30, tzinfo=UTC)  # 10:30 New York
    advice = timer.advise(
        now=utc_open_plus_hour,
        bid=Decimal("100.00"),
        ask=Decimal("100.03"),
        plan_entry=Decimal(100),
    )
    assert advice.action is TimerAction.LIMIT
    saturday = datetime(2026, 12, 5, 11, tzinfo=NY)
    weekend = timer.advise(
        now=saturday, bid=Decimal("100.00"), ask=Decimal("100.03"), plan_entry=Decimal(100)
    )
    assert weekend.action is TimerAction.WAIT
