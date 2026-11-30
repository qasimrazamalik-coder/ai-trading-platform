"""Orchestrator: scheduler, router and budgeter for the research desk (docs/AGENT_ORG.md 4.0).

Deterministic code. It reads the ledger, decides which hypothesis gets which task next, and
caps spending. It does not run models itself and has no broker access; trading ticks stay
with the existing paper loop and its supervisor.

* :class:`Schedule` maps a timezone-aware moment to the jobs due then (pre-market discovery
  and research, market-hours trading ticks, post-close build/validate and report, a weekly
  retrain).
* :func:`route` maps a hypothesis status to its next task.
* :class:`Orchestrator` admits proposed ideas while fewer than ``max_in_flight`` are in work,
  and plans tasks in ledger order, so replaying the same ledger state gives the same plan.
* :class:`Budgeter` caps model tokens and backtest minutes per UTC day.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from enum import StrEnum
from zoneinfo import ZoneInfo

from quant_os_core.desk.ledger import IN_FLIGHT, HypothesisLedger, Status


class Job(StrEnum):
    DISCOVERY = "discovery"
    RESEARCH_SHIFT = "research_shift"
    TRADING_TICK = "trading_tick"
    BUILD_VALIDATE = "build_validate"
    MEMORY_REPORT = "memory_report"
    WEEKLY_RETRAIN = "weekly_retrain"


class Task(StrEnum):
    RESEARCH = "research"
    BUILD = "build"
    VALIDATE = "validate"
    CRITIQUE = "critique"
    PAPER_REVIEW = "paper_review"


_ROUTES: dict[Status, Task] = {
    Status.RESEARCHING: Task.RESEARCH,
    Status.BUILDING: Task.BUILD,
    Status.VALIDATING: Task.VALIDATE,
    Status.REWRITING: Task.CRITIQUE,
    Status.PAPER_CHALLENGER: Task.PAPER_REVIEW,
}


def route(status: Status) -> Task | None:
    return _ROUTES.get(status)


@dataclass(frozen=True, slots=True)
class Schedule:
    tz: ZoneInfo = field(default_factory=lambda: ZoneInfo("America/New_York"))
    market_open: time = time(9, 30)
    market_close: time = time(16, 0)
    pre_market: timedelta = timedelta(minutes=90)
    post_close: timedelta = timedelta(hours=3)
    weekly_day: int = 6  # Sunday

    def jobs_at(self, now: datetime) -> list[Job]:
        if now.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        local = now.astimezone(self.tz)
        day = local.date()
        jobs: list[Job] = []
        if local.weekday() == self.weekly_day:
            jobs.append(Job.WEEKLY_RETRAIN)
        if local.weekday() >= 5:
            return jobs
        opens = datetime.combine(day, self.market_open, self.tz)
        closes = datetime.combine(day, self.market_close, self.tz)
        if opens - self.pre_market <= local < opens:
            jobs += [Job.DISCOVERY, Job.RESEARCH_SHIFT]
        elif opens <= local < closes:
            jobs.append(Job.TRADING_TICK)
        elif closes <= local < closes + self.post_close:
            jobs += [Job.BUILD_VALIDATE, Job.MEMORY_REPORT]
        return jobs


class BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Budget:
    llm_tokens_per_day: int = 200_000
    backtest_minutes_per_day: int = 120
    max_in_flight: int = 5

    def __post_init__(self) -> None:
        if min(self.llm_tokens_per_day, self.backtest_minutes_per_day, self.max_in_flight) < 0:
            raise ValueError("budgets cannot be negative")


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Budgeter:
    KINDS = ("llm_tokens", "backtest_minutes")

    def __init__(self, budget: Budget, clock: Callable[[], datetime] = _utc_now) -> None:
        self._budget = budget
        self._clock = clock
        self._day: date | None = None
        self._spent: dict[str, int] = {}

    def _limit(self, kind: str) -> int:
        if kind == "llm_tokens":
            return self._budget.llm_tokens_per_day
        if kind == "backtest_minutes":
            return self._budget.backtest_minutes_per_day
        raise ValueError(f"unknown budget kind {kind!r}")

    def _roll(self) -> None:
        today = self._clock().astimezone(UTC).date()
        if today != self._day:
            self._day = today
            self._spent = dict.fromkeys(self.KINDS, 0)

    def remaining(self, kind: str) -> int:
        self._roll()
        return self._limit(kind) - self._spent[kind]

    def spend(self, kind: str, amount: int) -> int:
        """Reserve ``amount``; raises :class:`BudgetExceeded` (nothing is spent) when over."""
        if amount < 0:
            raise ValueError("amount cannot be negative")
        left = self.remaining(kind)
        if amount > left:
            raise BudgetExceeded(f"{kind}: need {amount}, {left} left today")
        self._spent[kind] += amount
        return left - amount


@dataclass(frozen=True, slots=True)
class Assignment:
    hypothesis_id: str
    task: Task


class Orchestrator:
    def __init__(self, ledger: HypothesisLedger, budget: Budget | None = None) -> None:
        self._ledger = ledger
        self.budget = budget or Budget()

    def in_flight(self) -> int:
        return len(self._ledger.query(IN_FLIGHT))

    def admit(self) -> list[str]:
        """Move proposed ideas into research while there is room. Returns admitted ids."""
        room = self.budget.max_in_flight - self.in_flight()
        admitted: list[str] = []
        for hyp in self._ledger.query([Status.PROPOSED]):
            if room <= 0:
                break
            self._ledger.transition(hyp.id, Status.RESEARCHING, "admitted by orchestrator")
            admitted.append(hyp.id)
            room -= 1
        return admitted

    def plan(self) -> list[Assignment]:
        """Pure: the next task for every routable hypothesis, in ledger order."""
        out: list[Assignment] = []
        for hyp in self._ledger.query():
            task = route(hyp.status)
            if task is not None:
                out.append(Assignment(hyp.id, task))
        return out
