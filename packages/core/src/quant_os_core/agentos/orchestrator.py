"""Chief orchestrator with a research team and a trading team.

One cycle: the research team backtests the allocators, tests alpha signals and lets the
strategist propose a switch; the trading team's risk agent approves or vetoes it; only an
approved switch is applied (by the chief, the only ``operate`` agent above the teams); then
the operator ticks the paper executor with the champion's weights. Live mode becomes a
``refuse`` event (no live executor yet; owner decision 2026-12-02: paper now, live-ready).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from quant_os_core.agentos.agents import (
    BACKTEST_SPEC,
    OPERATOR_SPEC,
    RESEARCH_SPEC,
    RISK_SPEC,
    STRATEGIST_SPEC,
    BacktestAgent,
    OperatorAgent,
    Proposal,
    ResearchAgent,
    RiskAgent,
    StrategistAgent,
    _market,
)
from quant_os_core.agentos.core import (
    AgentSpec,
    Budget,
    EventLog,
    Permission,
    require,
)
from quant_os_core.agentos.executor import MODES, SettingsProvider
from quant_os_core.lab import SCENARIOS, Scenario
from quant_os_core.settings import get_settings

Decision = Literal["switched", "kept", "vetoed", "skipped"]
DEFAULT_CHAMPION = "Risk parity"

CHIEF_SPEC = AgentSpec(
    "chief",
    "Chief orchestrator",
    "command",
    "orchestrator",
    Permission.OPERATE,
    None,
    "Runs each cycle, keeps the budget and applies a switch only after risk approval.",
)
RESEARCH_LEAD_SPEC = AgentSpec(
    "research_lead",
    "Research lead",
    "research",
    "team orchestrator",
    Permission.PROPOSE,
    "chief",
    "Runs the backtest, research and strategist agents and passes on any proposal.",
)
TRADING_LEAD_SPEC = AgentSpec(
    "trading_lead",
    "Trading lead",
    "trading",
    "team orchestrator",
    Permission.OPERATE,
    "chief",
    "Sends proposals to the risk agent and has the operator tick the paper executor.",
)
ROSTER: tuple[AgentSpec, ...] = (
    CHIEF_SPEC,
    RESEARCH_LEAD_SPEC,
    TRADING_LEAD_SPEC,
    BACKTEST_SPEC,
    RESEARCH_SPEC,
    STRATEGIST_SPEC,
    RISK_SPEC,
    OPERATOR_SPEC,
)


def roster() -> list[dict[str, Any]]:
    """Every agent in the chain of command, chief first (the data contract's ``roster``)."""
    return [spec.to_dict() for spec in ROSTER]


@dataclass(slots=True)
class CycleReport:
    cycle: int
    scenario: str
    mode: str
    champion_before: str
    champion_after: str
    decision: Decision
    equity: list[float]
    log: EventLog = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle": self.cycle,
            "scenario": self.scenario,
            "mode": self.mode,
            "champion_before": self.champion_before,
            "champion_after": self.champion_after,
            "decision": self.decision,
            "equity": list(self.equity),
            "events": self.log.to_dict(),
        }


def contract(reports: Sequence[CycleReport]) -> dict[str, Any]:
    """The full data contract: roster plus the given cycles."""
    return {"roster": roster(), "cycles": [r.to_dict() for r in reports]}


@dataclass(slots=True)
class ResearchOutcome:
    lab: dict[str, Any] | None
    research: dict[str, Any] | None
    proposal: Proposal | None


class ResearchTeam:
    spec = RESEARCH_LEAD_SPEC

    def __init__(
        self,
        backtest: BacktestAgent | None = None,
        research: ResearchAgent | None = None,
        strategist: StrategistAgent | None = None,
    ) -> None:
        self.backtest = backtest or BacktestAgent()
        self.research = research or ResearchAgent()
        self.strategist = strategist or StrategistAgent()

    def run(
        self, scenario: Scenario, seed: int, champion: str, log: EventLog, budget: Budget
    ) -> ResearchOutcome:
        log.emit(
            self.spec,
            "task",
            f"Research team: test allocators and signals on {_market(scenario)}",
            {"scenario": scenario, "seed": seed},
        )
        if not budget.use_backtest():
            log.emit(
                self.spec,
                "budget",
                "Backtest budget used up; research skipped this cycle",
                budget.to_dict(),
            )
            return ResearchOutcome(None, None, None)
        lab = self.backtest.run(scenario, seed, log)
        research = self.research.run(scenario, seed, log)
        proposal = self.strategist.decide(champion, lab, log)
        return ResearchOutcome(lab, research, proposal)


class TradingTeam:
    spec = TRADING_LEAD_SPEC

    def __init__(self, risk: RiskAgent | None = None, operator: OperatorAgent | None = None):
        self.risk = risk or RiskAgent()
        self.operator = operator or OperatorAgent()

    def review(self, proposal: Proposal, lab: dict[str, Any], log: EventLog) -> bool:
        log.emit(
            self.spec,
            "task",
            f"Trading team: check the risk of switching to {proposal.challenger}",
            {"challenger": proposal.challenger},
        )
        return self.risk.review(proposal, lab, log)

    def operate(
        self, mode: str, champion: str, lab: dict[str, Any], log: EventLog
    ) -> dict[str, Any] | None:
        log.emit(
            self.spec,
            "task",
            f"Trading team: run the {mode} loop with {champion}",
            {"mode": mode, "champion": champion},
        )
        return self.operator.tick(mode, champion, lab, log)


class ChiefOrchestrator:
    spec = CHIEF_SPEC

    def __init__(
        self,
        champion: str = DEFAULT_CHAMPION,
        budget: Budget | None = None,
        settings_provider: SettingsProvider = get_settings,
        research_team: ResearchTeam | None = None,
        trading_team: TradingTeam | None = None,
    ) -> None:
        self.champion = champion
        self.budget = budget or Budget()
        self.research_team = research_team or ResearchTeam()
        self.trading_team = trading_team or TradingTeam(operator=OperatorAgent(settings_provider))
        self.cycles_run = 0
        self.last_report: CycleReport | None = None

    def authorize(self, spec: AgentSpec, needed: Permission) -> None:
        """Refuse any agent acting above its permission (raises ``PermissionDenied``)."""
        require(spec, needed)

    def apply_switch(self, spec: AgentSpec, proposal: Proposal, approved: bool) -> bool:
        """Apply an approved switch. Only an ``operate`` agent may call this."""
        self.authorize(spec, Permission.OPERATE)
        if not approved:
            return False
        self.champion = proposal.challenger
        return True

    def run_cycle(self, scenario: str, seed: int, mode: str = "paper") -> CycleReport:
        if scenario not in SCENARIOS:
            raise ValueError(f"scenario must be one of {list(SCENARIOS)}")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {list(MODES)}")
        if not 0 <= seed < 2**31:
            raise ValueError("seed must be a non-negative 31-bit integer")
        scen: Scenario = scenario  # type: ignore[assignment]
        log = EventLog()
        before = self.champion
        number = self.cycles_run + 1
        if not self.budget.use_cycle():
            log.emit(
                self.spec,
                "budget",
                "Cycle budget used up; no more cycles this run",
                self.budget.to_dict(),
            )
            return self._finish(number, scen, mode, before, "skipped", [], log)
        self.cycles_run = number
        log.emit(
            self.spec,
            "task",
            f"Cycle {number}: research then trading on {_market(scen)} ({mode} mode)",
            {"cycle": number, "scenario": scen, "seed": seed, "mode": mode, "champion": before},
        )
        outcome = self.research_team.run(scen, seed, before, log, self.budget)
        if outcome.lab is None:
            return self._finish(number, scen, mode, before, "skipped", [], log)
        lab = outcome.lab
        decision: Decision = "kept"
        if outcome.proposal is not None:
            approved = self.trading_team.review(outcome.proposal, lab, log)
            if self.apply_switch(self.spec, outcome.proposal, approved):
                decision = "switched"
                log.emit(
                    self.spec,
                    "switch",
                    f"Champion switched from {before} to {self.champion}",
                    outcome.proposal.to_dict(),
                )
            else:
                decision = "vetoed"
        self.trading_team.operate(mode, self.champion, lab, log)
        run = next((r for r in lab["runs"] if r["allocator"] == self.champion), None)
        equity = list(run["equity"]) if run is not None else []
        return self._finish(number, scen, mode, before, decision, equity, log)

    def run_cycles(
        self, scenarios: Sequence[str], seed: int, mode: str = "paper", seed_step: int = 0
    ) -> list[CycleReport]:
        """Run one cycle per scenario, keeping the champion; cycle k uses seed + k*seed_step."""
        return [
            self.run_cycle(scenario, (seed + k * seed_step) % 2**31, mode)
            for k, scenario in enumerate(scenarios)
        ]

    def _finish(
        self,
        number: int,
        scenario: str,
        mode: str,
        before: str,
        decision: Decision,
        equity: list[float],
        log: EventLog,
    ) -> CycleReport:
        report = CycleReport(number, scenario, mode, before, self.champion, decision, equity, log)
        self.last_report = report
        return report
