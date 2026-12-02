"""Agent OS: deterministic agents under a chief orchestrator (paper now, live-ready).

See ``docs/superpowers/specs/2026-12-02-agent-os-design.md``. Agents read, propose or operate;
none sizes, approves or sends an order. Live mode is refused until the two-key interlock holds
and a live executor exists.
"""

from quant_os_core.agentos.agents import (
    DRAWDOWN_TOLERANCE,
    MAX_DRAWDOWN_Q95,
    SHARPE_MARGIN,
    BacktestAgent,
    OperatorAgent,
    Proposal,
    ResearchAgent,
    RiskAgent,
    StrategistAgent,
)
from quant_os_core.agentos.core import (
    EVENT_KINDS,
    AgentEvent,
    AgentSpec,
    Budget,
    EventLog,
    Permission,
    PermissionDenied,
)
from quant_os_core.agentos.executor import (
    Executor,
    LiveUnavailable,
    PaperExecutor,
    executor_for,
)
from quant_os_core.agentos.orchestrator import (
    ChiefOrchestrator,
    CycleReport,
    ResearchTeam,
    TradingTeam,
    contract,
    roster,
)

__all__ = [
    "DRAWDOWN_TOLERANCE",
    "EVENT_KINDS",
    "MAX_DRAWDOWN_Q95",
    "SHARPE_MARGIN",
    "AgentEvent",
    "AgentSpec",
    "BacktestAgent",
    "Budget",
    "ChiefOrchestrator",
    "CycleReport",
    "EventLog",
    "Executor",
    "LiveUnavailable",
    "OperatorAgent",
    "PaperExecutor",
    "Permission",
    "PermissionDenied",
    "Proposal",
    "ResearchAgent",
    "ResearchTeam",
    "RiskAgent",
    "StrategistAgent",
    "TradingTeam",
    "contract",
    "executor_for",
    "roster",
]
