"""The working agents: backtest, research, strategist, risk and operator.

All of them are deterministic code, not language models. Thresholds are module constants so
they are documented in one place:

- ``SHARPE_MARGIN``: a challenger must beat the champion's walk-forward Sharpe by at least
  this much before the strategist proposes a switch (filters noise-level differences).
- ``DRAWDOWN_TOLERANCE``: the challenger's out-of-sample (walk-forward) max drawdown may be
  at most this many points deeper than the champion's.
- ``MAX_DRAWDOWN_Q95``: the risk agent vetoes when the lab's Monte Carlo 95th-percentile max
  drawdown (``drawdown_risk["q0.95"]``) exceeds this limit.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from quant_os_core.advanced.discovery import DiscoveryConfig, DiscoveryReport, discover_alphas
from quant_os_core.agentos.core import AgentSpec, EventLog, Permission, require
from quant_os_core.agentos.executor import LiveUnavailable, SettingsProvider, executor_for
from quant_os_core.lab import STRATEGIES, LabParams, Scenario, run_lab, synthetic_strategies
from quant_os_core.settings import get_settings

SHARPE_MARGIN = 0.10
DRAWDOWN_TOLERANCE = 0.10
MAX_DRAWDOWN_Q95 = 0.25
RESEARCH_PERIODS = 504  # two years per synthetic asset keeps discovery well under a second
RESEARCH_ASSETS = 3  # seeds stacked into the panel: 3 x 4 strategies = 12 assets
SIM_EPOCH = datetime(2026, 1, 1, tzinfo=UTC)  # the paper executor's simulated clock origin

MARKET_WORDS: dict[str, str] = {
    "trending": "a trending market",
    "choppy": "a choppy market",
    "crash": "a market with a crash",
}

LabRunner = Callable[[LabParams], dict[str, Any]]
Discoverer = Callable[[Mapping[str, np.ndarray], np.ndarray, DiscoveryConfig], DiscoveryReport]


def _discover(
    features: Mapping[str, np.ndarray], close: np.ndarray, config: DiscoveryConfig
) -> DiscoveryReport:
    return discover_alphas(features, close, config)


def _market(scenario: str) -> str:
    return MARKET_WORDS[scenario]


def _run_for(lab: Mapping[str, Any], allocator: str) -> dict[str, Any] | None:
    runs: Sequence[dict[str, Any]] = lab["runs"]
    return next((r for r in runs if r["allocator"] == allocator), None)


BACKTEST_SPEC = AgentSpec(
    "backtest",
    "Backtest agent",
    "research",
    "backtester",
    Permission.READ,
    "research_lead",
    "Walks five capital allocators forward on a synthetic market and ranks them.",
)
RESEARCH_SPEC = AgentSpec(
    "research",
    "Research agent",
    "research",
    "researcher",
    Permission.READ,
    "research_lead",
    "Tests simple alpha signals with a multiple-testing correction and a one-shot holdout.",
)
STRATEGIST_SPEC = AgentSpec(
    "strategist",
    "Strategist agent",
    "research",
    "strategist",
    Permission.PROPOSE,
    "research_lead",
    "Compares the champion allocator with the challengers and proposes a switch.",
)
RISK_SPEC = AgentSpec(
    "risk",
    "Risk agent",
    "trading",
    "risk officer",
    Permission.PROPOSE,
    "trading_lead",
    "Approves or vetoes a proposed switch using the Monte Carlo drawdown band.",
)
OPERATOR_SPEC = AgentSpec(
    "operator",
    "Operator agent",
    "trading",
    "operator",
    Permission.OPERATE,
    "trading_lead",
    "Ticks the paper executor with the champion's weights; refuses live trading.",
)


class BacktestAgent:
    spec = BACKTEST_SPEC

    def __init__(self, runner: LabRunner = run_lab, cost_bps: float = 10.0) -> None:
        self._runner = runner
        self._cost_bps = cost_bps

    def run(self, scenario: Scenario, seed: int, log: EventLog) -> dict[str, Any]:
        log.emit(
            self.spec,
            "task",
            f"Backtest five allocators on {_market(scenario)}",
            {"scenario": scenario, "seed": seed, "cost_bps": self._cost_bps},
        )
        lab = self._runner(LabParams(scenario, self._cost_bps, 21, seed))
        top = lab["runs"][0]
        log.emit(
            self.spec,
            "result",
            f"{top['allocator']} ranked first with Sharpe {top['sharpe']:.2f}",
            {
                "ranking": [
                    {
                        "allocator": r["allocator"],
                        "sharpe": r["sharpe"],
                        "max_drawdown": r["max_drawdown"],
                    }
                    for r in lab["runs"]
                ],
                "drawdown_risk": lab["drawdown_risk"],
            },
        )
        return lab


def research_panel(
    scenario: Scenario, seed: int, periods: int = RESEARCH_PERIODS, assets: int = RESEARCH_ASSETS
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """A small synthetic panel (prices and three classic features) for alpha discovery."""
    returns = np.hstack(
        [synthetic_strategies(scenario, (seed + k) % 2**31, periods) for k in range(assets)]
    )
    close = np.cumprod(1.0 + returns, axis=0)

    def lagged(values: np.ndarray, n: int) -> np.ndarray:
        out = np.full_like(values, np.nan)
        out[n:] = values[:-n]
        return out

    vol = np.full_like(returns, np.nan)
    for i in range(19, returns.shape[0]):
        vol[i] = returns[i - 19 : i + 1].std(axis=0)
    features = {
        "momentum_20": close / lagged(close, 20) - 1.0,
        "reversal_5": -(close / lagged(close, 5) - 1.0),
        "volatility_20": vol,
    }
    return features, close


class ResearchAgent:
    spec = RESEARCH_SPEC

    def __init__(self, discover: Discoverer = _discover) -> None:
        self._discover = discover

    def run(self, scenario: Scenario, seed: int, log: EventLog) -> dict[str, Any]:
        features, close = research_panel(scenario, seed)
        log.emit(
            self.spec,
            "task",
            f"Test {len(features)} alpha signals on {_market(scenario)}",
            {"signals": sorted(features), "assets": int(close.shape[1])},
        )
        report = self._discover(features, close, DiscoveryConfig(symbolic=False, seed=seed))
        survivors = [c.name for c in report.survivors]
        tested = len(report.candidates)
        if survivors:
            summary = f"{len(survivors)} of {tested} signals survived: {', '.join(survivors)}"
        else:
            summary = f"No signal survived out of {tested} tested"
        result = {
            "tested": tested,
            "survivors": survivors,
            "critical_t": round(float(report.critical_t), 3),
            "reasons": {c.name: c.reason for c in report.candidates},
        }
        log.emit(self.spec, "result", summary, result)
        return result


@dataclass(frozen=True, slots=True)
class Proposal:
    champion: str
    challenger: str
    champion_sharpe: float
    challenger_sharpe: float
    champion_drawdown: float
    challenger_drawdown: float

    @property
    def sharpe_gain(self) -> float:
        return round(self.challenger_sharpe - self.champion_sharpe, 4)

    @property
    def drawdown_change(self) -> float:
        """Extra drawdown depth of the challenger (positive means deeper)."""
        return round(abs(self.challenger_drawdown) - abs(self.champion_drawdown), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "champion": self.champion,
            "challenger": self.challenger,
            "champion_sharpe": self.champion_sharpe,
            "challenger_sharpe": self.challenger_sharpe,
            "champion_drawdown": self.champion_drawdown,
            "challenger_drawdown": self.challenger_drawdown,
            "sharpe_gain": self.sharpe_gain,
            "drawdown_change": self.drawdown_change,
        }


class StrategistAgent:
    spec = STRATEGIST_SPEC

    def __init__(
        self, sharpe_margin: float = SHARPE_MARGIN, drawdown_tolerance: float = DRAWDOWN_TOLERANCE
    ) -> None:
        self.sharpe_margin = sharpe_margin
        self.drawdown_tolerance = drawdown_tolerance

    def decide(self, champion: str, lab: Mapping[str, Any], log: EventLog) -> Proposal | None:
        rule = {"sharpe_margin": self.sharpe_margin, "drawdown_tolerance": self.drawdown_tolerance}
        challengers = [r for r in lab["runs"] if r["allocator"] != champion]
        current = _run_for(lab, champion)
        if current is None:
            log.emit(
                self.spec,
                "result",
                f"{champion} was not in the backtest, so it stays",
                {"champion": champion, **rule},
            )
            return None
        best = max(challengers, key=lambda r: r["sharpe"])
        proposal = Proposal(
            champion,
            best["allocator"],
            float(current["sharpe"]),
            float(best["sharpe"]),
            float(current["max_drawdown"]),
            float(best["max_drawdown"]),
        )
        detail = {**proposal.to_dict(), **rule}
        if proposal.sharpe_gain < self.sharpe_margin:
            log.emit(
                self.spec,
                "result",
                f"{champion} stays: no challenger beats it by {self.sharpe_margin:.2f} Sharpe",
                detail,
            )
            return None
        if proposal.drawdown_change > self.drawdown_tolerance:
            log.emit(
                self.spec,
                "result",
                f"{champion} stays: {best['allocator']} has a much deeper drawdown",
                detail,
            )
            return None
        log.emit(
            self.spec,
            "proposal",
            f"Propose switching from {champion} to {best['allocator']}",
            detail,
        )
        return proposal


class RiskAgent:
    spec = RISK_SPEC

    def __init__(self, max_drawdown_q95: float = MAX_DRAWDOWN_Q95) -> None:
        self.max_drawdown_q95 = max_drawdown_q95

    def review(self, proposal: Proposal, lab: Mapping[str, Any], log: EventLog) -> bool:
        q95 = float(lab["drawdown_risk"]["q0.95"])
        detail = {
            "challenger": proposal.challenger,
            "drawdown_q95": q95,
            "limit": self.max_drawdown_q95,
        }
        if q95 > self.max_drawdown_q95:
            log.emit(
                self.spec,
                "veto",
                f"Veto: 95% worst-case drawdown {q95:.0%} is above the {self.max_drawdown_q95:.0%}"
                " limit",
                detail,
            )
            return False
        log.emit(
            self.spec,
            "approve",
            f"Approve: 95% worst-case drawdown {q95:.0%} is within the "
            f"{self.max_drawdown_q95:.0%} limit",
            detail,
        )
        return True


class OperatorAgent:
    spec = OPERATOR_SPEC

    def __init__(self, settings_provider: SettingsProvider = get_settings) -> None:
        self._settings_provider = settings_provider

    def tick(
        self,
        mode: str,
        champion: str,
        lab: Mapping[str, Any],
        log: EventLog,
    ) -> dict[str, Any] | None:
        """Tick the executor for ``mode``. A live request becomes a ``refuse`` event."""
        require(self.spec, Permission.OPERATE)
        run = _run_for(lab, champion)
        weights = run["final_weights"] if run is not None else []
        target = dict(zip(STRATEGIES, weights, strict=False))
        try:
            executor = executor_for(
                mode, self._settings_provider, target=target, allocator=champion
            )
        except LiveUnavailable as exc:
            log.emit(self.spec, "refuse", f"Refused live trading. {exc.reason}", {"mode": mode})
            return None
        summary = executor.tick(SIM_EPOCH + timedelta(milliseconds=log.clock_ms))
        log.emit(
            self.spec,
            "tick",
            f"Paper portfolio rebalanced to {champion} weights; no orders sent",
            summary,
        )
        return summary
