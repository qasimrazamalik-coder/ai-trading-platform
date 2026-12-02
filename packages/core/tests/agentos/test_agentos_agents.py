from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from quant_os_core.advanced.discovery import DiscoveryConfig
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
    research_panel,
)
from quant_os_core.agentos.core import EventLog
from quant_os_core.agentos.executor import INTERLOCK_OFF, LIVE_ACK, NO_LIVE_EXECUTOR
from quant_os_core.lab import LabParams


def fake_lab(runs: list[tuple[str, float, float]], q95: float = 0.15) -> dict[str, Any]:
    """A lab result with (allocator, sharpe, max_drawdown) runs, best first."""
    return {
        "runs": [
            {
                "allocator": name,
                "sharpe": sharpe,
                "max_drawdown": dd,
                "final_weights": [0.4, 0.3, 0.2, 0.1],
                "equity": [1.0, 1.01, 1.02],
            }
            for name, sharpe, dd in runs
        ],
        "drawdown_risk": {"q0.95": q95},
    }


LAB = fake_lab([("Fractional Kelly", 1.0, -0.15), ("Risk parity", 0.2, -0.10)])


def test_thresholds_are_documented_values() -> None:
    assert (SHARPE_MARGIN, DRAWDOWN_TOLERANCE, MAX_DRAWDOWN_Q95) == (0.10, 0.10, 0.25)


def test_backtest_agent_uses_runner_and_reports() -> None:
    seen: list[LabParams] = []

    def runner(params: LabParams) -> dict[str, Any]:
        seen.append(params)
        return LAB

    log = EventLog()
    lab = BacktestAgent(runner).run("crash", 3, log)
    assert lab is LAB and seen == [LabParams("crash", 10.0, 21, 3)]
    assert log.kinds() == ["task", "result"]
    assert log.events[0].summary == "Backtest five allocators on a market with a crash"
    assert log.events[1].summary == "Fractional Kelly ranked first with Sharpe 1.00"
    assert log.events[1].detail["ranking"][1]["allocator"] == "Risk parity"


def test_research_panel_shape() -> None:
    features, close = research_panel("trending", 7, periods=120, assets=2)
    assert close.shape == (120, 8)
    assert set(features) == {"momentum_20", "reversal_5", "volatility_20"}
    assert all(f.shape == close.shape for f in features.values())


def test_research_agent_real_discovery_is_deterministic() -> None:
    first, second = EventLog(), EventLog()
    a = ResearchAgent().run("choppy", 7, first)
    b = ResearchAgent().run("choppy", 7, second)
    assert a == b and a["tested"] == 3
    assert first.to_dict() == second.to_dict()


def test_research_agent_reports_survivors() -> None:
    def discover(
        features: Mapping[str, np.ndarray], close: np.ndarray, config: DiscoveryConfig
    ) -> Any:
        assert config.symbolic is False
        cands = [
            SimpleNamespace(name="momentum_20", reason="holdout confirmed"),
            SimpleNamespace(name="reversal_5", reason="sign flipped"),
        ]
        return SimpleNamespace(candidates=cands, survivors=cands[:1], critical_t=2.24)

    log = EventLog()
    result = ResearchAgent(discover).run("trending", 7, log)
    assert result["survivors"] == ["momentum_20"]
    assert log.events[-1].summary == "1 of 2 signals survived: momentum_20"


def test_strategist_proposes_when_margin_and_drawdown_ok() -> None:
    log = EventLog()
    proposal = StrategistAgent().decide("Risk parity", LAB, log)
    assert proposal is not None and proposal.challenger == "Fractional Kelly"
    assert proposal.sharpe_gain == 0.8 and proposal.drawdown_change == 0.05
    assert log.kinds() == ["proposal"]
    assert log.events[0].summary == "Propose switching from Risk parity to Fractional Kelly"
    assert log.events[0].detail["sharpe_margin"] == SHARPE_MARGIN


def test_strategist_keeps_champion_when_gain_below_margin() -> None:
    lab = fake_lab([("Fractional Kelly", 0.59, -0.10), ("Risk parity", 0.5, -0.10)])
    log = EventLog()
    assert StrategistAgent().decide("Risk parity", lab, log) is None
    assert log.kinds() == ["result"]
    assert "no challenger beats it by 0.10 Sharpe" in log.events[0].summary


def test_strategist_keeps_champion_when_best_already() -> None:
    log = EventLog()
    assert StrategistAgent().decide("Fractional Kelly", LAB, log) is None
    assert log.events[0].summary.startswith("Fractional Kelly stays")


def test_strategist_keeps_champion_when_drawdown_much_deeper() -> None:
    lab = fake_lab([("Fractional Kelly", 1.5, -0.31), ("Risk parity", 0.2, -0.10)])
    log = EventLog()
    assert StrategistAgent().decide("Risk parity", lab, log) is None
    assert log.events[0].summary == "Risk parity stays: Fractional Kelly has a much deeper drawdown"


def test_strategist_unknown_champion_stays() -> None:
    log = EventLog()
    assert StrategistAgent().decide("Mystery", LAB, log) is None
    assert log.events[0].summary == "Mystery was not in the backtest, so it stays"


PROPOSAL = Proposal("Risk parity", "Fractional Kelly", 0.2, 1.0, -0.10, -0.15)


def test_risk_approves_within_limit() -> None:
    log = EventLog()
    assert RiskAgent().review(PROPOSAL, fake_lab([], q95=0.18), log)
    assert log.kinds() == ["approve"]
    assert log.events[0].summary == "Approve: 95% worst-case drawdown 18% is within the 25% limit"


def test_risk_vetoes_above_limit() -> None:
    log = EventLog()
    assert not RiskAgent().review(PROPOSAL, fake_lab([], q95=0.31), log)
    assert log.kinds() == ["veto"]
    assert log.events[0].summary == "Veto: 95% worst-case drawdown 31% is above the 25% limit"
    assert log.events[0].detail == {
        "challenger": "Fractional Kelly",
        "drawdown_q95": 0.31,
        "limit": 0.25,
    }


def test_operator_paper_tick() -> None:
    log = EventLog()
    out = OperatorAgent().tick("paper", "Risk parity", LAB, log)
    assert out is not None and out["orders_sent"] == 0
    assert out["target_weights"] == {
        "Trend": 0.4,
        "Mean reversion": 0.3,
        "Carry": 0.2,
        "Breakout": 0.1,
    }
    assert log.kinds() == ["tick"]
    assert (
        log.events[0].summary == "Paper portfolio rebalanced to Risk parity weights; no orders sent"
    )


def test_operator_unknown_champion_ticks_empty_target() -> None:
    out = OperatorAgent().tick("paper", "Mystery", LAB, EventLog())
    assert out is not None and out["target_weights"] == {}


def test_operator_refuses_live_interlock_off() -> None:
    off = SimpleNamespace(env="development", live_trading_enabled=False, live_trading_ack="")
    log = EventLog()
    assert OperatorAgent(lambda: off).tick("live", "Risk parity", LAB, log) is None
    assert log.kinds() == ["refuse"]
    assert log.events[0].summary == f"Refused live trading. {INTERLOCK_OFF}"


def test_operator_refuses_live_without_executor() -> None:
    on = SimpleNamespace(env="production", live_trading_enabled=True, live_trading_ack=LIVE_ACK)
    log = EventLog()
    assert OperatorAgent(lambda: on).tick("live", "Risk parity", LAB, log) is None
    assert log.kinds() == ["refuse"]
    assert NO_LIVE_EXECUTOR in log.events[0].summary


def test_operator_unknown_mode_raises() -> None:
    with pytest.raises(ValueError):
        OperatorAgent().tick("margin", "Risk parity", LAB, EventLog())
