import importlib.util
import itertools
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from quant_os_core.agentos import (
    EVENT_KINDS,
    BacktestAgent,
    Budget,
    ChiefOrchestrator,
    OperatorAgent,
    PermissionDenied,
    ResearchAgent,
    ResearchTeam,
    RiskAgent,
    TradingTeam,
    contract,
    roster,
)
from quant_os_core.agentos.agents import RESEARCH_SPEC, STRATEGIST_SPEC, Proposal
from quant_os_core.agentos.executor import LIVE_ACK, NO_LIVE_EXECUTOR
from quant_os_core.agentos.orchestrator import RESEARCH_LEAD_SPEC
from quant_os_core.lab import LabParams

ROOT = Path(__file__).resolve().parents[4]
ROSTER_KEYS = {"id", "name", "team", "role", "permission", "parent", "description"}
CYCLE_KEYS = {
    "cycle",
    "scenario",
    "mode",
    "champion_before",
    "champion_after",
    "decision",
    "equity",
    "events",
}
EVENT_KEYS = {"seq", "t_ms", "agent", "kind", "summary", "detail"}


def _load_export() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "export_agents", ROOT / "scripts" / "export_agents.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def exported() -> dict[str, Any]:
    data: dict[str, Any] = _load_export().build()
    return data


def _lab(q95: float, kelly_sharpe: float = 1.0) -> dict[str, Any]:
    def run(name: str, sharpe: float, dd: float) -> dict[str, Any]:
        return {
            "allocator": name,
            "sharpe": sharpe,
            "max_drawdown": dd,
            "final_weights": [0.25, 0.25, 0.25, 0.25],
            "equity": [1.0, 1.1],
        }

    return {
        "runs": [run("Fractional Kelly", kelly_sharpe, -0.15), run("Risk parity", 0.2, -0.10)],
        "drawdown_risk": {"q0.95": q95},
    }


def _stub_chief(q95: float, budget: Budget | None = None, **kw: Any) -> ChiefOrchestrator:
    def no_discovery(features: Any, close: Any, config: Any) -> Any:
        return SimpleNamespace(candidates=[], survivors=[], critical_t=2.0)

    def runner(params: LabParams) -> dict[str, Any]:
        return _lab(q95)

    team = ResearchTeam(BacktestAgent(runner), ResearchAgent(no_discovery))
    return ChiefOrchestrator(budget=budget, research_team=team, **kw)


def test_roster_contract() -> None:
    agents = roster()
    assert [a["id"] for a in agents] == [
        "chief",
        "research_lead",
        "trading_lead",
        "backtest",
        "research",
        "strategist",
        "risk",
        "operator",
    ]
    assert all(set(a) == ROSTER_KEYS for a in agents)
    by_id = {a["id"]: a for a in agents}
    assert by_id["chief"]["parent"] is None and by_id["chief"]["permission"] == "operate"
    assert by_id["backtest"]["parent"] == "research_lead"
    assert by_id["operator"]["parent"] == "trading_lead"
    assert {a["permission"] for a in agents} == {"read", "propose", "operate"}


def test_exported_contract_shape(exported: dict[str, Any]) -> None:
    assert set(exported) == {"roster", "cycles"}
    cycles = exported["cycles"]
    assert [c["scenario"] for c in cycles] == ["trending", "choppy", "crash", "trending"]
    assert [c["mode"] for c in cycles] == ["paper", "paper", "paper", "live"]
    ids = {a["id"] for a in exported["roster"]}
    for number, cycle in enumerate(cycles, start=1):
        assert set(cycle) == CYCLE_KEYS and cycle["cycle"] == number
        assert cycle["decision"] in {"switched", "kept", "vetoed", "skipped"}
        assert cycle["equity"] and all(isinstance(v, float) for v in cycle["equity"])
        seqs = [e["seq"] for e in cycle["events"]]
        times = [e["t_ms"] for e in cycle["events"]]
        assert seqs == list(range(1, len(seqs) + 1))
        assert times[0] == 0 and times == sorted(times) and len(set(times)) == len(times)
        for event in cycle["events"]:
            assert set(event) == EVENT_KEYS
            assert event["kind"] in EVENT_KINDS and event["agent"] in ids
            assert event["summary"][0].isupper() and len(event["summary"]) < 140
    # The champion carries across cycles.
    for prev, nxt in itertools.pairwise(cycles):
        assert nxt["champion_before"] == prev["champion_after"]
    assert cycles[0]["champion_before"] == "Risk parity"
    assert cycles[0]["decision"] == "switched"
    assert [e["kind"] for e in cycles[0]["events"]].count("switch") == 1
    live_kinds = [e["kind"] for e in cycles[-1]["events"]]
    assert "refuse" in live_kinds and "tick" not in live_kinds
    assert all("tick" in [e["kind"] for e in c["events"]] for c in cycles[:3])
    json.dumps(exported)  # JSON-serialisable


def test_cycles_are_deterministic(exported: dict[str, Any]) -> None:
    assert _load_export().build() == exported


def test_export_script_writes_valid_json(tmp_path: Path, exported: dict[str, Any]) -> None:
    module = _load_export()
    out = tmp_path / "agents.json"
    assert module.main(["export_agents.py", str(out)]) == 0
    assert json.loads(out.read_text("utf-8")) == exported
    assert module.main(["export_agents.py"]) == 2


def test_veto_keeps_champion() -> None:
    chief = _stub_chief(q95=0.40)
    report = chief.run_cycle("crash", 1)
    kinds = report.log.kinds()
    assert report.decision == "vetoed" and "veto" in kinds and "switch" not in kinds
    assert report.champion_before == report.champion_after == "Risk parity"
    assert chief.champion == "Risk parity" and report.equity == [1.0, 1.1]
    assert kinds[-1] == "tick"


def test_approve_switches_champion() -> None:
    chief = _stub_chief(q95=0.10)
    report = chief.run_cycle("trending", 1)
    kinds = report.log.kinds()
    assert report.decision == "switched" and kinds.index("approve") < kinds.index("switch")
    assert chief.champion == report.champion_after == "Fractional Kelly"
    again = chief.run_cycle("trending", 1)
    assert again.decision == "kept" and again.champion_before == "Fractional Kelly"


def test_run_cycles_seed_step_and_last_report() -> None:
    seeds: list[int] = []

    def runner(params: LabParams) -> dict[str, Any]:
        seeds.append(params.seed)
        return _lab(0.1)

    def no_discovery(features: Any, close: Any, config: Any) -> Any:
        return SimpleNamespace(candidates=[], survivors=[], critical_t=2.0)

    team = ResearchTeam(BacktestAgent(runner), ResearchAgent(no_discovery))
    chief = ChiefOrchestrator(research_team=team)
    reports = chief.run_cycles(["trending", "trending"], 2**31 - 1, seed_step=1)
    assert seeds == [2**31 - 1, 0]
    assert chief.last_report is reports[-1] and [r.cycle for r in reports] == [1, 2]


def test_cycle_budget_event() -> None:
    chief = _stub_chief(q95=0.1, budget=Budget(max_cycles=1, max_backtests=5))
    chief.run_cycle("trending", 1)
    skipped = chief.run_cycle("trending", 1)
    assert skipped.decision == "skipped" and skipped.log.kinds() == ["budget"]
    assert skipped.log.events[0].agent == "chief" and skipped.equity == []
    assert skipped.cycle == 2


def test_backtest_budget_event() -> None:
    chief = _stub_chief(q95=0.1, budget=Budget(max_cycles=3, max_backtests=1))
    chief.run_cycle("trending", 1)
    report = chief.run_cycle("trending", 1)
    assert report.decision == "skipped"
    assert report.log.kinds() == ["task", "task", "budget"]
    assert report.log.events[-1].agent == "research_lead"
    assert report.log.events[-1].detail["backtests_used"] == 1


def test_live_refusals_through_the_chief() -> None:
    off = SimpleNamespace(env="development", live_trading_enabled=False, live_trading_ack="")
    on = SimpleNamespace(env="production", live_trading_enabled=True, live_trading_ack=LIVE_ACK)
    refused = _stub_chief(q95=0.1, settings_provider=lambda: off).run_cycle("trending", 1, "live")
    assert refused.log.kinds()[-1] == "refuse" and "interlock" in refused.log.events[-1].summary
    trading = TradingTeam(operator=OperatorAgent(lambda: on))
    no_exec = _stub_chief(q95=0.1, trading_team=trading).run_cycle("trending", 1, "live")
    assert no_exec.log.events[-1].kind == "refuse"
    assert NO_LIVE_EXECUTOR in no_exec.log.events[-1].summary
    assert no_exec.mode == "live"


def test_unknown_champion_has_no_equity() -> None:
    chief = _stub_chief(q95=0.1, champion="Mystery")
    report = chief.run_cycle("choppy", 1)
    assert report.decision == "kept" and report.equity == []


def test_orchestrator_refuses_agents_above_permission() -> None:
    chief = ChiefOrchestrator()
    proposal = Proposal("Risk parity", "Fractional Kelly", 0.2, 1.0, -0.1, -0.15)
    for spec in (RESEARCH_SPEC, STRATEGIST_SPEC, RESEARCH_LEAD_SPEC):
        with pytest.raises(PermissionDenied):
            chief.apply_switch(spec, proposal, approved=True)
    assert chief.champion == "Risk parity"
    with pytest.raises(PermissionDenied):
        chief.authorize(RiskAgent.spec, chief.spec.permission)
    assert chief.apply_switch(chief.spec, proposal, approved=False) is False
    assert chief.apply_switch(chief.spec, proposal, approved=True) is True
    assert chief.champion == "Fractional Kelly"


@pytest.mark.parametrize(
    ("scenario", "seed", "mode"),
    [
        ("moon", 1, "paper"),
        ("trending", -1, "paper"),
        ("trending", 2**31, "paper"),
        ("trending", 1, "margin"),
    ],
)
def test_run_cycle_validates_inputs(scenario: str, seed: int, mode: str) -> None:
    with pytest.raises(ValueError):
        ChiefOrchestrator().run_cycle(scenario, seed, mode)


def test_contract_helper_and_jsonl() -> None:
    report = _stub_chief(q95=0.1).run_cycle("trending", 1)
    data = contract([report])
    assert data["cycles"][0]["events"] == report.log.to_dict()
    lines = report.log.to_jsonl().splitlines()
    assert [json.loads(line)["seq"] for line in lines] == list(range(1, len(lines) + 1))
