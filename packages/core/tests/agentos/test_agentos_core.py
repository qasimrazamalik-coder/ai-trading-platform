import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from quant_os_core.agentos.core import (
    EVENT_KINDS,
    KIND_COST_MS,
    KIND_PERMISSION,
    AgentSpec,
    Budget,
    EventLog,
    Permission,
    PermissionDenied,
    require,
)
from quant_os_core.agentos.executor import (
    INTERLOCK_OFF,
    LIVE_ACK,
    NO_LIVE_EXECUTOR,
    LiveUnavailable,
    PaperExecutor,
    executor_for,
    interlock_satisfied,
)
from quant_os_core.settings import Settings


def _spec(permission: Permission, agent_id: str = "a") -> AgentSpec:
    return AgentSpec(agent_id, "Agent", "team", "role", permission, None, "test agent")


def test_permission_ordering() -> None:
    assert Permission.OPERATE.allows(Permission.READ)
    assert Permission.PROPOSE.allows(Permission.PROPOSE)
    assert not Permission.READ.allows(Permission.PROPOSE)
    assert not Permission.PROPOSE.allows(Permission.OPERATE)
    assert [p.rank for p in Permission] == [0, 1, 2]


def test_require_refuses_above_permission() -> None:
    require(_spec(Permission.OPERATE), Permission.OPERATE)
    with pytest.raises(PermissionDenied, match="needs 'operate'"):
        require(_spec(Permission.PROPOSE), Permission.OPERATE)


def test_every_kind_has_a_permission_and_cost() -> None:
    assert set(KIND_PERMISSION) == set(EVENT_KINDS) == set(KIND_COST_MS)


@pytest.mark.parametrize("kind", ["proposal", "veto", "approve", "switch", "tick"])
def test_read_agent_cannot_emit_privileged_kinds(kind: str) -> None:
    log = EventLog()
    with pytest.raises(PermissionDenied):
        log.emit(_spec(Permission.READ), kind, "nope")  # type: ignore[arg-type]
    assert len(log) == 0


def test_propose_agent_cannot_switch_or_tick() -> None:
    log = EventLog()
    spec = _spec(Permission.PROPOSE)
    log.emit(spec, "proposal", "ok")
    for kind in ("switch", "tick"):
        with pytest.raises(PermissionDenied):
            log.emit(spec, kind, "nope")
    assert log.kinds() == ["proposal"]


def test_unknown_kind_rejected() -> None:
    with pytest.raises(ValueError, match="unknown event kind"):
        EventLog().emit(_spec(Permission.OPERATE), "launch", "x")  # type: ignore[arg-type]


def test_event_log_seq_and_clock() -> None:
    log = EventLog()
    spec = _spec(Permission.OPERATE)
    first = log.emit(spec, "task", "Start", {"n": 1})
    second = log.emit(spec, "result", "Done")
    third = log.emit(spec, "tick", "Tick")
    assert [e.seq for e in log.events] == [1, 2, 3]
    assert first.t_ms == 0
    assert second.t_ms == KIND_COST_MS["task"]
    assert third.t_ms == KIND_COST_MS["task"] + KIND_COST_MS["result"]
    assert log.clock_ms == third.t_ms + KIND_COST_MS["tick"]
    assert log.to_dict()[0] == {
        "seq": 1,
        "t_ms": 0,
        "agent": "a",
        "kind": "task",
        "summary": "Start",
        "detail": {"n": 1},
    }
    lines = log.to_jsonl().splitlines()
    assert len(lines) == 3 and json.loads(lines[2])["kind"] == "tick"


def test_event_detail_is_copied() -> None:
    detail = {"x": 1}
    event = EventLog().emit(_spec(Permission.READ), "task", "t", detail)
    detail["x"] = 2
    assert event.detail == {"x": 1}


def test_budget_caps() -> None:
    budget = Budget(max_cycles=1, max_backtests=2)
    assert budget.use_cycle() and not budget.use_cycle()
    assert budget.use_backtest() and budget.use_backtest() and not budget.use_backtest()
    assert budget.to_dict() == {
        "max_cycles": 1,
        "max_backtests": 2,
        "cycles_used": 1,
        "backtests_used": 2,
    }
    with pytest.raises(ValueError):
        Budget(max_cycles=-1)


def test_paper_executor_tick() -> None:
    executor = executor_for("paper", target={"Trend": 0.6, "Carry": 0.4}, allocator="Risk parity")
    assert executor.mode == "paper"
    out = executor.tick(datetime(2026, 1, 1, tzinfo=UTC))
    assert out["orders_sent"] == 0 and out["broker_calls"] == 0
    assert out["target_weights"] == {"Trend": 0.6, "Carry": 0.4}
    assert out["gross_exposure"] == 1.0 and out["allocator"] == "Risk parity"
    assert out["at"].startswith("2026-01-01T00:00:00")
    with pytest.raises(ValueError, match="timezone-aware"):
        PaperExecutor().tick(datetime(2026, 1, 1))


def test_live_refused_when_interlock_off() -> None:
    with pytest.raises(LiveUnavailable) as info:
        executor_for("live", Settings)
    assert info.value.reason == INTERLOCK_OFF


def test_live_refused_without_executor_even_with_interlock() -> None:
    fake = SimpleNamespace(env="production", live_trading_enabled=True, live_trading_ack=LIVE_ACK)
    assert interlock_satisfied(fake)
    with pytest.raises(LiveUnavailable) as info:
        executor_for("live", lambda: fake)
    assert info.value.reason == NO_LIVE_EXECUTOR
    assert "paper now, live-ready" in str(info.value)


def test_interlock_needs_every_key() -> None:
    base = {"env": "production", "live_trading_enabled": True, "live_trading_ack": LIVE_ACK}
    for key, bad in (
        ("env", "development"),
        ("live_trading_enabled", False),
        ("live_trading_ack", ""),
    ):
        assert not interlock_satisfied(SimpleNamespace(**{**base, key: bad}))


def test_unknown_mode_rejected() -> None:
    with pytest.raises(ValueError, match="mode must be one of"):
        executor_for("margin")
