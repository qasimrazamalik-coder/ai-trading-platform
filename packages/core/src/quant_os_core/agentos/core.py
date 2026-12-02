"""Agent OS building blocks: permissions, agent specs, the audited event log and the budget.

Every agent declares one permission. The event log refuses an event whose kind needs more
than the agent holds, so no agent can act above its permission (GUARDRAILS rules 14 and 16:
agents read, propose or operate; none sizes, approves or sends an order).

Time is simulated: ``t_ms`` counts milliseconds since the cycle started on a deterministic
clock that advances by a fixed cost per event kind, so the same seed gives the same log.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

EventKind = Literal[
    "task", "result", "proposal", "veto", "approve", "switch", "tick", "refuse", "budget"
]
EVENT_KINDS: tuple[EventKind, ...] = (
    "task",
    "result",
    "proposal",
    "veto",
    "approve",
    "switch",
    "tick",
    "refuse",
    "budget",
)


class Permission(StrEnum):
    """What an agent may do. Each level includes the ones below it."""

    READ = "read"  # run research and report results
    PROPOSE = "propose"  # write proposals, approve or veto them
    OPERATE = "operate"  # apply an approved switch, tick the (paper) executor

    @property
    def rank(self) -> int:
        return _RANK[self]

    def allows(self, needed: Permission) -> bool:
        return self.rank >= needed.rank


_RANK = {Permission.READ: 0, Permission.PROPOSE: 1, Permission.OPERATE: 2}

# The permission each event kind needs. Reporting (task, result, refuse, budget) is open to all.
KIND_PERMISSION: dict[EventKind, Permission] = {
    "task": Permission.READ,
    "result": Permission.READ,
    "refuse": Permission.READ,
    "budget": Permission.READ,
    "proposal": Permission.PROPOSE,
    "veto": Permission.PROPOSE,
    "approve": Permission.PROPOSE,
    "switch": Permission.OPERATE,
    "tick": Permission.OPERATE,
}

# Simulated cost of each event kind in milliseconds (drives the deterministic ``t_ms`` clock).
KIND_COST_MS: dict[EventKind, int] = {
    "task": 120,
    "result": 480,
    "proposal": 260,
    "veto": 200,
    "approve": 200,
    "switch": 160,
    "tick": 320,
    "refuse": 140,
    "budget": 80,
}


class PermissionDenied(PermissionError):
    """An agent tried to do something above its declared permission."""


@dataclass(frozen=True, slots=True)
class AgentSpec:
    id: str
    name: str
    team: str
    role: str
    permission: Permission
    parent: str | None
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "team": self.team,
            "role": self.role,
            "permission": self.permission.value,
            "parent": self.parent,
            "description": self.description,
        }


def require(spec: AgentSpec, needed: Permission) -> None:
    """Raise ``PermissionDenied`` unless ``spec`` holds at least ``needed``."""
    if not spec.permission.allows(needed):
        raise PermissionDenied(
            f"agent {spec.id!r} has permission {spec.permission.value!r}; "
            f"this action needs {needed.value!r}"
        )


@dataclass(frozen=True, slots=True)
class AgentEvent:
    seq: int
    t_ms: int
    agent: str
    kind: EventKind
    summary: str
    detail: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "t_ms": self.t_ms,
            "agent": self.agent,
            "kind": self.kind,
            "summary": self.summary,
            "detail": self.detail,
        }


class EventLog:
    """Append-only audit log of one cycle. ``seq`` starts at 1; ``t_ms`` never decreases."""

    def __init__(self) -> None:
        self._events: list[AgentEvent] = []
        self._clock_ms = 0

    def emit(
        self,
        spec: AgentSpec,
        kind: EventKind,
        summary: str,
        detail: dict[str, Any] | None = None,
    ) -> AgentEvent:
        if kind not in KIND_PERMISSION:
            raise ValueError(f"unknown event kind {kind!r}")
        require(spec, KIND_PERMISSION[kind])
        event = AgentEvent(
            seq=len(self._events) + 1,
            t_ms=self._clock_ms,
            agent=spec.id,
            kind=kind,
            summary=summary,
            detail=dict(detail or {}),
        )
        self._events.append(event)
        self._clock_ms += KIND_COST_MS[kind]
        return event

    @property
    def events(self) -> tuple[AgentEvent, ...]:
        return tuple(self._events)

    @property
    def clock_ms(self) -> int:
        return self._clock_ms

    def __len__(self) -> int:
        return len(self._events)

    def kinds(self) -> list[str]:
        return [e.kind for e in self._events]

    def to_dict(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self._events]

    def to_jsonl(self) -> str:
        return "".join(json.dumps(e.to_dict(), sort_keys=True) + "\n" for e in self._events)


@dataclass(slots=True)
class Budget:
    """Caps the work one run may do. ``use_*`` returns False once a cap is reached."""

    max_cycles: int = 3
    max_backtests: int = 3
    cycles_used: int = field(default=0, init=False)
    backtests_used: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.max_cycles < 0 or self.max_backtests < 0:
            raise ValueError("budget caps must be non-negative")

    def use_cycle(self) -> bool:
        if self.cycles_used >= self.max_cycles:
            return False
        self.cycles_used += 1
        return True

    def use_backtest(self) -> bool:
        if self.backtests_used >= self.max_backtests:
            return False
        self.backtests_used += 1
        return True

    def to_dict(self) -> dict[str, int]:
        return {
            "max_cycles": self.max_cycles,
            "max_backtests": self.max_backtests,
            "cycles_used": self.cycles_used,
            "backtests_used": self.backtests_used,
        }
