"""Executors the operator agent may tick. Paper now, live-ready.

Owner decision 2026-12-02: paper now, live-ready. ``PaperExecutor`` records a simulated
rebalance and never calls a broker. ``executor_for("live")`` always raises ``LiveUnavailable``:
first because the two-key interlock (GUARDRAILS rule 17) must hold, and even then because no
live executor is built yet. A live executor is a drop-in later behind the same protocol.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any, Literal, Protocol

from quant_os_core.settings import get_settings

Mode = Literal["paper", "live"]
MODES: tuple[Mode, ...] = ("paper", "live")
LIVE_ACK = "I_UNDERSTAND_REAL_MONEY_RISK"  # same acknowledgement the Settings interlock checks
NO_LIVE_EXECUTOR = (
    "No live executor is built yet (owner decision 2026-12-02: paper now, live-ready)."
)
INTERLOCK_OFF = (
    "Live trading is off: the two-key interlock needs production mode, live trading enabled "
    "and the risk acknowledgement."
)


class LiveUnavailable(RuntimeError):
    """Live execution was asked for but cannot run. ``reason`` is shown to the user."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class LiveSettings(Protocol):
    """The settings fields the live interlock reads (``Settings`` satisfies this)."""

    @property
    def env(self) -> str: ...

    @property
    def live_trading_enabled(self) -> bool: ...

    @property
    def live_trading_ack(self) -> str: ...


SettingsProvider = Callable[[], LiveSettings]


class Executor(Protocol):
    @property
    def mode(self) -> str: ...

    def tick(self, now: datetime) -> dict[str, Any]: ...


class PaperExecutor:
    """Simulated rebalance to target weights. No broker, no orders, no network."""

    def __init__(self, target: Mapping[str, float] | None = None, allocator: str = "") -> None:
        self._target = {name: round(float(w), 4) for name, w in (target or {}).items()}
        self._allocator = allocator

    @property
    def mode(self) -> str:
        return "paper"

    def tick(self, now: datetime) -> dict[str, Any]:
        if now.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        return {
            "mode": "paper",
            "at": now.isoformat(),
            "allocator": self._allocator,
            "target_weights": dict(self._target),
            "gross_exposure": round(sum(abs(w) for w in self._target.values()), 4),
            "orders_sent": 0,
            "broker_calls": 0,
        }


def interlock_satisfied(settings: LiveSettings) -> bool:
    return (
        settings.live_trading_enabled
        and settings.env == "production"
        and settings.live_trading_ack == LIVE_ACK
    )


def executor_for(
    mode: str,
    settings_provider: SettingsProvider = get_settings,
    *,
    target: Mapping[str, float] | None = None,
    allocator: str = "",
) -> Executor:
    """Return the executor for ``mode``. ``live`` raises ``LiveUnavailable`` with a reason."""
    if mode == "paper":
        return PaperExecutor(target, allocator)
    if mode == "live":
        if not interlock_satisfied(settings_provider()):
            raise LiveUnavailable(INTERLOCK_OFF)
        raise LiveUnavailable(NO_LIVE_EXECUTOR)
    raise ValueError(f"mode must be one of {list(MODES)}")
