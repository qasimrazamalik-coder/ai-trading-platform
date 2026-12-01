"""Reporter: morning report and weekly scorecard (docs/AGENT_ORG.md 4.6).

Every number comes from code: the ledger and a :class:`DeskSnapshot` the paper loop fills.
The text has a fixed shape. A language model may be asked to rephrase it later, but it is
given only these numbers and must not add any. Reports go out through the existing alert
sinks (ntfy, webhook, email); Telegram is not used.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from quant_os_core.desk.ledger import HypothesisLedger, Status
from quant_os_core.ops.alerts import AlertSink

DISCLAIMER = "Research and paper trading only; not financial advice."


@dataclass(frozen=True, slots=True)
class DeskSnapshot:
    equity_change: Decimal  # fraction, e.g. Decimal("0.019") for +1.9%
    weeks: int
    kill_switch_hit: bool
    quarantined_sources: int = 0

    def __post_init__(self) -> None:
        if self.weeks < 0 or self.quarantined_sources < 0:
            raise ValueError("counts cannot be negative")


def _pct(value: Decimal) -> str:
    return f"{value * 100:+.1f}%"


def morning_report(ledger: HypothesisLedger, snapshot: DeskSnapshot, since: datetime) -> str:
    """One paragraph: equity, ideas that died or advanced since ``since``, kill switch."""
    if since.tzinfo is None:
        raise ValueError("since must be timezone-aware")
    moves = ledger.transitions(since)
    died = [t for t in moves if t.to_status is Status.DEAD]
    advanced = [t for t in moves if t.to_status in (Status.PAPER_CHALLENGER, Status.CHAMPION)]
    parts = [f"Paper equity {_pct(snapshot.equity_change)} over {snapshot.weeks} weeks."]
    if died:
        details = ", ".join(f"{t.hypothesis_id} {t.reason}" for t in died)
        parts.append(f"{len(died)} idea{'s' if len(died) != 1 else ''} died ({details}).")
    else:
        parts.append("No ideas died.")
    if advanced:
        ids = ", ".join(f"{t.hypothesis_id} to {t.to_status.value}" for t in advanced)
        parts.append(f"{len(advanced)} advanced ({ids}).")
    in_work = len(
        ledger.query([Status.RESEARCHING, Status.BUILDING, Status.VALIDATING, Status.REWRITING])
    )
    parts.append(f"{in_work} in work.")
    if snapshot.quarantined_sources:
        parts.append(f"{snapshot.quarantined_sources} sources quarantined.")
    parts.append("Kill switch HIT." if snapshot.kill_switch_hit else "Kill switch not hit.")
    parts.append(DISCLAIMER)
    return " ".join(parts)


@dataclass(frozen=True, slots=True)
class Scorecard:
    by_status: dict[str, int]
    death_reasons: dict[str, int]
    total_trials: int
    rewrites_used: int

    def text(self) -> str:
        statuses = ", ".join(f"{k} {v}" for k, v in sorted(self.by_status.items()))
        reasons = ", ".join(f"{k} {v}" for k, v in sorted(self.death_reasons.items())) or "none"
        return (
            f"Hypotheses: {statuses}. Death reasons: {reasons}. "
            f"Trials logged: {self.total_trials}. Rewrites used: {self.rewrites_used}. "
            f"{DISCLAIMER}"
        )


def weekly_scorecard(ledger: HypothesisLedger) -> Scorecard:
    hyps = ledger.query()
    statuses = Counter(h.status.value for h in hyps)
    reasons = Counter(
        (h.death_reason or "").split(":", 1)[0] for h in hyps if h.status is Status.DEAD
    )
    return Scorecard(
        by_status=dict(statuses),
        death_reasons=dict(reasons),
        total_trials=sum(h.trials for h in hyps),
        rewrites_used=sum(h.rewrites_used for h in hyps),
    )


def send_report(sink: AlertSink, title: str, text: str, *, alert: bool = False) -> None:
    sink.send("warning" if alert else "info", title, text)
