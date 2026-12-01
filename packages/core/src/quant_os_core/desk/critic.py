"""Critic: loss autopsy and budgeted, risk-narrowing rewrites (docs/AGENT_ORG.md 4.4).

Workflow after a failed breaker *screen* (never after the sealed holdout was opened):

1. :func:`cluster_losses` (code) groups the worst losing trades by cause;
2. a language model writes an autopsy and proposes a rewritten :class:`StrategySpec`;
3. :func:`validate_rewrite` (code) accepts the rewrite only if it *narrows* the strategy:
   it may add filters, tighten the stop, or lower confidence. It may not change the entry,
   universe or horizon, widen the stop, or touch reward-to-risk;
4. :meth:`Critic.apply` spends one rewrite from the ledger budget (``MAX_REWRITES``). When the
   budget is gone the hypothesis dies with ``rewrite_budget_spent``.

Tightening the stop keeps risk per trade fixed (the plan governor sizes from the risk budget),
so the position grows, but it stays under the 20% position cap and the 1% minimum stop
distance of ``PlanPolicy``; gap risk on a larger position is what the 2x-cost and stress
screens are for.

A rewrite toward the losers is curve fitting. The narrowing rule plus the trial count in the
deflated Sharpe keep that in check.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

from quant_os_core.desk.ledger import (
    MAX_REWRITES,
    DeathReason,
    Hypothesis,
    HypothesisLedger,
    RewriteBudgetSpent,
    Status,
)
from quant_os_core.desk.spec import StrategySpec


@dataclass(frozen=True, slots=True)
class ClosedTrade:
    symbol: str
    pnl: Decimal
    cause: str  # exit tag from the exit manager, e.g. "gap_down_through_stop", "time_exit"


@dataclass(frozen=True, slots=True)
class LossCluster:
    cause: str
    count: int
    total_loss: Decimal
    share_of_worst: float


def cluster_losses(trades: Sequence[ClosedTrade], worst_n: int = 12) -> list[LossCluster]:
    """Group the ``worst_n`` losing trades by cause, biggest total loss first."""
    if worst_n <= 0:
        raise ValueError("worst_n must be positive")
    losers = sorted((t for t in trades if t.pnl < 0), key=lambda t: t.pnl)[:worst_n]
    if not losers:
        return []
    groups: dict[str, list[ClosedTrade]] = defaultdict(list)
    for trade in losers:
        groups[trade.cause].append(trade)
    clusters = [
        LossCluster(
            cause=cause,
            count=len(items),
            total_loss=sum((t.pnl for t in items), Decimal(0)),
            share_of_worst=len(items) / len(losers),
        )
        for cause, items in groups.items()
    ]
    return sorted(clusters, key=lambda c: (c.total_loss, c.cause))


def validate_rewrite(old: StrategySpec, new: StrategySpec) -> list[str]:
    """Return why ``new`` is not an allowed rewrite of ``old`` (empty list means allowed)."""
    problems: list[str] = []
    if new.entry != old.entry:
        problems.append("entry rule changed (a new entry is a new hypothesis)")
    if new.universe != old.universe:
        problems.append("universe changed")
    if new.horizon != old.horizon:
        problems.append("horizon changed")
    if new.atr_window != old.atr_window:
        problems.append("atr_window changed")
    if new.reward_to_risk != old.reward_to_risk:
        problems.append("reward_to_risk changed")
    if new.stop_atr > old.stop_atr:
        problems.append("stop widened")
    if new.confidence > old.confidence:
        problems.append("confidence raised")
    missing = [f for f in old.filters if f not in new.filters]
    if missing:
        problems.append(f"removed {len(missing)} filter(s)")
    if new == old.model_copy(update={"name": new.name}):
        problems.append("no change")
    return problems


class RewriteRejected(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class RewriteOutcome:
    hypothesis: Hypothesis
    accepted: bool
    problems: tuple[str, ...]


class Critic:
    def __init__(self, ledger: HypothesisLedger) -> None:
        self._ledger = ledger

    def apply(
        self, hyp_id: str, old: StrategySpec, new: StrategySpec, autopsy: str
    ) -> RewriteOutcome:
        """Accept a rewrite (status -> rewriting -> validating) or reject it.

        A rejected rewrite still spends budget: the model had its turn. When the budget is
        spent the hypothesis is marked dead.
        """
        current = self._ledger.get(hyp_id)
        if current.status is not Status.VALIDATING:
            raise RewriteRejected(f"{hyp_id} is {current.status}, rewrites need 'validating'")
        if current.holdout_opened:
            raise RewriteRejected(f"{hyp_id}: no rewrites after the sealed holdout was opened")
        problems = validate_rewrite(old, new)
        try:
            if problems:
                self._ledger.use_rewrite(hyp_id)
            else:
                self._ledger.begin_rewrite(hyp_id, autopsy[:300] or "critic rewrite")
        except RewriteBudgetSpent:
            dead = self._ledger.mark_dead(hyp_id, DeathReason.REWRITE_BUDGET)
            return RewriteOutcome(dead, False, ("rewrite budget spent",))
        if problems:
            self._ledger.add_evidence(hyp_id, "critic rejected: " + "; ".join(problems))
            return RewriteOutcome(self._ledger.get(hyp_id), False, tuple(problems))
        self._ledger.update_spec(hyp_id, new.canonical_text())
        updated = self._ledger.transition(hyp_id, Status.VALIDATING, "rewrite ready")
        return RewriteOutcome(updated, True, ())

    def give_up_if_spent(self, hyp_id: str) -> Hypothesis:
        """Kill the hypothesis when it failed screening with no budget left."""
        current = self._ledger.get(hyp_id)
        if current.rewrites_used >= MAX_REWRITES and current.status is Status.VALIDATING:
            return self._ledger.mark_dead(hyp_id, DeathReason.REWRITE_BUDGET)
        return current
