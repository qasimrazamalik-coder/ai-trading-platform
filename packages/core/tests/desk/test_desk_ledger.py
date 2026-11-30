from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from quant_os_core.desk.ledger import (
    MAX_REWRITES,
    DeathReason,
    DuplicateHypothesis,
    Fingerprint,
    HoldoutAlreadyOpened,
    HypothesisLedger,
    InvalidTransition,
    RewriteBudgetSpent,
    Status,
    cosine,
    hashed_embedding,
)


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 1, 12, tzinfo=UTC)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


def fp(family: str = "drift", *features: str) -> Fingerprint:
    return Fingerprint(family, features or ("overnight_return",), "1d", "us_halal")


def test_ids_are_sequential_and_status_starts_proposed() -> None:
    ledger = HypothesisLedger(clock=Clock())
    a = ledger.propose("RSI reversion", "rsi 2 below 10 buy", fp("pullback"))
    b = ledger.propose("Gap fade", "fade opening gaps", fp("gap"))
    assert (a.id, b.id) == ("H-001", "H-002")
    assert a.status is Status.PROPOSED


def test_fingerprint_ignores_feature_order_and_case() -> None:
    assert fp("drift", "B", "a").key() == fp("drift", "a", "b").key()


def test_same_fingerprint_is_rejected_even_with_override() -> None:
    ledger = HypothesisLedger(clock=Clock())
    ledger.propose("one", "text one", fp())
    with pytest.raises(DuplicateHypothesis) as err:
        ledger.propose("renamed", "other words", fp(), override_reason="owner wants it")
    assert err.value.duplicate_of == "H-001"


def test_renamed_copy_of_dead_idea_is_rejected() -> None:
    ledger = HypothesisLedger(clock=Clock())
    text = "buy when rsi 2 closes below 10 and price above 200 day average sell at 5 day high"
    h = ledger.propose("RSI(2) reversion", text, fp("pullback"))
    ledger.mark_dead(h.id, DeathReason.OVERFIT)
    with pytest.raises(DuplicateHypothesis) as err:
        ledger.propose("Short-term oversold bounce", text + " please", fp("pullback", "x"))
    assert err.value.duplicate_of == h.id
    # The owner may override a near-duplicate with a written reason.
    again = ledger.propose(
        "bounce v2", text + " please", fp("pullback", "x"), override_reason="new data"
    )
    assert "owner override" in ledger.transitions()[-1].reason
    assert again.id == "H-002"


def test_unrelated_idea_is_admitted_after_a_death() -> None:
    ledger = HypothesisLedger(clock=Clock())
    h = ledger.propose("a", "rsi oversold bounce on large caps", fp("pullback"))
    ledger.mark_dead(h.id, DeathReason.COSTS_BEAT_EDGE)
    ledger.propose("b", "overnight drift with a volatility filter on etfs", fp("drift"))


def test_transitions_are_enforced() -> None:
    ledger = HypothesisLedger(clock=Clock())
    h = ledger.propose("a", "text", fp())
    with pytest.raises(InvalidTransition):
        ledger.transition(h.id, Status.CHAMPION, "skip")
    with pytest.raises(InvalidTransition):
        ledger.transition(h.id, Status.DEAD, "needs mark_dead")
    ledger.transition(h.id, Status.RESEARCHING, "go")
    dead = ledger.mark_dead(h.id, DeathReason.SKEPTIC_VETO, "costs eat 60%")
    assert dead.death_reason == "skeptic_veto: costs eat 60%"
    with pytest.raises(InvalidTransition):
        ledger.mark_dead(h.id, DeathReason.OWNER)


def test_trials_rewrites_and_holdout() -> None:
    ledger = HypothesisLedger(clock=Clock())
    h = ledger.propose("a", "text", fp())
    assert ledger.record_trial(h.id, "is", 0.5) == 1
    assert ledger.record_trial(h.id, "2x", -0.1) == 2
    assert ledger.trial_sharpes(h.id) == [0.5, -0.1]
    for n in range(1, MAX_REWRITES + 1):
        assert ledger.use_rewrite(h.id) == n
    with pytest.raises(RewriteBudgetSpent):
        ledger.use_rewrite(h.id)
    ledger.open_holdout(h.id)
    with pytest.raises(HoldoutAlreadyOpened):
        ledger.open_holdout(h.id)
    with pytest.raises(KeyError):
        ledger.open_holdout("H-999")


def test_ledger_survives_restart(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "ledger.db"
    ledger = HypothesisLedger(path, clock=Clock())
    h = ledger.propose("a", "some idea text", fp())
    ledger.open_holdout(h.id)
    ledger.close()
    reopened = HypothesisLedger(path, clock=Clock())
    again = reopened.get(h.id)
    assert again.holdout_opened and again.title == "a"
    with pytest.raises(DuplicateHypothesis):
        reopened.propose("b", "x", fp())
    reopened.close()


def test_naive_clock_is_refused() -> None:
    ledger = HypothesisLedger(clock=lambda: datetime(2026, 1, 1))
    with pytest.raises(ValueError, match="timezone-aware"):
        ledger.propose("a", "b", fp())


def test_embedding_similarity() -> None:
    a = hashed_embedding("buy breakout above 55 day high")
    assert cosine(a, a) == pytest.approx(1.0)
    assert cosine(a, hashed_embedding("sell covered calls on bonds")) < 0.5


def test_fingerprint_strips_whitespace() -> None:
    a = Fingerprint("drift", ("x",), "1d", "SPY ")
    b = Fingerprint(" Drift", ("x",), "1D", "spy")
    assert a.key() == b.key()
    with pytest.raises(ValueError):
        Fingerprint("  ", ("x",), "1d", "spy")
