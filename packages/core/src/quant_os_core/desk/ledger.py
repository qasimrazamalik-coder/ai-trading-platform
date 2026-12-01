"""Hypothesis ledger: the research desk's memory (docs/AGENT_ORG.md section 5).

Every trading idea gets one row, from proposal to death or promotion. Before a new idea is
admitted, the ledger rejects it when its fingerprint matches an existing idea, or when its
spec text is too similar to an idea that already died. The desk therefore never spends
compute on the same bad idea twice.

The ledger also owns the two counters that keep research honest:

* ``trials`` - every backtest variant of a hypothesis, fed to the deflated Sharpe ratio;
* ``rewrites_used`` - the critic's budget (at most ``MAX_REWRITES``);

and the sealed holdout flag: the holdout of a hypothesis can be opened once, by code.

Only the Saver writes here. Language models never get a handle on this object.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from itertools import pairwise
from pathlib import Path

MAX_REWRITES = 3
DEFAULT_SIMILARITY = 0.92
EMBED_DIM = 256

Embedder = Callable[[str], Sequence[float]]
Clock = Callable[[], datetime]


class Status(StrEnum):
    PROPOSED = "proposed"
    RESEARCHING = "researching"
    BUILDING = "building"
    VALIDATING = "validating"
    REWRITING = "rewriting"
    PAPER_CHALLENGER = "paper_challenger"
    CHAMPION = "champion"
    DEAD = "dead"
    RETIRED = "retired"


class DeathReason(StrEnum):
    COSTS_BEAT_EDGE = "costs_beat_edge"
    OVERFIT = "overfit"
    FAILS_WORST_REGIME = "fails_worst_regime"
    DUPLICATE = "duplicate"
    SHARIAH_BLOCKED = "shariah_blocked"
    SKEPTIC_VETO = "skeptic_veto"
    REWRITE_BUDGET = "rewrite_budget_spent"
    SPEC_INVALID = "spec_invalid"
    QA_FAILED = "qa_failed"
    OWNER = "owner"


IN_FLIGHT = frozenset({Status.RESEARCHING, Status.BUILDING, Status.VALIDATING, Status.REWRITING})
TERMINAL = frozenset({Status.DEAD, Status.RETIRED})

_ALLOWED: dict[Status, frozenset[Status]] = {
    Status.PROPOSED: frozenset({Status.RESEARCHING, Status.DEAD}),
    Status.RESEARCHING: frozenset({Status.BUILDING, Status.DEAD}),
    Status.BUILDING: frozenset({Status.VALIDATING, Status.DEAD}),
    Status.VALIDATING: frozenset({Status.REWRITING, Status.PAPER_CHALLENGER, Status.DEAD}),
    Status.REWRITING: frozenset({Status.VALIDATING, Status.DEAD}),
    Status.PAPER_CHALLENGER: frozenset({Status.CHAMPION, Status.RETIRED, Status.DEAD}),
    Status.CHAMPION: frozenset({Status.RETIRED}),
    Status.DEAD: frozenset(),
    Status.RETIRED: frozenset(),
}


class LedgerError(Exception):
    """Base error for ledger rule violations."""


class DuplicateHypothesis(LedgerError):
    def __init__(self, duplicate_of: str, why: str) -> None:
        super().__init__(f"duplicate of {duplicate_of}: {why}")
        self.duplicate_of = duplicate_of
        self.why = why


class InvalidTransition(LedgerError):
    pass


class RewriteBudgetSpent(LedgerError):
    pass


class HoldoutAlreadyOpened(LedgerError):
    pass


class PromotionRefused(LedgerError):
    pass


@dataclass(frozen=True, slots=True)
class Fingerprint:
    """What makes two ideas "the same idea", independent of the name someone gives it."""

    family: str
    features: tuple[str, ...]
    horizon: str
    universe: str

    def __post_init__(self) -> None:
        for name in ("family", "horizon", "universe"):
            object.__setattr__(self, name, getattr(self, name).strip().lower())
        if not self.family or not self.horizon or not self.universe:
            raise ValueError("fingerprint needs family, horizon and universe")
        object.__setattr__(
            self, "features", tuple(sorted({f.strip().lower() for f in self.features if f}))
        )

    def key(self) -> str:
        payload = json.dumps([self.family, list(self.features), self.horizon, self.universe])
        return hashlib.sha256(payload.encode()).hexdigest()

    def to_json(self) -> str:
        return json.dumps(
            {
                "family": self.family,
                "features": list(self.features),
                "horizon": self.horizon,
                "universe": self.universe,
            },
            sort_keys=True,
        )

    @classmethod
    def from_json(cls, text: str) -> Fingerprint:
        data = json.loads(text)
        return cls(data["family"], tuple(data["features"]), data["horizon"], data["universe"])


_TOKEN = re.compile(r"[a-z0-9]+")


def hashed_embedding(text: str, dim: int = EMBED_DIM) -> list[float]:
    """Offline bag-of-words embedding (word unigrams and bigrams hashed into ``dim`` buckets).

    Deterministic and dependency-free; good enough to catch a renamed copy of a dead idea.
    A real local embedding model can be injected instead.
    """
    tokens = _TOKEN.findall(text.lower())
    grams = tokens + [f"{a}_{b}" for a, b in pairwise(tokens)]
    vector = [0.0] * dim
    for gram in grams:
        digest = hashlib.blake2b(gram.encode(), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[bucket] += sign
    return vector


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("embeddings must have the same length")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass(frozen=True, slots=True)
class Hypothesis:
    id: str
    title: str
    spec_text: str
    fingerprint: Fingerprint
    status: Status
    trials: int
    rewrites_used: int
    holdout_opened: bool
    final_passed: bool
    death_reason: str | None
    evidence: tuple[str, ...]
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class Transition:
    hypothesis_id: str
    from_status: Status | None
    to_status: Status
    reason: str
    at: datetime


_SCHEMA = """
CREATE TABLE IF NOT EXISTS hypotheses (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    spec_text TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    fingerprint_key TEXT NOT NULL,
    embedding TEXT NOT NULL,
    status TEXT NOT NULL,
    trials INTEGER NOT NULL DEFAULT 0,
    rewrites_used INTEGER NOT NULL DEFAULT 0,
    holdout_opened INTEGER NOT NULL DEFAULT 0,
    final_passed INTEGER NOT NULL DEFAULT 0,
    death_reason TEXT,
    evidence TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS hyp_fp ON hypotheses(fingerprint_key);
CREATE TABLE IF NOT EXISTS hypothesis_trials (
    hypothesis_id TEXT NOT NULL,
    label TEXT NOT NULL,
    sharpe REAL NOT NULL,
    at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS hypothesis_transitions (
    hypothesis_id TEXT NOT NULL,
    from_status TEXT,
    to_status TEXT NOT NULL,
    reason TEXT NOT NULL,
    at TEXT NOT NULL
);
"""


def _utc_now() -> datetime:
    return datetime.now(UTC)


class HypothesisLedger:
    """SQLite-backed ledger. Pass ``":memory:"`` for tests."""

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        embedder: Embedder = hashed_embedding,
        similarity_threshold: float = DEFAULT_SIMILARITY,
        clock: Clock = _utc_now,
    ) -> None:
        if not 0.0 < similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in (0, 1]")
        self._db = sqlite3.connect(str(path))
        self._db.row_factory = sqlite3.Row
        self._db.executescript(_SCHEMA)
        self._embed = embedder
        self._threshold = similarity_threshold
        self._clock = clock

    def close(self) -> None:
        self._db.close()

    # -- time ------------------------------------------------------------------------------

    def _now(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None:
            raise ValueError("ledger clock must return timezone-aware datetimes")
        return now

    # -- admission -------------------------------------------------------------------------

    def find_duplicate(self, spec_text: str, fingerprint: Fingerprint) -> tuple[str, str] | None:
        """Return ``(id, why)`` of the idea this one repeats, or ``None``."""
        row = self._db.execute(
            "SELECT id FROM hypotheses WHERE fingerprint_key = ? ORDER BY seq LIMIT 1",
            (fingerprint.key(),),
        ).fetchone()
        if row is not None:
            return str(row["id"]), "same fingerprint"
        vector = list(self._embed(spec_text))
        for dead in self._db.execute(
            "SELECT id, embedding FROM hypotheses WHERE status = ? ORDER BY seq",
            (Status.DEAD.value,),
        ):
            score = cosine(vector, json.loads(dead["embedding"]))
            if score >= self._threshold:
                return str(dead["id"]), f"similar to a dead idea (cosine {score:.2f})"
        return None

    def propose(
        self,
        title: str,
        spec_text: str,
        fingerprint: Fingerprint,
        *,
        override_reason: str | None = None,
    ) -> Hypothesis:
        """Admit a new hypothesis or raise :class:`DuplicateHypothesis`.

        ``override_reason`` is the owner's written reason to retest a near-duplicate of a dead
        idea. It cannot override an exact fingerprint match.
        """
        if not title.strip() or not spec_text.strip():
            raise ValueError("title and spec_text are required")
        duplicate = self.find_duplicate(spec_text, fingerprint)
        if duplicate is not None:
            dup_id, why = duplicate
            exact = why == "same fingerprint"
            if exact or not (override_reason and override_reason.strip()):
                raise DuplicateHypothesis(dup_id, why)
        now = self._now().isoformat()
        with self._db:
            cur = self._db.execute(
                "INSERT INTO hypotheses (id, title, spec_text, fingerprint, fingerprint_key, "
                "embedding, status, created_at, updated_at) VALUES ('', ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    title.strip(),
                    spec_text,
                    fingerprint.to_json(),
                    fingerprint.key(),
                    json.dumps(list(self._embed(spec_text))),
                    Status.PROPOSED.value,
                    now,
                    now,
                ),
            )
            hyp_id = f"H-{cur.lastrowid:03d}"
            self._db.execute("UPDATE hypotheses SET id = ? WHERE seq = ?", (hyp_id, cur.lastrowid))
            reason = "proposed"
            if duplicate is not None:
                reason = f"owner override of {duplicate[0]}: {override_reason}"
            self._log_transition(hyp_id, None, Status.PROPOSED, reason, now)
        return self.get(hyp_id)

    # -- reads -----------------------------------------------------------------------------

    def get(self, hyp_id: str) -> Hypothesis:
        row = self._db.execute("SELECT * FROM hypotheses WHERE id = ?", (hyp_id,)).fetchone()
        if row is None:
            raise KeyError(hyp_id)
        return self._row(row)

    def query(self, statuses: Iterable[Status] | None = None) -> list[Hypothesis]:
        rows = self._db.execute("SELECT * FROM hypotheses ORDER BY seq").fetchall()
        wanted = None if statuses is None else {s.value for s in statuses}
        return [self._row(r) for r in rows if wanted is None or r["status"] in wanted]

    def transitions(self, since: datetime | None = None) -> list[Transition]:
        rows = self._db.execute("SELECT * FROM hypothesis_transitions ORDER BY rowid").fetchall()
        out = [
            Transition(
                hypothesis_id=r["hypothesis_id"],
                from_status=Status(r["from_status"]) if r["from_status"] else None,
                to_status=Status(r["to_status"]),
                reason=r["reason"],
                at=datetime.fromisoformat(r["at"]),
            )
            for r in rows
        ]
        return out if since is None else [t for t in out if t.at >= since]

    def trial_sharpes(self, hyp_id: str) -> list[float]:
        return [
            float(r["sharpe"])
            for r in self._db.execute(
                "SELECT sharpe FROM hypothesis_trials WHERE hypothesis_id = ? ORDER BY rowid",
                (hyp_id,),
            )
        ]

    # -- writes ----------------------------------------------------------------------------

    def transition(self, hyp_id: str, to: Status, reason: str) -> Hypothesis:
        current = self.get(hyp_id)
        if to not in _ALLOWED[current.status]:
            raise InvalidTransition(f"{hyp_id}: {current.status} -> {to} is not allowed")
        if to is Status.DEAD:
            raise InvalidTransition("use mark_dead() so a death reason is recorded")
        if to is Status.REWRITING:
            raise InvalidTransition("use begin_rewrite() so the rewrite budget is spent")
        if to is Status.PAPER_CHALLENGER and not (current.holdout_opened and current.final_passed):
            raise PromotionRefused(
                f"{hyp_id}: promotion needs an opened holdout and a recorded final pass"
            )
        self._set_status(hyp_id, current.status, to, reason)
        return self.get(hyp_id)

    def mark_dead(self, hyp_id: str, reason: DeathReason, detail: str = "") -> Hypothesis:
        current = self.get(hyp_id)
        if Status.DEAD not in _ALLOWED[current.status]:
            raise InvalidTransition(f"{hyp_id}: {current.status} cannot die")
        text = reason.value if not detail else f"{reason.value}: {detail}"
        now = self._now().isoformat()
        with self._db:
            self._db.execute(
                "UPDATE hypotheses SET status = ?, death_reason = ?, updated_at = ? WHERE id = ?",
                (Status.DEAD.value, text, now, hyp_id),
            )
            self._log_transition(hyp_id, current.status, Status.DEAD, text, now)
        return self.get(hyp_id)

    def record_trial(self, hyp_id: str, label: str, sharpe: float) -> int:
        """Log one backtest variant; returns the new trial count."""
        if not math.isfinite(sharpe):
            raise ValueError("sharpe must be finite")
        self.get(hyp_id)
        now = self._now().isoformat()
        with self._db:
            self._db.execute(
                "INSERT INTO hypothesis_trials VALUES (?, ?, ?, ?)", (hyp_id, label, sharpe, now)
            )
            self._db.execute(
                "UPDATE hypotheses SET trials = trials + 1, updated_at = ? WHERE id = ?",
                (now, hyp_id),
            )
        return self.get(hyp_id).trials

    def use_rewrite(self, hyp_id: str) -> int:
        """Spend one critic rewrite atomically; raises :class:`RewriteBudgetSpent` when gone.

        Refused once the holdout is open: a rewrite after seeing the holdout would fit it.
        """
        with self._db:
            cur = self._db.execute(
                "UPDATE hypotheses SET rewrites_used = rewrites_used + 1, updated_at = ? "
                "WHERE id = ? AND rewrites_used < ? AND holdout_opened = 0",
                (self._now().isoformat(), hyp_id, MAX_REWRITES),
            )
        current = self.get(hyp_id)
        if cur.rowcount == 0:
            if current.holdout_opened:
                raise InvalidTransition(f"{hyp_id}: no rewrites after the holdout was opened")
            raise RewriteBudgetSpent(f"{hyp_id} used all {MAX_REWRITES} rewrites")
        return current.rewrites_used

    def begin_rewrite(self, hyp_id: str, reason: str) -> Hypothesis:
        """VALIDATING -> REWRITING, spending one rewrite in the same step."""
        current = self.get(hyp_id)
        if current.status is not Status.VALIDATING:
            raise InvalidTransition(f"{hyp_id}: rewrites start from validating")
        self.use_rewrite(hyp_id)
        self._set_status(hyp_id, Status.VALIDATING, Status.REWRITING, reason)
        return self.get(hyp_id)

    def record_final_pass(self, hyp_id: str) -> None:
        """Called by the breaker when the sealed-holdout final passed."""
        if not self.get(hyp_id).holdout_opened:
            raise PromotionRefused(f"{hyp_id}: final pass without an opened holdout")
        with self._db:
            self._db.execute(
                "UPDATE hypotheses SET final_passed = 1, updated_at = ? WHERE id = ?",
                (self._now().isoformat(), hyp_id),
            )

    def open_holdout(self, hyp_id: str) -> None:
        """Mark the sealed holdout as opened. A second call raises."""
        with self._db:
            cur = self._db.execute(
                "UPDATE hypotheses SET holdout_opened = 1, updated_at = ? "
                "WHERE id = ? AND holdout_opened = 0",
                (self._now().isoformat(), hyp_id),
            )
        if cur.rowcount == 0:
            self.get(hyp_id)
            raise HoldoutAlreadyOpened(f"{hyp_id}: the sealed holdout was already opened")

    def update_spec(self, hyp_id: str, spec_text: str) -> Hypothesis:
        """Store a rewritten spec (the fingerprint key stays the original's)."""
        if not spec_text.strip():
            raise ValueError("spec_text is required")
        self.get(hyp_id)
        with self._db:
            self._db.execute(
                "UPDATE hypotheses SET spec_text = ?, embedding = ?, updated_at = ? WHERE id = ?",
                (
                    spec_text,
                    json.dumps(list(self._embed(spec_text))),
                    self._now().isoformat(),
                    hyp_id,
                ),
            )
        return self.get(hyp_id)

    def add_evidence(self, hyp_id: str, link: str) -> Hypothesis:
        current = self.get(hyp_id)
        evidence = [*current.evidence, link]
        with self._db:
            self._db.execute(
                "UPDATE hypotheses SET evidence = ?, updated_at = ? WHERE id = ?",
                (json.dumps(evidence), self._now().isoformat(), hyp_id),
            )
        return self.get(hyp_id)

    # -- internals -------------------------------------------------------------------------

    def _set_status(self, hyp_id: str, old: Status, new: Status, reason: str) -> None:
        now = self._now().isoformat()
        with self._db:
            self._db.execute(
                "UPDATE hypotheses SET status = ?, updated_at = ? WHERE id = ?",
                (new.value, now, hyp_id),
            )
            self._log_transition(hyp_id, old, new, reason, now)

    def _log_transition(
        self, hyp_id: str, old: Status | None, new: Status, reason: str, at: str
    ) -> None:
        self._db.execute(
            "INSERT INTO hypothesis_transitions VALUES (?, ?, ?, ?, ?)",
            (hyp_id, old.value if old else None, new.value, reason, at),
        )

    @staticmethod
    def _row(row: sqlite3.Row) -> Hypothesis:
        return Hypothesis(
            id=row["id"],
            title=row["title"],
            spec_text=row["spec_text"],
            fingerprint=Fingerprint.from_json(row["fingerprint"]),
            status=Status(row["status"]),
            trials=int(row["trials"]),
            rewrites_used=int(row["rewrites_used"]),
            holdout_opened=bool(row["holdout_opened"]),
            final_passed=bool(row["final_passed"]),
            death_reason=row["death_reason"],
            evidence=tuple(json.loads(row["evidence"])),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )
