"""Automated alpha discovery: formulaic features plus symbolic search, honestly validated.

Ideas from Microsoft Qlib (formulaic factors scored by IC) and RD-Agent (an automated
propose -> test -> keep loop); reimplemented without an LLM so it runs offline and in CI.

The loop, on panels shaped ``(T time, N assets)``:

1. Split time into train, validation and a sealed holdout (in that order, no shuffling).
   Labels start ``execution_lag`` bars after the signal (default 1: trade at the next bar),
   and each split ends ``horizon + execution_lag`` bars early so labels never cross splits.
2. Candidates: every supplied feature panel, plus formulas found by genetic symbolic
   regression on the train rows (target: cross-sectional rank of forward returns).
3. Keep a candidate only if its train and validation mean IC share a sign and its validation
   IC t-stat clears a Bonferroni bar for the number of candidates tried. IC t-stats use every
   ``horizon``-th row, so overlapping labels do not inflate them.
4. Drop near-duplicates (|correlation of cross-sectional ranks| above ``max_signal_corr``).
5. Open the holdout once for the survivors; it confirms only if its own IC t-stat clears
   ``holdout_z`` (one-sided).
6. Optionally register survivors in the research desk ledger as ``proposed`` hypotheses, where
   the breaker, critic and champion/challenger gate take over.

Nothing here sizes, approves or sends an order (AGENTS.md).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np

from quant_os_core.advanced.alpha import (
    ICMethod,
    ICSummary,
    cs_rank,
    forward_returns,
    ic_summary,
    information_coefficient,
)
from quant_os_core.advanced.symbolic import SymbolicRegressor, expression_fingerprint
from quant_os_core.desk.ledger import DuplicateHypothesis, Fingerprint, HypothesisLedger
from quant_os_core.quant._validation import FloatArray


@dataclass(frozen=True, slots=True)
class DiscoveryConfig:
    horizon: int = 5
    train_frac: float = 0.6
    val_frac: float = 0.2
    family_wise_alpha: float = 0.05
    max_signal_corr: float = 0.9
    ic_method: ICMethod = "spearman"
    symbolic: bool = True
    population_size: int = 300
    generations: int = 15
    max_depth: int = 4
    hall_of_fame: int = 10
    max_samples: int = 20_000
    seed: int = 0
    # Bars between the signal's close and the label's start: 1 = trade at the next bar,
    # 0 = trade at the very close the signal used (optimistic).
    execution_lag: int = 1
    # One-sided z the holdout IC t-stat must clear before an alpha counts as confirmed.
    holdout_z: float = 1.645
    min_ic_periods: int = 10

    def __post_init__(self) -> None:
        if self.horizon < 1:
            raise ValueError("horizon must be >= 1")
        if self.execution_lag < 0:
            raise ValueError("execution_lag must be >= 0")
        if self.holdout_z <= 0.0:
            raise ValueError("holdout_z must be positive")
        if self.min_ic_periods < 2:
            raise ValueError("min_ic_periods must be >= 2")
        if not (0.0 < self.train_frac < 1.0 and 0.0 < self.val_frac < 1.0):
            raise ValueError("train_frac and val_frac must be in (0, 1)")
        if self.train_frac + self.val_frac >= 1.0:
            raise ValueError("train_frac + val_frac must leave a holdout")
        if not 0.0 < self.family_wise_alpha < 1.0:
            raise ValueError("family_wise_alpha must be in (0, 1)")
        if not 0.0 < self.max_signal_corr <= 1.0:
            raise ValueError("max_signal_corr must be in (0, 1]")
        if self.max_samples < 100:
            raise ValueError("max_samples must be >= 100")


@dataclass(slots=True)
class Candidate:
    name: str
    formula: str
    kind: str
    train: ICSummary
    validation: ICSummary
    direction: int = 1
    holdout: ICSummary | None = None
    passed: bool = False
    reason: str = ""
    ledger_id: str | None = None
    holdout_confirmed: bool = False
    signal: FloatArray = field(default_factory=lambda: np.empty((0, 0)), repr=False)


@dataclass(frozen=True, slots=True)
class DiscoveryReport:
    candidates: tuple[Candidate, ...]
    critical_t: float
    n_trials: int
    split: tuple[int, int, int]

    @property
    def validated(self) -> list[Candidate]:
        """Passed validation and deduplication (holdout may still have failed)."""
        return [c for c in self.candidates if c.passed]

    @property
    def survivors(self) -> list[Candidate]:
        """Passed validation, deduplication and the one-shot holdout."""
        return [c for c in self.candidates if c.passed and c.holdout_confirmed]


def _validate_panels(features: Mapping[str, FloatArray], close: FloatArray) -> tuple[int, int]:
    if close.ndim != 2:
        raise ValueError("close must be a 2-D (T, N) panel")
    if not features:
        raise ValueError("features must not be empty")
    for name, panel in features.items():
        if panel.shape != close.shape:
            raise ValueError(f"feature {name!r} shape {panel.shape} != close {close.shape}")
    t, n = close.shape
    if n < 3:
        raise ValueError("need at least 3 assets for cross-sectional IC")
    return t, n


_EMPTY = ICSummary(
    mean_ic=float("nan"),
    ic_std=float("nan"),
    icir=float("nan"),
    t_stat=float("nan"),
    hit_rate=float("nan"),
    n=0,
)


def _summary(
    signal: FloatArray, fwd: FloatArray, rows: slice, method: ICMethod, step: int
) -> ICSummary:
    """IC summary on every ``step``-th row so overlapping labels do not inflate the t-stat."""
    try:
        ic = information_coefficient(signal[rows], fwd[rows], method=method)
        return ic_summary(ic[::step])
    except ValueError:  # fewer than two valid IC observations
        return _EMPTY


def _labels(close: FloatArray, horizon: int, lag: int) -> FloatArray:
    """Row t holds the return from close[t + lag] to close[t + lag + horizon]."""
    raw = forward_returns(close, horizon)
    if lag == 0:
        return raw
    out = np.full_like(raw, np.nan)
    out[:-lag] = raw[lag:]
    return out


def _symbolic_candidates(
    features: Mapping[str, FloatArray], fwd: FloatArray, train: slice, cfg: DiscoveryConfig
) -> list[tuple[str, str, FloatArray]]:
    names = list(features)
    cube = np.stack([features[k] for k in names], axis=-1)  # (T, N, F)
    target = cs_rank(fwd)
    t, n, f = cube.shape
    flat = cube.reshape(t * n, f)
    finite_x = np.isfinite(flat).all(axis=1)
    row_ids = np.repeat(np.arange(t), n)
    in_train = (row_ids >= (train.start or 0)) & (row_ids < (train.stop or t))
    fit_mask = finite_x & in_train & np.isfinite(target.reshape(-1))
    idx = np.flatnonzero(fit_mask)
    if idx.size < 100:
        return []
    rng = np.random.default_rng(cfg.seed)
    if idx.size > cfg.max_samples:
        idx = np.sort(rng.choice(idx, size=cfg.max_samples, replace=False))
    model = SymbolicRegressor(
        population_size=cfg.population_size,
        generations=cfg.generations,
        max_depth=cfg.max_depth,
        fitness="spearman",
        seed=cfg.seed,
        feature_names=names,
    )
    model.fit(flat[idx], target.reshape(-1)[idx])
    out: list[tuple[str, str, FloatArray]] = []
    for expr, _fitness in model.hall_of_fame(cfg.hall_of_fame):
        values = np.full(t * n, np.nan)
        values[finite_x] = expr.evaluate(flat[finite_x])
        out.append((f"sym_{expression_fingerprint(expr)}", str(expr), values.reshape(t, n)))
    return out


def _corr(a: FloatArray, b: FloatArray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return 0.0
    x, y = a[mask], b[mask]
    if np.std(x) == 0.0 or np.std(y) == 0.0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def discover_alphas(
    features: Mapping[str, FloatArray],
    close: FloatArray,
    config: DiscoveryConfig | None = None,
    *,
    ledger: HypothesisLedger | None = None,
    universe: str = "custom",
) -> DiscoveryReport:
    """Search, validate and (optionally) register alpha candidates. See the module docstring."""
    cfg = config or DiscoveryConfig()
    t, _ = _validate_panels(features, close)
    # Infinite values would make the IC code raise; treat them as missing.
    features = {
        name: np.where(np.isfinite(panel), panel, np.nan).astype(np.float64)
        for name, panel in features.items()
    }
    reach = cfg.horizon + cfg.execution_lag  # bars a label looks ahead
    n_train = int(t * cfg.train_frac)
    n_val = int(t * cfg.val_frac)
    if n_train < 2 * reach or n_val < 2 * reach or t - n_train - n_val < 2 * reach:
        raise ValueError("panel too short for the split and horizon")
    # Gaps of `reach` rows keep forward-return labels from leaking across splits.
    train = slice(0, n_train - reach)
    val = slice(n_train, n_train + n_val - reach)
    hold = slice(n_train + n_val, t)
    fwd = _labels(close, cfg.horizon, cfg.execution_lag)
    step = cfg.horizon  # non-overlapping label windows for the t-stats

    raw: list[tuple[str, str, str, FloatArray]] = [
        (name, name, "formulaic", panel) for name, panel in features.items()
    ]
    if cfg.symbolic:
        raw += [
            (name, formula, "symbolic", signal)
            for name, formula, signal in _symbolic_candidates(features, fwd, train, cfg)
        ]

    n_trials = len(raw)
    critical_t = NormalDist().inv_cdf(1.0 - cfg.family_wise_alpha / (2.0 * n_trials))
    candidates: list[Candidate] = []
    for name, formula, kind, signal in raw:
        tr = _summary(signal, fwd, train, cfg.ic_method, step)
        va = _summary(signal, fwd, val, cfg.ic_method, step)
        cand = Candidate(name, formula, kind, tr, va, signal=signal)
        finite = np.isfinite(tr.mean_ic) and np.isfinite(va.mean_ic) and np.isfinite(va.t_stat)
        if not finite or va.n < cfg.min_ic_periods:
            cand.reason = "not enough valid data"
        elif np.sign(tr.mean_ic) != np.sign(va.mean_ic) or tr.mean_ic == 0.0:
            cand.reason = "sign flipped between train and validation"
        elif abs(va.t_stat) < critical_t:
            cand.reason = f"validation |t| {abs(va.t_stat):.2f} < {critical_t:.2f}"
        else:
            cand.passed = True
            cand.direction = 1 if va.mean_ic > 0 else -1
        candidates.append(cand)

    # Deduplicate survivors, strongest validation t first. Compare cross-sectional ranks,
    # the same view the IC uses, so level drift and scale do not dominate.
    kept: list[Candidate] = []
    ranks: dict[str, FloatArray] = {}
    for cand in sorted(
        (c for c in candidates if c.passed), key=lambda c: -abs(c.validation.t_stat)
    ):
        ranks[cand.name] = cs_rank(cand.signal[val])
        twin = next(
            (k for k in kept if abs(_corr(ranks[cand.name], ranks[k.name])) > cfg.max_signal_corr),
            None,
        )
        if twin is not None:
            cand.passed = False
            cand.reason = f"duplicate of {twin.name}"
        else:
            kept.append(cand)

    # The holdout is opened once, for survivors only, and must be significant on its own.
    for cand in kept:
        hold_summary = _summary(cand.direction * cand.signal, fwd, hold, cfg.ic_method, step)
        cand.holdout = hold_summary
        cand.holdout_confirmed = bool(
            np.isfinite(hold_summary.t_stat) and hold_summary.t_stat >= cfg.holdout_z
        )
        cand.reason = "holdout confirmed" if cand.holdout_confirmed else "holdout failed"
        if ledger is not None and cand.holdout_confirmed:
            _register(ledger, cand, cfg, universe)

    return DiscoveryReport(
        tuple(candidates), critical_t, n_trials, (n_train, n_val, t - n_train - n_val)
    )


def _register(
    ledger: HypothesisLedger, cand: Candidate, cfg: DiscoveryConfig, universe: str
) -> None:
    sign = "" if cand.direction > 0 else "-"
    spec = (
        f"Alpha {cand.name}: signal = {sign}({cand.formula}); horizon {cfg.horizon} bars; "
        f"validation mean IC {cand.validation.mean_ic:.4f} (t {cand.validation.t_stat:.2f}); "
        f"holdout mean IC {cand.holdout.mean_ic if cand.holdout else float('nan'):.4f}."
    )
    fingerprint = Fingerprint(
        family="formulaic_alpha",
        features=(f"{sign}{cand.formula}",),
        horizon=f"{cfg.horizon}bar",
        universe=universe,
    )
    try:
        cand.ledger_id = ledger.propose(f"Discovered alpha {cand.name}", spec, fingerprint).id
    except DuplicateHypothesis as exc:
        cand.reason = f"holdout confirmed; ledger duplicate of {exc.duplicate_of}"
