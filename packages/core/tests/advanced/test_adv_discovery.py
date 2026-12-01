from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np
import pytest

from quant_os_core.advanced.discovery import DiscoveryConfig, discover_alphas
from quant_os_core.desk.ledger import HypothesisLedger
from quant_os_core.quant._validation import FloatArray

FAST: dict[str, Any] = {
    "population_size": 60,
    "generations": 3,
    "hall_of_fame": 3,
    "max_samples": 500,
}


def _panel(seed: int = 0, t: int = 400, n: int = 20) -> tuple[dict[str, FloatArray], FloatArray]:
    """A feature that predicts next-bar returns, a noise feature and a near-copy."""
    rng = np.random.default_rng(seed)
    good = rng.standard_normal((t, n))
    ret = np.zeros((t, n))
    # good[t] predicts the return from close[t+1] to close[t+2]: tradable at the next bar.
    ret[2:] = 0.01 * good[:-2] + 0.01 * rng.standard_normal((t - 2, n))
    close = 100.0 * np.cumprod(1.0 + ret, axis=0)
    features = {
        "good": good,
        "noise": rng.standard_normal((t, n)),
        "good_copy": 2.0 * good + 1e-3 * rng.standard_normal((t, n)),
    }
    return features, close


def _ledger() -> HypothesisLedger:
    return HypothesisLedger(":memory:", clock=lambda: datetime(2026, 12, 1, tzinfo=UTC))


def test_planted_alpha_survives_noise_fails_and_copy_is_deduplicated() -> None:
    features, close = _panel()
    report = discover_alphas(features, close, DiscoveryConfig(horizon=1, symbolic=False))
    by_name = {c.name: c for c in report.candidates}
    assert report.n_trials == 3
    assert report.critical_t > 2.0
    assert sum(report.split) == close.shape[0]
    survivor = report.survivors
    assert len(survivor) == 1 and survivor[0].name in {"good", "good_copy"}
    assert survivor[0].holdout_confirmed and survivor[0].direction == 1
    other = "good_copy" if survivor[0].name == "good" else "good"
    assert by_name[other].reason.startswith("duplicate of")
    assert not by_name["noise"].passed


def test_negative_alpha_is_kept_with_flipped_direction() -> None:
    features, close = _panel(seed=1)
    report = discover_alphas(
        {"inverted": -features["good"]}, close, DiscoveryConfig(horizon=1, symbolic=False)
    )
    (cand,) = report.survivors
    assert cand.direction == -1 and cand.holdout_confirmed


def test_symbolic_search_adds_candidates() -> None:
    features, close = _panel(seed=2, t=240, n=12)
    report = discover_alphas(features, close, DiscoveryConfig(horizon=1, **FAST))
    kinds = {c.kind for c in report.candidates}
    assert kinds == {"formulaic", "symbolic"}
    assert report.n_trials > 3
    assert any(c.passed for c in report.candidates)


def test_survivors_go_to_the_ledger_once() -> None:
    features, close = _panel(seed=3)
    ledger = _ledger()
    cfg = DiscoveryConfig(horizon=1, symbolic=False)
    first = discover_alphas(features, close, cfg, ledger=ledger, universe="synthetic")
    (cand,) = first.survivors
    assert cand.ledger_id == "H-001"
    second = discover_alphas(features, close, cfg, ledger=ledger, universe="synthetic")
    (again,) = second.survivors
    assert again.ledger_id is None and "ledger duplicate of H-001" in again.reason


def test_holdout_failure_is_reported_not_registered() -> None:
    features, close = _panel(seed=4)
    t = close.shape[0]
    flipped = features["good"].copy()
    flipped[int(t * 0.8) :] *= -1.0  # works in train/validation, reverses in holdout
    ledger = _ledger()
    report = discover_alphas(
        {"regime_break": flipped},
        close,
        DiscoveryConfig(horizon=1, symbolic=False),
        ledger=ledger,
    )
    (cand,) = report.candidates
    assert cand.passed and not cand.holdout_confirmed
    assert cand.reason == "holdout failed" and cand.ledger_id is None
    assert report.validated == [cand] and report.survivors == []
    assert ledger.query() == []


def test_sign_flip_and_sparse_data_are_rejected() -> None:
    features, close = _panel(seed=5)
    t = close.shape[0]
    flip = features["good"].copy()
    flip[int(t * 0.6) :] *= -1.0
    sparse = np.full_like(close, np.nan)
    report = discover_alphas(
        {"flip": flip, "sparse": sparse}, close, DiscoveryConfig(horizon=1, symbolic=False)
    )
    by_name = {c.name: c for c in report.candidates}
    assert by_name["flip"].reason == "sign flipped between train and validation"
    assert by_name["sparse"].reason == "not enough valid data"
    assert report.survivors == []


def test_symbolic_needs_enough_rows() -> None:
    features, close = _panel(seed=6, t=60, n=3)
    nan_features = {
        k: np.where(np.arange(60)[:, None] < 55, np.nan, v) for k, v in features.items()
    }
    report = discover_alphas(nan_features, close, DiscoveryConfig(horizon=1, **FAST))
    assert all(c.kind == "formulaic" for c in report.candidates)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"horizon": 0},
        {"train_frac": 0.0},
        {"val_frac": 1.0},
        {"train_frac": 0.7, "val_frac": 0.3},
        {"family_wise_alpha": 1.0},
        {"max_signal_corr": 0.0},
        {"max_samples": 10},
        {"execution_lag": -1},
        {"holdout_z": 0.0},
        {"min_ic_periods": 1},
    ],
)
def test_config_validation(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        DiscoveryConfig(**kwargs)  # type: ignore[arg-type]


def test_input_validation() -> None:
    features, close = _panel(t=100, n=5)
    with pytest.raises(ValueError, match="2-D"):
        discover_alphas(features, close[:, 0])
    with pytest.raises(ValueError, match="empty"):
        discover_alphas({}, close)
    with pytest.raises(ValueError, match="shape"):
        discover_alphas({"x": close[:, :2]}, close)
    with pytest.raises(ValueError, match="3 assets"):
        discover_alphas({"x": close[:, :2]}, close[:, :2])
    with pytest.raises(ValueError, match="too short"):
        discover_alphas(features, close, DiscoveryConfig(horizon=30, symbolic=False))


def test_signal_correlation_guards() -> None:
    from quant_os_core.advanced.discovery import _corr

    assert _corr(np.array([1.0, np.nan]), np.array([1.0, 2.0])) == 0.0
    assert _corr(np.ones(5), np.arange(5.0)) == 0.0
    assert _corr(np.arange(5.0), 2.0 * np.arange(5.0)) == pytest.approx(1.0)


def test_same_bar_lag_zero_misses_a_next_bar_signal() -> None:
    features, close = _panel(seed=7)
    cfg = DiscoveryConfig(horizon=1, symbolic=False, execution_lag=0)
    report = discover_alphas({"good": features["good"]}, close, cfg)
    assert report.survivors == []  # the edge only exists from the next bar on


def test_null_signals_rarely_survive_with_overlapping_labels() -> None:
    rng = np.random.default_rng(11)
    t, n = 600, 25
    close = 100.0 * np.cumprod(1.0 + 0.01 * rng.standard_normal((t, n)), axis=0)
    # Persistent noise features: autocorrelated, so overlapping 5-bar labels would inflate t.
    base = rng.standard_normal((t, n, 40)).cumsum(axis=0)
    features = {f"null{i}": base[:, :, i] for i in range(40)}
    report = discover_alphas(features, close, DiscoveryConfig(horizon=5, symbolic=False))
    assert len(report.validated) <= 2
    assert report.survivors == []


def test_infinite_values_are_treated_as_missing() -> None:
    features, close = _panel(seed=8)
    good = features["good"].copy()
    good[:5, :] = np.inf
    report = discover_alphas({"good": good}, close, DiscoveryConfig(horizon=1, symbolic=False))
    assert report.survivors and report.survivors[0].name == "good"
