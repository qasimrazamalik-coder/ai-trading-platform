from __future__ import annotations

import numpy as np
import pytest

from quant_os_core.advanced.drift import ADWIN, PageHinkley, detect_drift_points

SHIFT_AT = 500


def _shifted(seed: int = 7, size: float = 2.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.normal(0.0, 1.0, SHIFT_AT), rng.normal(size, 1.0, SHIFT_AT)])


def _stationary(seed: int = 11) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, 1.0, 1000)


def test_page_hinkley_detects_upward_shift() -> None:
    points = detect_drift_points(_shifted(), PageHinkley)
    assert points
    assert SHIFT_AT <= points[0] < SHIFT_AT + 60


def test_page_hinkley_detects_downward_shift() -> None:
    points = detect_drift_points(-_shifted(), PageHinkley)
    assert points
    assert SHIFT_AT <= points[0] < SHIFT_AT + 60


def test_page_hinkley_quiet_on_stationary_series() -> None:
    assert detect_drift_points(_stationary(), PageHinkley) == []


def test_page_hinkley_resets_after_detection_and_counts() -> None:
    detector = PageHinkley(threshold=5.0, min_samples=5)
    fired_at = None
    for i, value in enumerate([0.0] * 10 + [10.0] * 5):
        if detector.update(value):
            fired_at = i
            break
    assert fired_at is not None
    assert detector.n_detections == 1
    assert detector.n_samples == 0
    assert detector.n_seen == fired_at + 1
    detector.update(1.0)
    assert detector.n_samples == 1


def test_page_hinkley_waits_for_min_samples() -> None:
    detector = PageHinkley(threshold=1.0, min_samples=50)
    assert not any(detector.update(v) for v in [0.0] * 10 + [100.0] * 10)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"delta": -1.0},
        {"delta": float("nan")},
        {"threshold": 0.0},
        {"alpha": 0.0},
        {"alpha": 1.5},
        {"min_samples": 0},
    ],
)
def test_page_hinkley_rejects_bad_params(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        PageHinkley(**kwargs)  # type: ignore[arg-type]


def test_page_hinkley_rejects_non_finite_values() -> None:
    with pytest.raises(ValueError, match="finite"):
        PageHinkley().update(float("inf"))


def test_adwin_detects_shift_and_shrinks_window() -> None:
    detector = ADWIN()
    points = [i for i, v in enumerate(_shifted()) if detector.update(float(v))]
    assert points
    assert SHIFT_AT <= points[0] < SHIFT_AT + 100
    assert all(p >= SHIFT_AT for p in points)
    assert detector.n_detections == len(points)
    assert detector.width < 1000 - SHIFT_AT + 40
    assert detector.mean == pytest.approx(2.0, abs=0.3)
    assert detector.variance == pytest.approx(1.0, abs=0.4)


def test_adwin_quiet_on_stationary_series() -> None:
    detector = ADWIN()
    assert detect_drift_points(_stationary(), lambda: detector) == []
    assert detector.width == 1000
    assert detector.mean == pytest.approx(float(np.mean(_stationary())))
    assert detector.variance == pytest.approx(float(np.var(_stationary())))


def test_adwin_exact_statistics_after_compression() -> None:
    values = np.random.default_rng(1).normal(5.0, 2.0, 333)
    detector = ADWIN(max_buckets=2, clock=10_000)
    for v in values:
        detector.update(float(v))
    assert detector.width == 333
    assert detector.mean == pytest.approx(float(np.mean(values)))
    assert detector.variance == pytest.approx(float(np.var(values)))


def test_adwin_empty_state() -> None:
    detector = ADWIN()
    assert detector.width == 0
    assert detector.mean == 0.0
    assert detector.variance == 0.0
    assert detector.n_detections == 0


def test_adwin_clock_one_detects_quickly() -> None:
    points = detect_drift_points(_shifted(size=3.0), lambda: ADWIN(clock=1))
    assert points
    assert SHIFT_AT <= points[0] < SHIFT_AT + 30


@pytest.mark.parametrize(
    "kwargs",
    [{"delta": 0.0}, {"delta": 1.0}, {"delta": float("nan")}, {"max_buckets": 1}, {"clock": 0}],
)
def test_adwin_rejects_bad_params(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        ADWIN(**kwargs)  # type: ignore[arg-type]


def test_adwin_rejects_non_finite_values() -> None:
    with pytest.raises(ValueError, match="finite"):
        ADWIN().update(float("nan"))


def test_detect_drift_points_rejects_bad_values() -> None:
    with pytest.raises(ValueError):
        detect_drift_points([], PageHinkley)
    with pytest.raises(ValueError):
        detect_drift_points([1.0, float("nan")], ADWIN)
