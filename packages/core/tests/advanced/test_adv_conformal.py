from __future__ import annotations

import math

import numpy as np
import pytest

from quant_os_core.advanced.conformal import (
    AdaptiveConformal,
    conformalized_quantile_interval,
    split_conformal_interval,
)


def test_split_conformal_covers_ninety_percent() -> None:
    rng = np.random.default_rng(0)
    calibration = rng.standard_normal(5000)
    preds = rng.uniform(-1.0, 1.0, 5000)
    y = preds + rng.standard_normal(5000)
    lower, upper = split_conformal_interval(calibration, preds, alpha=0.1)
    covered = float(np.mean((y >= lower) & (y <= upper)))
    assert abs(covered - 0.9) < 0.03
    np.testing.assert_allclose(upper - lower, 2 * 1.645, atol=0.1)


def test_split_conformal_finite_sample_rank() -> None:
    # n = 9, alpha = 0.1: rank ceil(10 * 0.9) = 9, the largest score.
    lower, upper = split_conformal_interval(np.arange(1.0, 10.0), 0.0, alpha=0.1)
    assert lower.tolist() == [-9.0] and upper.tolist() == [9.0]
    # n = 5, alpha = 0.1: rank 6 > 5, so the half-width is infinite.
    lower, upper = split_conformal_interval(np.ones(5), [1.0, 2.0], alpha=0.1)
    assert np.isinf(lower).all() and np.isinf(upper).all()


def test_split_conformal_errors() -> None:
    with pytest.raises(ValueError, match="alpha"):
        split_conformal_interval([1.0], [0.0], alpha=1.0)
    with pytest.raises(ValueError, match="residuals_calibration"):
        split_conformal_interval([], [0.0])


def test_cqr_coverage_and_widening() -> None:
    rng = np.random.default_rng(1)
    n = 4000
    x_cal, x_test = rng.uniform(0, 4, n), rng.uniform(0, 4, n)
    scale_cal, scale_test = 0.5 + x_cal, 0.5 + x_test
    y_cal = rng.standard_normal(n) * scale_cal
    y_test = rng.standard_normal(n) * scale_test
    # Deliberately too-narrow quantile band (+-1 sd instead of +-1.645 sd).
    lo, hi = conformalized_quantile_interval(
        -scale_cal, scale_cal, y_cal, -scale_test, scale_test, alpha=0.1
    )
    covered = float(np.mean((y_test >= lo) & (y_test <= hi)))
    assert abs(covered - 0.9) < 0.03
    assert (hi - lo > 2 * scale_test).all()
    # An over-wide band is narrowed (negative correction).
    lo_w, hi_w = conformalized_quantile_interval(
        -5 * scale_cal, 5 * scale_cal, y_cal, -5 * scale_test, 5 * scale_test, alpha=0.1
    )
    assert (hi_w - lo_w < 10 * scale_test).all()


def test_cqr_errors() -> None:
    with pytest.raises(ValueError, match="calibration arrays"):
        conformalized_quantile_interval([0.0], [1.0, 2.0], [0.5], [0.0], [1.0])
    with pytest.raises(ValueError, match="lower_pred and upper_pred"):
        conformalized_quantile_interval([0.0], [1.0], [0.5], [0.0, 1.0], [1.0])
    with pytest.raises(ValueError, match="alpha"):
        conformalized_quantile_interval([0.0], [1.0], [0.5], [0.0], [1.0], alpha=0.0)


@pytest.mark.parametrize("window", [None, 500])
def test_aci_tracks_coverage_after_noise_jump(window: int | None) -> None:
    rng = np.random.default_rng(2)
    n = 4000
    scale = np.where(np.arange(n) < n // 2, 1.0, 3.0)
    y = scale * rng.standard_normal(n)
    aci = AdaptiveConformal(alpha=0.1, gamma=0.005, window=window)
    hits = np.array([aci.update(0.0, float(v)) for v in y])
    second_half = float(hits[n // 2 :].mean())
    assert abs(second_half - 0.9) < 0.03
    assert abs(aci.coverage - 0.9) < 0.03
    assert aci.n_updates == n


def test_aci_beats_static_split_after_jump() -> None:
    rng = np.random.default_rng(3)
    first = rng.standard_normal(2000)
    second = 3.0 * rng.standard_normal(2000)
    static_lo, static_hi = split_conformal_interval(first, np.zeros(2000), alpha=0.1)
    static_cov = float(np.mean((second >= static_lo) & (second <= static_hi)))
    aci = AdaptiveConformal(alpha=0.1, gamma=0.01, window=300)
    for v in first:
        aci.update(0.0, float(v))
    aci_cov = float(np.mean([aci.update(0.0, float(v)) for v in second]))
    assert static_cov < 0.6
    assert aci_cov > 0.85


def test_aci_interval_edge_states() -> None:
    aci = AdaptiveConformal(alpha=0.2, gamma=0.5)
    assert math.isnan(aci.coverage)
    assert aci.interval(1.0) == (-math.inf, math.inf)
    assert aci.update(0.0, 5.0)  # infinite interval always covers
    assert aci.alpha_t == pytest.approx(0.3)
    aci.alpha_t = 1.5  # driven above 1: zero-width interval
    assert aci.interval(2.0) == (2.0, 2.0)
    aci.alpha_t = -0.1  # driven below 0: infinite interval
    assert aci.interval(2.0) == (-math.inf, math.inf)


def test_aci_errors() -> None:
    with pytest.raises(ValueError, match="alpha"):
        AdaptiveConformal(alpha=0.0)
    with pytest.raises(ValueError, match="gamma"):
        AdaptiveConformal(gamma=0.0)
    with pytest.raises(ValueError, match="window"):
        AdaptiveConformal(window=0)
    aci = AdaptiveConformal()
    with pytest.raises(ValueError, match="prediction"):
        aci.interval(math.nan)
    with pytest.raises(ValueError, match="actual"):
        aci.update(0.0, math.inf)
