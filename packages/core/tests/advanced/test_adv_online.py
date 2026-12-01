from __future__ import annotations

import numpy as np
import pytest

from quant_os_core.advanced.online import (
    ExponentiatedGradientExperts,
    FixedShareExperts,
    RecursiveLeastSquares,
    uncertainty_sampling,
)


def test_rls_recovers_coefficients() -> None:
    rng = np.random.default_rng(0)
    true = np.array([0.5, 2.0, -1.0])
    rls = RecursiveLeastSquares(3, forgetting=1.0)
    for _ in range(2000):
        x = np.array([1.0, *rng.standard_normal(2)])
        rls.update(x, float(x @ true + 0.1 * rng.standard_normal()))
    np.testing.assert_allclose(rls.coef_, true, atol=0.02)
    assert rls.n_updates == 2000
    assert rls.predict([1.0, 1.0, 1.0]) == pytest.approx(1.5, abs=0.05)


def test_rls_update_returns_prior_forecast() -> None:
    rls = RecursiveLeastSquares(1)
    assert rls.update([2.0], 4.0) == 0.0
    assert rls.update([2.0], 4.0) == pytest.approx(4.0, abs=0.05)


def test_rls_forgetting_tracks_coefficient_switch() -> None:
    rng = np.random.default_rng(1)
    before, after = np.array([1.0, 2.0]), np.array([-1.0, 0.5])
    forgetful = RecursiveLeastSquares(2, forgetting=0.97)
    rigid = RecursiveLeastSquares(2, forgetting=1.0)
    for t in range(1000):
        x = rng.standard_normal(2)
        beta = before if t < 500 else after
        y = float(x @ beta + 0.05 * rng.standard_normal())
        forgetful.update(x, y)
        rigid.update(x, y)
    np.testing.assert_allclose(forgetful.coef_, after, atol=0.05)
    assert np.abs(rigid.coef_ - after).max() > 0.5


def test_rls_errors() -> None:
    with pytest.raises(ValueError, match="n_features"):
        RecursiveLeastSquares(0)
    with pytest.raises(ValueError, match="forgetting"):
        RecursiveLeastSquares(2, forgetting=0.0)
    with pytest.raises(ValueError, match="delta"):
        RecursiveLeastSquares(2, delta=-1.0)
    rls = RecursiveLeastSquares(2)
    with pytest.raises(ValueError, match="2 feature"):
        rls.predict([1.0])
    with pytest.raises(ValueError, match="y must be finite"):
        rls.update([1.0, 2.0], float("nan"))


def test_hedge_concentrates_on_best_expert() -> None:
    rng = np.random.default_rng(2)
    hedge = ExponentiatedGradientExperts(3, eta=0.5)
    np.testing.assert_allclose(hedge.weights, [1 / 3] * 3)
    for _ in range(300):
        y = rng.standard_normal()
        forecasts = [y + 0.1 * rng.standard_normal(), y + 1.0, y - 2.0]
        hedge.update(forecasts, y)
    assert hedge.weights[0] > 0.99
    assert hedge.weights.sum() == pytest.approx(1.0)
    assert hedge.predict([1.0, 5.0, 9.0]) == pytest.approx(1.0, abs=0.05)


def test_hedge_absolute_loss_and_huge_losses() -> None:
    hedge = ExponentiatedGradientExperts(2, eta=1.0)
    weights = hedge.update([0.0, 1.0], 0.0, loss="absolute")
    np.testing.assert_allclose(weights, [1 / (1 + np.exp(-1)), np.exp(-1) / (1 + np.exp(-1))])
    # Both experts suffer enormous losses: weights stay finite and normalised.
    weights = hedge.update([1e6, 2e6], 0.0)
    assert np.isfinite(weights).all() and weights.sum() == pytest.approx(1.0)


def test_fixed_share_recovers_after_switch() -> None:
    rng = np.random.default_rng(3)
    share = FixedShareExperts(2, eta=2.0, alpha_share=0.02)
    hedge = ExponentiatedGradientExperts(2, eta=2.0)
    for t in range(400):
        y = rng.standard_normal()
        good, bad = y + 0.05 * rng.standard_normal(), y + 1.5
        forecasts = [good, bad] if t < 200 else [bad, good]
        share.update(forecasts, y)
        hedge.update(forecasts, y)
        if t == 199:
            assert share.weights[0] > 0.95
        if t == 220:
            # Fixed Share has moved to the new leader; plain Hedge is still stuck on the old one.
            assert share.weights[1] > 0.95
            assert hedge.weights[1] < 0.01
    assert share.weights[1] > 0.95
    assert share.weights.min() >= 0.02 / 2 - 1e-12


def test_experts_errors() -> None:
    with pytest.raises(ValueError, match="n_experts"):
        ExponentiatedGradientExperts(0)
    with pytest.raises(ValueError, match="eta"):
        ExponentiatedGradientExperts(2, eta=0.0)
    with pytest.raises(ValueError, match="alpha_share"):
        FixedShareExperts(2, alpha_share=1.5)
    hedge = ExponentiatedGradientExperts(2)
    with pytest.raises(ValueError, match="2 entries"):
        hedge.predict([1.0])
    with pytest.raises(ValueError, match="actual"):
        hedge.update([1.0, 2.0], float("inf"))
    with pytest.raises(ValueError, match="loss"):
        hedge.update([1.0, 2.0], 0.0, loss="huber")  # type: ignore[arg-type]


def test_uncertainty_sampling_std() -> None:
    std = np.array([0.1, 0.9, 0.5, 0.9, 0.0])
    assert uncertainty_sampling(std, 3).tolist() == [1, 3, 2]


def test_uncertainty_sampling_margin_and_entropy() -> None:
    proba = np.array(
        [
            [0.90, 0.05, 0.05],
            [0.40, 0.35, 0.25],
            [0.34, 0.33, 0.33],
            [0.60, 0.40, 0.00],
        ]
    )
    assert uncertainty_sampling(proba, 2, method="margin").tolist() == [2, 1]
    assert uncertainty_sampling(proba, 2, method="entropy").tolist() == [2, 1]
    binary = np.array([0.95, 0.5, 0.7, 0.05])
    assert uncertainty_sampling(binary, 2, method="margin").tolist() == [1, 2]
    assert uncertainty_sampling(binary, 1, method="entropy").tolist() == [1]


def test_uncertainty_sampling_errors() -> None:
    with pytest.raises(ValueError, match=">= 0"):
        uncertainty_sampling([-0.1, 0.2], 1)
    with pytest.raises(ValueError, match="k must"):
        uncertainty_sampling([0.1, 0.2], 3)
    with pytest.raises(ValueError, match="method"):
        uncertainty_sampling([0.1, 0.2], 1, method="random")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="1-D"):
        uncertainty_sampling(np.ones((2, 2, 2)) / 2, 1, method="margin")
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        uncertainty_sampling([1.2, 0.5], 1, method="entropy")
    with pytest.raises(ValueError, match="sum to 1"):
        uncertainty_sampling([[0.5, 0.6]], 1, method="margin")
