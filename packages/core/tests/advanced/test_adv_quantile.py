from __future__ import annotations

import numpy as np
import pytest

from quant_os_core.advanced.quantile import (
    QuantileRegression,
    coverage,
    fit_quantiles,
    non_crossing,
    pinball_loss,
)


def _hetero_data(n: int = 3000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 5.0, size=n)
    y = 1.0 + 2.0 * x + (0.5 + 0.5 * x) * rng.standard_normal(n)
    return x, y


def test_pinball_loss_known_values() -> None:
    assert pinball_loss([1.0, 3.0], [2.0, 2.0], 0.5) == pytest.approx(0.5)
    assert pinball_loss([3.0], [2.0], 0.9) == pytest.approx(0.9)
    assert pinball_loss([1.0], [2.0], 0.9) == pytest.approx(0.1)


def test_pinball_loss_errors() -> None:
    with pytest.raises(ValueError, match="tau"):
        pinball_loss([1.0], [1.0], 1.0)
    with pytest.raises(ValueError, match="equal length"):
        pinball_loss([1.0, 2.0], [1.0], 0.5)


def test_median_regression_recovers_slope() -> None:
    x, y = _hetero_data()
    model = QuantileRegression(0.5).fit(x, y)
    assert model.converged_
    assert model.coef_ is not None
    assert model.coef_[0] == pytest.approx(2.0, abs=0.1)
    assert model.intercept_ == pytest.approx(1.0, abs=0.2)


def test_upper_quantile_covers_about_ninety_percent() -> None:
    x, y = _hetero_data()
    model = QuantileRegression(0.9).fit(x, y)
    share_below = float(np.mean(y <= model.predict(x)))
    assert abs(share_below - 0.9) < 0.03
    # Heteroscedastic noise widens with x, so the 0.9 slope exceeds the median slope.
    assert model.coef_ is not None and model.coef_[0] > 2.3


def test_irls_minimises_pinball_better_than_ols() -> None:
    x, y = _hetero_data(seed=4)
    model = QuantileRegression(0.9).fit(x, y)
    slope, intercept = np.polyfit(x, y, 1)
    ols = intercept + slope * x
    assert pinball_loss(y, model.predict(x), 0.9) < pinball_loss(y, ols, 0.9)


def test_no_intercept_and_2d_design() -> None:
    rng = np.random.default_rng(1)
    x = rng.uniform(1.0, 2.0, size=(500, 2))
    y = x @ np.array([1.5, -0.5]) + 0.01 * rng.standard_normal(500)
    model = QuantileRegression(0.5, fit_intercept=False).fit(x, y)
    assert model.intercept_ == 0.0
    assert model.coef_ is not None
    np.testing.assert_allclose(model.coef_, [1.5, -0.5], atol=0.02)
    assert model.predict(x).shape == (500,)


def test_non_converged_flag() -> None:
    x, y = _hetero_data(n=200)
    model = QuantileRegression(0.5, max_iter=1).fit(x, y)
    assert model.n_iter_ == 1
    assert not model.converged_


def test_quantile_regression_errors() -> None:
    with pytest.raises(ValueError, match="tau"):
        QuantileRegression(0.0)
    with pytest.raises(ValueError, match="max_iter"):
        QuantileRegression(0.5, max_iter=0)
    with pytest.raises(ValueError, match="tol"):
        QuantileRegression(0.5, tol=0.0)
    model = QuantileRegression(0.5)
    with pytest.raises(ValueError, match="not fitted"):
        model.predict([1.0])
    with pytest.raises(ValueError, match="same number of rows"):
        model.fit([1.0, 2.0, 3.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="as many observations"):
        model.fit([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        model.fit([1.0, np.inf], [1.0, 2.0])
    with pytest.raises(ValueError, match="1-D or 2-D"):
        model.fit(np.ones((2, 2, 2)), [1.0, 2.0])
    model.fit([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 5.0])
    with pytest.raises(ValueError, match="feature column"):
        model.predict([[1.0, 2.0]])


def test_fit_quantiles_and_non_crossing() -> None:
    x, y = _hetero_data()
    models = fit_quantiles(x, y)
    assert sorted(models) == [0.05, 0.5, 0.95]
    preds = {tau: m.predict(x) for tau, m in models.items()}
    fixed = non_crossing(preds)
    assert (fixed[0.05] <= fixed[0.5]).all() and (fixed[0.5] <= fixed[0.95]).all()
    assert abs(coverage(y, fixed[0.05], fixed[0.95]) - 0.9) < 0.03


def test_non_crossing_sorts_crossed_rows() -> None:
    fixed = non_crossing({0.9: [1.0, 5.0], 0.1: [2.0, 0.0], 0.5: [3.0, 1.0]})
    assert list(fixed) == [0.1, 0.5, 0.9]
    np.testing.assert_allclose(fixed[0.1], [1.0, 0.0])
    np.testing.assert_allclose(fixed[0.5], [2.0, 1.0])
    np.testing.assert_allclose(fixed[0.9], [3.0, 5.0])


def test_helper_errors() -> None:
    with pytest.raises(ValueError, match="taus"):
        fit_quantiles([1.0, 2.0], [1.0, 2.0], taus=())
    with pytest.raises(ValueError, match="preds"):
        non_crossing({})
    with pytest.raises(ValueError, match="equal length"):
        non_crossing({0.1: [1.0], 0.9: [1.0, 2.0]})
    with pytest.raises(ValueError, match="equal length"):
        coverage([1.0, 2.0], [0.0], [3.0, 3.0])
    assert coverage([1.0, 2.0], [-np.inf, 2.5], [1.0, np.inf]) == 0.5
