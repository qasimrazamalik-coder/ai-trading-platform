from __future__ import annotations

import numpy as np
import pytest

from quant_os_core.advanced.stacking import (
    Regressor,
    RidgeRegressor,
    StackingRegressor,
    blend_weights,
    purged_time_series_folds,
)


class MeanRegressor:
    """Useless baseline: predicts the training mean."""

    def __init__(self) -> None:
        self.mean_ = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> MeanRegressor:
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(np.asarray(x).shape[0], self.mean_)


def _linear_data(n: int = 600, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 3))
    y = 0.5 + x @ np.array([1.5, -2.0, 0.7]) + 0.3 * rng.standard_normal(n)
    return x, y


def test_folds_never_leak_into_test_or_embargo() -> None:
    n, embargo = 103, 4
    folds = purged_time_series_folds(n, n_folds=5, embargo=embargo)
    assert len(folds) == 5
    covered = np.concatenate([test for _, test in folds])
    assert np.array_equal(covered, np.arange(covered[0], n))
    for train, test in folds:
        assert train.size > 0
        assert train.max() < test.min() - embargo
        assert np.array_equal(test, np.arange(test[0], test[-1] + 1))
    # Expanding window: each training set contains the previous one.
    sizes = [train.size for train, _ in folds]
    assert sizes == sorted(sizes)


def test_folds_errors() -> None:
    with pytest.raises(ValueError, match="n_folds"):
        purged_time_series_folds(10, n_folds=0)
    with pytest.raises(ValueError, match="embargo must"):
        purged_time_series_folds(10, embargo=-1)
    with pytest.raises(ValueError, match="at least"):
        purged_time_series_folds(3, n_folds=5)
    with pytest.raises(ValueError, match="empty training"):
        purged_time_series_folds(12, n_folds=5, embargo=2)


def test_ridge_recovers_coefficients_and_shrinks() -> None:
    x, y = _linear_data()
    model = RidgeRegressor(alpha=0.0).fit(x, y)
    assert model.coef_ is not None
    np.testing.assert_allclose(model.coef_, [1.5, -2.0, 0.7], atol=0.05)
    assert model.intercept_ == pytest.approx(0.5, abs=0.05)
    heavy = RidgeRegressor(alpha=1e6).fit(x, y)
    assert heavy.coef_ is not None and np.abs(heavy.coef_).max() < 0.01
    no_icpt = RidgeRegressor(alpha=0.0, fit_intercept=False).fit(x, y)
    assert no_icpt.intercept_ == 0.0
    assert isinstance(model, Regressor)


def test_ridge_errors() -> None:
    with pytest.raises(ValueError, match="alpha"):
        RidgeRegressor(alpha=-1.0)
    model = RidgeRegressor()
    with pytest.raises(ValueError, match="not fitted"):
        model.predict([[1.0]])
    with pytest.raises(ValueError, match="same number of rows"):
        model.fit([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="finite"):
        model.fit([1.0, np.nan], [1.0, 2.0])
    with pytest.raises(ValueError, match="1-D or 2-D"):
        model.fit(np.ones((2, 2, 2)), [1.0, 2.0])
    model.fit([[1.0, 2.0], [2.0, 1.0], [3.0, 3.0]], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="feature column"):
        model.predict([[1.0]])


def test_stacking_weights_good_model_and_beats_bases() -> None:
    x, y = _linear_data()
    stack = StackingRegressor([RidgeRegressor(0.1), MeanRegressor], n_folds=5, embargo=2)
    stack.fit(x, y)
    assert stack.weights_ is not None and stack.oof_predictions_ is not None
    assert stack.oof_index_ is not None
    assert stack.weights_[0] > 0.7
    assert stack.weights_.sum() == pytest.approx(1.0)
    oof_y = y[stack.oof_index_]
    stacked = stack.oof_predictions_ @ stack.weights_
    stack_mse = float(np.mean((stacked - oof_y) ** 2))
    base_mse = np.mean((stack.oof_predictions_ - oof_y[:, None]) ** 2, axis=0)
    assert stack_mse <= base_mse.min() + 1e-12
    assert stack_mse < base_mse.max()
    pred = stack.predict(x[:5])
    assert pred.shape == (5,)
    assert stack.base_predictions(x[:5]).shape == (5, 2)


def test_stacking_ridge_meta() -> None:
    x, y = _linear_data(seed=1)
    stack = StackingRegressor([RidgeRegressor(0.1), MeanRegressor()], meta="ridge").fit(x, y)
    assert stack.weights_ is not None
    assert stack.weights_[0] > 0.7
    resid = stack.predict(x) - y
    assert float(np.mean(resid**2)) < 0.2


def test_stacking_errors() -> None:
    with pytest.raises(ValueError, match="empty"):
        StackingRegressor([])
    with pytest.raises(ValueError, match="meta"):
        StackingRegressor([RidgeRegressor()], meta="lasso")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_folds"):
        StackingRegressor([RidgeRegressor()], n_folds=0)
    with pytest.raises(ValueError, match="embargo"):
        StackingRegressor([RidgeRegressor()], embargo=-1)
    with pytest.raises(ValueError, match="not fitted"):
        StackingRegressor([RidgeRegressor()]).predict([[1.0]])
    x, y = _linear_data(n=60)
    with pytest.raises(ValueError, match="factory must return"):
        StackingRegressor([lambda: 42]).fit(x, y)  # type: ignore[list-item, return-value]
    with pytest.raises(ValueError, match="regressors or"):
        StackingRegressor([42]).fit(x, y)  # type: ignore[list-item]


def test_blend_weights_methods() -> None:
    rng = np.random.default_rng(3)
    y = rng.standard_normal(400)
    good = y + 0.1 * rng.standard_normal(400)
    bad = y + 1.0 * rng.standard_normal(400)
    preds = np.column_stack([good, bad])
    w_nnls = blend_weights(preds, y, "nnls")
    w_inv = blend_weights(preds, y, "inverse_mse")
    assert w_nnls[0] > 0.9 and w_nnls.sum() == pytest.approx(1.0)
    assert w_inv[0] > 0.95 and w_inv.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(blend_weights(preds, y, "equal"), [0.5, 0.5])
    # A perfect forecaster takes all the inverse-MSE weight.
    np.testing.assert_allclose(blend_weights(np.column_stack([y, bad]), y, "inverse_mse"), [1, 0])
    # All forecasts anti-correlated with y: NNLS returns zeros, fall back to equal weights.
    np.testing.assert_allclose(blend_weights(-preds, y, "nnls"), [0.5, 0.5])
    assert blend_weights(good, y).tolist() == [1.0]


def test_blend_weights_errors() -> None:
    y = np.arange(4.0)
    with pytest.raises(ValueError, match="method"):
        blend_weights(np.ones((4, 2)), y, "median")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="same number of rows"):
        blend_weights(np.ones((3, 2)), y)
    with pytest.raises(ValueError, match="non-empty"):
        blend_weights(np.ones((4, 0)), y)
    with pytest.raises(ValueError, match="finite"):
        blend_weights(np.full((4, 2), np.inf), y)
