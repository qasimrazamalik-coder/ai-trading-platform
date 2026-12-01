from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest

from quant_os_core.advanced.alpha import (
    ICSummary,
    alpha158_lite,
    cs_demean,
    cs_rank,
    cs_zscore,
    decay_linear,
    delay,
    delta,
    ewm,
    forward_returns,
    ic_summary,
    information_coefficient,
    quantile_spread,
    rank_weights,
    safe_div,
    signed_power,
    ts_argmax,
    ts_argmin,
    ts_corr,
    ts_cov,
    ts_max,
    ts_mean,
    ts_min,
    ts_rank,
    ts_std,
    ts_sum,
    turnover,
)

Panel = np.ndarray
WindowFn = Callable[[np.ndarray], float]


def _panel(t: int = 40, n: int = 6, seed: int = 0, nan_frac: float = 0.05) -> Panel:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((t, n))
    x[rng.random((t, n)) < nan_frac] = np.nan
    return x


def _naive(x: Panel, w: int, fn: WindowFn) -> Panel:
    out = np.full_like(x, np.nan)
    for t in range(w - 1, x.shape[0]):
        for j in range(x.shape[1]):
            win = x[t - w + 1 : t + 1, j]
            if not np.isnan(win).any():
                out[t, j] = fn(win)
    return out


def _naive_pair(x: Panel, y: Panel, w: int, fn: Callable[[np.ndarray, np.ndarray], float]) -> Panel:
    out = np.full_like(x, np.nan)
    for t in range(w - 1, x.shape[0]):
        for j in range(x.shape[1]):
            a, b = x[t - w + 1 : t + 1, j], y[t - w + 1 : t + 1, j]
            if not (np.isnan(a).any() or np.isnan(b).any()):
                out[t, j] = fn(a, b)
    return out


def _rank_last(win: np.ndarray) -> float:
    last = win[-1]
    return float(((win < last).sum() + ((win == last).sum() + 1) / 2) / win.size)


def _decay(win: np.ndarray) -> float:
    wts = np.arange(1, win.size + 1, dtype=float)
    return float(win @ wts / wts.sum())


NAIVE: list[tuple[Callable[[Panel, int], Panel], WindowFn]] = [
    (ts_sum, lambda v: float(v.sum())),
    (ts_mean, lambda v: float(v.mean())),
    (ts_std, lambda v: float(v.std(ddof=1))),
    (ts_min, lambda v: float(v.min())),
    (ts_max, lambda v: float(v.max())),
    (ts_argmax, lambda v: float(np.argmax(v))),
    (ts_argmin, lambda v: float(np.argmin(v))),
    (ts_rank, _rank_last),
    (decay_linear, _decay),
]


@pytest.mark.parametrize(("op", "ref"), NAIVE)
@pytest.mark.parametrize("w", [2, 5, 10])
def test_rolling_ops_match_naive_loops(
    op: Callable[[Panel, int], Panel], ref: WindowFn, w: int
) -> None:
    x = _panel(seed=w)
    out = op(x, w)
    assert out.shape == x.shape
    assert np.isnan(out[: w - 1]).all()
    np.testing.assert_allclose(out, _naive(x, w, ref), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("w", [2, 5, 10])
def test_ts_cov_and_corr_match_naive(w: int) -> None:
    x, y = _panel(seed=1), _panel(seed=2)
    np.testing.assert_allclose(
        ts_cov(x, y, w), _naive_pair(x, y, w, lambda a, b: float(np.cov(a, b)[0, 1])), atol=1e-12
    )
    np.testing.assert_allclose(
        ts_corr(x, y, w),
        _naive_pair(x, y, w, lambda a, b: float(np.corrcoef(a, b)[0, 1])),
        atol=1e-10,
    )


def test_ts_corr_flat_window_is_nan_and_bounded() -> None:
    x = np.ones((10, 2))
    y = _panel(10, 2, seed=3, nan_frac=0.0)
    assert np.isnan(ts_corr(x, y, 4)).all()
    out = ts_corr(y, 2.0 * y + 1.0, 4)
    np.testing.assert_allclose(out[3:], 1.0)


def test_window_longer_than_panel_gives_all_nan() -> None:
    x = _panel(5, 3)
    for op in (ts_sum, ts_mean, ts_std, ts_rank):
        assert np.isnan(op(x, 8)).all()
    assert np.isnan(ts_corr(x, x, 8)).all()
    assert np.isnan(delay(x, 9)).all()


def test_delay_and_delta() -> None:
    x = np.arange(12, dtype=float).reshape(6, 2)
    d2 = delay(x, 2)
    assert np.isnan(d2[:2]).all()
    np.testing.assert_array_equal(d2[2:], x[:-2])
    np.testing.assert_array_equal(delay(x, 0), x)
    np.testing.assert_array_equal(delta(x, 1)[1:], np.full((5, 2), 2.0))


def test_known_small_answers() -> None:
    x = np.array([[1.0], [3.0], [2.0], [5.0], [5.0]])
    np.testing.assert_allclose(ts_mean(x, 3)[2:, 0], [2.0, 10 / 3, 4.0])
    np.testing.assert_allclose(ts_argmax(x, 3)[2:, 0], [1.0, 2.0, 1.0])
    np.testing.assert_allclose(ts_rank(x, 3)[2:, 0], [2 / 3, 1.0, 2.5 / 3])
    np.testing.assert_allclose(decay_linear(x, 2)[1:, 0], [7 / 3, 7 / 3, 4.0, 5.0])


@pytest.mark.parametrize(
    "op",
    [
        lambda x: ts_mean(x, 5),
        lambda x: ts_std(x, 5),
        lambda x: ts_rank(x, 5),
        lambda x: ts_argmin(x, 5),
        lambda x: decay_linear(x, 5),
        lambda x: ts_corr(x, x**2, 5),
        lambda x: delta(x, 3),
        lambda x: ewm(x, 4.0),
    ],
)
def test_no_look_ahead(op: Callable[[Panel], Panel]) -> None:
    x = _panel(50, 4, seed=7)
    base = op(x)
    shocked = x.copy()
    shocked[30:] = 1e6 * np.random.default_rng(9).standard_normal(shocked[30:].shape)
    np.testing.assert_array_equal(op(shocked)[:30], base[:30])


def test_ewm_matches_recursion_and_handles_nan() -> None:
    x = np.array([[np.nan, 1.0], [2.0, np.nan], [4.0, 3.0]])
    out = ewm(x, 1.0)
    assert math.isnan(out[0, 0])
    np.testing.assert_allclose(out[:, 0][1:], [2.0, 3.0])
    np.testing.assert_allclose(out[:, 1], [1.0, 1.0, 2.0])


def test_cs_rank_average_ties_and_nan() -> None:
    x = np.array([[3.0, 1.0, np.nan, 1.0], [np.nan] * 4, [2.0, np.nan, np.nan, np.nan]])
    out = cs_rank(x)
    np.testing.assert_allclose(out[0], [1.0, 0.5, np.nan, 0.5])
    assert np.isnan(out[1]).all()
    np.testing.assert_allclose(out[2], [1.0, np.nan, np.nan, np.nan])


def test_cs_rank_matches_naive_on_random_panel() -> None:
    x = _panel(20, 9, seed=4, nan_frac=0.2)
    out = cs_rank(x)
    for t in range(x.shape[0]):
        valid = ~np.isnan(x[t])
        vals = x[t, valid]
        expected = [((vals < v).sum() + ((vals == v).sum() + 1) / 2) / vals.size for v in vals]
        np.testing.assert_allclose(out[t, valid], expected)


def test_cs_zscore_and_demean() -> None:
    x = np.array([[1.0, 2.0, 3.0, np.nan], [5.0, 5.0, 5.0, 5.0], [4.0] + [np.nan] * 3])
    z = cs_zscore(x)
    np.testing.assert_allclose(z[0, :3], (np.array([1, 2, 3]) - 2) / np.std([1, 2, 3]))
    assert np.isnan(z[1]).all() and np.isnan(z[2]).all()
    dm = cs_demean(x)
    np.testing.assert_allclose(dm[0, :3], [-1.0, 0.0, 1.0])
    np.testing.assert_allclose(dm[1], 0.0)
    assert np.isnan(cs_demean(np.full((2, 3), np.nan))).all()


def test_signed_power_and_safe_div() -> None:
    np.testing.assert_allclose(signed_power([-4.0, 0.0, 9.0], 0.5), [-2.0, 0.0, 3.0])
    out = safe_div([1.0, 1.0, np.nan, 6.0], [0.0, 1e-15, 2.0, 3.0])
    assert np.isnan(out[:3]).all()
    assert out[3] == 2.0
    assert np.isnan(safe_div(1.0, 0.0, eps=0.0))


def _ohlcv(t: int = 120, n: int = 8, seed: int = 11) -> tuple[Panel, ...]:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(0.01 * rng.standard_normal((t, n)), axis=0))
    open_ = close * np.exp(0.003 * rng.standard_normal((t, n)))
    high = np.maximum(open_, close) * (1 + 0.01 * rng.random((t, n)))
    low = np.minimum(open_, close) * (1 - 0.01 * rng.random((t, n)))
    volume = rng.uniform(1e4, 1e5, (t, n))
    return open_, high, low, close, volume


def test_alpha158_lite_keys_and_finite_after_warmup() -> None:
    windows = (5, 10, 20, 60)
    o, h, lo, c, v = _ohlcv()
    feats = alpha158_lite(o, h, lo, c, v, windows=windows)
    base = ["KMID", "KLEN", "KMID2", "KUP", "KUP2", "KLOW", "KLOW2", "KSFT"]
    base += ["OPEN0", "HIGH0", "LOW0"]
    per = ["ROC", "MA", "STD", "MAX", "MIN", "RANK", "RSV", "IMAX", "IMIN", "CORR", "CORD"]
    per += ["CNTP", "SUMP", "VMA", "VSTD", "WVMA"]
    expected = set(base) | {f"{p}{d}" for p in per for d in windows}
    assert set(feats) == expected
    for key, panel in feats.items():
        assert panel.shape == (120, 8), key
        assert np.isfinite(panel[61:]).all(), key
    np.testing.assert_allclose(feats["ROC5"][5:], delay(c, 5)[5:] / c[5:])
    assert ((feats["RSV20"][20:] >= 0) & (feats["RSV20"][20:] <= 1)).all()


def test_alpha158_lite_rejects_bad_inputs() -> None:
    o, h, lo, c, v = _ohlcv(30, 3)
    with pytest.raises(ValueError, match="same shape"):
        alpha158_lite(o, h, lo, c[:-1], v)
    with pytest.raises(ValueError, match="close must be > 0"):
        alpha158_lite(o, h, lo, -c, v)
    with pytest.raises(ValueError, match="volume"):
        alpha158_lite(o, h, lo, c, -v)
    with pytest.raises(ValueError, match="empty"):
        alpha158_lite(o, h, lo, c, v, windows=())
    with pytest.raises(ValueError, match="unique"):
        alpha158_lite(o, h, lo, c, v, windows=(5, 5))
    with pytest.raises(ValueError, match="window"):
        alpha158_lite(o, h, lo, c, v, windows=(1,))


def test_forward_returns_alignment() -> None:
    close = np.array([[100.0, 10.0], [110.0, 12.0], [121.0, 9.0], [133.1, 9.0]])
    fwd = forward_returns(close, 2)
    np.testing.assert_allclose(fwd[:2], [[0.21, -0.1], [0.21, -0.25]])
    assert np.isnan(fwd[2:]).all()
    with pytest.raises(ValueError, match="horizon"):
        forward_returns(close, 4)
    with pytest.raises(ValueError, match="horizon"):
        forward_returns(close, 0)


def _planted(seed: int, strength: float, t: int = 500, n: int = 50) -> tuple[Panel, Panel]:
    rng = np.random.default_rng(seed)
    signal = rng.standard_normal((t, n))
    fwd = strength * signal + rng.standard_normal((t, n))
    return signal, fwd


@pytest.mark.parametrize("method", ["spearman", "pearson"])
def test_planted_signal_has_positive_ic(method: str) -> None:
    signal, fwd = _planted(21, 0.1)
    ic = information_coefficient(signal, fwd, method)  # type: ignore[arg-type]
    summary = ic_summary(ic)
    assert summary.mean_ic > 0.05
    assert summary.t_stat > 3.0
    assert summary.n == 500
    assert 0.5 < summary.hit_rate <= 1.0


def test_pure_noise_has_near_zero_ic() -> None:
    signal, fwd = _planted(22, 0.0)
    summary = ic_summary(information_coefficient(signal, fwd, "spearman"))
    assert abs(summary.mean_ic) < 0.03


def test_ic_handles_sparse_rows_and_ties() -> None:
    signal = np.array([[1.0, 2.0, np.nan, 4.0], [1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0]])
    fwd = np.array([[0.1, np.nan, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1], [0.1, 0.2, 0.3, 0.4]])
    ic = information_coefficient(signal, fwd, "spearman")
    assert math.isnan(ic[0])
    assert ic[1] == pytest.approx(-1.0)
    assert math.isnan(ic[2])


def test_ic_summary_values() -> None:
    summary = ic_summary(np.array([0.1, 0.3, np.nan, -0.1]))
    assert isinstance(summary, ICSummary)
    assert summary.mean_ic == pytest.approx(0.1)
    assert summary.ic_std == pytest.approx(0.2)
    assert summary.icir == pytest.approx(0.5)
    assert summary.t_stat == pytest.approx(0.5 * math.sqrt(3))
    assert summary.hit_rate == pytest.approx(2 / 3)
    flat = ic_summary([0.2, 0.2])
    assert math.isnan(flat.icir) and math.isnan(flat.t_stat)


def test_rank_weights_and_turnover() -> None:
    sig = np.array([[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0], [4.0, 3.0, 2.0, 1.0]])
    w = rank_weights(sig)
    np.testing.assert_allclose(np.abs(w).sum(axis=1), 1.0)
    np.testing.assert_allclose(w.sum(axis=1), 0.0, atol=1e-12)
    assert turnover(sig) == pytest.approx(1.0)  # flip costs 2, then 0
    assert turnover(np.vstack([sig[0], sig[0]])) == 0.0
    nan_rows = np.array([[1.0, np.nan, np.nan], [np.nan] * 3])
    assert np.isnan(rank_weights(nan_rows)).all()
    assert math.isnan(turnover(nan_rows))


def test_quantile_spread() -> None:
    signal = np.tile(np.arange(10, dtype=float), (3, 1))
    fwd = signal / 100
    fwd[2, :8] = np.nan
    out = quantile_spread(signal, fwd, n_groups=5)
    np.testing.assert_allclose(out[:2], 0.08)
    assert math.isnan(out[2])
    planted, noisy = _planted(23, 0.5, t=200, n=40)
    assert np.nanmean(quantile_spread(planted, noisy)) > 0


def test_panel_validation_errors() -> None:
    with pytest.raises(ValueError, match="2-D"):
        ts_mean(np.ones(5), 2)
    with pytest.raises(ValueError, match="empty"):
        ts_mean(np.ones((0, 3)), 2)
    with pytest.raises(ValueError, match="infinite"):
        cs_rank(np.array([[1.0, np.inf]]))
    with pytest.raises(ValueError, match="same shape"):
        ts_corr(np.ones((5, 2)), np.ones((5, 3)), 2)


def test_parameter_validation_errors() -> None:
    x = _panel(10, 2)
    with pytest.raises(ValueError, match="integer"):
        ts_mean(x, 2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="integer"):
        ts_sum(x, True)
    with pytest.raises(ValueError, match=">= 2"):
        ts_std(x, 1)
    with pytest.raises(ValueError, match=">= 2"):
        ts_cov(x, x, 1)
    with pytest.raises(ValueError, match=">= 0"):
        delay(x, -1)
    with pytest.raises(ValueError, match=">= 1"):
        delta(x, 0)
    with pytest.raises(ValueError, match="halflife"):
        ewm(x, 0.0)
    with pytest.raises(ValueError, match="halflife"):
        ewm(x, float("nan"))
    with pytest.raises(ValueError, match="exponent"):
        signed_power(x, float("inf"))
    with pytest.raises(ValueError, match="eps"):
        safe_div(1.0, 2.0, eps=-1.0)
    with pytest.raises(ValueError, match="method"):
        information_coefficient(x, x, "kendall")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="one-dimensional"):
        ic_summary(np.ones((2, 2)))
    with pytest.raises(ValueError, match="at least 2"):
        ic_summary([0.1, np.nan])
    with pytest.raises(ValueError, match="at least 2 rows"):
        turnover(np.ones((1, 3)))
    with pytest.raises(ValueError, match="n_groups"):
        quantile_spread(x, x, n_groups=1)
