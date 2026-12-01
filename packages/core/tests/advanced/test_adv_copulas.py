from __future__ import annotations

import numpy as np
import pytest

from quant_os_core.advanced.copulas import (
    GaussianCopula,
    StudentTCopula,
    empirical_tail_dependence,
    pseudo_observations,
)


def _gaussian_data(n: int, rho: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cov = np.array([[1.0, rho], [rho, 1.0]])
    return rng.multivariate_normal(np.zeros(2), cov, size=n)


def _t_data(n: int, rho: float, nu: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = _gaussian_data(n, rho, seed + 1)
    w = rng.chisquare(nu, size=(n, 1)) / nu
    return z / np.sqrt(w)


def test_pseudo_observations_ranks_and_bounds() -> None:
    u = pseudo_observations([[3.0, 1.0], [1.0, 2.0], [2.0, 2.0]])
    np.testing.assert_allclose(u[:, 0], [0.75, 0.25, 0.5])
    np.testing.assert_allclose(u[:, 1], [0.25, 0.625, 0.625])
    assert ((u > 0) & (u < 1)).all()


@pytest.mark.parametrize(
    "bad",
    [[1.0, 2.0], [[1.0, 2.0]], np.empty((3, 0)), [[1.0, np.nan], [2.0, 3.0]]],
)
def test_pseudo_observations_rejects_bad_input(bad: object) -> None:
    with pytest.raises(ValueError):
        pseudo_observations(bad)  # type: ignore[arg-type]


def test_gaussian_copula_recovers_rho() -> None:
    u = pseudo_observations(_gaussian_data(5000, 0.6, seed=7))
    cop = GaussianCopula.fit(u)
    assert cop.dim == 2
    assert abs(cop.corr[0, 1] - 0.6) < 0.05


def test_gaussian_copula_sample_and_likelihood() -> None:
    cop = GaussianCopula(np.array([[1.0, 0.6], [0.6, 1.0]]))
    u = cop.sample(4000, seed=3)
    assert u.shape == (4000, 2)
    assert ((u > 0) & (u < 1)).all()
    refit = GaussianCopula.fit(u)
    assert abs(refit.corr[0, 1] - 0.6) < 0.05
    independent = GaussianCopula(np.eye(2))
    assert independent.log_likelihood(u) == pytest.approx(0.0)
    assert cop.log_likelihood(u) > 0.0


def test_gaussian_copula_errors() -> None:
    cop = GaussianCopula(np.eye(2))
    with pytest.raises(ValueError, match="n must be"):
        cop.sample(0)
    with pytest.raises(ValueError, match="3 columns"):
        GaussianCopula(np.eye(3)).log_likelihood(cop.sample(10))
    with pytest.raises(ValueError, match="strictly inside"):
        GaussianCopula.fit([[0.0, 0.5], [0.5, 0.5]])
    with pytest.raises(ValueError, match="square"):
        GaussianCopula(np.ones((2, 3)))
    with pytest.raises(ValueError, match="symmetric"):
        GaussianCopula(np.array([[1.0, 0.2], [0.3, 1.0]]))
    with pytest.raises(ValueError, match="positive definite"):
        GaussianCopula(np.array([[1.0, 1.0], [1.0, 1.0]]))


def test_t_copula_picks_low_nu_on_t_data() -> None:
    u = pseudo_observations(_t_data(3000, 0.5, nu=3.0, seed=11))
    cop = StudentTCopula.fit(u)
    assert cop.nu <= 6.0
    assert abs(cop.corr[0, 1] - 0.5) < 0.06


def test_t_copula_tail_dependence_higher_than_gaussian_data() -> None:
    t_fit = StudentTCopula.fit(pseudo_observations(_t_data(3000, 0.5, nu=3.0, seed=11)))
    g_fit = StudentTCopula.fit(pseudo_observations(_gaussian_data(3000, 0.5, seed=12)))
    assert g_fit.nu > t_fit.nu
    assert t_fit.tail_dependence() > g_fit.tail_dependence()
    assert 0.0 < t_fit.tail_dependence() < 1.0


def test_t_copula_tail_dependence_formula() -> None:
    cop = StudentTCopula(np.array([[1.0, 0.5], [0.5, 1.0]]), nu=4.0)
    # Reference value of 2 * t_5(-sqrt(5 * 0.5 / 1.5)).
    assert cop.tail_dependence() == pytest.approx(0.2532, abs=1e-3)
    assert cop.tail_dependence(1, 0) == pytest.approx(cop.tail_dependence())


def test_t_copula_sample_round_trip_and_likelihood() -> None:
    cop = StudentTCopula(np.array([[1.0, 0.4], [0.4, 1.0]]), nu=4.0)
    u = cop.sample(3000, seed=5)
    assert u.shape == (3000, 2)
    assert ((u > 0) & (u < 1)).all()
    refit = StudentTCopula.fit(u, nu_grid=(2.0, 4.0, 8.0, 30.0))
    assert refit.nu in (2.0, 4.0, 8.0)
    gauss = GaussianCopula.fit(u)
    assert cop.log_likelihood(u) > gauss.log_likelihood(u)


def test_t_copula_errors() -> None:
    corr = np.array([[1.0, 0.3], [0.3, 1.0]])
    with pytest.raises(ValueError, match="nu must be"):
        StudentTCopula(corr, nu=0.0)
    cop = StudentTCopula(corr, nu=5.0)
    with pytest.raises(ValueError, match="n must be"):
        cop.sample(0)
    with pytest.raises(ValueError, match="distinct"):
        cop.tail_dependence(0, 0)
    with pytest.raises(ValueError, match="distinct"):
        cop.tail_dependence(0, 2)
    u = cop.sample(50)
    with pytest.raises(ValueError, match="nu_grid"):
        StudentTCopula.fit(u, nu_grid=())
    with pytest.raises(ValueError, match="nu_grid"):
        StudentTCopula.fit(u, nu_grid=(-1.0,))
    with pytest.raises(ValueError, match="3 columns"):
        StudentTCopula(np.eye(3), nu=5.0).log_likelihood(u)


def test_empirical_tail_dependence() -> None:
    comonotone = np.arange(200.0)
    assert empirical_tail_dependence(comonotone, comonotone, q=0.05) == (1.0, 1.0)
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal(20000), rng.standard_normal(20000)
    lower, upper = empirical_tail_dependence(x, y, q=0.1)
    assert lower == pytest.approx(0.1, abs=0.03)
    assert upper == pytest.approx(0.1, abs=0.03)
    t = _t_data(20000, 0.5, nu=3.0, seed=2)
    g = _gaussian_data(20000, 0.5, seed=3)
    assert (
        empirical_tail_dependence(t[:, 0], t[:, 1], 0.02)[0]
        > empirical_tail_dependence(g[:, 0], g[:, 1], 0.02)[0]
    )


def test_empirical_tail_dependence_errors() -> None:
    with pytest.raises(ValueError, match="strictly between"):
        empirical_tail_dependence([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], q=0.6)
    with pytest.raises(ValueError):
        empirical_tail_dependence([1.0, 2.0, 3.0], [1.0, 2.0], q=0.1)
    with pytest.raises(ValueError, match="too small"):
        empirical_tail_dependence([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], q=0.1)
