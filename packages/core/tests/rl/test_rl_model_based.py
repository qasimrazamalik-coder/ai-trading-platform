import numpy as np
import pytest

torch = pytest.importorskip("torch")

from quant_os_core.rl.env import EnvConfig, PortfolioEnv, rollout  # noqa: E402
from quant_os_core.rl.model_based import CEMPlanner, DynamicsEnsemble  # noqa: E402


@pytest.fixture(autouse=True)
def _single_thread():
    # Tiny models: one intra-op thread is faster and avoids oversubscribing shared CI cores.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _planted(t=420, feature_dim=3, n_assets=2, window=2, noise=0.001, seed=0):
    """Returns at t+1 are a fixed linear map of the feature window ending at t, plus noise."""
    rng = np.random.default_rng(seed)
    f = rng.standard_normal((t, feature_dim))
    coef = rng.standard_normal((window * feature_dim, n_assets)) * 0.01
    r = np.zeros((t, n_assets))
    for i in range(window - 1, t - 1):
        r[i + 1] = f[i - window + 1 : i + 1].reshape(-1) @ coef + noise * rng.standard_normal(
            n_assets
        )
    return f, r


def _fitted(seed=0, epochs=40):
    f, r = _planted()
    ens = DynamicsEnsemble(3, 2, 2, n_models=4, hidden=32)
    history = ens.fit(f[:340], r[:340], epochs=epochs, lr=3e-3, seed=seed)
    return ens, f, r, history


class _Stub:
    """Fixed per-asset Gaussian returns, the same for every member."""

    def __init__(self, means, variances, n_models=2, window=2, feature_dim=1):
        self.mean = np.asarray(means, dtype=float)
        self.var = np.asarray(variances, dtype=float)
        self.n_models = n_models
        self.n_assets = self.mean.size
        self.window = window
        self.feature_dim = feature_dim
        self.calls = 0
        self.windows = []

    def sample_members(self, windows):
        self.calls += 1
        self.windows.append(windows.copy())
        shape = (self.n_models, windows.shape[0], self.n_assets)
        return np.broadcast_to(self.mean, shape).copy(), np.broadcast_to(self.var, shape).copy()


def _weights(action):
    z = np.exp(action - action.max())
    return z / z.sum()


CASH3 = np.array([0.0, 0.0, 0.0, 1.0])


# ---------------------------------------------------------------- ensemble


def test_ensemble_learns_planted_linear_model():
    ens, f, r, history = _fitted()
    assert len(history) == 40
    assert history[-1] < history[0]
    idx = np.arange(340, 419)  # held-out windows ending at idx, targets idx + 1
    windows = np.stack([f[i - 1 : i + 1] for i in idx])
    mean, epistemic, aleatoric = ens.predict(windows)
    target = r[idx + 1]
    assert mean.shape == epistemic.shape == aleatoric.shape == (idx.size, 2)
    mse = ((mean - target) ** 2).mean()
    assert mse < 0.05 * (target**2).mean()
    assert (epistemic >= 0).all() and (aleatoric > 0).all()


def test_epistemic_variance_grows_off_distribution():
    ens, f, _, _ = _fitted()
    _, on, _ = ens.predict(f[100:102])
    _, off, _ = ens.predict(np.full((2, 3), 8.0))
    assert on.shape == off.shape == (2,)
    assert off.mean() > 10 * on.mean()


def test_sample_members_shapes_and_determinism():
    a, f, _, _ = _fitted(seed=3, epochs=5)
    b, _, _, _ = _fitted(seed=3, epochs=5)
    means, variances = a.sample_members(np.stack([f[:2], f[2:4], f[4:6]]))
    assert means.shape == variances.shape == (4, 3, 2)
    np.testing.assert_allclose(a.predict(f[:2])[0], b.predict(f[:2])[0])


def test_constant_columns_are_safe():
    f, r = _planted(t=60)
    f[:, 0] = 1.0
    r[:, 1] = 0.0
    ens = DynamicsEnsemble(3, 2, 2, n_models=2, hidden=8)
    ens.fit(f, r, epochs=2, seed=0, batch_size=16)
    mean, _, _ = ens.predict(f[:2])
    assert np.isfinite(mean).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"feature_dim": 0},
        {"n_assets": 0},
        {"window": 0},
        {"n_models": 0},
        {"hidden": 0},
    ],
)
def test_ensemble_rejects_bad_params(kwargs):
    params = {"feature_dim": 1, "n_assets": 1, "window": 1} | kwargs
    with pytest.raises(ValueError):
        DynamicsEnsemble(**params)


def test_fit_rejects_bad_data():
    ens = DynamicsEnsemble(3, 2, 2, n_models=2, hidden=8)
    f, r = _planted(t=30)
    bad = f.copy()
    bad[0, 0] = np.nan
    cases = [
        (f[:, 0], r, {}),  # not 2-D
        (np.zeros((0, 3)), r, {}),  # empty
        (bad, r, {}),  # not finite
        (f[:, :2], r, {}),  # wrong feature columns
        (f, r[:, :1], {}),  # wrong asset columns
        (f[:20], r, {}),  # row mismatch
        (f[:3], r[:3], {}),  # too short
        (f, r, {"epochs": 0}),
        (f, r, {"batch_size": 0}),
        (f, r, {"lr": 0.0}),
    ]
    for feats, rets, kwargs in cases:
        with pytest.raises(ValueError):
            ens.fit(feats, rets, **kwargs)


def test_predict_errors():
    ens = DynamicsEnsemble(3, 2, 2, n_models=2, hidden=8)
    with pytest.raises(RuntimeError, match="fit"):
        ens.predict(np.zeros((2, 3)))
    f, r = _planted(t=30)
    ens.fit(f, r, epochs=1)
    with pytest.raises(ValueError, match="shaped"):
        ens.predict(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="finite"):
        ens.predict(np.full((2, 3), np.inf))


# ---------------------------------------------------------------- CEM planner


def test_planner_favours_the_best_asset():
    stub = _Stub([0.01, -0.005, -0.005], [1e-6, 1e-6, 1e-6])
    planner = CEMPlanner(stub, 3, cost_bps=0.0, seed=0)
    action = planner.plan(np.zeros((2, 1)), CASH3)
    w = _weights(action)
    assert action.shape == (4,)
    assert w.argmax() == 0 and w[0] > 0.6
    assert stub.calls == planner.horizon * planner.iterations


def test_planner_respects_horizon_population_and_elites():
    stub = _Stub([0.01, 0.0], [1e-6, 1e-6])
    planner = CEMPlanner(
        stub, 2, horizon=5, population=30, elites=7, iterations=2, n_particles=3, seed=1
    )
    planner.plan(np.zeros((2, 1)), [0.0, 0.0, 1.0])
    assert stub.calls == 5 * 2
    assert stub.windows[0].shape == (30 * 3, 2, 1)  # population x particles
    assert planner.last_mean.shape == (5, 3)
    assert planner.last_elites.shape == (7, 5, 3)
    assert planner.last_scores.shape == (30,)


def test_risk_aversion_trades_mean_for_variance():
    # Asset 0: higher mean, huge variance. Asset 1: lower mean, almost no variance.
    stub = _Stub([0.02, 0.01], [0.04, 1e-8])
    kwargs = {"cost_bps": 0.0, "iterations": 6, "n_particles": 32, "seed": 2}
    neutral = _weights(
        CEMPlanner(stub, 2, risk_aversion=0.0, **kwargs).plan(np.zeros((2, 1)), [0, 0, 1])
    )
    averse = _weights(
        CEMPlanner(stub, 2, risk_aversion=50.0, **kwargs).plan(np.zeros((2, 1)), [0, 0, 1])
    )
    assert neutral[0] > neutral[1]
    assert averse[1] > averse[0]


def test_turnover_cost_keeps_current_weights():
    stub = _Stub([0.001, 0.001], [1e-8, 1e-8])
    planner = CEMPlanner(stub, 2, horizon=1, cost_bps=500.0, iterations=6, seed=3)
    w = _weights(planner.plan(np.zeros((2, 1)), [0.0, 0.0, 1.0]))
    assert w.argmax() == 2  # stays in cash


def test_warm_start_and_reset():
    stub = _Stub([0.01, -0.01], [1e-6, 1e-6])
    planner = CEMPlanner(stub, 2, horizon=3, seed=4)
    planner.plan(np.zeros((2, 1)), [0, 0, 1])
    first = planner.last_mean.copy()
    np.testing.assert_allclose(planner._warm[:2], first[1:])
    np.testing.assert_allclose(planner._warm[2], 0.0)
    planner.reset()
    assert planner._warm is None


def test_roll_features_appends_sampled_returns():
    stub = _Stub([0.5, -0.5], [0.0, 0.0], window=3, feature_dim=2)
    planner = CEMPlanner(
        stub, 2, horizon=2, population=4, elites=2, iterations=1, n_particles=1, roll_features=True
    )
    planner.plan(np.zeros((3, 2)), [0, 0, 1])
    rolled = stub.windows[1]
    np.testing.assert_allclose(rolled[:, -1], np.broadcast_to([0.5, -0.5], (4, 2)))
    np.testing.assert_allclose(rolled[:, :2], 0.0)


def test_planner_is_deterministic_with_a_seed():
    stub = _Stub([0.01, 0.0], [1e-4, 1e-4])
    a = CEMPlanner(stub, 2, seed=7).plan(np.zeros((2, 1)), [0, 0, 1])
    b = CEMPlanner(stub, 2, seed=7).plan(np.zeros((2, 1)), [0, 0, 1])
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_assets": 0},
        {"n_assets": 3},
        {"horizon": 0},
        {"iterations": 0},
        {"n_particles": 0},
        {"population": 1},
        {"elites": 0},
        {"elites": 201},
        {"cost_bps": -1.0},
        {"risk_aversion": -1.0},
        {"init_std": 0.0},
        {"min_std": -0.1},
        {"roll_features": True},
    ],
)
def test_planner_rejects_bad_params(kwargs):
    stub = _Stub([0.0, 0.0], [1e-6, 1e-6])
    params = {"n_assets": 2} | kwargs
    with pytest.raises(ValueError):
        CEMPlanner(stub, **params)


def test_plan_rejects_bad_inputs():
    planner = CEMPlanner(_Stub([0.0, 0.0], [1e-6, 1e-6]), 2)
    with pytest.raises(ValueError, match="feature_window"):
        planner.plan(np.zeros((3, 1)), [0, 0, 1])
    with pytest.raises(ValueError, match="feature_window"):
        planner.plan(np.full((2, 1), np.nan), [0, 0, 1])
    with pytest.raises(ValueError, match="current_weights"):
        planner.plan(np.zeros((2, 1)), [0, 1])
    with pytest.raises(ValueError, match="current_weights"):
        planner.plan(np.zeros((2, 1)), [0, np.nan, 1])


# ---------------------------------------------------------------- env integration


def _env_returns(t=80, n_assets=2, seed=5):
    rng = np.random.default_rng(seed)
    drift = np.array([0.002, -0.001])[:n_assets]
    return drift + 0.01 * rng.standard_normal((t, n_assets))


def test_policy_runs_a_full_rollout():
    returns = _env_returns()
    env = PortfolioEnv(returns, config=EnvConfig(window=3, random_start=False))
    ens = DynamicsEnsemble(2, 2, 3, n_models=3, hidden=16)
    ens.fit(returns[:60], returns[:60], epochs=10, seed=0)
    planner = CEMPlanner(
        ens,
        2,
        horizon=2,
        population=40,
        elites=8,
        iterations=2,
        n_particles=4,
        roll_features=True,
        seed=0,
    )
    out = rollout(env, planner.policy_for(env), seed=0)
    assert out["rewards"].shape == (80 - 3,)
    assert np.isfinite(out["values"]).all()
    assert out["final_value"] > 0


def test_policy_for_validates_env_and_obs():
    returns = _env_returns()
    stub = _Stub([0.0, 0.0], [1e-6, 1e-6], window=3, feature_dim=2)
    planner = CEMPlanner(stub, 2, population=10, elites=2, iterations=1)
    with pytest.raises(ValueError, match="match"):
        planner.policy_for(PortfolioEnv(returns, config=EnvConfig(window=4)))
    with pytest.raises(ValueError, match="match"):
        planner.policy_for(
            PortfolioEnv(returns, features=returns[:, :1], config=EnvConfig(window=3))
        )
    with pytest.raises(ValueError, match="match"):
        planner.policy_for(
            PortfolioEnv(np.hstack([returns, returns]), returns, EnvConfig(window=3))
        )
    short = EnvConfig(window=3, allow_short=True)
    with pytest.raises(ValueError, match="long-only"):
        planner.policy_for(PortfolioEnv(returns, config=short))
    policy = planner.policy_for(PortfolioEnv(returns, config=EnvConfig(window=3)))
    with pytest.raises(ValueError, match="observation"):
        policy(np.zeros(5))
    action = policy(np.r_[np.zeros(6), 0.0, 0.0, 1.0])
    assert action.shape == (3,)
