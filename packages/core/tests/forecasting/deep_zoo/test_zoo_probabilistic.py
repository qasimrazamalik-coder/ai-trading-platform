import math

import pytest

torch = pytest.importorskip("torch")

from quant_os_core.forecasting.deep_zoo.probabilistic import (  # noqa: E402
    BayesianMLPForecaster,
    BayesLinear,
    DeepAR,
    DiffusionForecaster,
    MCDropoutForecaster,
    NeuralODEForecaster,
)

B, L, C = 5, 8, 2

PROBABILISTIC = {
    "deepar_gauss": lambda: DeepAR(C, L, hidden=8),
    "deepar_t": lambda: DeepAR(C, L, hidden=8, layers=2, likelihood="student_t", dropout=0.1),
    "bnn": lambda: BayesianMLPForecaster(C, L, hidden=8, mc_samples=4),
    "mc_dropout": lambda: MCDropoutForecaster(C, L, hidden=8, mc_samples=4),
    "diffusion": lambda: DiffusionForecaster(C, L, hidden=8, n_steps=10, forward_samples=4),
    "diffusion_lin": lambda: DiffusionForecaster(
        C, L, hidden=8, n_steps=10, schedule="linear", forward_samples=4
    ),
}


def _gen(seed=0):
    return torch.Generator().manual_seed(seed)


def _params(model):
    return sum(p.numel() for p in model.parameters())


@pytest.mark.parametrize("name", sorted(PROBABILISTIC))
def test_probabilistic_shapes_and_gradients(name):
    torch.manual_seed(0)
    model = PROBABILISTIC[name]()
    x, y = torch.randn(B, L, C), torch.randn(B)
    model.train()
    assert model(x).shape == (B,)
    loss = model.nll(x, y)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    for pname, p in model.named_parameters():
        assert p.grad is not None and torch.any(p.grad != 0), pname
    model.eval()
    with torch.no_grad():
        assert model(x).shape == (B,)
        draws = model.sample(x, 7, generator=_gen())
        assert draws.shape == (7, B)
        assert torch.equal(draws, model.sample(x, 7, generator=_gen()))  # seeded => repeatable
        assert not torch.equal(draws, model.sample(x, 7, generator=_gen(1)))
        with pytest.raises(ValueError):
            model.sample(x, 0)
        with pytest.raises(ValueError):
            model(torch.randn(B, L + 1, C))  # wrong window


def test_default_sizes_are_small():
    counts = {
        "deepar": _params(DeepAR(2, 20)),
        "deepar_t": _params(DeepAR(2, 20, likelihood="student_t")),
        "bnn": _params(BayesianMLPForecaster(2, 20)),
        "mc_dropout": _params(MCDropoutForecaster(2, 20)),
        "diffusion": _params(DiffusionForecaster(2, 20)),
        "node": _params(NeuralODEForecaster(2, 20)),
    }
    assert all(0 < n < 50_000 for n in counts.values()), counts


def test_eval_forward_is_deterministic():
    x = torch.randn(B, L, C)
    for model in (
        BayesianMLPForecaster(C, L, hidden=8, mc_samples=4),
        MCDropoutForecaster(C, L, hidden=8, mc_samples=4),
        DiffusionForecaster(C, L, hidden=8, n_steps=5, forward_samples=3),
    ):
        model.eval()
        with torch.no_grad():
            assert torch.equal(model(x), model(x))
            assert torch.equal(model(x, generator=_gen(3)), model(x, generator=_gen(3)))


# ---------------------------------------------------------------- DeepAR


def _iid_gaussian(n, mean, std, seed=0):
    g = _gen(seed)
    return torch.randn(n, L, 1, generator=g), mean + std * torch.randn(n, generator=g)


def _fit(model, loss_fn, steps, lr):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def test_deepar_gaussian_learns_mean_and_std():
    torch.manual_seed(0)
    x, y = _iid_gaussian(256, 1.5, 0.5)
    model = DeepAR(1, L, hidden=8)
    _fit(model, lambda: model.nll(x, y), 200, 0.05)
    with torch.no_grad():
        dist = model.distribution(x)
        assert abs(float(model(x).mean()) - 1.5) < 0.2
        assert abs(float(dist.scale.mean()) - 0.5) < 0.15


def test_deepar_student_t_keeps_df_above_two():
    torch.manual_seed(0)
    x, y = _iid_gaussian(256, 0.0, 1.0)
    model = DeepAR(1, L, hidden=8, likelihood="student_t")
    _fit(model, lambda: model.nll(x, y), 100, 0.03)
    with torch.no_grad():
        dist = model.distribution(x)
        assert torch.all(dist.df > 2.0)
        std = dist.scale * torch.sqrt(dist.df / (dist.df - 2.0))
        assert 0.6 < float(std.mean()) < 1.4


def test_deepar_sample_paths():
    torch.manual_seed(0)
    model = DeepAR(1, L, hidden=8)
    x = torch.randn(3, L, 1)
    with torch.no_grad():
        paths = model.sample_paths(x, horizon=4, n_samples=6, generator=_gen())
        assert paths.shape == (6, 3, 4)
        assert torch.equal(paths, model.sample_paths(x, 4, 6, generator=_gen()))
        assert torch.isfinite(paths).all()
        assert model.sample(x, 2).shape == (2, 3)  # global RNG path
    with pytest.raises(ValueError):
        DeepAR(2, L).sample_paths(torch.randn(3, L, 2), 4, 6)
    with pytest.raises(ValueError):
        model.sample_paths(x, 0, 6)
    with pytest.raises(ValueError):
        model.sample_paths(x, 4, 0)


# ---------------------------------------------------------------- Bayesian layers


def test_bayes_linear_kl_and_modes():
    torch.manual_seed(0)
    layer = BayesLinear(4, 3, prior_std=0.5)
    assert float(layer.kl()) > 0
    with torch.no_grad():
        layer.weight_mu.zero_()
        layer.bias_mu.zero_()
        rho = math.log(math.expm1(0.5))
        layer.weight_rho.fill_(rho)
        layer.bias_rho.fill_(rho)
    assert abs(float(layer.kl())) < 1e-4  # posterior == prior
    x = torch.randn(6, 4)
    assert torch.equal(layer(x, sample=False), layer(x, sample=False))
    assert not torch.equal(layer(x), layer(x))
    assert torch.equal(layer(x, generator=_gen()), layer(x, generator=_gen()))


def test_bayesian_mlp_nll_scaling_and_spread():
    torch.manual_seed(0)
    model = BayesianMLPForecaster(C, L, hidden=8)
    x, y = torch.randn(B, L, C), torch.randn(B)
    assert float(model.kl()) > 0
    torch.manual_seed(1)
    one = model.nll(x, y, num_batches=1)
    torch.manual_seed(1)
    many = model.nll(x, y, num_batches=100)
    assert float(one) > float(many)  # KL weight shrinks with more minibatches
    with pytest.raises(ValueError):
        model.nll(x, y, num_batches=0)
    with torch.no_grad():
        assert float(model.sample(x, 200, generator=_gen()).std(0).min()) > 0


def test_mc_dropout_uncertainty():
    torch.manual_seed(0)
    model = MCDropoutForecaster(C, L, hidden=8, dropout=0.2)
    x = torch.randn(B, L, C)
    with torch.no_grad():
        mean, std = model.predict_with_uncertainty(x, 20, generator=_gen())
        assert mean.shape == (B,) and std.shape == (B,)
        assert torch.all(std > 0)
        mean2, _ = model.predict_with_uncertainty(x, 20, generator=_gen())
        assert torch.equal(mean, mean2)
    with pytest.raises(ValueError):
        model.predict_with_uncertainty(x, 1)


# ---------------------------------------------------------------- diffusion


def test_diffusion_learns_gaussian_target():
    torch.manual_seed(0)
    x, y = _iid_gaussian(256, 2.0, 0.5)
    model = DiffusionForecaster(1, L, hidden=16, n_steps=30)
    g = _gen()
    losses = _fit(model, lambda: model.nll(x, y, generator=g), 200, 0.01)
    assert sum(losses[-20:]) / 20 < 0.8 * sum(losses[:20]) / 20
    model.eval()
    with torch.no_grad():
        draws = model.sample(x[:16], 64, generator=_gen()).flatten()
    assert abs(float(draws.mean()) - 2.0) < 0.5
    assert 0.2 < float(draws.std()) < 1.0


# ---------------------------------------------------------------- neural ODE


def test_neural_ode_fits_sine_next_value():
    torch.manual_seed(0)
    t = torch.arange(260, dtype=torch.float32)
    series = torch.sin(0.3 * t)
    x = torch.stack([series[i : i + L] for i in range(250)])[:, :, None]
    y = series[L : L + 250]
    model = NeuralODEForecaster(1, L, hidden=16, ode_hidden=16, ode_steps=2)
    assert model(x).shape == (250,)
    _fit(model, lambda: torch.mean((model(x) - y) ** 2), 150, 0.01)
    with torch.no_grad():
        mse = float(torch.mean((model(x) - y) ** 2))
    baseline = float(torch.mean((y - y.mean()) ** 2))
    assert mse < 0.1 * baseline
    loss = torch.mean((model(x[:4]) - y[:4]) ** 2)
    model.zero_grad()
    loss.backward()
    assert all(p.grad is not None and torch.any(p.grad != 0) for p in model.parameters())


# ---------------------------------------------------------------- argument checks


@pytest.mark.parametrize(
    "build",
    [
        lambda: DeepAR(0, L),
        lambda: DeepAR(C, 0),
        lambda: DeepAR(C, L, hidden=0),
        lambda: DeepAR(C, L, layers=0),
        lambda: DeepAR(C, L, likelihood="laplace"),
        lambda: DeepAR(C, L, dropout=1.0),
        lambda: BayesLinear(0, 3),
        lambda: BayesLinear(3, 3, prior_std=0.0),
        lambda: BayesLinear(3, 3, init_std=-1.0),
        lambda: BayesianMLPForecaster(C, L, hidden=0),
        lambda: BayesianMLPForecaster(C, L, mc_samples=0),
        lambda: MCDropoutForecaster(C, L, layers=0),
        lambda: MCDropoutForecaster(C, L, dropout=0.0),
        lambda: MCDropoutForecaster(C, L, dropout=1.0),
        lambda: DiffusionForecaster(C, L, n_steps=1),
        lambda: DiffusionForecaster(C, L, forward_samples=0),
        lambda: DiffusionForecaster(C, L, time_dim=7),
        lambda: DiffusionForecaster(C, L, time_dim=0),
        lambda: DiffusionForecaster(C, L, schedule="sigmoid"),
        lambda: NeuralODEForecaster(C, L, ode_steps=0),
        lambda: NeuralODEForecaster(0, L),
    ],
)
def test_bad_hyper_parameters_raise(build):
    with pytest.raises(ValueError):
        build()


def test_wrong_window_shapes_raise():
    x_bad = torch.randn(B, L, C + 1)
    y = torch.randn(B)
    with pytest.raises(ValueError):
        NeuralODEForecaster(C, L)(x_bad)
    with pytest.raises(ValueError):
        DeepAR(C, L).nll(x_bad, y)
    with pytest.raises(ValueError):
        BayesianMLPForecaster(C, L).nll(x_bad, y)
    with pytest.raises(ValueError):
        BayesianMLPForecaster(C, L).sample(x_bad, 3)
    with pytest.raises(ValueError):
        MCDropoutForecaster(C, L).nll(x_bad, y)
    with pytest.raises(ValueError):
        MCDropoutForecaster(C, L).sample(x_bad, 3)
    with pytest.raises(ValueError):
        MCDropoutForecaster(C, L).predict_with_uncertainty(x_bad, 3)
    with pytest.raises(ValueError):
        DiffusionForecaster(C, L).nll(x_bad, y)
    with pytest.raises(ValueError):
        DeepAR(1, L).sample_paths(torch.randn(B, L + 1, 1), 2, 2)
    with pytest.raises(ValueError):
        DeepAR(C, L)(torch.randn(L, C))  # 2-D input
