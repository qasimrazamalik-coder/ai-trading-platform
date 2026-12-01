import pytest

torch = pytest.importorskip("torch")

from quant_os_core.forecasting.deep_forecast import ModelSpec  # noqa: E402
from quant_os_core.rl.hyper import HyperNetworkForecaster  # noqa: E402

LOOKBACK = 8


@pytest.fixture(autouse=True)
def _single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _regime_task(n: int = 512, seed: int = 0):
    """Target = +mean(window) in regime 1 and -mean(window) in regime 0.

    Without the regime the best forecast is 0, so a context-free model cannot learn it.
    """

    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, LOOKBACK, 1, generator=g)
    regime = torch.randint(0, 2, (n,), generator=g)
    context = torch.nn.functional.one_hot(regime, 2).float()
    sign = regime.float() * 2.0 - 1.0
    y = sign * x.mean(dim=(1, 2))
    return x, context, y


def _fit(model, forward, y, steps: int = 300) -> None:
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(forward(), y)
        loss.backward()
        opt.step()


def _mse(prediction, y) -> float:
    with torch.no_grad():
        return float(torch.nn.functional.mse_loss(prediction, y))


def test_shapes_and_generated_weights_depend_on_context() -> None:
    torch.manual_seed(0)
    model = HyperNetworkForecaster(2, LOOKBACK, context_dim=3, hidden=5, hyper_hidden=7)
    x = torch.randn(4, LOOKBACK, 2)
    ctx = torch.randn(4, 3)
    assert model(x, ctx).shape == (4,)
    w1, b1, w2, b2 = model.generate_weights(ctx)
    assert w1.shape == (4, 5, 2 * LOOKBACK) and b1.shape == (4, 5)
    assert w2.shape == (4, 5) and b2.shape == (4,)
    assert model.n_target == 5 * 2 * LOOKBACK + 5 + 5 + 1
    other = model.generate_weights(ctx + 1.0)
    assert not torch.allclose(w1, other[0]) and not torch.allclose(w2, other[2])
    # Same context -> same weights; different contexts in one batch -> different outputs.
    same = model.generate_weights(ctx)
    assert torch.equal(w1, same[0])
    one = x[:1].expand(2, -1, -1)
    two_ctx = torch.stack([ctx[0], ctx[0] + 5.0])
    out = model(one, two_ctx)
    assert out[0] != out[1]


def test_starts_close_to_a_static_mlp() -> None:
    torch.manual_seed(1)
    model = HyperNetworkForecaster(1, LOOKBACK, context_dim=2, init_scale=0.0)
    w_a = model.generate_weights(torch.zeros(1, 2))[0]
    w_b = model.generate_weights(torch.randn(1, 2) * 10)[0]
    assert torch.equal(w_a, w_b)  # zero head weights: the bias is the shared base network


def test_learns_context_dependent_task_better_than_context_free_mlp() -> None:
    x, context, y = _regime_task(seed=0)
    x_test, context_test, y_test = _regime_task(n=256, seed=1)  # scored out of sample
    torch.manual_seed(0)
    hyper = HyperNetworkForecaster(1, LOOKBACK, context_dim=2, hidden=8, hyper_hidden=16)
    _fit(hyper, lambda: hyper(x, context), y)
    torch.manual_seed(0)
    plain = torch.nn.Sequential(
        torch.nn.Flatten(), torch.nn.Linear(LOOKBACK, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1)
    )
    _fit(plain, lambda: plain(x).squeeze(-1), y)
    hyper_mse = _mse(hyper(x_test, context_test), y_test)
    plain_mse = _mse(plain(x_test).squeeze(-1), y_test)
    assert plain_mse > 0.8 * float(y_test.var())  # no better than predicting ~0
    assert hyper_mse < 0.2 * plain_mse


def test_context_from_window_follows_plain_contract_and_trains() -> None:
    torch.manual_seed(0)
    spec = ModelSpec(
        "hyper",
        lambda c, lookback: HyperNetworkForecaster(c, lookback, 4, context_from_window=True),
    )
    model = spec.build(2, LOOKBACK)
    x = torch.randn(64, LOOKBACK, 2)
    assert model(x).shape == (64,)
    assert model.window_context(x).shape == (64, 4)
    y = x[:, -1, 0] * 0.5
    before = _mse(model(x), y)
    _fit(model, lambda: model(x), y, steps=100)
    assert _mse(model(x), y) < before
    assert model.summary.weight.grad is not None  # the summary is learned end to end


def test_determinism() -> None:
    x, context, _ = _regime_task(n=16)
    torch.manual_seed(5)
    a = HyperNetworkForecaster(1, LOOKBACK, 2)
    torch.manual_seed(5)
    b = HyperNetworkForecaster(1, LOOKBACK, 2)
    assert torch.equal(a(x, context), b(x, context))


def test_value_errors() -> None:
    with pytest.raises(ValueError, match=">= 1"):
        HyperNetworkForecaster(1, LOOKBACK, 0)
    with pytest.raises(ValueError, match="init_scale"):
        HyperNetworkForecaster(1, LOOKBACK, 2, init_scale=-1.0)
    model = HyperNetworkForecaster(1, LOOKBACK, 2)
    x = torch.randn(3, LOOKBACK, 1)
    with pytest.raises(ValueError, match="expected input"):
        model(torch.randn(3, LOOKBACK, 2), torch.zeros(3, 2))
    with pytest.raises(ValueError, match="context tensor is required"):
        model(x)
    with pytest.raises(ValueError, match="same batch size"):
        model(x, torch.zeros(2, 2))
    with pytest.raises(ValueError, match="context must be shaped"):
        model(x, torch.zeros(3, 5))
    with pytest.raises(ValueError, match="context_from_window=True"):
        model.window_context(x)
    windowed = HyperNetworkForecaster(1, LOOKBACK, 2, context_from_window=True)
    with pytest.raises(ValueError, match="pass x only"):
        windowed(x, torch.zeros(3, 2))
