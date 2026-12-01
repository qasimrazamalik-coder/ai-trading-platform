import math

import pytest

torch = pytest.importorskip("torch")

from quant_os_core.forecasting.deep_zoo.mlp import (  # noqa: E402
    KANForecaster,
    KANLayer,
    MixtureOfExperts,
    MultiTaskForecaster,
    NHiTS,
    UncertaintyWeightedLoss,
    _cv_squared,
)

LOOKBACK = 12


@pytest.fixture(autouse=True)
def _single_thread():
    # Tiny models: one intra-op thread is faster and avoids oversubscribing shared CI cores.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _sine_task(n=160, lookback=LOOKBACK, input_size=1):
    t = torch.arange(n + lookback, dtype=torch.float32)
    s = torch.sin(0.3 * t)
    x = torch.stack([s[i : i + lookback] for i in range(n)]).unsqueeze(-1)
    if input_size == 2:
        x = torch.cat([x, x.abs()], dim=-1)
    y = s[lookback : lookback + n]
    return x, y


def _builders():
    return {
        "nhits": lambda c, lb: NHiTS(c, lb, pool_kernels=(2, 1), downsample=(2, 1)),
        "nhits_h3": lambda c, lb: NHiTS(c, lb, horizon=3, pool_kernels=(2, 1), downsample=(2, 1)),
        "kan": lambda c, lb: KANForecaster(c, lb),
        "moe": lambda c, lb: MixtureOfExperts(c, lb),
        "multitask": lambda c, lb: MultiTaskForecaster(c, lb),
    }


@pytest.mark.parametrize("name", list(_builders()))
@pytest.mark.parametrize(("input_size", "lookback"), [(1, 4), (2, 12), (3, 20)])
def test_output_shapes(name, input_size, lookback):
    torch.manual_seed(0)
    model = _builders()[name](input_size, lookback)
    out = model(torch.randn(5, lookback, input_size))
    assert out.shape == (5,)
    assert out.dtype == torch.float32


@pytest.mark.parametrize("name", list(_builders()))
def test_defaults_are_small(name):
    model = _builders()[name](2, 20)
    assert sum(p.numel() for p in model.parameters()) < 50_000


@pytest.mark.parametrize("name", list(_builders()))
def test_rejects_wrong_window(name):
    model = _builders()[name](2, 8)
    for bad in (torch.randn(4, 9, 2), torch.randn(4, 8, 3), torch.randn(8, 2)):
        with pytest.raises(ValueError, match="expected input shaped"):
            model(bad)


@pytest.mark.parametrize("name", ["nhits", "nhits_h3", "kan", "multitask"])
def test_gradients_reach_every_parameter(name):
    torch.manual_seed(0)
    model = _builders()[name](2, LOOKBACK)
    x = torch.randn(16, LOOKBACK, 2)
    if name == "multitask":
        model.forward_all(x).pow(2).sum().backward()
    elif name == "nhits_h3":
        model.forecast_horizon(x).pow(2).sum().backward()
    else:
        model(x).pow(2).sum().backward()
    unused = set()
    if name.startswith("nhits"):  # the last block's backcast feeds no later block
        unused = {
            f"blocks.{len(model.blocks) - 1}.backcast.weight",
            f"blocks.{len(model.blocks) - 1}.backcast.bias",
        }
    for pname, param in model.named_parameters():
        if pname in unused:
            assert param.grad is None
            continue
        assert param.grad is not None, pname
        assert param.grad.abs().sum() > 0, pname


def test_moe_gradients_reach_gate_noise_and_selected_experts():
    torch.manual_seed(0)
    model = MixtureOfExperts(2, LOOKBACK, n_experts=4, top_k=2)
    model.train()
    x = torch.randn(32, LOOKBACK, 2)
    (model(x).pow(2).mean() + model.aux_loss).backward()
    for module in (model.encoder, model.gate, model.noise):
        for param in module.parameters():
            assert param.grad is not None and param.grad.abs().sum() > 0
    used = (model.last_gate > 0).any(0)
    assert used.sum() >= 2
    for i, expert in enumerate(model.experts):
        grads = [p.grad for p in expert.parameters()]
        if used[i]:
            assert all(g is not None and g.abs().sum() > 0 for g in grads)


def _fit(model, x, y, steps=150, lr=1e-2, extra=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.mean((model(x) - y) ** 2)
        if extra is not None:
            loss = loss + extra(model)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return float(torch.mean((model(x) - y) ** 2))


@pytest.mark.parametrize("name", ["nhits", "kan", "moe", "multitask"])
def test_fits_noiseless_sine_next_value(name):
    torch.manual_seed(0)
    x, y = _sine_task()
    model = _builders()[name](1, LOOKBACK)
    extra = None
    if name == "moe":

        def extra(m):
            return m.aux_loss

    elif name == "kan":

        def extra(m):
            return 1e-4 * m.regularization_loss()

    mse = _fit(model, x, y, extra=extra)
    baseline = float(torch.var(y, unbiased=False))
    assert mse < 0.05 * baseline


def test_nhits_horizon_forecast_shape_and_step_one():
    torch.manual_seed(0)
    model = NHiTS(2, 16, horizon=5)
    x = torch.randn(3, 16, 2)
    full = model.forecast_horizon(x)
    assert full.shape == (3, 5)
    assert torch.allclose(model(x), full[:, 0])


def test_nhits_one_step_forecast_head_has_one_coefficient():
    model = NHiTS(1, 8)
    assert all(block.n_fore == 1 for block in model.blocks)
    assert [block.n_back for block in model.blocks] == [2, 4, 8]


def test_kan_layer_fits_sine():
    torch.manual_seed(0)
    layer = KANLayer(1, 1, grid_size=12, grid_range=(-math.pi, math.pi), layer_norm=False)
    x = torch.linspace(-math.pi, math.pi, 200).unsqueeze(-1)
    y = torch.sin(x)
    opt = torch.optim.Adam(layer.parameters(), lr=0.05)
    for _ in range(300):
        opt.zero_grad()
        loss = torch.mean((layer(x) - y) ** 2)
        loss.backward()
        opt.step()
    with torch.no_grad():
        assert float(torch.mean((layer(x) - y) ** 2)) < 1e-3


def test_kan_basis_shape_and_regularization():
    layer = KANLayer(3, 2, grid_size=5)
    assert layer.basis(torch.randn(4, 3)).shape == (4, 3, 5)
    assert layer(torch.randn(4, 3)).shape == (4, 2)
    expected = layer.spline_weight.abs().mean()
    assert torch.allclose(layer.regularization_loss(), expected)
    model = KANForecaster(2, 6, hidden=(4, 3))
    assert len(model.layers) == 3
    reg = model.regularization_loss()
    assert reg.dim() == 0 and reg > 0
    reg.backward()
    assert all(layer.spline_weight.grad is not None for layer in model.layers)


def test_moe_gate_rows_sum_to_one_and_top1_is_one_hot():
    torch.manual_seed(0)
    x = torch.randn(20, LOOKBACK, 2)
    model = MixtureOfExperts(2, LOOKBACK, n_experts=4, top_k=2)
    model(x)
    assert model.last_gate.shape == (20, 4)
    assert torch.allclose(model.last_gate.sum(1), torch.ones(20))
    assert torch.all((model.last_gate > 0).sum(1) == 2)
    top1 = MixtureOfExperts(2, LOOKBACK, n_experts=4, top_k=1)
    for mode in (top1.train, top1.eval):
        mode()
        top1(x)
        assert torch.all((top1.last_gate > 0).sum(1) == 1)
        assert torch.allclose(top1.last_gate.sum(1), torch.ones(20))


def test_moe_aux_loss_minimal_for_uniform_gate():
    torch.manual_seed(0)
    x = torch.randn(20, LOOKBACK, 2)
    model = MixtureOfExperts(2, LOOKBACK, n_experts=4, top_k=4)
    model.eval()
    with torch.no_grad():
        model.gate.weight.zero_()
    model(x)
    assert torch.allclose(model.last_gate, torch.full((20, 4), 0.25))
    assert float(model.aux_loss.detach()) == pytest.approx(0.0, abs=1e-8)
    with torch.no_grad():
        model.gate.weight.normal_(std=3.0)
    model(x)
    assert float(model.aux_loss.detach()) > 1e-4


def test_moe_noisy_load_estimator_and_noiseless_mode():
    torch.manual_seed(0)
    x = torch.randn(20, LOOKBACK, 2)
    noisy = MixtureOfExperts(2, LOOKBACK, top_k=2)
    noisy.train()
    noisy(x)
    assert noisy.aux_loss.requires_grad and float(noisy.aux_loss.detach()) >= 0
    plain = MixtureOfExperts(2, LOOKBACK, top_k=2, noisy=False)
    plain.train()
    a = plain(x)
    b = plain(x)
    assert torch.equal(a, b)  # no noise: deterministic even in training mode


def test_cv_squared():
    assert float(_cv_squared(torch.tensor([2.0, 2.0, 2.0]))) == 0.0
    assert float(_cv_squared(torch.tensor([5.0]))) == 0.0
    assert float(_cv_squared(torch.tensor([1.0, 3.0]))) == pytest.approx(0.25)


def test_multitask_forward_all_and_task_zero():
    torch.manual_seed(0)
    model = MultiTaskForecaster(2, 8, n_tasks=3)
    x = torch.randn(4, 8, 2)
    all_tasks = model.forward_all(x)
    assert all_tasks.shape == (4, 3)
    assert torch.allclose(model(x), all_tasks[:, 0])


def test_uncertainty_weighting_downweights_noisier_task():
    torch.manual_seed(0)
    x, y = _sine_task()
    targets = torch.stack([y, y + 0.7 * torch.randn_like(y)], dim=1)
    model = MultiTaskForecaster(1, LOOKBACK, n_tasks=2)
    weighting = UncertaintyWeightedLoss(2)
    opt = torch.optim.Adam([*model.parameters(), *weighting.parameters()], lr=2e-2)
    for _ in range(150):
        opt.zero_grad()
        per_task = ((model.forward_all(x) - targets) ** 2).mean(0)
        weighting(per_task).backward()
        opt.step()
    weights = weighting.weights
    assert weights[1] < weights[0]
    assert not weights.requires_grad


def test_uncertainty_loss_optimum_is_log_loss():
    weighting = UncertaintyWeightedLoss(2)
    losses = torch.tensor([0.1, 1.0])
    assert float(weighting(losses).detach()) == pytest.approx(1.1)
    opt = torch.optim.Adam(weighting.parameters(), lr=0.05)
    for _ in range(400):
        opt.zero_grad()
        weighting(losses).backward()
        opt.step()
    assert torch.allclose(weighting.log_vars.detach(), losses.log(), atol=0.05)


@pytest.mark.parametrize("name", list(_builders()))
def test_deterministic_with_same_seed(name):
    x = torch.randn(6, LOOKBACK, 2, generator=torch.Generator().manual_seed(1))
    outs = []
    for _ in range(2):
        torch.manual_seed(42)
        model = _builders()[name](2, LOOKBACK)
        model.train()
        outs.append(model(x))
    assert torch.equal(outs[0], outs[1])


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: NHiTS(0, 8), "must be >= 1"),
        (lambda: NHiTS(1, 0), "must be >= 1"),
        (lambda: NHiTS(1, 8, horizon=0), "must be >= 1"),
        (lambda: NHiTS(1, 8, blocks_per_stack=0), "must be >= 1"),
        (lambda: NHiTS(1, 8, hidden=0), "must be >= 1"),
        (lambda: NHiTS(1, 8, layers=0), "must be >= 1"),
        (lambda: NHiTS(1, 8, pool_kernels=(), downsample=()), "same length"),
        (lambda: NHiTS(1, 8, pool_kernels=(2, 1), downsample=(1,)), "same length"),
        (lambda: NHiTS(1, 8, pool_kernels=(0,), downsample=(1,)), "pool kernels"),
        (lambda: NHiTS(1, 8, pool_kernels=(1,), downsample=(0,)), "pool kernels"),
        (lambda: NHiTS(1, 4, pool_kernels=(5,), downsample=(1,)), "pool kernels"),
        (lambda: KANLayer(0, 1), "in_features and out_features"),
        (lambda: KANLayer(2, 0), "in_features and out_features"),
        (lambda: KANLayer(2, 1, grid_size=1), "grid_size"),
        (lambda: KANLayer(2, 1, grid_range=(1.0, 1.0)), "grid_range"),
        (lambda: KANLayer(1, 1), "layer_norm"),
        (lambda: KANForecaster(0, 4), "hidden width"),
        (lambda: KANForecaster(1, 0), "hidden width"),
        (lambda: KANForecaster(1, 4, hidden=(4, 0)), "hidden width"),
        (lambda: MixtureOfExperts(0, 4), "must be >= 1"),
        (lambda: MixtureOfExperts(1, 4, n_experts=0), "must be >= 1"),
        (lambda: MixtureOfExperts(1, 4, expert_hidden=0), "must be >= 1"),
        (lambda: MixtureOfExperts(1, 4, n_experts=3, top_k=4), "top_k"),
        (lambda: MixtureOfExperts(1, 4, top_k=0), "top_k"),
        (lambda: MixtureOfExperts(1, 4, importance_weight=-1.0), "weight"),
        (lambda: MixtureOfExperts(1, 4, load_weight=-1.0), "weight"),
        (lambda: MultiTaskForecaster(1, 4, n_tasks=0), "must be >= 1"),
        (lambda: MultiTaskForecaster(1, 4, hidden=0), "must be >= 1"),
        (lambda: UncertaintyWeightedLoss(0), "n_tasks"),
    ],
)
def test_bad_hyper_parameters_raise(build, match):
    with pytest.raises(ValueError, match=match):
        build()


def test_uncertainty_loss_rejects_wrong_shape():
    with pytest.raises(ValueError, match="per-task losses"):
        UncertaintyWeightedLoss(2)(torch.tensor([1.0, 2.0, 3.0]))
