import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from quant_os_core.forecasting.deep_zoo.structured import (  # noqa: E402
    AssetGraphForecaster,
    CNN1DForecaster,
    CNN2DForecaster,
    CNN3DForecaster,
    DeepLOB,
    GraphAttentionLayer,
    GraphConvLayer,
    correlation_adjacency,
    gramian_angular_field,
    lob_mid_price_labels,
    normalize_adjacency,
)


@pytest.fixture(autouse=True)
def _one_thread():
    # Tiny models: thread start-up and contention cost far more than they save.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _fit(model, x, y, steps, lr=1e-2, loss_fn=None):
    loss_fn = loss_fn or torch.nn.functional.mse_loss
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return float(loss_fn(model(x), y))


def _sine_windows(lookback=16, n=240, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n + lookback + 1)
    series = np.sin(2 * math.pi * t / 12) + 0.02 * rng.standard_normal(t.size)
    x = np.stack([series[i : i + lookback] for i in range(n)])[..., None]
    y = series[lookback : lookback + n]
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


# ---------------------------------------------------------------- shapes


def test_single_series_shapes():
    torch.manual_seed(0)
    x = torch.randn(5, 12, 3)
    assert CNN1DForecaster(3, 12)(x).shape == (5,)
    assert CNN2DForecaster(3, 12)(x).shape == (5,)
    assert CNN2DForecaster(3, 12, kind="difference").images(x).shape == (5, 3, 12, 12)


def test_panel_shapes():
    torch.manual_seed(0)
    x = torch.randn(2, 4, 10, 3)
    for kind in ("gat", "gcn"):
        for learn in (False, True):
            model = AssetGraphForecaster(3, 10, 4, kind=kind, learn_adjacency=learn)
            assert model(x).shape == (2, 4)
    assert CNN3DForecaster(3, 10, 4)(x).shape == (2, 4)
    assert CNN3DForecaster(3, 10, 4, asset_kernel=1)(x).shape == (2, 4)


def test_deeplob_shapes_and_proba():
    torch.manual_seed(0)
    model = DeepLOB()
    x = torch.randn(3, 20, 40)
    logits = model(x)
    assert logits.shape == (3, 3)
    proba = model.predict_proba(x)
    assert proba.shape == (3, 3) and not proba.requires_grad
    assert torch.allclose(proba.sum(-1), torch.ones(3))
    assert DeepLOB(levels=5, n_classes=2)(torch.randn(2, 8, 20)).shape == (2, 2)


def test_param_counts_stay_small():
    counts = {
        "cnn1d": CNN1DForecaster(2, 32),
        "cnn2d": CNN2DForecaster(2, 32),
        "graph": AssetGraphForecaster(2, 32, 8, learn_adjacency=True),
        "cnn3d": CNN3DForecaster(2, 32, 8),
        "deeplob": DeepLOB(),
    }
    for name, model in counts.items():
        n = sum(p.numel() for p in model.parameters())
        assert n < 50_000, name


# ---------------------------------------------------------------- GAF


def test_gaf_hand_example():
    x = torch.tensor([[0.0, 1.0, 2.0]])  # scaled to [-1, 0, 1]: phi = [pi, pi/2, 0]
    gasf = gramian_angular_field(x, "summation")[0]
    gadf = gramian_angular_field(x, "difference")[0]
    expected_s = torch.tensor([[1.0, 0.0, -1.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 1.0]])
    expected_d = torch.tensor([[0.0, 1.0, 0.0], [-1.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    assert torch.allclose(gasf, expected_s, atol=1e-6)
    assert torch.allclose(gadf, expected_d, atol=1e-6)


def test_gaf_range_symmetry_and_constant_window():
    torch.manual_seed(0)
    x = torch.randn(6, 15) * 10 + 3
    gasf = gramian_angular_field(x)
    gadf = gramian_angular_field(x, "difference")
    for g in (gasf, gadf):
        assert g.shape == (6, 15, 15)
        assert g.min() >= -1 and g.max() <= 1
    assert torch.allclose(gasf, gasf.transpose(1, 2), atol=1e-6)
    assert torch.allclose(gadf, -gadf.transpose(1, 2), atol=1e-6)
    # the diagonal of GASF is cos(2 phi) = 2 s^2 - 1
    lo, hi = x.min(1, keepdim=True).values, x.max(1, keepdim=True).values
    s = 2 * (x - lo) / (hi - lo) - 1
    assert torch.allclose(torch.diagonal(gasf, dim1=1, dim2=2), 2 * s * s - 1, atol=1e-5)
    flat = gramian_angular_field(torch.full((1, 4), 7.0))
    assert torch.isfinite(flat).all() and torch.allclose(flat, -torch.ones(1, 4, 4))


# ---------------------------------------------------------------- graphs


def test_gcn_normalisation_on_tiny_graph():
    adj = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])  # path 0-1-2
    a_hat = adj + torch.eye(3)
    deg = torch.tensor([2.0, 3.0, 2.0])
    expected = a_hat / torch.sqrt(deg[:, None] * deg[None, :])
    assert torch.allclose(normalize_adjacency(adj), expected)
    assert torch.allclose(normalize_adjacency(adj.expand(2, 3, 3)), expected.expand(2, 3, 3))
    layer = GraphConvLayer(2, 2, bias=False)
    with torch.no_grad():
        layer.linear.weight.copy_(torch.eye(2))
    h = torch.arange(6, dtype=torch.float32).reshape(1, 3, 2)
    assert torch.allclose(layer(h, adj), expected @ h[0])


def test_gat_attention_rows_sum_to_one_and_respect_mask():
    torch.manual_seed(0)
    adj = torch.tensor(
        [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    )
    layer = GraphAttentionLayer(3, 5, heads=3)
    out = layer(torch.randn(2, 4, 3), adj)
    assert out.shape == (2, 4, 15)
    att = layer.last_attention
    assert att is not None and att.shape == (2, 3, 4, 4)
    assert torch.allclose(att.sum(-1), torch.ones(2, 3, 4))
    allowed = (adj != 0) | torch.eye(4, dtype=torch.bool)
    assert (att[:, :, ~allowed] == 0).all()
    assert (att[:, :, allowed] > 0).all()
    assert torch.allclose(att[:, :, 3, 3], torch.ones(2, 3))  # isolated node attends to itself


def test_gat_batched_mask_bias_and_mean_heads():
    torch.manual_seed(0)
    adj = torch.ones(2, 3, 3)
    adj[0, 0, 1] = 0
    layer = GraphAttentionLayer(4, 2, heads=2, concat=False)
    bias = torch.zeros(2, 3, 3)
    bias[:, :, 2] = 50.0  # pushes almost all attention onto node 2
    out = layer(torch.randn(2, 3, 4), adj, bias)
    assert out.shape == (2, 3, 2)
    att = layer.last_attention
    assert att[0, :, 0, 1].eq(0).all() and att[1, :, 0, 1].gt(0).all()
    assert att[..., 2].min() > 0.99
    layer(torch.randn(1, 3, 4), torch.ones(3, 3), torch.zeros(3, 3))


def test_correlation_adjacency_finds_planted_pairs():
    rng = np.random.default_rng(0)
    base = rng.standard_normal((500, 2))
    noise = 0.3 * rng.standard_normal((500, 5))
    returns = np.column_stack(
        [base[:, 0], base[:, 0] + noise[:, 0], base[:, 1], -base[:, 1] + noise[:, 1], noise[:, 2]]
    )
    adj = correlation_adjacency(returns, threshold=0.5)
    expected = np.eye(5)
    expected[0, 1] = expected[1, 0] = expected[2, 3] = expected[3, 2] = 1.0
    np.testing.assert_array_equal(adj, expected)
    constant = np.column_stack([np.ones(10), rng.standard_normal(10)])
    np.testing.assert_array_equal(correlation_adjacency(constant, 0.0), np.eye(2))
    assert correlation_adjacency(rng.standard_normal((10, 1))).shape == (1, 1)


def _neighbour_task(n_assets=6, lookback=6, batch=128, seed=0):
    rng = np.random.default_rng(seed)
    adj = np.zeros((n_assets, n_assets))
    for i in range(n_assets):
        adj[i, (i + 1) % n_assets] = adj[i, (i - 1) % n_assets] = 1.0
    x = rng.standard_normal((batch, n_assets, lookback, 1))
    last = x[:, :, -1, 0]
    y = last @ adj.T / adj.sum(1)
    return adj, torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


@pytest.mark.parametrize("kind", ["gcn", "gat"])
def test_asset_graph_learns_neighbour_mean_better_than_no_graph(kind):
    adj, x, y = _neighbour_task()
    mean_mse = float(((y - y.mean()) ** 2).mean())
    torch.manual_seed(0)
    graph = AssetGraphForecaster(1, 6, 6, adjacency=adj, kind=kind)
    torch.manual_seed(0)
    alone = AssetGraphForecaster(1, 6, 6, adjacency=np.eye(6), kind=kind)
    graph_mse = _fit(graph, x, y, 200)
    alone_mse = _fit(alone, x, y, 200)
    assert graph_mse < 0.5 * mean_mse
    assert graph_mse < 0.5 * alone_mse


def test_learned_adjacency_is_row_stochastic_and_trainable():
    torch.manual_seed(0)
    model = AssetGraphForecaster(1, 5, 4, kind="gcn", learn_adjacency=True)
    learned = model.learned_adjacency()
    assert learned is not None and learned.shape == (4, 4)
    assert torch.allclose(learned.sum(1), torch.ones(4))
    assert AssetGraphForecaster(1, 5, 4).learned_adjacency() is None
    model(torch.randn(3, 4, 5, 1)).sum().backward()
    assert model.embedding is not None and model.embedding.grad is not None


# ---------------------------------------------------------------- fitting and gradients


@pytest.mark.parametrize(
    ("build", "ratio"),
    [(lambda: CNN1DForecaster(1, 16), 0.1), (lambda: CNN2DForecaster(1, 16), 0.5)],
    ids=["1d", "2d"],
)
def test_cnns_fit_sine_next_value(build, ratio):
    x, y = _sine_windows()
    torch.manual_seed(0)
    mse = _fit(build(), x, y, 150)
    assert mse < ratio * float(y.var(unbiased=False))  # well below predicting the mean


def test_cnn1d_is_causal():
    torch.manual_seed(0)
    model = CNN1DForecaster(1, 10)
    net = model.net
    x = torch.randn(1, 10, 1)
    later = x.clone()
    later[0, -1, 0] += 5.0
    h1, h2 = net(x.transpose(1, 2)), net(later.transpose(1, 2))
    assert torch.allclose(h1[..., :-1], h2[..., :-1])  # changing step 9 leaves steps 0-8 alone


def test_cnn3d_fits_panel_task():
    _, x, y = _neighbour_task(n_assets=5, lookback=6, batch=96)
    y = x[:, :, -1, 0] * 0.5 + x[:, :, -2, 0]  # own-history target
    torch.manual_seed(0)
    mse = _fit(CNN3DForecaster(1, 6, 5), x, y, 200)
    assert mse < 0.2 * float(y.var(unbiased=False))


def test_deeplob_overfits_tiny_labelled_batch():
    torch.manual_seed(0)
    x = torch.randn(32, 16, 40)
    y = torch.randint(0, 3, (32,))
    model = DeepLOB()
    _fit(model, x, y, 150, lr=5e-3, loss_fn=torch.nn.functional.cross_entropy)
    accuracy = float((model.predict_proba(x).argmax(-1) == y).float().mean())
    assert accuracy > 0.9


def test_deeplob_is_causal_in_time():
    torch.manual_seed(0)
    model = DeepLOB(levels=2)
    x = torch.randn(1, 8, 8)
    later = x.clone()
    later[0, -1] += 3.0
    with torch.no_grad():
        a = model.across_levels(model.ask_bid(model.price_size(x.unsqueeze(1))))
        b = model.across_levels(model.ask_bid(model.price_size(later.unsqueeze(1))))
    assert torch.allclose(a[:, :, :-1], b[:, :, :-1])


def _all_models():
    return [
        (CNN1DForecaster(2, 8), torch.randn(3, 8, 2)),
        (CNN2DForecaster(2, 8), torch.randn(3, 8, 2)),
        (AssetGraphForecaster(2, 8, 3, kind="gat", learn_adjacency=True), torch.randn(3, 3, 8, 2)),
        (AssetGraphForecaster(2, 8, 3, kind="gcn", learn_adjacency=True), torch.randn(3, 3, 8, 2)),
        (CNN3DForecaster(2, 8, 3), torch.randn(3, 3, 8, 2)),
        (DeepLOB(levels=2), torch.randn(3, 8, 8)),
    ]


def test_gradients_reach_every_parameter():
    torch.manual_seed(0)
    for model, x in _all_models():
        model(x).pow(2).sum().backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), (type(model), name)
            assert p.grad.abs().sum() > 0, (type(model), name)


def test_seeded_models_are_deterministic():
    outputs = []
    for _ in range(2):
        torch.manual_seed(7)
        outputs.append([model(x).detach() for model, x in _all_models()])
    for a, b in zip(*outputs, strict=True):
        assert torch.equal(a, b)


# ---------------------------------------------------------------- labels


def test_lob_labels_hand_example():
    mid = [100.0, 101.0, 102.0, 101.0, 100.0]
    labels = lob_mid_price_labels(mid, horizon=2, threshold=0.005)
    # t0: (101+102)/2 = 101.5 -> +1.5% up; t1: 101.5 vs 101 -> +0.495% flat;
    # t2: 100.5 vs 102 -> -1.47% down; last two have no full window.
    np.testing.assert_array_equal(labels, [2, 1, 0, -1, -1])
    assert labels.dtype == np.int64
    np.testing.assert_array_equal(lob_mid_price_labels([10.0, 10.0], 1, 0.0), [1, -1])


def test_lob_labels_ignore_points_beyond_horizon():
    mid = np.array([100.0, 100.0, 100.0, 200.0, 50.0])
    a = lob_mid_price_labels(mid, horizon=2, threshold=0.01)
    b = lob_mid_price_labels(np.array([100.0, 100.0, 100.0, 200.0, 999.0]), 2, 0.01)
    assert a[0] == b[0] == 1  # t0 sees only t1 and t2


# ---------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "build",
    [
        lambda: CNN1DForecaster(0, 8),
        lambda: CNN1DForecaster(1, 0),
        lambda: CNN1DForecaster(1, 8, channels=0),
        lambda: CNN1DForecaster(1, 8, layers=0),
        lambda: CNN1DForecaster(1, 8, kernel_size=1),
        lambda: CNN2DForecaster(1, 8, pool=0),
        lambda: CNN2DForecaster(1, 8, kind="product"),
        lambda: GraphConvLayer(0, 2),
        lambda: GraphAttentionLayer(2, 2, heads=0),
        lambda: GraphAttentionLayer(2, 2, negative_slope=-0.1),
        lambda: AssetGraphForecaster(1, 8, 0),
        lambda: AssetGraphForecaster(1, 8, 3, kind="sage"),
        lambda: AssetGraphForecaster(1, 8, 3, adjacency=np.ones((2, 2))),
        lambda: AssetGraphForecaster(1, 8, 2, adjacency=[[1.0, -1.0], [0.0, 1.0]]),
        lambda: AssetGraphForecaster(1, 8, 2, adjacency=[[1.0, np.nan], [0.0, 1.0]]),
        lambda: CNN3DForecaster(1, 8, 3, time_kernel=0),
        lambda: CNN3DForecaster(1, 8, 3, asset_kernel=2),
        lambda: CNN3DForecaster(1, 8, 3, asset_kernel=0),
        lambda: DeepLOB(levels=0),
        lambda: DeepLOB(n_classes=1),
        lambda: DeepLOB(negative_slope=-1.0),
    ],
)
def test_bad_hyper_parameters_raise(build):
    with pytest.raises(ValueError):
        build()


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        CNN1DForecaster(2, 8)(torch.randn(3, 7, 2))
    with pytest.raises(ValueError):
        CNN2DForecaster(2, 8)(torch.randn(3, 8))
    with pytest.raises(ValueError):
        AssetGraphForecaster(1, 8, 3)(torch.randn(2, 4, 8, 1))
    with pytest.raises(ValueError):
        CNN3DForecaster(1, 8, 3)(torch.randn(2, 3, 8))
    with pytest.raises(ValueError):
        DeepLOB()(torch.randn(2, 10, 39))
    with pytest.raises(ValueError):
        DeepLOB()(torch.randn(2, 0, 40))
    with pytest.raises(ValueError):
        gramian_angular_field(torch.randn(2, 3), kind="product")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        gramian_angular_field(torch.randn(2, 3, 4))
    with pytest.raises(ValueError):
        normalize_adjacency(torch.ones(2, 3))
    with pytest.raises(ValueError):
        normalize_adjacency(torch.ones(3))
    with pytest.raises(ValueError):
        GraphConvLayer(2, 2)(torch.randn(3, 2), torch.ones(3, 3))
    layer = GraphAttentionLayer(2, 2)
    with pytest.raises(ValueError):
        layer(torch.randn(3, 2), torch.ones(3, 3))
    with pytest.raises(ValueError):
        layer(torch.randn(1, 3, 2), torch.ones(4, 4))
    with pytest.raises(ValueError):
        layer(torch.randn(1, 3, 2), torch.ones(3))


@pytest.mark.parametrize(
    ("returns", "threshold"),
    [
        (np.ones(10), 0.5),
        (np.ones((2, 3)), 0.5),
        (np.ones((5, 0)), 0.5),
        (np.array([[1.0, np.inf]] * 5), 0.5),
        (np.ones((5, 2)), 1.0),
        (np.ones((5, 2)), -0.1),
    ],
)
def test_correlation_adjacency_validation(returns, threshold):
    with pytest.raises(ValueError):
        correlation_adjacency(returns, threshold)


@pytest.mark.parametrize(
    ("mid", "horizon", "threshold"),
    [
        (np.ones((3, 2)), 1, 0.0),
        (np.ones(5), 0, 0.0),
        (np.ones(5), 1, -0.1),
        (np.ones(3), 3, 0.0),
        (np.array([1.0, np.nan, 1.0]), 1, 0.0),
        (np.array([1.0, 0.0, 1.0]), 1, 0.0),
    ],
)
def test_lob_labels_validation(mid, horizon, threshold):
    with pytest.raises(ValueError):
        lob_mid_price_labels(mid, horizon, threshold)
