import math

import pytest

torch = pytest.importorskip("torch")

from quant_os_core.forecasting.deep_forecast import ModelSpec  # noqa: E402
from quant_os_core.forecasting.deep_zoo.attention import (  # noqa: E402
    TemporalFusionTransformer,
    TimeMixer,
    TimesNet,
    _InceptionBlock2d,
    _top_periods,
)

MODELS = [TemporalFusionTransformer, TimesNet, TimeMixer]


@pytest.fixture(autouse=True)
def _one_thread():
    # Tiny tensors: thread start-up costs far more than it saves, worst on a busy machine.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _sine_windows(n=256, lookback=16, period=10.0, noise=0.0, seed=0):
    """Windows of a sine with random phase; the target is the next value."""
    gen = torch.Generator().manual_seed(seed)
    phase = torch.rand(n, 1, generator=gen) * 2 * math.pi
    steps = torch.arange(lookback + 1, dtype=torch.float32)
    series = torch.sin(2 * math.pi * steps / period + phase)
    x = series[:, :lookback].unsqueeze(-1)
    y = series[:, lookback] + noise * torch.randn(n, generator=gen)
    return x, y


def _fit(model, x, y, steps=150, lr=1e-2, loss_fn=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(model, x, y) if loss_fn else torch.mean((model(x) - y) ** 2)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return float(torch.mean((model(x) - y) ** 2))


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize(("input_size", "lookback"), [(1, 4), (2, 7), (3, 13), (2, 20), (1, 33)])
def test_output_shape(cls, input_size, lookback):
    torch.manual_seed(0)
    model = cls(input_size, lookback)
    out = model(torch.randn(5, lookback, input_size))
    assert out.shape == (5,)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("lookback", [1, 2, 3])
def test_tiny_lookbacks_below_top_k(lookback):
    torch.manual_seed(0)
    x = torch.randn(3, lookback, 2)
    assert TemporalFusionTransformer(2, lookback)(x).shape == (3,)
    assert TimesNet(2, lookback, top_k=5)(x).shape == (3,)
    assert TimeMixer(2, lookback, down_sampling_layers=0)(x).shape == (3,)
    assert TimeMixer(2, lookback, down_sampling_layers=1 if lookback > 1 else 0)(x).shape == (3,)


def test_top_periods_caps_k_and_skips_zero_frequency():
    t = torch.arange(12, dtype=torch.float32)
    x = torch.sin(2 * math.pi * t / 4).reshape(1, 12, 1) + 5.0  # big DC offset
    periods, amps = _top_periods(x, 1)
    assert periods.tolist() == [[4]] and amps.shape == (1, 1)
    periods, _ = _top_periods(torch.randn(2, 2, 3), 9)  # T=2: one non-zero frequency
    assert periods.tolist() == [[2], [2]]


def test_fused_inception_equals_mean_of_kernels():
    torch.manual_seed(0)
    block = _InceptionBlock2d(4, 5, 3)
    x = torch.randn(2, 4, 3, 6)
    reference = torch.stack([conv(x) for conv in block.kernels], dim=-1).mean(dim=-1)
    assert torch.allclose(block(x), reference, atol=1e-5)


def test_timesnet_is_batch_independent():
    torch.manual_seed(0)
    model = TimesNet(2, 11)
    x = torch.randn(6, 11, 2)
    full = model(x)
    single = torch.stack([model(x[i : i + 1])[0] for i in range(6)])
    assert torch.allclose(full, single, atol=1e-5)


@pytest.mark.parametrize("cls", MODELS)
def test_gradients_reach_every_parameter(cls):
    torch.manual_seed(0)
    model = cls(3, 12)
    x = torch.randn(16, 12, 3)
    model(x).pow(2).mean().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_tft_quantile_gradients_reach_every_parameter():
    torch.manual_seed(0)
    q = (0.1, 0.5, 0.9)
    model = TemporalFusionTransformer(2, 6, quantiles=q)
    x, y = torch.randn(8, 6, 2), torch.randn(8)
    TemporalFusionTransformer.quantile_loss(model.forward_quantiles(x), y, q).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


@pytest.mark.parametrize("cls", MODELS)
def test_fits_noiseless_sine(cls):
    torch.manual_seed(0)
    x, y = _sine_windows(n=64)
    baseline = float(torch.mean((y - y.mean()) ** 2))
    mse = _fit(cls(1, 16), x, y)
    assert mse < 0.05 * baseline


@pytest.mark.parametrize("cls", MODELS)
def test_same_seed_same_model(cls):
    x = torch.randn(4, 9, 2)
    torch.manual_seed(7)
    a = cls(2, 9, dropout=0.1)
    torch.manual_seed(7)
    b = cls(2, 9, dropout=0.1)
    torch.manual_seed(1)
    out_a = a(x)
    torch.manual_seed(1)
    out_b = b(x)
    assert torch.equal(out_a, out_b)
    a.eval()
    assert torch.equal(a(x), a(x))


@pytest.mark.parametrize("cls", MODELS)
def test_plugs_into_model_spec(cls):
    spec = ModelSpec(cls.__name__, lambda c, lookback: cls(c, lookback))
    assert 0 < spec.parameter_count(2, 20) < 50_000


def test_tft_attention_is_causal_and_normalised():
    torch.manual_seed(0)
    model = TemporalFusionTransformer(3, 10, heads=2)
    assert model.last_attention is None and model.last_variable_weights is None
    model(torch.randn(4, 10, 3))
    attn, var_w = model.last_attention, model.last_variable_weights
    assert attn.shape == (4, 2, 10, 10)
    assert torch.all(attn.triu(1) == 0)
    assert torch.allclose(attn.sum(-1), torch.ones(4, 2, 10))
    assert var_w.shape == (4, 10, 3)
    assert torch.allclose(var_w.sum(-1), torch.ones(4, 10))
    assert not attn.requires_grad and not var_w.requires_grad


def test_tft_ignores_nothing_before_and_sees_nothing_after_window():
    torch.manual_seed(0)
    model = TemporalFusionTransformer(1, 8)
    model.eval()
    x = torch.randn(1, 8, 1)
    x2 = x.clone()
    x2[0, 0, 0] += 1.0  # earliest step still matters to the last-step output
    assert not torch.allclose(model(x), model(x2))


def test_quantile_loss_hand_example():
    pred = torch.tensor([[0.0, 1.0], [2.0, 2.0]])
    y = torch.tensor([1.0, 0.0])
    # row 1: e = (1, 0) -> (0.1*1, 0); row 2: e = (-2, -2) -> (0.9*2, 0.1*2)
    loss = TemporalFusionTransformer.quantile_loss(pred, y, (0.1, 0.9))
    assert loss.item() == pytest.approx((0.1 + 0.0 + 1.8 + 0.2) / 4)


def test_tft_quantiles_ordered_and_cover_after_training():
    torch.manual_seed(0)
    q = (0.1, 0.5, 0.9)
    x, y = _sine_windows(n=256, noise=0.3, seed=3)
    model = TemporalFusionTransformer(1, 16, quantiles=q)

    def loss_fn(m, xb, yb):
        return TemporalFusionTransformer.quantile_loss(m.forward_quantiles(xb), yb, q)

    _fit(model, x, y, steps=150, loss_fn=loss_fn)
    with torch.no_grad():
        preds = model.forward_quantiles(x)
        median = model(x)
    assert preds.shape == (256, 3)
    assert torch.all(preds[:, 0] < preds[:, 1]) and torch.all(preds[:, 1] < preds[:, 2])
    assert torch.equal(median, preds[:, 1])
    below = (y.unsqueeze(1) < preds).float().mean(0)
    assert 0.02 < below[0] < 0.25 and 0.35 < below[1] < 0.65 and 0.75 < below[2] < 0.98


def test_tft_single_median_quantile():
    model = TemporalFusionTransformer(1, 4, quantiles=(0.5,))
    x = torch.randn(2, 4, 1)
    assert model.forward_quantiles(x).shape == (2, 1)
    assert model(x).shape == (2,)


def test_tft_value_errors():
    with pytest.raises(ValueError, match="input_size"):
        TemporalFusionTransformer(0, 5)
    with pytest.raises(ValueError, match="lookback"):
        TemporalFusionTransformer(1, 0)
    with pytest.raises(ValueError, match="d_model, heads, lstm_layers"):
        TemporalFusionTransformer(1, 5, d_model=0, heads=0, lstm_layers=0)
    with pytest.raises(ValueError, match="divisible"):
        TemporalFusionTransformer(1, 5, d_model=10, heads=4)
    with pytest.raises(ValueError, match="dropout"):
        TemporalFusionTransformer(1, 5, dropout=1.0)
    with pytest.raises(ValueError, match="dropout"):
        TemporalFusionTransformer(1, 5, dropout=-0.1)
    with pytest.raises(ValueError, match="empty"):
        TemporalFusionTransformer(1, 5, quantiles=())
    with pytest.raises(ValueError, match="between"):
        TemporalFusionTransformer(1, 5, quantiles=(0.0, 0.5))
    with pytest.raises(ValueError, match="between"):
        TemporalFusionTransformer(1, 5, quantiles=(0.5, 1.0))
    with pytest.raises(ValueError, match="increasing"):
        TemporalFusionTransformer(1, 5, quantiles=(0.5, 0.5))
    with pytest.raises(ValueError, match="median"):
        TemporalFusionTransformer(1, 5, quantiles=(0.1, 0.9))
    with pytest.raises(ValueError, match="without quantiles"):
        TemporalFusionTransformer(1, 5).forward_quantiles(torch.randn(2, 5, 1))
    with pytest.raises(ValueError, match="pred must be"):
        TemporalFusionTransformer.quantile_loss(torch.zeros(3, 2), torch.zeros(3), (0.5,))
    with pytest.raises(ValueError, match="pred must be"):
        TemporalFusionTransformer.quantile_loss(torch.zeros(3), torch.zeros(3), (0.5,))
    with pytest.raises(ValueError, match="pred must be"):
        TemporalFusionTransformer.quantile_loss(torch.zeros(3, 1), torch.zeros(2), (0.5,))
    TemporalFusionTransformer(1, 5, lstm_layers=2, dropout=0.1)  # stacked LSTM path


def test_timesnet_value_errors():
    with pytest.raises(ValueError, match="input_size"):
        TimesNet(0, 5)
    with pytest.raises(ValueError, match="lookback"):
        TimesNet(1, 0)
    with pytest.raises(ValueError, match="d_model, d_ff, layers, top_k, num_kernels"):
        TimesNet(1, 5, d_model=0, d_ff=0, layers=0, top_k=0, num_kernels=0)
    with pytest.raises(ValueError, match="dropout"):
        TimesNet(1, 5, dropout=1.5)


def test_timemixer_value_errors():
    with pytest.raises(ValueError, match="input_size"):
        TimeMixer(0, 8)
    with pytest.raises(ValueError, match="lookback"):
        TimeMixer(1, 0)
    with pytest.raises(ValueError, match="d_model, d_ff, layers, moving_avg"):
        TimeMixer(1, 8, d_model=0, d_ff=0, layers=0, moving_avg=0)
    with pytest.raises(ValueError, match="down_sampling_layers"):
        TimeMixer(1, 8, down_sampling_layers=-1)
    with pytest.raises(ValueError, match="odd"):
        TimeMixer(1, 8, moving_avg=4)
    with pytest.raises(ValueError, match="2 \\*\\* down_sampling_layers"):
        TimeMixer(1, 3, down_sampling_layers=2)
    with pytest.raises(ValueError, match="dropout"):
        TimeMixer(1, 8, dropout=1.0)
    assert TimeMixer(1, 8, moving_avg=1)(torch.randn(2, 8, 1)).shape == (2,)


@pytest.mark.parametrize("cls", MODELS)
def test_wrong_window_shape_rejected(cls):
    model = cls(2, 8)
    for bad in (torch.randn(3, 8), torch.randn(3, 9, 2), torch.randn(3, 8, 1)):
        with pytest.raises(ValueError, match="expected input shaped"):
            model(bad)
