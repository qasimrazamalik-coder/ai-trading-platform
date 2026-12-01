import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from quant_os_core.forecasting.deep_zoo.learning import (  # noqa: E402
    ContinualReport,
    ElasticWeightConsolidation,
    ExperienceReplayBuffer,
    FineTuneForecaster,
    PretrainReport,
    WindowEncoder,
    augment,
    contrastive_pretrain,
    fine_tune,
    masked_reconstruction_pretrain,
    nt_xent_loss,
    train_continual,
)

LOOKBACK = 16


def _sine(n, seed, noise=0.05, lookback=LOOKBACK):
    """Noisy sines with random phase and frequency; target is the clean next value."""
    g = torch.Generator().manual_seed(seed)
    phase = torch.rand(n, 1, generator=g) * 6.283
    freq = 0.3 + 0.5 * torch.rand(n, 1, generator=g)
    clean = torch.sin(freq * torch.arange(lookback + 1).float() + phase)
    noisy = clean + noise * torch.randn(n, lookback + 1, generator=g)
    return noisy[:, :lookback, None], clean[:, lookback]


def _encoder(seed=0, d_model=8, lookback=LOOKBACK):
    torch.manual_seed(seed)
    return WindowEncoder(1, lookback, d_model)


class _Linear(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.lin = nn.Linear(width, 1)

    def forward(self, x):
        return self.lin(x.flatten(1)).squeeze(-1)


def _linear_task(weights, seed, n=200):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, len(weights), 1, generator=g)
    return x, x.squeeze(-1) @ torch.tensor(weights)


def _params(module):
    return [p.detach().clone() for p in module.parameters()]


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


# ---------------------------------------------------------------- encoder


def test_encoder_shapes_and_causality():
    enc = _encoder(d_model=6)
    x = torch.randn(3, LOOKBACK, 1)
    assert enc(x).shape == (3, LOOKBACK, 6)
    assert enc.embed(x).shape == (3, 6)
    later = x.clone()
    later[:, -1] += 5.0  # changing the last step must not change earlier representations
    assert torch.allclose(enc(x)[:, :-1], enc(later)[:, :-1])
    assert len(enc.layers()) == 4
    with pytest.raises(ValueError):
        enc(torch.randn(3, LOOKBACK, 2))
    with pytest.raises(ValueError):
        enc(torch.randn(LOOKBACK, 1))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_size": 0},
        {"lookback": 0},
        {"d_model": 0},
        {"levels": 0},
        {"kernel_size": 1},
    ],
)
def test_encoder_rejects_bad_hyper_parameters(kwargs):
    args = {"input_size": 1, "lookback": 8, **kwargs}
    with pytest.raises(ValueError):
        WindowEncoder(**args)


# ---------------------------------------------------------------- pretraining


def test_masked_pretraining_loss_decreases_and_is_deterministic():
    x, _ = _sine(96, seed=1)
    report = masked_reconstruction_pretrain(_encoder(), x, epochs=6, batch_size=32, seed=3)
    assert isinstance(report, PretrainReport) and len(report.losses) == 6
    assert report.final_loss < 0.7 * report.losses[0]
    a = masked_reconstruction_pretrain(_encoder(), x[:32], epochs=2, batch_size=16, seed=3)
    b = masked_reconstruction_pretrain(_encoder(), x[:32], epochs=2, batch_size=16, seed=3)
    assert a.losses == b.losses


def test_contrastive_pretraining_aligns_views():
    x, _ = _sine(130, seed=2)  # 130 = 2 * 64 + 2, and 129 would leave a lone window
    enc = _encoder(d_model=16)
    report = contrastive_pretrain(enc, x, epochs=8, batch_size=64, lr=5e-3, seed=0)
    assert len(report.losses) == 8
    assert report.final_loss < report.losses[0]
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        e1 = nn.functional.normalize(enc.embed(augment(x, g)), dim=1)
        e2 = nn.functional.normalize(enc.embed(augment(x, g)), dim=1)
    same = (e1 * e2).sum(1).mean()
    other = (e1 * e2.roll(1, 0)).sum(1).mean()
    assert same > other + 0.1


def test_contrastive_skips_a_lone_last_window():
    x, _ = _sine(5, seed=3)
    report = contrastive_pretrain(_encoder(), x, epochs=2, batch_size=4)
    assert len(report.losses) == 2


def test_augment_keeps_shape_and_identity_without_noise():
    x, _ = _sine(4, seed=4)
    g = torch.Generator().manual_seed(0)
    view = augment(x, g)
    assert view.shape == x.shape and not torch.allclose(view, x)
    assert torch.allclose(augment(x, g, jitter=0.0, scale=0.0, min_crop=1.0), x, atol=1e-6)
    single = torch.randn(2, 1, 3)
    assert augment(single, g).shape == single.shape


def test_nt_xent_prefers_matching_pairs():
    z = torch.eye(4)
    good = nt_xent_loss(z, z.clone(), 0.1)
    bad = nt_xent_loss(z, z.roll(1, 0), 0.1)
    assert good < bad


def test_pretraining_rejects_bad_inputs():
    enc = _encoder()
    x, _ = _sine(8, seed=0)
    g = torch.Generator()
    bad_calls = [
        lambda: masked_reconstruction_pretrain(enc, x[:, :, 0]),
        lambda: masked_reconstruction_pretrain(enc, torch.zeros(0, LOOKBACK, 1)),
        lambda: masked_reconstruction_pretrain(enc, x[:, :8]),
        lambda: masked_reconstruction_pretrain(enc, torch.cat([x, x], dim=2)),
        lambda: masked_reconstruction_pretrain(enc, x, mask_ratio=0.0),
        lambda: masked_reconstruction_pretrain(enc, x, mask_ratio=1.0),
        lambda: masked_reconstruction_pretrain(enc, x, epochs=0),
        lambda: masked_reconstruction_pretrain(enc, x, lr=0.0),
        lambda: masked_reconstruction_pretrain(enc, x, batch_size=0),
        lambda: contrastive_pretrain(enc, x, temperature=0.0),
        lambda: contrastive_pretrain(enc, x, epochs=0),
        lambda: contrastive_pretrain(enc, x, batch_size=1),
        lambda: contrastive_pretrain(enc, x[:1]),
        lambda: augment(x, g, jitter=-0.1),
        lambda: augment(x, g, scale=-0.1),
        lambda: augment(x, g, min_crop=0.0),
        lambda: augment(x, g, min_crop=1.5),
        lambda: nt_xent_loss(torch.zeros(4), torch.zeros(4)),
        lambda: nt_xent_loss(torch.zeros(4, 2), torch.zeros(3, 2)),
        lambda: nt_xent_loss(torch.zeros(1, 2), torch.zeros(1, 2)),
        lambda: nt_xent_loss(torch.zeros(4, 2), torch.zeros(4, 2), temperature=0.0),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


# ---------------------------------------------------------------- transfer


def test_frozen_encoder_stays_put_and_unfreeze_opens_layers():
    x, y = _sine(32, seed=5)
    model = FineTuneForecaster(_encoder())
    assert model(x).shape == (32,)
    enc_before, head_before = _params(model.encoder), _params(model.head)
    losses = fine_tune(model, x, y, epochs=5, seed=0)
    assert len(losses) == 5
    assert _same(enc_before, _params(model.encoder))
    assert not _same(head_before, _params(model.head))

    model.unfreeze(1)
    trainable = [
        all(p.requires_grad for p in layer.parameters()) for layer in model.encoder.layers()
    ]
    assert trainable == [False, False, False, True]
    model.unfreeze()
    assert all(p.requires_grad for p in model.encoder.parameters())
    enc_before = _params(model.encoder)
    fine_tune(model, x, y, epochs=2, seed=0)
    assert not _same(enc_before, _params(model.encoder))

    model.freeze_encoder()
    assert not any(p.requires_grad for p in model.encoder.parameters())
    with pytest.raises(ValueError):
        model.unfreeze(0)


def test_unfrozen_model_trains_everything_and_can_read_the_last_step():
    model = FineTuneForecaster(_encoder(), freeze_encoder=False, mask_query=False)
    assert all(p.requires_grad for p in model.parameters())
    x, _ = _sine(3, seed=6)
    expected = model.head(model.encoder.embed(x)).squeeze(-1)
    assert torch.allclose(model(x), expected)


def test_masked_pretraining_transfers_to_few_label_forecasting():
    unlabeled, _ = _sine(256, seed=1)
    x_few, y_few = _sine(16, seed=2)
    x_test, y_test = _sine(400, seed=3)
    pretrained = _encoder(seed=0)
    masked_reconstruction_pretrain(pretrained, unlabeled, epochs=8, batch_size=32, seed=0)
    scores = []
    for encoder in (pretrained, _encoder(seed=0)):  # same initial weights, no pretraining
        model = FineTuneForecaster(encoder)  # frozen encoder, linear head only
        fine_tune(model, x_few, y_few, epochs=100, seed=0)
        with torch.no_grad():
            scores.append(float(nn.functional.mse_loss(model(x_test), y_test)))
    assert scores[0] < 0.6 * scores[1]


def test_fine_tune_rejects_bad_inputs():
    x, y = _sine(8, seed=0)
    model = FineTuneForecaster(_encoder())
    for call in [
        lambda: fine_tune(model, x, y[:4]),
        lambda: fine_tune(model, x, y[:, None]),
        lambda: fine_tune(model, x, y, epochs=0),
        lambda: fine_tune(model, x, y, lr=-1.0),
        lambda: fine_tune(model, x, y, batch_size=0),
    ]:
        with pytest.raises(ValueError):
            call()
    for p in model.parameters():
        p.requires_grad_(False)
    with pytest.raises(ValueError, match="no trainable"):
        fine_tune(model, x, y)


# ---------------------------------------------------------------- continual learning


def test_ewc_penalty_zero_after_consolidate_then_positive():
    x, y = _linear_task([1.0, 1.0, 0.0, 0.0], seed=0)
    model = _Linear(4)
    ewc = ElasticWeightConsolidation(model, lambda_=10.0)
    assert float(ewc.penalty().detach()) == 0.0  # nothing consolidated yet
    ewc.consolidate(x, y, n_batches=5)
    assert all(bool((f >= 0).all()) for f in ewc.fisher.values())
    assert sum(float(f.sum()) for f in ewc.fisher.values()) > 0
    assert float(ewc.penalty().detach()) == 0.0
    with torch.no_grad():
        model.lin.weight += 0.5
    assert float(ewc.penalty().detach()) > 0.0

    first = {n: f.clone() for n, f in ewc.fisher.items()}
    ewc.consolidate(x, y, loss_fn=nn.functional.l1_loss, n_batches=500)
    assert ewc.n_consolidations == 2
    assert all(bool((ewc.fisher[n] >= first[n]).all()) for n in first)  # accumulated
    assert float(ewc.penalty().detach()) == 0.0  # re-anchored to the moved weights


def test_ewc_rejects_bad_inputs():
    x, y = _linear_task([1.0, 0.0], seed=0)
    with pytest.raises(ValueError):
        ElasticWeightConsolidation(_Linear(2), lambda_=-1.0)
    ewc = ElasticWeightConsolidation(_Linear(2))
    with pytest.raises(ValueError):
        ewc.consolidate(x, y, n_batches=0)
    with pytest.raises(ValueError):
        ewc.consolidate(x, y[:3])


def test_ewc_and_replay_forget_less_than_naive():
    tasks = [
        _linear_task([1.0, 1.0, 0.0, 0.0], seed=0),
        _linear_task([1.0, -1.0, 1.0, 0.0], seed=1),
    ]
    reports = {}
    for method in ("naive", "ewc", "replay"):
        torch.manual_seed(0)
        reports[method] = train_continual(_Linear(4), tasks, method=method, epochs=30, seed=0)
    for report in reports.values():
        assert isinstance(report, ContinualReport)
        assert len(report.mse) == 2 and all(len(row) == 2 for row in report.mse)
        assert report.mse[0][0] < 0.05  # task 1 was learnt before task 2 arrived
        assert report.final == report.mse[-1]
    naive = reports["naive"].mse[1][0]
    assert reports["ewc"].mse[1][0] < 0.5 * naive
    assert reports["replay"].mse[1][0] < 0.5 * naive
    assert reports["ewc"].backward_transfer > reports["naive"].backward_transfer
    assert reports["naive"].forgetting[0] > 0


def test_continual_single_task_has_no_backward_transfer():
    report = train_continual(_Linear(2), [_linear_task([1.0, 0.0], seed=0)], epochs=2)
    assert report.forgetting == [] and report.backward_transfer == 0.0
    assert report.method == "naive"


def test_train_continual_rejects_bad_inputs():
    task = _linear_task([1.0, 0.0], seed=0)
    for call in [
        lambda: train_continual(_Linear(2), [task], method="magic"),
        lambda: train_continual(_Linear(2), []),
        lambda: train_continual(_Linear(2), [(task[0], task[1][:5])]),
        lambda: train_continual(_Linear(2), [task], epochs=0),
    ]:
        with pytest.raises(ValueError):
            call()


def test_reservoir_buffer_keeps_capacity_and_samples_from_stream():
    buffer = ExperienceReplayBuffer(capacity=10, seed=0)
    stream_x = torch.arange(100.0).reshape(100, 1, 1)
    stream_y = torch.arange(100.0)
    for start in range(0, 100, 20):
        buffer.add(stream_x[start : start + 20], stream_y[start : start + 20])
    assert len(buffer) == 10 and buffer.seen == 100
    x, y = buffer.sample(4)
    assert x.shape == (4, 1, 1) and y.shape == (4,)
    assert torch.equal(x.flatten(), y)  # pairs stay together
    assert len(set(y.tolist())) == 4  # without replacement
    assert all(0 <= v < 100 for v in y.tolist())
    assert max(buffer.sample(10)[1].tolist()) >= 10  # later items replaced early ones
    assert buffer.sample(50)[0].shape[0] == 10


def test_reservoir_buffer_rejects_bad_inputs():
    with pytest.raises(ValueError):
        ExperienceReplayBuffer(0)
    buffer = ExperienceReplayBuffer(3)
    with pytest.raises(ValueError, match="empty"):
        buffer.sample(1)
    buffer.add(torch.zeros(2, 1, 1), torch.zeros(2))
    with pytest.raises(ValueError):
        buffer.sample(0)
    with pytest.raises(ValueError):
        buffer.add(torch.zeros(2, 1, 1), torch.zeros(3))
