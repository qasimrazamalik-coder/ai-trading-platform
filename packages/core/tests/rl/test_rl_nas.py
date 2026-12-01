import numpy as np
import pytest

torch = pytest.importorskip("torch")

from quant_os_core.rl.nas import (  # noqa: E402
    Architecture,
    MLPForecaster,
    SearchSpace,
    architecture_spec,
    build_mlp_forecaster,
    evaluate_architecture,
    evolutionary_nas,
    parameter_count,
    random_search_nas,
)

LOOKBACK = 6


@pytest.fixture(autouse=True)
def _single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _task(n: int = 240, seed: int = 0):
    """A nonlinear function of the window plus a little noise; train / validation split."""

    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, LOOKBACK, 1)).astype(np.float32)
    y = np.tanh(2.0 * x[:, -1, 0]) * x[:, -2, 0] + 0.05 * rng.normal(size=n)
    cut = int(0.75 * n)
    return x[:cut], y[:cut], x[cut:], y[cut:]


# ---------------------------------------------------------------- search space


def test_sample_and_mutate_stay_in_space() -> None:
    space = SearchSpace()
    rng = np.random.default_rng(0)
    for _ in range(50):
        arch = space.sample(rng)
        assert space.contains(arch)
        child = space.mutate(arch, rng)
        assert space.contains(child) and child != arch
    assert not space.contains(Architecture((7,), "relu", 0.0, 1e-3))


def test_mutate_covers_every_move_and_degenerate_space() -> None:
    space = SearchSpace(layer_counts=(0, 1, 3), widths=(4, 8))
    rng = np.random.default_rng(1)
    arch = Architecture((4,), "relu", 0.0, 1e-3)
    seen_depths, changed = set(), set()
    for _ in range(200):
        child = space.mutate(arch, rng)
        seen_depths.add(child.depth)
        for name in ("widths", "activation", "dropout", "learning_rate"):
            if getattr(child, name) != getattr(arch, name):
                changed.add(name)
    assert seen_depths == {0, 1, 3}
    assert changed == {"widths", "activation", "dropout", "learning_rate"}
    frozen = SearchSpace(
        layer_counts=(1,),
        widths=(8,),
        activations=("tanh",),
        dropouts=(0.0,),
        learning_rates=(1e-3,),
    )
    only = frozen.sample(rng)
    assert frozen.mutate(only, rng) is only
    with pytest.raises(ValueError, match="not in this search space"):
        frozen.mutate(Architecture((16,)), rng)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"widths": ()}, "at least one option"),
        ({"layer_counts": (-1,)}, ">= 0"),
        ({"widths": (0,)}, ">= 1"),
        ({"activations": ("swish",)}, "activations"),
        ({"dropouts": (1.0,)}, "dropouts"),
        ({"learning_rates": (0.0,)}, "learning rates"),
    ],
)
def test_search_space_value_errors(kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        SearchSpace(**kwargs)


# ---------------------------------------------------------------- forecaster


@pytest.mark.parametrize(
    "arch",
    [
        Architecture((16, 8), "gelu", 0.1, 1e-3),
        Architecture((), "relu", 0.0, 1e-3),
        Architecture((4,), "silu", 0.0, 1e-3),
    ],
)
def test_build_mlp_forecaster_shapes_and_param_count(arch) -> None:
    model = build_mlp_forecaster(arch, input_size=3, lookback=LOOKBACK)
    out = model(torch.randn(5, LOOKBACK, 3))
    assert out.shape == (5,)
    assert sum(p.numel() for p in model.parameters()) == parameter_count(arch, 3, LOOKBACK)
    spec = architecture_spec(arch)
    assert spec.parameter_count(3, LOOKBACK) == parameter_count(arch, 3, LOOKBACK)
    assert spec.name.startswith("MLP-") and architecture_spec(arch, "x").name == "x"
    with pytest.raises(ValueError, match="expected input"):
        model(torch.randn(5, LOOKBACK + 1, 3))


def test_forecaster_value_errors() -> None:
    with pytest.raises(ValueError, match="input_size and lookback"):
        MLPForecaster(Architecture((4,)), 0, LOOKBACK)
    with pytest.raises(ValueError, match="unknown activation"):
        MLPForecaster(Architecture((4,), "swish"), 1, LOOKBACK)
    with pytest.raises(ValueError, match="dropout"):
        MLPForecaster(Architecture((4,), dropout=1.0), 1, LOOKBACK)
    with pytest.raises(ValueError, match="widths"):
        MLPForecaster(Architecture((0,)), 1, LOOKBACK)


# ---------------------------------------------------------------- search


def test_evaluate_architecture_is_deterministic() -> None:
    data = _task()
    arch = Architecture((16,), "tanh", 0.0, 1e-2)
    model, a = evaluate_architecture(arch, *data, epochs=3, seed=4)
    _, b = evaluate_architecture(arch, *data, epochs=3, seed=4)
    assert a == b and np.isfinite(a) and isinstance(model, MLPForecaster)
    _, diverged = evaluate_architecture(
        Architecture((16,), "relu", 0.0, 1e6), *data, epochs=3, seed=0
    )
    assert diverged > a  # a silly learning rate scores badly (inf if it overflows)


def test_evolution_beats_median_random_and_respects_budget() -> None:
    data = _task()
    space = SearchSpace()
    budget = 600
    rand = random_search_nas(space, *data, n_samples=8, epochs=4, seed=0, max_params=budget)
    evo = evolutionary_nas(
        space, *data, population=4, generations=8, epochs=4, seed=0, max_params=budget
    )
    assert len(rand.history) == 8 and len(evo.history) == 4 + 8
    assert [r.step for r in evo.history] == list(range(12))
    for record in (*rand.history, *evo.history):
        assert record.n_params <= budget and space.contains(record.arch)
    median_random = float(np.median([r.val_mse for r in rand.history]))
    assert evo.best_val_mse <= median_random
    assert evo.best_val_mse == min(r.val_mse for r in evo.history)
    assert evo.best in {r.arch for r in evo.history}
    again = evolutionary_nas(
        space, *data, population=4, generations=8, epochs=4, seed=0, max_params=budget
    )
    assert again == evo  # fully deterministic for a fixed seed


def test_search_value_errors() -> None:
    data = _task(n=40)
    space = SearchSpace()
    x_tr, y_tr, x_va, y_va = data
    with pytest.raises(ValueError, match="population"):
        evolutionary_nas(space, *data, population=1)
    with pytest.raises(ValueError, match="generations"):
        evolutionary_nas(space, *data, generations=-1)
    with pytest.raises(ValueError, match="sample_size"):
        evolutionary_nas(space, *data, population=2, sample_size=3)
    with pytest.raises(ValueError, match="n_samples"):
        random_search_nas(space, *data, n_samples=0)
    with pytest.raises(ValueError, match="epochs and batch_size"):
        random_search_nas(space, *data, epochs=0)
    with pytest.raises(ValueError, match="max_params must be"):
        random_search_nas(space, *data, max_params=0)
    with pytest.raises(ValueError, match="within max_params"):
        random_search_nas(space, *data, n_samples=1, max_params=3)
    with pytest.raises(ValueError, match="same shape"):
        random_search_nas(space, x_tr, y_tr, x_va[:, :-1], y_va)
    with pytest.raises(ValueError, match="x_train"):
        random_search_nas(space, x_tr[:, :, 0], y_tr, x_va, y_va)
    with pytest.raises(ValueError, match="y_val"):
        random_search_nas(space, x_tr, y_tr, x_va, y_va[:-1])
    bad = x_tr.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        evaluate_architecture(Architecture((4,)), bad, y_tr, x_va, y_va)
    with pytest.raises(ValueError, match="epochs and batch_size"):
        evaluate_architecture(Architecture((4,)), *data, batch_size=0)
