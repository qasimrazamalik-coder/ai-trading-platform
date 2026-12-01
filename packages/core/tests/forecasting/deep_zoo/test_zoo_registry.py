from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from quant_os_core.forecasting.deep_zoo.probabilistic import DeepAR  # noqa: E402
from quant_os_core.forecasting.deep_zoo.registry import train_nll, zoo_specs  # noqa: E402


@pytest.fixture(autouse=True)
def _one_thread() -> object:
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_every_spec_builds_and_follows_the_contract() -> None:
    torch.manual_seed(0)
    x = torch.randn(3, 16, 2)
    names = set()
    for spec in zoo_specs():
        model = spec.build(2, 16)
        model.eval()
        with torch.no_grad():
            out = model(x)
        assert out.shape == (3,), spec.name
        assert torch.isfinite(out).all(), spec.name
        assert spec.parameter_count(2, 16) < 50_000, spec.name
        names.add(spec.name)
    assert len(names) == len(zoo_specs()) >= 14


def test_named_subset_keeps_order_and_rejects_unknown() -> None:
    assert [s.name for s in zoo_specs(["KAN", "TFT"])] == ["KAN", "TFT"]
    with pytest.raises(ValueError, match="unknown zoo models"):
        zoo_specs(["GPT-9"])


def test_train_nll_lowers_the_proper_loss() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((256, 8, 1)).astype(np.float32)
    y = (0.8 * x[:, -1, 0] + 0.1 * rng.standard_normal(256)).astype(np.float32)
    model = DeepAR(1, 8, hidden=8)
    history = train_nll(model, x, y, epochs=15, batch_size=64, seed=0)
    assert len(history) == 15 and history[-1] < history[0]
    assert not model.training


def test_train_nll_validates_inputs() -> None:
    plain = torch.nn.Linear(2, 1)
    with pytest.raises(ValueError, match="no nll"):
        train_nll(plain, np.zeros((4, 3, 2)), np.zeros(4))
    model = DeepAR(1, 8, hidden=4)
    with pytest.raises(ValueError, match="epochs"):
        train_nll(model, np.zeros((4, 8, 1)), np.zeros(4), epochs=0)
    with pytest.raises(ValueError, match="x must be"):
        train_nll(model, np.zeros((4, 8)), np.zeros(4))
