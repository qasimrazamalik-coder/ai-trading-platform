from __future__ import annotations

import numpy as np
import pytest

from quant_os_core.lab import (
    ALLOCATORS,
    COSTS_BPS,
    PERIODS,
    REBALANCE_DAYS,
    SCENARIOS,
    STRATEGIES,
    LabParams,
    _downsample,
    lab_grid,
    run_lab,
    synthetic_strategies,
)


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_synthetic_strategies_are_seeded_and_shaped(scenario: str) -> None:
    a = synthetic_strategies(scenario, 1)  # type: ignore[arg-type]
    b = synthetic_strategies(scenario, 1)  # type: ignore[arg-type]
    assert a.shape == (PERIODS, len(STRATEGIES)) and np.array_equal(a, b)
    assert np.isfinite(a).all() and (np.abs(a) <= 0.25).all()


def test_crash_scenario_has_a_joint_drawdown() -> None:
    r = synthetic_strategies("crash", 3)
    crash = int(PERIODS * 0.6)
    assert r[crash : crash + 15].mean() < -0.005 < r[:crash].mean() + 0.005


def test_run_lab_reports_every_allocator_sorted_by_sharpe() -> None:
    out = run_lab(LabParams("choppy", 10.0, 21, 7))
    names = [run["allocator"] for run in out["runs"]]
    assert sorted(names) == sorted(ALLOCATORS)
    sharpes = [run["sharpe"] for run in out["runs"]]
    assert sharpes == sorted(sharpes, reverse=True) and out["best"] == names[0]
    for run in out["runs"]:
        assert len(run["equity"]) <= 260 and run["equity"][0] > 0
        assert sum(run["final_weights"]) <= 1.0 + 1e-6 and min(run["final_weights"]) >= 0
        assert run["max_drawdown"] <= 0
    risk = out["drawdown_risk"]
    assert risk["q0.05"] <= risk["q0.5"] <= risk["q0.95"]
    assert out["params"] == {
        "scenario": "choppy",
        "cost_bps": 10.0,
        "rebalance_every": 21,
        "seed": 7,
    }


def test_costs_lower_returns() -> None:
    cheap = run_lab(LabParams("trending", 0.0, 5, 7))
    dear = run_lab(LabParams("trending", 30.0, 5, 7))
    by_name = {r["allocator"]: r["total_return"] for r in dear["runs"]}
    for run in cheap["runs"]:
        assert run["total_return"] >= by_name[run["allocator"]]


def test_downsample_keeps_ends() -> None:
    values = np.arange(1000, dtype=float)
    out = _downsample(values, 10)
    assert len(out) == 10 and out[0] == 0 and out[-1] == 999
    assert _downsample(np.array([1.0, 2.0])) == [1.0, 2.0]


def test_grid_covers_every_control_combination() -> None:
    grid = lab_grid()
    assert len(grid["results"]) == len(SCENARIOS) * len(COSTS_BPS) * len(REBALANCE_DAYS)
    assert "crash|30|5" in grid["results"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scenario": "sideways"},
        {"cost_bps": -1.0},
        {"cost_bps": 101.0},
        {"rebalance_every": 0},
        {"seed": -1},
    ],
)
def test_params_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        LabParams(**kwargs)  # type: ignore[arg-type]


def test_synthetic_input_validation() -> None:
    with pytest.raises(ValueError, match="scenario"):
        synthetic_strategies("sideways", 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="periods"):
        synthetic_strategies("trending", 0, periods=10)
