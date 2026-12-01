"""Strategy lab: compare capital allocators on synthetic strategy return streams.

Feeds the web terminal's Strategy lab view. ``run_lab`` is pure and bounded; ``lab_grid``
precomputes every combination of the lab's controls so the static demo (GitHub Pages) works
without a server. Synthetic data only: nothing here reads market data or sends an order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from quant_os_core.advanced.drift import ADWIN, detect_drift_points
from quant_os_core.advanced.montecarlo import (
    max_drawdown_distribution,
    stationary_block_bootstrap,
    summarize_distribution,
)
from quant_os_core.portfolio.allocation import (
    Allocator,
    DrawdownThrottle,
    FractionalKelly,
    InverseVolatility,
    RiskParity,
    ThompsonAllocator,
    compare_allocators,
)

Scenario = Literal["trending", "choppy", "crash"]
SCENARIOS: dict[str, str] = {
    "trending": "Steady trends: one strategy keeps an edge, the others drift.",
    "choppy": "Regime switches: the best strategy changes every few months.",
    "crash": "Calm, then a sharp crash that hits every strategy at once.",
}
STRATEGIES = ("Trend", "Mean reversion", "Carry", "Breakout")
ALLOCATORS = ("Inverse volatility", "Risk parity", "Fractional Kelly", "Thompson", "Throttled")
COSTS_BPS = (0, 10, 30)
REBALANCE_DAYS = (5, 21)
PERIODS = 756  # three years of daily returns
LOOKBACK = 63
MAX_POINTS = 260  # equity-curve points sent to the browser


@dataclass(frozen=True, slots=True)
class LabParams:
    scenario: Scenario = "trending"
    cost_bps: float = 10.0
    rebalance_every: int = 21
    seed: int = 7

    def __post_init__(self) -> None:
        if self.scenario not in SCENARIOS:
            raise ValueError(f"scenario must be one of {list(SCENARIOS)}")
        if not 0.0 <= self.cost_bps <= 100.0:
            raise ValueError("cost_bps must be in [0, 100]")
        if not 1 <= self.rebalance_every <= 63:
            raise ValueError("rebalance_every must be in [1, 63]")
        if not 0 <= self.seed < 2**31:
            raise ValueError("seed must be a non-negative 31-bit integer")


def synthetic_strategies(scenario: Scenario, seed: int, periods: int = PERIODS) -> np.ndarray:
    """Daily returns of four toy strategies, shape ``(periods, 4)``, for the given scenario."""
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {list(SCENARIOS)}")
    if periods < LOOKBACK + 20:
        raise ValueError(f"periods must be at least {LOOKBACK + 20}")
    rng = np.random.default_rng(seed)
    vols = np.array([0.012, 0.008, 0.005, 0.015])
    noise = rng.standard_normal((periods, 4)) * vols
    market = rng.standard_normal(periods) * 0.004
    drift = np.zeros((periods, 4))
    if scenario == "trending":
        drift[:] = [0.0007, 0.0001, 0.0002, -0.0001]
    elif scenario == "choppy":
        leader = 0
        for start in range(0, periods, 63):
            leader = int(rng.integers(0, 4)) if start else leader
            drift[start : start + 63] = -0.0001
            drift[start : start + 63, leader] = 0.0009
    else:
        drift[:] = [0.0003, 0.0002, 0.0002, 0.0003]
        crash = int(periods * 0.6)
        drift[crash : crash + 15] = [-0.012, -0.006, -0.009, -0.015]
    betas = np.array([0.6, -0.2, 0.3, 0.8])
    out: np.ndarray = drift + noise + market[:, None] * betas
    clipped: np.ndarray = np.clip(out, -0.25, 0.25)
    return clipped


def _allocators() -> list[Allocator]:
    return [
        InverseVolatility(),
        RiskParity(),
        FractionalKelly(),
        ThompsonAllocator(seed=0),
        DrawdownThrottle(RiskParity(), max_drawdown=0.15, floor=0.25),
    ]


def _downsample(values: np.ndarray, points: int = MAX_POINTS) -> list[float]:
    if values.size <= points:
        return [round(float(v), 5) for v in values]
    idx = np.linspace(0, values.size - 1, points).round().astype(int)
    return [round(float(values[i]), 5) for i in idx]


def run_lab(params: LabParams) -> dict[str, Any]:
    """Walk every allocator forward on one synthetic scenario and summarise the results."""
    returns = synthetic_strategies(params.scenario, params.seed)
    allocators = _allocators()
    results = compare_allocators(
        returns, allocators, LOOKBACK, params.rebalance_every, params.cost_bps
    )
    names = dict(zip((a.name for a in allocators), ALLOCATORS, strict=True))
    runs: list[dict[str, Any]] = []
    for result in results:
        equity = np.cumprod(1.0 + result.returns)
        runs.append(
            {
                "allocator": names[result.name],
                "sharpe": round(result.sharpe, 3),
                "max_drawdown": round(result.max_drawdown, 4),
                "total_return": round(float(equity[-1] - 1.0), 4),
                "turnover": round(result.total_turnover, 3),
                "final_weights": [round(float(w), 4) for w in result.weights[-1]],
                "equity": _downsample(equity),
            }
        )
    best = results[0]
    drift = [int(i) for i in detect_drift_points(best.returns, ADWIN)]
    paths = stationary_block_bootstrap(best.returns, 300, mean_block=10.0, seed=params.seed)
    drawdowns = summarize_distribution(max_drawdown_distribution(paths))
    return {
        "params": {
            "scenario": params.scenario,
            "cost_bps": params.cost_bps,
            "rebalance_every": params.rebalance_every,
            "seed": params.seed,
        },
        "strategies": list(STRATEGIES),
        "periods": int(best.returns.size),
        "runs": runs,
        "best": runs[0]["allocator"],
        "drift_points": drift,
        "drawdown_risk": {k: round(v, 4) for k, v in drawdowns.items()},
    }


def lab_grid(seed: int = 7) -> dict[str, Any]:
    """Every combination of the lab's controls, keyed ``scenario|cost|rebalance``."""
    grid: dict[str, Any] = {}
    for scenario in SCENARIOS:
        for cost in COSTS_BPS:
            for every in REBALANCE_DAYS:
                params = LabParams(scenario, float(cost), every, seed)  # type: ignore[arg-type]
                grid[f"{scenario}|{cost}|{every}"] = run_lab(params)
    return {
        "scenarios": SCENARIOS,
        "costs_bps": list(COSTS_BPS),
        "rebalance_days": list(REBALANCE_DAYS),
        "allocators": list(ALLOCATORS),
        "results": grid,
    }
