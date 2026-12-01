"""Read-only research tools for the MCP server: model zoo, DEX quotes, Monte Carlo, conformal
intervals, drift detection and allocator comparison.

Every tool is a pure calculation on the arguments it receives. None reads state, secrets or
the network, and none can reach a broker or sign a transaction (GUARDRAILS 16, 17b). Inputs
are size-capped so a client cannot make the server burn unbounded CPU.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from typing import Any

import numpy as np

from quant_os_core.advanced.conformal import split_conformal_interval
from quant_os_core.advanced.drift import ADWIN, PageHinkley, detect_drift_points
from quant_os_core.advanced.montecarlo import (
    max_drawdown_distribution,
    stationary_block_bootstrap,
    summarize_distribution,
)
from quant_os_core.execution.amm import V2Pool, sandwich_exposure
from quant_os_core.mcp_board_tools import ToolError, decimal_arg
from quant_os_core.portfolio.allocation import (
    FractionalKelly,
    InverseVolatility,
    RiskParity,
    ThompsonAllocator,
    compare_allocators,
)
from quant_os_core.zoo import catalog, summary
from quant_os_core.zoo.catalog import FAMILIES

JSON = dict[str, Any]
MAX_SERIES = 5000
MAX_PATHS = 2000
MAX_SLEEVES = 20
MAX_CELLS = 20_000  # rows x strategies for compare_allocators
MAX_REBALANCES = 250
MAX_SIM_POINTS = 2_000_000  # n_paths x len(returns) for monte_carlo_drawdown

_READ_ONLY = {"readOnlyHint": True, "destructiveHint": False}
_NUMBERS: JSON = {"type": "array", "items": {"type": "number"}, "maxItems": MAX_SERIES}

RESEARCH_TOOLS: list[JSON] = [
    {
        "name": "zoo_catalog",
        "description": "List the platform's quant, ML, DL and RL techniques (implemented or "
        "planned) with the module that holds each. Optional filters: family, status.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "family": {"type": "string", "enum": list(FAMILIES)},
                "status": {"type": "string", "enum": ["implemented", "planned"]},
            },
        },
        "annotations": _READ_ONLY,
    },
    {
        "name": "dex_quote_v2",
        "description": "Simulate a Uniswap-v2-style swap on supplied reserves (raw units): "
        "output, price impact, fee and, with slippage_bps, the worst-case sandwich loss. Pure "
        "math; nothing is sent on-chain.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "reserve_in": {"type": "integer", "minimum": 1},
                "reserve_out": {"type": "integer", "minimum": 1},
                "amount_in": {"type": "number", "exclusiveMinimum": 0},
                "decimals_in": {"type": "integer", "minimum": 0, "maximum": 36},
                "decimals_out": {"type": "integer", "minimum": 0, "maximum": 36},
                "fee_bps": {"type": "integer", "minimum": 0, "maximum": 1000},
                "slippage_bps": {"type": "integer", "minimum": 0, "maximum": 9999},
            },
            "required": ["reserve_in", "reserve_out", "amount_in"],
        },
        "annotations": _READ_ONLY,
    },
    {
        "name": "monte_carlo_drawdown",
        "description": "Bootstrap a return series (stationary block bootstrap) and summarise "
        "the distribution of maximum drawdowns: mean and 5/50/95% quantiles.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "returns": _NUMBERS,
                "n_paths": {"type": "integer", "minimum": 10, "maximum": MAX_PATHS},
                "mean_block": {"type": "number", "minimum": 1},
                "seed": {"type": "integer"},
            },
            "required": ["returns"],
        },
        "annotations": _READ_ONLY,
    },
    {
        "name": "conformal_interval",
        "description": "Distribution-free prediction intervals: given past forecast residuals "
        "and new point forecasts, return lower/upper bounds with (1 - alpha) coverage.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "residuals": _NUMBERS,
                "predictions": _NUMBERS,
                "alpha": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
            },
            "required": ["residuals", "predictions"],
        },
        "annotations": _READ_ONLY,
    },
    {
        "name": "drift_check",
        "description": "Run a concept-drift detector (ADWIN or Page-Hinkley) over a series, "
        "e.g. a strategy's daily returns or a model's errors, and return where it fired.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "values": _NUMBERS,
                "detector": {"type": "string", "enum": ["adwin", "page_hinkley"]},
            },
            "required": ["values"],
        },
        "annotations": _READ_ONLY,
    },
    {
        "name": "compare_allocators",
        "description": "Walk-forward comparison of capital allocators (inverse volatility, "
        "risk parity, fractional Kelly, Thompson sampling) across strategy return streams "
        "(rows = periods, columns = strategies), net of turnover costs. Proposes weights "
        "only; the risk engine still decides orders.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "returns": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number"}},
                    "maxItems": MAX_SERIES,
                },
                "lookback": {"type": "integer", "minimum": 10},
                "rebalance_every": {"type": "integer", "minimum": 1},
                "cost_bps": {"type": "number", "minimum": 0},
            },
            "required": ["returns", "lookback"],
        },
        "annotations": _READ_ONLY,
    },
]


def _series(args: Mapping[str, Any], key: str, *, min_size: int = 2) -> np.ndarray:
    raw = args.get(key)
    if not isinstance(raw, list) or not raw:
        raise ToolError(f"'{key}' must be a non-empty list of numbers")
    if len(raw) > MAX_SERIES:
        raise ToolError(f"'{key}' is limited to {MAX_SERIES} values")
    try:
        values = np.asarray([float(v) for v in raw], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ToolError(f"'{key}' must contain only numbers") from exc
    if not np.isfinite(values).all():
        raise ToolError(f"'{key}' must contain only finite numbers")
    if values.size < min_size:
        raise ToolError(f"'{key}' needs at least {min_size} values")
    return values


def _int(args: Mapping[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    value = args.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ToolError(f"'{key}' must be an integer in [{lo}, {hi}]")
    return int(value)


class ResearchTools:
    """Handlers for ``RESEARCH_TOOLS``; each returns a JSON string."""

    def handlers(self) -> dict[str, Callable[[Mapping[str, Any]], str]]:
        tools: dict[str, Callable[[Mapping[str, Any]], str]] = {
            "zoo_catalog": self.zoo_catalog,
            "dex_quote_v2": self.dex_quote_v2,
            "monte_carlo_drawdown": self.monte_carlo_drawdown,
            "conformal_interval": self.conformal_interval,
            "drift_check": self.drift_check,
            "compare_allocators": self.compare_allocators,
        }
        return {name: _guard(fn) for name, fn in tools.items()}

    def zoo_catalog(self, args: Mapping[str, Any]) -> str:
        family = args.get("family")
        status = args.get("status")
        if status not in (None, "implemented", "planned"):
            raise ToolError("status must be 'implemented' or 'planned'")
        if family is not None and family not in FAMILIES:
            raise ToolError(f"unknown family; choose one of {list(FAMILIES)}")
        entries = catalog(family=family, status=status)
        return json.dumps(
            {"summary": summary(), "entries": [e.to_dict() for e in entries]}, default=str
        )

    def dex_quote_v2(self, args: Mapping[str, Any]) -> str:
        reserve_in = _int(args, "reserve_in", 0, 1, 10**40)
        reserve_out = _int(args, "reserve_out", 0, 1, 10**40)
        dec_in = _int(args, "decimals_in", 18, 0, 36)
        dec_out = _int(args, "decimals_out", 18, 0, 36)
        fee_bps = _int(args, "fee_bps", 30, 0, 1000)
        amount_in = decimal_arg(args, "amount_in")
        if amount_in <= 0:
            raise ToolError("'amount_in' must be positive")
        pool = V2Pool(reserve_in, reserve_out, dec_in, dec_out, fee_bps)
        quote = pool.quote(0, amount_in)
        body: JSON = {
            "amount_out": str(quote.amount_out),
            "execution_price": str(quote.execution_price.quantize(Decimal("1e-12"))),
            "mid_price": str(quote.mid_price.quantize(Decimal("1e-12"))),
            "price_impact_bps": str(quote.price_impact_bps.quantize(Decimal("0.01"))),
            "fee_paid": str(quote.fee_paid),
            "note": "simulation only; includes the pool fee; gas not included",
        }
        if "slippage_bps" in args:
            slip = _int(args, "slippage_bps", 0, 0, 9999)
            exposure = sandwich_exposure(pool, amount_in, slip)
            body["sandwich_worst_case_loss"] = str(exposure.extra_loss)
            body["sandwich_worst_case_loss_bps"] = str(
                exposure.extra_loss_bps.quantize(Decimal("0.01"))
            )
        return json.dumps(body)

    def monte_carlo_drawdown(self, args: Mapping[str, Any]) -> str:
        returns = _series(args, "returns", min_size=10)
        if (returns <= -1.0).any():
            raise ToolError("returns must be simple returns above -1")
        n_paths = _int(args, "n_paths", 500, 10, MAX_PATHS)
        if n_paths * returns.size > MAX_SIM_POINTS:
            raise ToolError(f"n_paths x len(returns) is limited to {MAX_SIM_POINTS}")
        seed = _int(args, "seed", 0, 0, 2**31 - 1)
        mean_block = float(args.get("mean_block", 10.0))
        if not np.isfinite(mean_block) or mean_block < 1.0:
            raise ToolError("'mean_block' must be >= 1")
        paths = stationary_block_bootstrap(returns, n_paths, mean_block=mean_block, seed=seed)
        drawdowns = max_drawdown_distribution(paths, from_returns=True)
        return json.dumps({"n_paths": n_paths, "max_drawdown": summarize_distribution(drawdowns)})

    def conformal_interval(self, args: Mapping[str, Any]) -> str:
        residuals = _series(args, "residuals", min_size=5)
        predictions = _series(args, "predictions", min_size=1)
        alpha = float(args.get("alpha", 0.1))
        if not 0.0 < alpha < 1.0:
            raise ToolError("'alpha' must be in (0, 1)")
        lower, upper = split_conformal_interval(residuals, predictions, alpha)
        return json.dumps(
            {"coverage": 1.0 - alpha, "lower": lower.tolist(), "upper": upper.tolist()}
        )

    def drift_check(self, args: Mapping[str, Any]) -> str:
        values = _series(args, "values", min_size=2)
        detector = args.get("detector", "adwin")
        factories: dict[str, Callable[[], Any]] = {"adwin": ADWIN, "page_hinkley": PageHinkley}
        if detector not in factories:
            raise ToolError("detector must be 'adwin' or 'page_hinkley'")
        points = detect_drift_points(values, factories[detector])
        return json.dumps({"detector": detector, "n": int(values.size), "drift_at": points})

    def compare_allocators(self, args: Mapping[str, Any]) -> str:
        raw = args.get("returns")
        if not isinstance(raw, list) or not raw or not all(isinstance(r, list) for r in raw):
            raise ToolError("'returns' must be a list of rows (one number per strategy)")
        if len(raw) > MAX_SERIES:
            raise ToolError(f"'returns' is limited to {MAX_SERIES} rows")
        widths = {len(r) for r in raw}
        if len(widths) != 1 or not 2 <= widths.pop() <= MAX_SLEEVES:
            raise ToolError(f"every row needs the same number of strategies (2-{MAX_SLEEVES})")
        try:
            matrix = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ToolError("'returns' must contain only numbers") from exc
        if not np.isfinite(matrix).all():
            raise ToolError("'returns' must contain only finite numbers")
        lookback = _int(args, "lookback", 0, 10, MAX_SERIES)
        every = _int(args, "rebalance_every", 21, 1, MAX_SERIES)
        cost = float(args.get("cost_bps", 10.0))
        if not np.isfinite(cost) or cost < 0:
            raise ToolError("'cost_bps' must be >= 0")
        if matrix.shape[0] <= lookback + 1:
            raise ToolError("need more rows than the lookback")
        if matrix.size > MAX_CELLS:
            raise ToolError(f"rows x strategies is limited to {MAX_CELLS}")
        if (matrix.shape[0] - lookback) / every > MAX_REBALANCES:
            raise ToolError(f"at most {MAX_REBALANCES} rebalances; raise rebalance_every")
        allocators: Sequence[Any] = (
            InverseVolatility(),
            RiskParity(),
            FractionalKelly(),
            ThompsonAllocator(seed=0),
        )
        results = compare_allocators(matrix, allocators, lookback, every, cost)
        return json.dumps(
            {
                "ranking": [
                    {
                        "allocator": r.name,
                        "sharpe": round(r.sharpe, 4),
                        "max_drawdown": round(r.max_drawdown, 4),
                        "total_turnover": round(r.total_turnover, 4),
                        "final_weights": [round(float(w), 4) for w in r.weights[-1]],
                    }
                    for r in results
                ],
                "note": "research only; weights are proposals, not orders",
            }
        )


def _guard(fn: Callable[[Mapping[str, Any]], str]) -> Callable[[Mapping[str, Any]], str]:
    """Turn library ValueErrors into tool errors the model can read."""

    def wrapped(args: Mapping[str, Any]) -> str:
        try:
            return fn(args)
        except ToolError:
            raise
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    return wrapped
