from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from quant_os_core.mcp_board_tools import ToolError
from quant_os_core.mcp_research_tools import MAX_SERIES, RESEARCH_TOOLS, ResearchTools
from quant_os_core.mcp_server import QuantOsMcp

MODERN = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientCapabilities": {},
}


def _tool(server: QuantOsMcp, name: str, **arguments: object) -> dict[str, Any]:
    params = {"name": name, "arguments": arguments, "_meta": MODERN}
    reply = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params})
    assert reply is not None and "result" in reply, reply
    return reply["result"]  # type: ignore[no-any-return]


def _json(server: QuantOsMcp, name: str, **arguments: object) -> Any:
    result = _tool(server, name, **arguments)
    assert result["isError"] is False, result
    return json.loads(result["content"][0]["text"])


@pytest.fixture
def server() -> QuantOsMcp:
    return QuantOsMcp(None)


def test_research_tools_are_listed_and_read_only(server: QuantOsMcp) -> None:
    names = {t["name"] for t in server.tools}
    assert {t["name"] for t in RESEARCH_TOOLS} <= names
    for tool in RESEARCH_TOOLS:
        assert tool["annotations"]["readOnlyHint"] is True
        assert tool["annotations"]["destructiveHint"] is False
    assert set(ResearchTools().handlers()) == {t["name"] for t in RESEARCH_TOOLS}


def test_zoo_catalog_filters(server: QuantOsMcp) -> None:
    body = _json(server, "zoo_catalog")
    assert body["summary"]["total"] == len(body["entries"])
    rl = _json(server, "zoo_catalog", family="reinforcement_learning", status="implemented")
    assert rl["entries"] and all(e["family"] == "reinforcement_learning" for e in rl["entries"])
    assert _tool(server, "zoo_catalog", status="maybe")["isError"]
    assert _tool(server, "zoo_catalog", family="astrology")["isError"]


def test_dex_quote_matches_the_contract_formula(server: QuantOsMcp) -> None:
    body = _json(
        server,
        "dex_quote_v2",
        reserve_in=100 * 10**18,
        reserve_out=200_000 * 10**6,
        amount_in=1,
        decimals_in=18,
        decimals_out=6,
        slippage_bps=50,
    )
    assert body["amount_out"] == "1974.316068"
    assert float(body["price_impact_bps"]) > 100
    assert float(body["sandwich_worst_case_loss_bps"]) >= 0
    plain = _json(server, "dex_quote_v2", reserve_in=10**18, reserve_out=10**18, amount_in=0.1)
    assert "sandwich_worst_case_loss" not in plain
    assert _tool(server, "dex_quote_v2", reserve_in=0, reserve_out=1, amount_in=1)["isError"]
    assert _tool(server, "dex_quote_v2", reserve_in=1, reserve_out=1, amount_in=-1)["isError"]
    assert _tool(server, "dex_quote_v2", reserve_in=True, reserve_out=1, amount_in=1)["isError"]


def test_monte_carlo_drawdown(server: QuantOsMcp) -> None:
    rng = np.random.default_rng(0)
    returns = (0.0005 + 0.01 * rng.standard_normal(250)).tolist()
    body = _json(server, "monte_carlo_drawdown", returns=returns, n_paths=200, seed=1)
    dd = body["max_drawdown"]
    assert body["n_paths"] == 200 and 0.0 < dd["q0.05"] <= dd["q0.5"] <= dd["q0.95"] < 1.0
    assert _tool(server, "monte_carlo_drawdown", returns=[0.01] * 5)["isError"]
    assert _tool(server, "monte_carlo_drawdown", returns=[-1.5] * 20)["isError"]
    bad_block = _tool(server, "monte_carlo_drawdown", returns=returns, mean_block=0.5)
    assert bad_block["isError"]


def test_conformal_interval(server: QuantOsMcp) -> None:
    rng = np.random.default_rng(1)
    body = _json(
        server,
        "conformal_interval",
        residuals=rng.standard_normal(500).tolist(),
        predictions=[0.0, 1.0],
        alpha=0.1,
    )
    assert body["coverage"] == pytest.approx(0.9)
    assert body["lower"][0] < 0 < body["upper"][0]
    assert body["upper"][1] - body["lower"][1] == pytest.approx(body["upper"][0] - body["lower"][0])
    assert _tool(server, "conformal_interval", residuals=[1.0] * 10, predictions=[0], alpha=2)[
        "isError"
    ]


def test_drift_check_finds_a_shift(server: QuantOsMcp) -> None:
    rng = np.random.default_rng(2)
    values = np.concatenate([rng.normal(0, 1, 500), rng.normal(3, 1, 500)]).tolist()
    for detector in ("adwin", "page_hinkley"):
        body = _json(server, "drift_check", values=values, detector=detector)
        assert body["drift_at"] and min(body["drift_at"]) >= 500
    assert _tool(server, "drift_check", values=values, detector="psychic")["isError"]


def test_compare_allocators_ranks_by_sharpe(server: QuantOsMcp) -> None:
    rng = np.random.default_rng(3)
    good = 0.001 + 0.01 * rng.standard_normal(300)
    bad = -0.0005 + 0.02 * rng.standard_normal(300)
    rows = np.column_stack([good, bad]).tolist()
    body = _json(server, "compare_allocators", returns=rows, lookback=60, rebalance_every=20)
    sharpes = [r["sharpe"] for r in body["ranking"]]
    assert sharpes == sorted(sharpes, reverse=True) and len(sharpes) == 4
    for r in body["ranking"]:
        assert sum(r["final_weights"]) <= 1.0 + 1e-6 and min(r["final_weights"]) >= 0


@pytest.mark.parametrize(
    "args",
    [
        {"returns": "nope", "lookback": 20},
        {"returns": [[1.0, 2.0], [1.0]], "lookback": 20},
        {"returns": [[0.0, 0.0]] * 30, "lookback": 5},
        {"returns": [[0.0, 0.0]] * 15, "lookback": 20},
        {"returns": [["x", 0.0]] * 30, "lookback": 20},
        {"returns": [[float("nan"), 0.0]] * 30, "lookback": 20},
        {"returns": [[0.0, 0.0]] * 30, "lookback": 20, "cost_bps": -1},
    ],
)
def test_compare_allocators_rejects_bad_input(server: QuantOsMcp, args: dict[str, Any]) -> None:
    assert _tool(server, "compare_allocators", **args)["isError"]


def test_series_limits_and_types() -> None:
    tools = ResearchTools().handlers()
    with pytest.raises(ToolError, match="non-empty list"):
        tools["drift_check"]({"values": []})
    with pytest.raises(ToolError, match="limited to"):
        tools["drift_check"]({"values": [0.0] * (MAX_SERIES + 1)})
    with pytest.raises(ToolError, match="only numbers"):
        tools["drift_check"]({"values": ["a", "b"]})
    with pytest.raises(ToolError, match="finite"):
        tools["drift_check"]({"values": [1.0, float("inf")]})
    with pytest.raises(ToolError, match="at least"):
        tools["drift_check"]({"values": [1.0]})
    with pytest.raises(ToolError, match="limited to"):
        tools["compare_allocators"]({"returns": [[0.0, 0.0]] * (MAX_SERIES + 1), "lookback": 20})


def test_library_value_errors_become_tool_errors() -> None:
    tools = ResearchTools().handlers()
    # Zero-variance sleeves make the inverse-volatility optimiser raise ValueError.
    with pytest.raises(ToolError):
        tools["compare_allocators"]({"returns": [[0.0, 0.0]] * 40, "lookback": 20})


def test_stdio_server_survives_an_oversized_integer() -> None:
    import io

    out = io.StringIO()
    line = '{"jsonrpc": "2.0", "id": ' + "9" * 5000 + "}"
    QuantOsMcp(None).serve(io.StringIO(line + "\n"), out)
    assert json.loads(out.getvalue().splitlines()[0])["error"]["code"] == -32700


def test_cpu_and_memory_caps() -> None:
    tools = ResearchTools().handlers()
    wide = [[0.001 * (i % 7), 0.002] * 10 for i in range(1500)]  # 1500 x 20 = 30k cells
    with pytest.raises(ToolError, match="rows x strategies"):
        tools["compare_allocators"]({"returns": wide, "lookback": 20})
    many = [[0.001 * (i % 5), -0.001 * (i % 3)] for i in range(600)]
    with pytest.raises(ToolError, match="rebalances"):
        tools["compare_allocators"]({"returns": many, "lookback": 10, "rebalance_every": 1})
    with pytest.raises(ToolError, match="n_paths x len"):
        tools["monte_carlo_drawdown"]({"returns": [0.001] * 5000, "n_paths": 1000})
