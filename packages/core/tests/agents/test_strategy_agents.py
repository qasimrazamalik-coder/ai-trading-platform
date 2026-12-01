from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from quant_os_core.agents.exits import Bar
from quant_os_core.agents.profit_engine import expected_edge
from quant_os_core.agents.strategy_agents import (
    AgentCrew,
    DcaAgent,
    GoldenCross,
    GridAgent,
    Rsi2Pullback,
    TurtleBreakout,
)
from quant_os_core.agents.trade_plan import TradePlan
from quant_os_core.ops.run_paper import _signal

T0 = datetime(2026, 1, 5, tzinfo=UTC)  # a Monday


def _bars(closes: list[str], step: timedelta = timedelta(days=1)) -> list[Bar]:
    return [
        Bar(T0 + step * i, Decimal(c) * Decimal("1.005"), Decimal(c) * Decimal("0.995"), Decimal(c))
        for i, c in enumerate(closes)
    ]


def _range_then(last: list[str]) -> list[Bar]:
    """60 bars swinging between 95 and 105, then the given closes."""

    swing = ["95", "100", "105", "100"] * 15
    return _bars([*swing, *last])


def test_grid_agent_buys_a_dip_through_a_level_and_targets_the_next_one() -> None:
    plan = GridAgent()("SPUS", _range_then(["100", "97"]))
    assert plan is not None and plan.justification.startswith("[grid]")
    assert plan.stop_loss < Decimal("94.6") < plan.entry_price == Decimal("97")
    assert plan.reward_to_risk >= 2 and plan.profit_target <= Decimal("105.525")  # in range


def test_grid_agent_stays_out_without_a_cross_or_below_the_range() -> None:
    agent = GridAgent()
    assert agent("SPUS", _range_then(["104", "104.5"])) is None  # upper half, no cross
    assert agent("SPUS", _range_then(["100", "90"])) is None  # broke the range
    assert agent("SPUS", _bars(["100"] * 70)) is None  # no range at all
    assert agent("SPUS", _bars(["100"] * 10)) is None  # not enough history


def test_dca_agent_buys_once_per_period_and_only_above_trend() -> None:
    agent = DcaAgent(trend_window=20)
    bars = _bars([str(100 + i) for i in range(40)])  # daily, rising
    fired = [i for i in range(21, 40) if agent("SPUS", bars[: i + 1]) is not None]
    # Periods are 7 days counted from the 1970 epoch (a Thursday): buys on days 24, 31, 38.
    assert fired == [24, 31, 38]
    falling = _bars([str(140 - i) for i in range(40)])
    assert all(agent("SPUS", falling[: i + 1]) is None for i in range(21, 40))


def _plan(target: str, confidence: str, note: str) -> TradePlan:
    return TradePlan(
        symbol="SPUS",
        entry_price=Decimal("100"),
        profit_target=Decimal(target),
        stop_loss=Decimal("95"),
        invalidation_condition="close below the stop level",
        confidence=Decimal(confidence),
        justification=note,
    )


def test_agent_crew_keeps_the_plan_with_the_best_expected_edge() -> None:
    small, big = _plan("106", "0.6", "small"), _plan("115", "0.6", "big")
    crew = AgentCrew(
        (
            ("a", lambda s, b: small),
            ("b", lambda s, b: big),
            ("c", lambda s, b: None),
        )
    )
    chosen = crew("SPUS", [])
    assert chosen is not None and chosen.justification == "[b] big"
    assert expected_edge(chosen) == expected_edge(big)
    assert AgentCrew((("c", lambda s, b: None),))("SPUS", []) is None


def test_run_paper_builds_the_crew_from_config() -> None:
    crew = _signal({"agents": ["breakout", "grid", "dca"]})
    assert isinstance(crew, AgentCrew) and [n for n, _ in crew.agents] == [
        "breakout",
        "grid",
        "dca",
    ]
    with pytest.raises(ValueError, match="unknown agents"):
        _signal({"agents": ["martingale"]})


def test_turtle_buys_a_close_above_the_55_day_high() -> None:
    flat = ["100"] * 70
    plan = TurtleBreakout()("SPUS", _bars([*flat, "103"]))
    assert plan is not None and plan.justification.startswith("[turtle]")
    assert plan.reward_to_risk == 2 and plan.entry_price == Decimal("103")
    assert TurtleBreakout()("SPUS", _bars([*flat, "100"])) is None


def test_golden_cross_fires_only_on_the_crossing_day() -> None:
    falling = [str(200 - i * 0.5) for i in range(200)]
    rising = [str(100 + i * 2) for i in range(60)]
    series = _bars([*falling, *rising])
    days = [i for i in range(205, len(series)) if GoldenCross()("SPUS", series[: i + 1])]
    assert len(days) == 1  # one cross, one plan


def test_rsi2_buys_a_sharp_dip_inside_an_uptrend_only() -> None:
    uptrend = [str(100 + i * 0.3) for i in range(220)]
    dip = _bars([*uptrend, "160", "155"])  # two sharp down days, still above the average
    plan = Rsi2Pullback()("SPUS", dip)
    assert plan is not None and plan.justification.startswith("[rsi2]")
    assert plan.reward_to_risk == Decimal("1.5")
    downtrend = [str(300 - i * 0.3) for i in range(220)]
    assert Rsi2Pullback()("SPUS", _bars([*downtrend, "230", "225"])) is None


def test_run_paper_knows_the_traders_strategies() -> None:
    crew = _signal({"agents": ["turtle", "golden_cross", "rsi2"]})
    assert [n for n, _ in crew.agents] == ["turtle", "golden_cross", "rsi2"]
