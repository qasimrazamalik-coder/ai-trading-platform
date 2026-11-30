from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from quant_os_core.agents.exits import Bar
from quant_os_core.desk.spec import (
    SpecRejected,
    build_strategy,
    check_imports,
    parse_spec,
    rsi,
    smoke_test,
)

T0 = datetime(2026, 1, 1, tzinfo=UTC)


def bars_from(closes: list[float]) -> list[Bar]:
    out = []
    for i, c in enumerate(closes):
        close = Decimal(str(c))
        out.append(
            Bar(T0 + timedelta(days=i), close * Decimal("1.01"), close * Decimal("0.99"), close)
        )
    return out


def spec_dict(**over: object) -> dict[str, object]:
    base: dict[str, object] = {
        "name": "breakout-20",
        "entry": {"kind": "breakout", "window": 20},
        "filters": [{"kind": "above_sma", "window": 50}],
        "stop_atr": 2.0,
        "reward_to_risk": 2,
        "confidence": 0.6,
        "invalidation": "close back below the 20-day low",
        "universe": "us_halal",
        "horizon": "1d",
    }
    base.update(over)
    return base


def test_json_floats_become_exact_decimals() -> None:
    spec = parse_spec(json.dumps(spec_dict(stop_atr=2.5)))
    assert spec.stop_atr == Decimal("2.5")
    assert spec.fingerprint().features == ("entry:breakout", "filter:above_sma")


@pytest.mark.parametrize(
    "bad",
    [
        spec_dict(stop_atr=9),  # stop too wide
        spec_dict(reward_to_risk=1),  # below the governor minimum
        spec_dict(confidence=0.95),  # overconfident
        spec_dict(leverage=2),  # unknown field
        spec_dict(entry={"kind": "short_breakout", "window": 20}),  # no shorts
        spec_dict(entry={"kind": "trend_cross", "window": 50, "fast_window": 60}),
        spec_dict(entry={"kind": "pullback", "window": 2}),  # missing threshold
        spec_dict(filters=[{"kind": "rsi_below", "window": 2}]),  # missing threshold
        spec_dict(filters=[{"kind": "max_atr_pct", "window": 14, "threshold": 2}]),  # 2 != 2%
    ],
)
def test_invalid_specs_are_rejected(bad: dict[str, object]) -> None:
    with pytest.raises(SpecRejected):
        parse_spec(bad)


def test_breakout_spec_emits_a_valid_long_plan() -> None:
    closes = [100 + i * 0.1 for i in range(60)] + [110.0]
    strategy = build_strategy(parse_spec(spec_dict()))
    plan = strategy("AAPL", bars_from(closes))
    assert plan is not None
    assert plan.stop_loss < plan.entry_price < plan.profit_target
    assert plan.reward_to_risk == Decimal(2)
    assert plan.justification.startswith("[spec:breakout-20]")


def test_filter_blocks_entry_below_trend() -> None:
    closes = [200 - i for i in range(60)] + [150.0]  # breakout of a short range, below SMA
    strategy = build_strategy(parse_spec(spec_dict(entry={"kind": "breakout", "window": 3})))
    assert strategy("AAPL", bars_from(closes)) is None


def test_too_few_bars_gives_no_plan() -> None:
    strategy = build_strategy(parse_spec(spec_dict()))
    assert strategy("AAPL", bars_from([100.0] * 10)) is None


def test_pullback_and_mean_reversion_and_cross() -> None:
    falling = [100.0] * 30 + [99, 97, 94]
    pull = build_strategy(
        parse_spec(spec_dict(entry={"kind": "pullback", "window": 2, "threshold": 10}, filters=[]))
    )
    assert pull("X", bars_from(falling)) is not None
    mr = build_strategy(
        parse_spec(
            spec_dict(entry={"kind": "mean_reversion", "window": 20, "threshold": 0.05}, filters=[])
        )
    )
    assert mr("X", bars_from(falling)) is not None
    cross_closes = [100.0] * 30 + [90.0] * 5 + [100.0, 115.0]
    cross = build_strategy(
        parse_spec(
            spec_dict(entry={"kind": "trend_cross", "window": 10, "fast_window": 3}, filters=[])
        )
    )
    assert cross("X", bars_from(cross_closes)) is not None


def test_rsi_bounds() -> None:
    up = [Decimal(i) for i in range(1, 20)]
    assert rsi(up, 14) == Decimal(100)
    down = list(reversed(up))
    assert rsi(down, 14) == Decimal(0)


def test_smoke_test_walks_every_prefix() -> None:
    closes = [100 + (i % 7) for i in range(120)]
    result = smoke_test(build_strategy(parse_spec(spec_dict(filters=[]))), {"A": bars_from(closes)})
    assert result.passed


@pytest.mark.parametrize(
    "source",
    [
        "import os",
        "from quant_os_core.execution import broker",
        "import quant_os_core.ops.alpaca_paper",
        "from urllib.request import urlopen",
        "import subprocess as sp",
        "x = eval('1')",
        "open('secrets.env')",
        "__import__('os')",
        "().__class__.__bases__",
        "from . import x",
        "from quant_os_core import execution",
        "import quant_os_core",
        "import io\nio.open('x')",
        "f = eval\nf('1')",
        "__builtins__['exec']('1')",
        "import tempfile",
        "import smtplib",
        "from decimal import *",
        "x = type('A', (), {})",
    ],
)
def test_import_guard_refuses_dangerous_code(source: str) -> None:
    assert check_imports(source)


def test_import_guard_allows_plain_strategy_code() -> None:
    source = (
        "from decimal import Decimal\n"
        "from quant_os_core.agents.trade_plan import TradePlan\n"
        "def f(x):\n    return Decimal(x)\n"
    )
    assert check_imports(source) == []
