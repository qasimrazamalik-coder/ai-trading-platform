"""Strategy-matrix challengers as paper signals: ensemble vote and volatility-filtered trend."""

import math
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from quant_os_core.agents.exits import Bar
from quant_os_core.ops.run_paper import _signal
from quant_os_core.ops.signals import EnsembleVoteSignal, VolTargetTrendSignal

T0 = datetime(2024, 1, 1, tzinfo=UTC)


def _bars(drift: float, n: int = 320, wiggle: float = 0.004, calm_tail: bool = False) -> list[Bar]:
    out, price = [], 100.0
    for i in range(n):
        amp = wiggle / 4 if calm_tail and i > n - 40 else wiggle
        price *= 1 + drift + amp * math.sin(i * 1.7)
        close = Decimal(str(round(price, 4)))
        out.append(
            Bar(T0 + timedelta(days=i), close * Decimal("1.003"), close * Decimal("0.997"), close)
        )
    return out


def test_ensemble_enters_a_steady_uptrend_with_a_valid_plan() -> None:
    bars = _bars(0.002)
    signal = EnsembleVoteSignal()
    assert signal.votes(bars) >= 3
    plan = signal("SPY", bars)
    assert plan is not None
    assert plan.stop_loss < plan.entry_price < plan.profit_target
    assert "4" in plan.justification


def test_ensemble_stays_out_of_a_downtrend_and_short_history() -> None:
    assert EnsembleVoteSignal()("SPY", _bars(-0.002)) is None
    assert EnsembleVoteSignal()("SPY", _bars(0.002, n=150)) is None


def test_vol_target_needs_an_uptrend_and_calm_volatility() -> None:
    assert VolTargetTrendSignal()("SPUS", _bars(0.001, calm_tail=True)) is not None
    assert VolTargetTrendSignal()("SPUS", _bars(-0.001, calm_tail=True)) is None


def test_vol_target_skips_turbulent_markets() -> None:
    bars = _bars(0.001)
    noisy = []
    for i, b in enumerate(bars):
        shock = Decimal("1.06") if i > len(bars) - 15 and i % 2 else Decimal("1")
        c = b.close * shock
        noisy.append(Bar(b.time, c * Decimal("1.003"), c * Decimal("0.997"), c))
    assert VolTargetTrendSignal()("SPUS", noisy) is None


def test_config_selects_the_challengers_and_rejects_unknown_signals() -> None:
    assert isinstance(_signal({"signal": "ensemble", "lookback_days": 500}), EnsembleVoteSignal)
    assert isinstance(_signal({"signal": "vol_target", "lookback_days": 500}), VolTargetTrendSignal)
    assert type(_signal({})).__name__ == "DonchianBreakout"
    with pytest.raises(ValueError, match="unknown signal"):
        _signal({"signal": "moonshot"})


def test_a_lookback_too_short_for_the_signal_is_refused_at_startup() -> None:
    for name in ("ensemble", "vol_target"):
        with pytest.raises(ValueError, match="lookback_days"):
            _signal({"signal": name})  # default 150 days is about 103 bars
