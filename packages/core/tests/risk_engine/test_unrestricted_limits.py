"""Unrestricted-mode risk limits: leverage setting, ceiling, notional cap, marked equity."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from quant_os_core.backtesting.models import OrderSide, OrderStatus
from quant_os_core.events import OrderIntent, Side
from quant_os_core.execution.contracts import load_contracts
from quant_os_core.execution.models import BrokerOrderRequest
from quant_os_core.execution.sim_derivatives import SimDerivativesBroker
from quant_os_core.instruments import InstrumentId
from quant_os_core.ops import run_paper
from quant_os_core.ops.settings_store import BY_KEY, SettingsError, SettingsStore
from quant_os_core.risk_engine import (
    RiskAction,
    RiskContext,
    RiskEngine,
    RiskPosition,
)
from quant_os_core.risk_engine.models import (
    MAX_LEVERAGE_CEILING,
    UNRESTRICTED_DEFAULT_LEVERAGE,
    unrestricted_risk_limits,
)
from quant_os_core.shariah import halal_risk_limits

SEED = Path(__file__).resolve().parents[4] / "config" / "contracts.json"
T0 = datetime(2026, 11, 24, 15, tzinfo=UTC)
KEY = "unrestricted.max_leverage"


def _config(mode: str = "unrestricted", **extra: Any) -> dict[str, Any]:
    return {"shariah_mode": mode, **extra}


def test_default_leverage_two() -> None:
    assert Decimal("2.0") == UNRESTRICTED_DEFAULT_LEVERAGE
    assert Decimal("5.0") == MAX_LEVERAGE_CEILING
    assert BY_KEY[KEY].default == Decimal("2.0")
    limits = unrestricted_risk_limits(UNRESTRICTED_DEFAULT_LEVERAGE)
    assert limits.max_gross_leverage == Decimal("2.0")
    assert limits.max_net_leverage == Decimal("2.0")
    assert limits.max_position_fraction == Decimal("0.20")
    assert limits.allow_short is True
    # the paper loop picks these when the mode is unrestricted and nothing is configured
    assert run_paper._risk_limits(_config()).max_gross_leverage == Decimal("2.0")
    assert run_paper._risk_limits(_config()).max_net_leverage == Decimal("2.0")


def test_halal_and_conventional_limits_unchanged() -> None:
    for mode in ("halal", "conventional"):
        # the unrestricted key must not leak into the other modes
        limits = run_paper._risk_limits(_config(mode, unrestricted={"max_leverage": "4"}))
        assert limits == halal_risk_limits()
        assert limits.max_gross_leverage == Decimal("1.0") and limits.allow_short is False


def test_max_leverage_above_ceiling_refused(tmp_path: Path) -> None:
    # factory
    assert unrestricted_risk_limits(Decimal("5.0")).max_gross_leverage == Decimal("5.0")
    for bad in ("5.01", "0", "-1"):
        with pytest.raises(ValueError, match="max_leverage"):
            unrestricted_risk_limits(Decimal(bad))
    # settings store: the panel refuses it, a hand-edited file is ignored and listed
    store = SettingsStore(tmp_path / "s.json")
    with pytest.raises(SettingsError) as exc:
        store.save({KEY: "5.1"})
    assert KEY in exc.value.errors
    assert store.save({KEY: "3"})[KEY] == Decimal("3")
    (tmp_path / "s.json").write_text(json.dumps({KEY: "9"}), "utf-8")
    assert store.values()[KEY] == Decimal("2.0")
    assert KEY in store.rejected
    # the config path (hand-edited paper_core.json) fails at startup
    with pytest.raises(ValueError, match="max_leverage"):
        run_paper._risk_limits(_config(unrestricted={"max_leverage": "5.5"}))


def test_settings_value_reaches_both_risk_limits_and_broker(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    SettingsStore(path).save({KEY: "3", "shariah_mode": "unrestricted"})
    config = run_paper.apply_settings(_config(), path)
    assert config["unrestricted"]["max_leverage"] == "3"
    assert run_paper._risk_limits(config).max_gross_leverage == Decimal("3")
    assert run_paper.unrestricted_max_leverage(config) == Decimal("3")


def test_position_cap_on_notional_for_short() -> None:
    # even at 5x leverage a single short is capped at 20% of equity, measured on notional
    limits = unrestricted_risk_limits(Decimal("5.0"))
    intent = OrderIntent(
        source="s", strategy_id="t", symbol="SPY", side=Side.SELL, quantity=Decimal("500")
    )
    context = RiskContext(
        equity=Decimal("100000"),
        peak_equity=Decimal("100000"),
        start_of_day_equity=Decimal("100000"),
        positions=(),
        mark_prices={"SPY": Decimal("100")},
    )
    result = RiskEngine(limits).evaluate(intent, context)
    assert result.action is RiskAction.RESIZE
    assert result.approved_quantity == Decimal("200")  # 20% x 100000 / 100
    assert result.projected_gross_leverage == Decimal("0.2")
    # the gross cap follows the setting: a second short is limited by leverage 1.0
    tight = unrestricted_risk_limits(Decimal("1.0"))
    full = RiskContext(
        equity=Decimal("100000"),
        peak_equity=Decimal("100000"),
        start_of_day_equity=Decimal("100000"),
        positions=tuple(RiskPosition(s, Decimal("-200"), Decimal("100"), group=s) for s in "ABCDE"),
        mark_prices={"SPY": Decimal("100"), **{s: Decimal("100") for s in "ABCDE"}},
    )
    rejected = RiskEngine(tight).evaluate(intent, full)  # gross already 1.0x
    assert not rejected.approved


def test_daily_loss_lock_counts_unrealised_short_loss() -> None:
    contracts = load_contracts(SEED)
    broker = SimDerivativesBroker(
        contracts, Decimal("100000"), Decimal("0"), Decimal("0"), Decimal("2")
    )
    spy = InstrumentId(venue="SIM", symbol="SPY")
    broker.update_mark(spy, Decimal("500"), T0)
    opened = broker.submit(
        BrokerOrderRequest(
            client_order_id="s1", instrument_id=spy, side=OrderSide.SELL, quantity=Decimal("100")
        )
    )
    assert opened.status is OrderStatus.FILLED
    broker.update_mark(spy, Decimal("535"), T0)  # short loses 100 x 35 = 3500 (3.5%)
    account = broker.account()
    assert account.cash == Decimal("100000")  # nothing realised: cash alone sees no loss
    assert account.equity == Decimal("96500")

    def context(equity: Decimal) -> RiskContext:
        return RiskContext(
            equity=equity,
            peak_equity=Decimal("100000"),
            start_of_day_equity=Decimal("100000"),
            positions=(RiskPosition("SPY", Decimal("-100"), Decimal("535")),),
            mark_prices={"SPY": Decimal("535"), "QQQ": Decimal("400")},
        )

    engine = RiskEngine(run_paper._risk_limits(_config()))
    entry = OrderIntent(
        source="s", strategy_id="t", symbol="QQQ", side=Side.BUY, quantity=Decimal("10")
    )
    locked = engine.evaluate(entry, context(account.equity))
    assert locked.action is RiskAction.HALT
    assert "daily loss limit" in locked.reasons[0]
    # control: a cash-based equity would have let the entry through
    assert engine.evaluate(entry, context(account.cash)).approved
