from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from quant_os_core.execution.contracts import ContractSpec, load_contracts
from quant_os_core.instruments import AssetClass, InstrumentType

SEED = Path(__file__).resolve().parents[4] / "config" / "contracts.json"


def _row(**over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "asset_class": "future",
        "instrument_type": "future",
        "multiplier": "50",
        "tick_size": "0.25",
        "initial_margin": "0.06",
        "maintenance_margin": "0.05",
        "expiry": "2030-12-20",
        "roll_days_before_expiry": 5,
        "funding_rate_daily": "0",
        "financing_rate_annual": "0",
        "borrow_rate_annual": "0",
        "data_symbol": "SPY",
        "data_available": True,
    }
    row.update(over)
    return row


def _write(tmp_path: Path, row: dict[str, Any]) -> Path:
    path = tmp_path / "contracts.json"
    path.write_text(json.dumps({"contracts": {"XX": row}}), encoding="utf-8")
    return path


def test_loads_seed_file() -> None:
    specs = load_contracts(SEED)
    assert {"ES", "GC", "CL", "BTC-PERP", "EURUSD", "XAUUSD", "SPY"} <= set(specs)
    es = specs["ES"]
    assert isinstance(es, ContractSpec)
    assert es.asset_class is AssetClass.FUTURE
    assert es.instrument_type is InstrumentType.FUTURE
    assert es.multiplier == Decimal("50")
    assert es.expiry is not None and es.roll_days_before_expiry is not None
    assert specs["BTC-PERP"].instrument_type is InstrumentType.PERPETUAL
    assert specs["BTC-PERP"].funding_rate_daily != 0
    assert specs["SPY"].asset_class is AssetClass.EQUITY
    assert specs["SPY"].instrument_type is InstrumentType.SPOT
    assert specs["SPY"].borrow_rate_annual > 0
    for spec in specs.values():
        assert 0 < spec.maintenance_margin <= spec.initial_margin <= 1
        assert spec.data_symbol


def test_rejects_maintenance_above_initial(tmp_path: Path) -> None:
    path = _write(tmp_path, _row(initial_margin="0.05", maintenance_margin="0.06"))
    with pytest.raises(ValueError, match="margin"):
        load_contracts(path)


def test_rejects_float_values(tmp_path: Path) -> None:
    path = _write(tmp_path, _row(initial_margin=0.06))
    with pytest.raises(ValueError, match="float"):
        load_contracts(path)


def test_rejects_zero_multiplier(tmp_path: Path) -> None:
    path = _write(tmp_path, _row(multiplier="0"))
    with pytest.raises(ValueError, match="multiplier"):
        load_contracts(path)


def test_rejects_zero_tick_size(tmp_path: Path) -> None:
    path = _write(tmp_path, _row(tick_size="0"))
    with pytest.raises(ValueError, match="tick_size"):
        load_contracts(path)


def test_seed_availability_and_scale() -> None:
    specs = load_contracts(SEED)
    assert {k for k, v in specs.items() if v.data_available} == {"BTC-PERP", "SPY"}
    assert specs["BTC-PERP"].price_scale == 1
    assert all(v.price_scale > 0 for v in specs.values())


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("borrow_rate_annual", "-0.01", "borrow"),
        ("financing_rate_annual", "NaN", "finite"),
        ("funding_rate_daily", "Infinity", "finite"),
        ("multiplier", "NaN", "finite"),
        ("multiplier", "Infinity", "finite"),
        ("price_scale", "0", "price_scale"),
        ("price_scale", "NaN", "finite"),
        ("expiry", None, "future requires"),
        ("roll_days_before_expiry", None, "future requires"),
        ("funding_rate_daily", "0.0003", "funding"),
        ("instrument_type", "perpetual", "must not have an expiry"),
        ("instrument_type", "cfd", "must not have an expiry"),
        ("instrument_type", "spot", "must not have an expiry"),
        ("expiry", 5, "XX"),
        ("asset_class", "bogus", "XX"),
        ("data_available", "yes", "boolean"),
    ],
)
def test_rejects_bad_rows(tmp_path: Path, field: str, value: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        load_contracts(_write(tmp_path, _row(**{field: value})))


def test_negative_financing_and_funding_allowed(tmp_path: Path) -> None:
    row = _row(
        instrument_type="perpetual",
        expiry=None,
        roll_days_before_expiry=None,
        funding_rate_daily="-0.0001",
        financing_rate_annual="-0.01",
    )
    spec = load_contracts(_write(tmp_path, row))["XX"]
    assert spec.funding_rate_daily == Decimal("-0.0001")
    assert spec.price_scale == 1


def test_missing_key_and_missing_contracts(tmp_path: Path) -> None:
    row = _row()
    del row["tick_size"]
    with pytest.raises(ValueError, match="XX: missing field"):
        load_contracts(_write(tmp_path, row))
    path = tmp_path / "c.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="contracts"):
        load_contracts(path)
    path.write_text(json.dumps({"contracts": {"XX": 3}}), encoding="utf-8")
    with pytest.raises(ValueError, match="XX"):
        load_contracts(path)
