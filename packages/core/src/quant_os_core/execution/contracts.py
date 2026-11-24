"""Contract specifications for the unrestricted-mode simulated broker.

The table lives in ``config/contracts.json``. Every numeric value is a ``Decimal``: JSON
fractions must be written as strings (``"0.06"``) and a bare float literal is rejected, so a
binary float can never reach margin or financing maths. Margins are fractions of notional.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from quant_os_core.instruments import AssetClass, InstrumentType


@dataclass(frozen=True)
class ContractSpec:
    symbol: str
    asset_class: AssetClass
    instrument_type: InstrumentType
    multiplier: Decimal
    tick_size: Decimal
    initial_margin: Decimal
    maintenance_margin: Decimal
    expiry: date | None
    roll_days_before_expiry: int | None
    funding_rate_daily: Decimal
    financing_rate_annual: Decimal
    borrow_rate_annual: Decimal
    data_symbol: str


def _reject_float(literal: str) -> Decimal:
    raise ValueError(f"float literal {literal} not allowed; write decimals as strings")


def _decimal(symbol: str, row: dict[str, Any], key: str) -> Decimal:
    value = row[key]
    if isinstance(value, bool) or not isinstance(value, int | str):
        raise ValueError(f"{symbol}: {key} must be a decimal string or integer")
    try:
        return Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"{symbol}: {key} is not a decimal: {value!r}") from exc


def _parse(symbol: str, row: dict[str, Any]) -> ContractSpec:
    multiplier = _decimal(symbol, row, "multiplier")
    tick_size = _decimal(symbol, row, "tick_size")
    initial = _decimal(symbol, row, "initial_margin")
    maintenance = _decimal(symbol, row, "maintenance_margin")
    if multiplier <= 0:
        raise ValueError(f"{symbol}: multiplier must be > 0")
    if tick_size <= 0:
        raise ValueError(f"{symbol}: tick_size must be > 0")
    if not 0 < maintenance <= initial <= 1:
        raise ValueError(f"{symbol}: margin must satisfy 0 < maintenance <= initial <= 1")
    expiry = row.get("expiry")
    roll = row.get("roll_days_before_expiry")
    if roll is not None and (isinstance(roll, bool) or not isinstance(roll, int) or roll < 0):
        raise ValueError(f"{symbol}: roll_days_before_expiry must be a non-negative integer")
    data_symbol = str(row["data_symbol"]).strip()
    if not data_symbol:
        raise ValueError(f"{symbol}: data_symbol is required")
    return ContractSpec(
        symbol=symbol,
        asset_class=AssetClass(row["asset_class"]),
        instrument_type=InstrumentType(row["instrument_type"]),
        multiplier=multiplier,
        tick_size=tick_size,
        initial_margin=initial,
        maintenance_margin=maintenance,
        expiry=date.fromisoformat(expiry) if expiry else None,
        roll_days_before_expiry=roll,
        funding_rate_daily=_decimal(symbol, row, "funding_rate_daily"),
        financing_rate_annual=_decimal(symbol, row, "financing_rate_annual"),
        borrow_rate_annual=_decimal(symbol, row, "borrow_rate_annual"),
        data_symbol=data_symbol,
    )


def load_contracts(path: Path) -> dict[str, ContractSpec]:
    """Load and validate the contract table; ``_``-prefixed keys are documentation."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"), parse_float=_reject_float)
    rows = raw["contracts"]
    return {symbol: _parse(symbol, row) for symbol, row in rows.items()}
