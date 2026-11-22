"""Fill quality: how far paper fills landed from the planned prices the simulator assumes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any


def _decimal(raw: object) -> Decimal | None:
    try:
        value = Decimal(str(raw))
    except ArithmeticError:
        return None
    return value if value.is_finite() else None


@dataclass(frozen=True, slots=True)
class FillSlippage:
    """How far fills landed from the planned prices; positive = worse than planned."""

    trades: int
    entry_bps: Decimal  # mean
    exit_bps: Decimal  # mean

    @property
    def round_trip_bps(self) -> Decimal:
        return self.entry_bps + self.exit_bps


def fill_slippage(rows: Sequence[Mapping[str, Any]]) -> FillSlippage | None:
    """Mean entry and exit slippage of ``closed_trades`` rows that store their planned prices."""

    entries, exits = [], []
    for r in rows:
        planned_in, filled_in = _decimal(r.get("planned_entry")), _decimal(r.get("entry_price"))
        planned_out, filled_out = _decimal(r.get("planned_exit")), _decimal(r.get("exit_price"))
        if not (planned_in and filled_in and planned_out and filled_out):
            continue
        entries.append((filled_in / planned_in - 1) * 10_000)  # paid more than planned: worse
        exits.append((1 - filled_out / planned_out) * 10_000)  # got less than planned: worse
    if not entries:
        return None
    return FillSlippage(
        len(entries), sum(entries, Decimal(0)) / len(entries), sum(exits, Decimal(0)) / len(exits)
    )
