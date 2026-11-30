"""Strategy specs and the template coder (docs/AGENT_ORG.md 4.3).

The post this desk is based on lets a language model write strategy code "wired to your
account". Here a model may only write a :class:`StrategySpec`: a small JSON document with a
fixed schema. :func:`build_strategy` (the Coder) turns a valid spec into a
:class:`SpecStrategy`, a fixed interpreter that can do one thing: return a long
:class:`~quant_os_core.agents.trade_plan.TradePlan` or ``None``. No model-written code is
ever executed, and the strategy has no path to a broker, the network or the file system.

:func:`check_imports` is the static guard QA runs on any hand-written strategy module: it
refuses imports of execution, ops, network, process or dynamic-import modules and calls such
as ``eval``/``exec``/``open``.

Every plan a spec strategy emits still passes the full entry pipeline.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from quant_os_core.agents.exits import Bar
from quant_os_core.agents.trade_plan import TradePlan
from quant_os_core.desk.ledger import Fingerprint

EntryKind = Literal["breakout", "pullback", "trend_cross", "mean_reversion"]
FilterKind = Literal[
    "above_sma", "below_sma", "rsi_below", "rsi_above", "min_atr_pct", "max_atr_pct"
]
Horizon = Literal["intraday", "1d", "1w", "1m"]

_ZERO = Decimal(0)
_HUNDRED = Decimal(100)


def _no_float(value: object) -> object:
    # JSON numbers arrive as floats; go through str so 2.5 becomes Decimal("2.5") exactly.
    if isinstance(value, float):
        return Decimal(str(value))
    return value


class EntryRule(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: EntryKind
    window: int = Field(ge=2, le=250)
    fast_window: int | None = Field(default=None, ge=2, le=200)
    threshold: Decimal | None = Field(default=None, ge=0, le=100)

    @field_validator("threshold", mode="before")
    @classmethod
    def coerce_decimal(cls, value: object) -> object:
        return _no_float(value)

    @model_validator(mode="after")
    def check_kind_fields(self) -> EntryRule:
        if self.kind == "trend_cross" and (
            self.fast_window is None or self.fast_window >= self.window
        ):
            raise ValueError("trend_cross needs fast_window < window")
        if self.kind in ("pullback", "mean_reversion") and self.threshold is None:
            raise ValueError(f"{self.kind} needs a threshold")
        if (
            self.kind == "mean_reversion"
            and self.threshold is not None
            and not _ZERO < self.threshold < Decimal("0.5")
        ):
            raise ValueError("mean_reversion threshold is a fraction below the SMA (0-0.5)")
        return self


class Filter(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: FilterKind
    window: int = Field(default=14, ge=2, le=250)
    threshold: Decimal | None = Field(default=None, ge=0, le=100)

    @field_validator("threshold", mode="before")
    @classmethod
    def coerce_decimal(cls, value: object) -> object:
        return _no_float(value)

    @model_validator(mode="after")
    def check_threshold(self) -> Filter:
        if self.kind not in ("above_sma", "below_sma") and self.threshold is None:
            raise ValueError(f"filter {self.kind} needs a threshold")
        if (
            self.kind in ("min_atr_pct", "max_atr_pct")
            and self.threshold is not None
            and not _ZERO < self.threshold <= Decimal("0.5")
        ):
            raise ValueError("ATR filters take a fraction of price, e.g. 0.02 for 2%")
        return self


class StrategySpec(BaseModel):
    """What a language model may write. Anything outside this schema is rejected."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=3, max_length=80)
    entry: EntryRule
    filters: tuple[Filter, ...] = Field(default=(), max_length=6)
    atr_window: int = Field(default=14, ge=5, le=100)
    stop_atr: Decimal = Field(ge=Decimal("0.5"), le=Decimal(5))
    reward_to_risk: Decimal = Field(ge=Decimal("1.5"), le=Decimal(5))
    confidence: Decimal = Field(ge=Decimal("0.5"), le=Decimal("0.8"))
    invalidation: str = Field(min_length=8, max_length=300)
    universe: str = Field(min_length=2, max_length=40)
    horizon: Horizon

    @field_validator("stop_atr", "reward_to_risk", "confidence", mode="before")
    @classmethod
    def coerce_decimal(cls, value: object) -> object:
        return _no_float(value)

    def fingerprint(self) -> Fingerprint:
        features = [f"entry:{self.entry.kind}"] + [f"filter:{f.kind}" for f in self.filters]
        return Fingerprint(self.entry.kind, tuple(features), self.horizon, self.universe)

    def canonical_text(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True)

    @property
    def min_bars(self) -> int:
        windows = [self.entry.window, self.atr_window + 1]
        windows += [f.window + 1 for f in self.filters]
        return max(windows) + 2


class SpecRejected(ValueError):
    """The model's spec failed the schema. Counts as "no opinion"."""


def parse_spec(text: str | Mapping[str, object]) -> StrategySpec:
    try:
        if isinstance(text, str):
            return StrategySpec.model_validate_json(text)
        return StrategySpec.model_validate(dict(text))
    except (ValidationError, ValueError) as exc:
        raise SpecRejected(str(exc)) from exc


# -- indicators (Decimal, no look-ahead: they only read bars up to the last one) -------------


def sma(closes: Sequence[Decimal], window: int) -> Decimal | None:
    if len(closes) < window:
        return None
    return sum(closes[-window:], _ZERO) / Decimal(window)


def rsi(closes: Sequence[Decimal], window: int) -> Decimal | None:
    if len(closes) < window + 1:
        return None
    gains = _ZERO
    losses = _ZERO
    for prev, cur in zip(closes[-window - 1 : -1], closes[-window:], strict=True):
        change = cur - prev
        if change > 0:
            gains += change
        else:
            losses -= change
    if losses == 0:
        return _HUNDRED
    rs = gains / losses
    return _HUNDRED - _HUNDRED / (1 + rs)


def atr(bars: Sequence[Bar], window: int) -> Decimal | None:
    if len(bars) < window + 1:
        return None
    ranges = [
        max(cur.high - cur.low, abs(cur.high - prev.close), abs(cur.low - prev.close))
        for prev, cur in zip(bars[-window - 1 : -1], bars[-window:], strict=True)
    ]
    return sum(ranges, _ZERO) / Decimal(window)


# -- the coder ---------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SpecStrategy:
    """Fixed interpreter for a :class:`StrategySpec`. Implements ``StrategyAgent``."""

    spec: StrategySpec

    def __call__(self, symbol: str, bars: Sequence[Bar]) -> TradePlan | None:
        if len(bars) < self.spec.min_bars:
            return None
        closes = [b.close for b in bars]
        if not self._entry(bars, closes):
            return None
        if not all(self._filter(f, bars, closes) for f in self.spec.filters):
            return None
        volatility = atr(bars, self.spec.atr_window)
        if volatility is None or volatility <= 0:
            return None
        entry = closes[-1]
        risk = volatility * self.spec.stop_atr
        stop = entry - risk
        if stop <= 0:
            return None
        return TradePlan(
            symbol=symbol,
            entry_price=entry,
            profit_target=entry + risk * self.spec.reward_to_risk,
            stop_loss=stop,
            invalidation_condition=self.spec.invalidation,
            confidence=self.spec.confidence,
            justification=f"[spec:{self.spec.name}] {self.spec.entry.kind} entry",
        )

    def _entry(self, bars: Sequence[Bar], closes: Sequence[Decimal]) -> bool:
        rule = self.spec.entry
        last = closes[-1]
        if rule.kind == "breakout":
            return last > max(b.high for b in bars[-rule.window - 1 : -1])
        if rule.kind == "pullback":
            value = rsi(closes, rule.window)
            return value is not None and rule.threshold is not None and value < rule.threshold
        if rule.kind == "trend_cross":
            assert rule.fast_window is not None
            fast_now = sma(closes, rule.fast_window)
            slow_now = sma(closes, rule.window)
            fast_prev = sma(closes[:-1], rule.fast_window)
            slow_prev = sma(closes[:-1], rule.window)
            if None in (fast_now, slow_now, fast_prev, slow_prev):
                return False
            return fast_prev <= slow_prev and fast_now > slow_now  # type: ignore[operator]
        # mean_reversion
        mean = sma(closes, rule.window)
        assert rule.threshold is not None
        return mean is not None and last < mean * (1 - rule.threshold)

    def _filter(self, flt: Filter, bars: Sequence[Bar], closes: Sequence[Decimal]) -> bool:
        last = closes[-1]
        if flt.kind in ("above_sma", "below_sma"):
            mean = sma(closes, flt.window)
            if mean is None:
                return False
            return last > mean if flt.kind == "above_sma" else last < mean
        assert flt.threshold is not None
        if flt.kind in ("rsi_below", "rsi_above"):
            value = rsi(closes, flt.window)
            if value is None:
                return False
            return value < flt.threshold if flt.kind == "rsi_below" else value > flt.threshold
        vol = atr(bars, flt.window)
        if vol is None:
            return False
        pct = vol / last
        return pct >= flt.threshold if flt.kind == "min_atr_pct" else pct <= flt.threshold


def build_strategy(spec: StrategySpec) -> SpecStrategy:
    """The Coder: a spec in, a fixed-template strategy out."""
    return SpecStrategy(spec)


@dataclass(frozen=True, slots=True)
class SmokeResult:
    plans: int
    errors: tuple[str, ...] = field(default=())

    @property
    def passed(self) -> bool:
        return not self.errors


def smoke_test(strategy: SpecStrategy, bars_by_symbol: Mapping[str, Sequence[Bar]]) -> SmokeResult:
    """Walk every bar prefix; the strategy must never raise and every plan must be valid."""
    plans = 0
    errors: list[str] = []
    for symbol, bars in bars_by_symbol.items():
        for end in range(1, len(bars) + 1):
            try:
                plan = strategy(symbol, bars[:end])
            except Exception as exc:
                errors.append(f"{symbol}@{end}: {type(exc).__name__}: {exc}")
                break
            if plan is not None:
                plans += 1
    return SmokeResult(plans=plans, errors=tuple(errors))


# -- static import guard -------------------------------------------------------------------------
#
# Defence in depth for hand-written strategy modules before QA loads them. It is not a sandbox
# and nothing in the desk executes model-written code: specs go through SpecStrategy above.

ALLOWED_IMPORTS = (
    "__future__",
    "collections",
    "dataclasses",
    "datetime",
    "decimal",
    "enum",
    "functools",
    "itertools",
    "math",
    "statistics",
    "typing",
    "quant_os_core.agents.exits",
    "quant_os_core.agents.trade_plan",
    "quant_os_core.desk.spec",
    "quant_os_core.strategies.indicators",
)
FORBIDDEN_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "__builtins__",
        "exit",
        "quit",
        "help",
        "memoryview",
        "type",
        "object",
    }
)


def _allowed(module: str) -> bool:
    return any(module == m or module.startswith(m + ".") for m in ALLOWED_IMPORTS)


def check_imports(source: str) -> list[str]:
    """Return every rule a strategy module breaks (empty list means it may be loaded).

    Only modules on ``ALLOWED_IMPORTS`` may be imported, and the dangerous builtins in
    ``FORBIDDEN_NAMES`` may not be named at all (so ``f = eval`` is refused too), nor reached
    as attributes, nor through dunder attributes.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax error: {exc}"]
    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            problems += [f"import {a.name}" for a in node.names if not _allowed(a.name)]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                problems.append("relative import")
            elif not node.module or not _allowed(node.module):
                problems.append(f"from {node.module} import ...")
            elif any(a.name == "*" for a in node.names):
                problems.append(f"from {node.module} import *")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"name {node.id}")
        elif isinstance(node, ast.Attribute) and (
            node.attr.startswith("__") or node.attr in FORBIDDEN_NAMES
        ):
            problems.append(f"attribute .{node.attr}")
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and (node.value in FORBIDDEN_NAMES or node.value.startswith("__"))
        ):
            problems.append(f"string {node.value!r}")
    return problems
