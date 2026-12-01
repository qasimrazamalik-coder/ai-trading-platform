"""Simulated DEX/AMM execution: Uniswap v2 and v3 swap math, costs and venue choice.

Everything here is pure arithmetic on pool state the caller supplies. Under GUARDRAILS rule
17b on-chain execution is simulated by default: this module never signs, sends or broadcasts a
transaction, never holds a key and never makes a network call.

The math is reimplemented from the whitepapers, not copied from any contract source:

* Uniswap v2 (Adams, Zinsmeister, Robinson 2020): constant product ``x * y = k`` with the fee
  taken from the input. Integer floor division matches the on-chain results exactly.
* Uniswap v3 (Adams, Zinsmeister, Salem, Keefer, Robinson 2021): concentrated liquidity with
  ``sqrt(P)`` stored as a Q64.96 fixed point number, ``P(i) = 1.0001 ** i`` per tick,
  ``delta x = L * (1/sqrt(Pa) - 1/sqrt(Pb))`` and ``delta y = L * (sqrt(Pb) - sqrt(Pa))``.

Raw token amounts (the smallest on-chain unit) are ``int``. Human amounts at the public
interface (``V2Pool.quote``, prices, costs) are ``Decimal``.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import ROUND_DOWN, ROUND_FLOOR, ROUND_HALF_EVEN, Decimal, localcontext
from enum import StrEnum
from functools import lru_cache
from types import MappingProxyType

BPS_DENOMINATOR = 10_000
PIPS_DENOMINATOR = 1_000_000
MIN_TICK = -887_272
MAX_TICK = 887_272
Q96 = 1 << 96
MAX_DECIMALS = 77

# Working precision for the Decimal side of the tick math. sqrt prices reach about 1.5e48
# (49 digits), so 90 digits keeps the rounding error far below one Q64.96 unit.
_TICK_PRECISION = 90
_CONVERSION_PRECISION = 100
_PRICE_PRECISION = 50

with localcontext() as _ctx:
    _ctx.prec = _TICK_PRECISION
    _LN_SQRT_BASE = (Decimal(10_001) / Decimal(10_000)).ln() / 2


# ---------------------------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------------------------


def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int")
    return value


def _require_decimal(name: str, value: object) -> Decimal:
    if not isinstance(value, Decimal):
        raise ValueError(f"{name} must be a Decimal")
    if not value.is_finite():
        raise ValueError(f"{name} must be finite")
    return value


def _require_decimals(name: str, value: object) -> int:
    number = _require_int(name, value)
    if not 0 <= number <= MAX_DECIMALS:
        raise ValueError(f"{name} must be between 0 and {MAX_DECIMALS}")
    return number


def _require_bps(name: str, value: object) -> int:
    number = _require_int(name, value)
    if not 0 <= number < BPS_DENOMINATOR:
        raise ValueError(f"{name} must be in [0, {BPS_DENOMINATOR})")
    return number


def _to_raw(amount: Decimal, decimals: int) -> int:
    """Human amount to the smallest token unit, rounded down."""
    with localcontext() as ctx:
        ctx.prec = _CONVERSION_PRECISION
        return int(amount.scaleb(decimals).to_integral_value(rounding=ROUND_DOWN))


def _from_raw(raw: int, decimals: int) -> Decimal:
    """Smallest token unit to an exact human amount."""
    with localcontext() as ctx:
        ctx.prec = _CONVERSION_PRECISION
        return Decimal(raw).scaleb(-decimals)


def _ceil_div(numerator: int, denominator: int) -> int:
    return -(-numerator // denominator)


# ---------------------------------------------------------------------------------------------
# Uniswap v2: constant product
# ---------------------------------------------------------------------------------------------


def _check_v2_reserves(reserve_in: object, reserve_out: object) -> tuple[int, int]:
    r_in = _require_int("reserve_in", reserve_in)
    r_out = _require_int("reserve_out", reserve_out)
    if r_in <= 0 or r_out <= 0:
        raise ValueError("reserves must be > 0")
    return r_in, r_out


def v2_get_amount_out(amount_in: int, reserve_in: int, reserve_out: int, fee_bps: int = 30) -> int:
    """Output of an exact-input v2 swap, in raw units, rounded down.

    The fee is taken from the input: ``out = a*(1-f)*R_out / (R_in + a*(1-f))``. With the
    default 30 bps this is identical to the ``997/1000`` form used on chain.
    """
    amount = _require_int("amount_in", amount_in)
    if amount <= 0:
        raise ValueError("amount_in must be > 0")
    r_in, r_out = _check_v2_reserves(reserve_in, reserve_out)
    fee = _require_bps("fee_bps", fee_bps)
    amount_with_fee = amount * (BPS_DENOMINATOR - fee)
    return amount_with_fee * r_out // (r_in * BPS_DENOMINATOR + amount_with_fee)


def v2_get_amount_in(amount_out: int, reserve_in: int, reserve_out: int, fee_bps: int = 30) -> int:
    """Input needed for an exact-output v2 swap, in raw units: floor division plus one."""
    amount = _require_int("amount_out", amount_out)
    if amount <= 0:
        raise ValueError("amount_out must be > 0")
    r_in, r_out = _check_v2_reserves(reserve_in, reserve_out)
    if amount >= r_out:
        raise ValueError("amount_out must be < reserve_out")
    fee = _require_bps("fee_bps", fee_bps)
    numerator = r_in * amount * BPS_DENOMINATOR
    denominator = (r_out - amount) * (BPS_DENOMINATOR - fee)
    return numerator // denominator + 1


@dataclass(frozen=True, slots=True)
class SwapQuote:
    """Result of a simulated swap. Prices are output token per input token (human units).

    ``price_impact_bps`` is the shortfall of the execution price against the pre-trade mid
    price and includes the pool fee; ``fee_paid`` is in input token units.
    """

    token_in: int
    amount_in: Decimal
    amount_in_raw: int
    amount_out: Decimal
    amount_out_raw: int
    execution_price: Decimal
    mid_price: Decimal
    price_impact_bps: Decimal
    fee_paid: Decimal
    decimals_out: int


@dataclass(frozen=True, slots=True)
class V2Pool:
    """Immutable snapshot of a v2 pair. Reserves are raw on-chain units."""

    reserve0: int
    reserve1: int
    decimals0: int = 18
    decimals1: int = 18
    fee_bps: int = 30

    def __post_init__(self) -> None:
        _check_v2_reserves(self.reserve0, self.reserve1)
        _require_decimals("decimals0", self.decimals0)
        _require_decimals("decimals1", self.decimals1)
        _require_bps("fee_bps", self.fee_bps)

    def _sides(self, token_in: object) -> tuple[int, int, int, int]:
        if isinstance(token_in, bool) or not isinstance(token_in, int) or token_in not in (0, 1):
            raise ValueError("token_in must be 0 or 1")
        if token_in == 0:
            return self.reserve0, self.reserve1, self.decimals0, self.decimals1
        return self.reserve1, self.reserve0, self.decimals1, self.decimals0

    def _raw_in(self, amount_in: object, decimals_in: int) -> int:
        amount = _require_decimal("amount_in", amount_in)
        if amount <= 0:
            raise ValueError("amount_in must be > 0")
        raw = _to_raw(amount, decimals_in)
        if raw <= 0:
            raise ValueError("amount_in rounds to zero raw units")
        return raw

    def mid_price(self, token_in: int) -> Decimal:
        """Spot price of ``token_in`` in units of the other token, ignoring the fee."""
        r_in, r_out, d_in, d_out = self._sides(token_in)
        with localcontext() as ctx:
            ctx.prec = _PRICE_PRECISION
            return _from_raw(r_out, d_out) / _from_raw(r_in, d_in)

    def quote(self, token_in: int, amount_in: Decimal) -> SwapQuote:
        """Simulate an exact-input swap of ``amount_in`` (human units) of ``token_in``."""
        r_in, r_out, d_in, d_out = self._sides(token_in)
        raw_in = self._raw_in(amount_in, d_in)
        raw_out = v2_get_amount_out(raw_in, r_in, r_out, self.fee_bps)
        human_in = _from_raw(raw_in, d_in)
        human_out = _from_raw(raw_out, d_out)
        mid = self.mid_price(token_in)
        with localcontext() as ctx:
            ctx.prec = _PRICE_PRECISION
            execution = human_out / human_in
            impact = (Decimal(1) - execution / mid) * BPS_DENOMINATOR
            fee_paid = human_in * self.fee_bps / BPS_DENOMINATOR
        return SwapQuote(
            token_in=token_in,
            amount_in=human_in,
            amount_in_raw=raw_in,
            amount_out=human_out,
            amount_out_raw=raw_out,
            execution_price=execution,
            mid_price=mid,
            price_impact_bps=impact,
            fee_paid=fee_paid,
            decimals_out=d_out,
        )

    def swap(self, token_in: int, amount_in: Decimal) -> V2Pool:
        """Return the pool state after the swap; ``self`` is left unchanged."""
        quote = self.quote(token_in, amount_in)
        if token_in == 0:
            return V2Pool(
                self.reserve0 + quote.amount_in_raw,
                self.reserve1 - quote.amount_out_raw,
                self.decimals0,
                self.decimals1,
                self.fee_bps,
            )
        return V2Pool(
            self.reserve0 - quote.amount_out_raw,
            self.reserve1 + quote.amount_in_raw,
            self.decimals0,
            self.decimals1,
            self.fee_bps,
        )


# ---------------------------------------------------------------------------------------------
# Uniswap v3: tick math in Q64.96
# ---------------------------------------------------------------------------------------------


def _check_tick(tick: object) -> int:
    value = _require_int("tick", tick)
    if not MIN_TICK <= value <= MAX_TICK:
        raise ValueError(f"tick must be in [{MIN_TICK}, {MAX_TICK}]")
    return value


@lru_cache(maxsize=8192)
def _sqrt_ratio_at_tick(tick: int) -> int:
    with localcontext() as ctx:
        ctx.prec = _TICK_PRECISION
        value = (tick * _LN_SQRT_BASE).exp() * Q96
        return int(value.to_integral_value(rounding=ROUND_HALF_EVEN))


def tick_to_sqrt_price_x96(tick: int) -> int:
    """``sqrt(1.0001 ** tick) * 2**96`` rounded to the nearest integer.

    Computed with 90-digit Decimal arithmetic, so it is within one unit of the exact value
    across the whole tick range (the on-chain table approximation can differ by a unit).
    """
    return _sqrt_ratio_at_tick(_check_tick(tick))


MIN_SQRT_RATIO = _sqrt_ratio_at_tick(MIN_TICK)
MAX_SQRT_RATIO = _sqrt_ratio_at_tick(MAX_TICK)


def _check_sqrt_price(name: str, value: object) -> int:
    number = _require_int(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be > 0")
    return number


def sqrt_price_x96_to_tick(sqrt_price_x96: int) -> int:
    """Greatest tick whose sqrt price is ``<= sqrt_price_x96``.

    Valid for ``MIN_SQRT_RATIO <= sqrt_price_x96 < MAX_SQRT_RATIO``.
    """
    value = _require_int("sqrt_price_x96", sqrt_price_x96)
    if not MIN_SQRT_RATIO <= value < MAX_SQRT_RATIO:
        raise ValueError("sqrt_price_x96 must be in [MIN_SQRT_RATIO, MAX_SQRT_RATIO)")
    with localcontext() as ctx:
        ctx.prec = _TICK_PRECISION
        estimate = (Decimal(value) / Q96).ln() / _LN_SQRT_BASE
        # Start one below the estimate so only an upward correction is ever needed.
        tick = int(estimate.to_integral_value(rounding=ROUND_FLOOR)) - 1
    tick = max(MIN_TICK, min(MAX_TICK - 1, tick))
    while _sqrt_ratio_at_tick(tick + 1) <= value:
        tick += 1
    return tick


def price_from_sqrt_x96(sqrt_price_x96: int, decimals0: int = 0, decimals1: int = 0) -> Decimal:
    """Price of one whole token0 in whole token1: ``(sqrtP / 2**96)**2 * 10**(d0 - d1)``."""
    value = _check_sqrt_price("sqrt_price_x96", sqrt_price_x96)
    d0 = _require_decimals("decimals0", decimals0)
    d1 = _require_decimals("decimals1", decimals1)
    with localcontext() as ctx:
        ctx.prec = _PRICE_PRECISION
        ratio = Decimal(value) / Q96
        return (ratio * ratio).scaleb(d0 - d1)


def _sorted_sqrt_pair(sqrt_a: object, sqrt_b: object, liquidity: object) -> tuple[int, int, int]:
    a = _check_sqrt_price("sqrt_a_x96", sqrt_a)
    b = _check_sqrt_price("sqrt_b_x96", sqrt_b)
    liq = _require_int("liquidity", liquidity)
    if liq < 0:
        raise ValueError("liquidity must be >= 0")
    return (a, b, liq) if a <= b else (b, a, liq)


def get_amount0_delta(sqrt_a_x96: int, sqrt_b_x96: int, liquidity: int, round_up: bool) -> int:
    """Token0 between two sqrt prices: ``L * 2**96 * (sb - sa) / (sb * sa)``.

    Round up for amounts the pool receives and down for amounts it pays out.
    """
    lower, upper, liq = _sorted_sqrt_pair(sqrt_a_x96, sqrt_b_x96, liquidity)
    numerator = (liq << 96) * (upper - lower)
    denominator = upper * lower
    return _ceil_div(numerator, denominator) if round_up else numerator // denominator


def get_amount1_delta(sqrt_a_x96: int, sqrt_b_x96: int, liquidity: int, round_up: bool) -> int:
    """Token1 between two sqrt prices: ``L * (sb - sa) / 2**96``, rounded as asked."""
    lower, upper, liq = _sorted_sqrt_pair(sqrt_a_x96, sqrt_b_x96, liquidity)
    numerator = liq * (upper - lower)
    return _ceil_div(numerator, Q96) if round_up else numerator // Q96


def _next_sqrt_price_from_input(
    sqrt_price: int, liquidity: int, amount_in: int, zero_for_one: bool
) -> int:
    """sqrt price after adding ``amount_in`` (fee already removed) at constant liquidity.

    token0 in: ``sqrtP' = L*sqrtP / (L + x*sqrtP)``, rounded up so the price moves less.
    token1 in: ``sqrtP' = sqrtP + y / L``, rounded down for the same reason.
    """
    if zero_for_one:
        numerator = liquidity << 96
        return _ceil_div(numerator * sqrt_price, numerator + amount_in * sqrt_price)
    return sqrt_price + (amount_in << 96) // liquidity


@dataclass(frozen=True, slots=True)
class SwapStep:
    """One exact-input step inside a single liquidity range. Amounts are raw units."""

    sqrt_price_next_x96: int
    amount_in: int
    amount_out: int
    fee_amount: int


def compute_swap_step(
    sqrt_price_current_x96: int,
    sqrt_price_target_x96: int,
    liquidity: int,
    amount_remaining: int,
    fee_pips: int,
) -> SwapStep:
    """Swap as much of ``amount_remaining`` (exact input, fee included) as fits before the
    target price at constant ``liquidity``.

    The direction follows the prices: a target at or below the current price is token0 in.
    ``amount_in`` excludes the fee; ``amount_in + fee_amount`` is what the step consumes.
    """
    current = _check_sqrt_price("sqrt_price_current_x96", sqrt_price_current_x96)
    target = _check_sqrt_price("sqrt_price_target_x96", sqrt_price_target_x96)
    liq = _require_int("liquidity", liquidity)
    if liq < 0:
        raise ValueError("liquidity must be >= 0")
    remaining = _require_int("amount_remaining", amount_remaining)
    if remaining < 0:
        raise ValueError("amount_remaining must be >= 0")
    fee = _require_int("fee_pips", fee_pips)
    if not 0 <= fee < PIPS_DENOMINATOR:
        raise ValueError(f"fee_pips must be in [0, {PIPS_DENOMINATOR})")

    zero_for_one = current >= target
    remaining_less_fee = remaining * (PIPS_DENOMINATOR - fee) // PIPS_DENOMINATOR
    if zero_for_one:
        amount_in_max = get_amount0_delta(target, current, liq, True)
    else:
        amount_in_max = get_amount1_delta(current, target, liq, True)

    if remaining_less_fee >= amount_in_max:
        sqrt_next = target
    else:
        sqrt_next = _next_sqrt_price_from_input(current, liq, remaining_less_fee, zero_for_one)
    reached_target = sqrt_next == target

    if zero_for_one:
        amount_in = (
            amount_in_max if reached_target else get_amount0_delta(sqrt_next, current, liq, True)
        )
        amount_out = get_amount1_delta(sqrt_next, current, liq, False)
    else:
        amount_in = (
            amount_in_max if reached_target else get_amount1_delta(current, sqrt_next, liq, True)
        )
        amount_out = get_amount0_delta(current, sqrt_next, liq, False)

    if reached_target:
        fee_amount = _ceil_div(amount_in * fee, PIPS_DENOMINATOR - fee)
    else:
        # The step consumes everything that is left; whatever is not swapped is the fee.
        fee_amount = remaining - amount_in
    return SwapStep(sqrt_next, amount_in, amount_out, fee_amount)


@dataclass(frozen=True, slots=True)
class V3SwapResult:
    """Outcome of a simulated v3 exact-input swap. Amounts are raw units.

    ``amount_in`` includes fees; ``amount_remaining`` is the part of the requested input left
    unswapped because the price limit (or the end of liquidity) was reached.
    """

    zero_for_one: bool
    amount_in: int
    amount_out: int
    fee_amount: int
    amount_remaining: int
    sqrt_price_x96: int
    tick: int
    liquidity: int
    ticks_crossed: tuple[int, ...]
    price: Decimal


@dataclass(frozen=True, slots=True)
class V3Pool:
    """Immutable snapshot of a v3 pool.

    ``ticks`` maps each initialized tick to its ``liquidity_net``: the liquidity added when the
    price crosses the tick moving up (and removed when it crosses moving down).
    """

    sqrt_price_x96: int
    liquidity: int
    tick: int
    tick_spacing: int
    fee_pips: int
    ticks: Mapping[int, int]
    decimals0: int = 18
    decimals1: int = 18
    _sorted_ticks: tuple[int, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        sqrt_price = _require_int("sqrt_price_x96", self.sqrt_price_x96)
        if not MIN_SQRT_RATIO <= sqrt_price < MAX_SQRT_RATIO:
            raise ValueError("sqrt_price_x96 must be in [MIN_SQRT_RATIO, MAX_SQRT_RATIO)")
        if _require_int("liquidity", self.liquidity) < 0:
            raise ValueError("liquidity must be >= 0")
        tick = _check_tick(self.tick)
        # The stored tick is the floor tick, or one below it right after a downward swap that
        # stopped exactly on a tick boundary.
        if tick == MAX_TICK or not (
            _sqrt_ratio_at_tick(tick) <= sqrt_price <= _sqrt_ratio_at_tick(tick + 1)
        ):
            raise ValueError("tick is inconsistent with sqrt_price_x96")
        if _require_int("tick_spacing", self.tick_spacing) <= 0:
            raise ValueError("tick_spacing must be > 0")
        fee = _require_int("fee_pips", self.fee_pips)
        if not 0 <= fee < PIPS_DENOMINATOR:
            raise ValueError(f"fee_pips must be in [0, {PIPS_DENOMINATOR})")
        _require_decimals("decimals0", self.decimals0)
        _require_decimals("decimals1", self.decimals1)
        if not isinstance(self.ticks, Mapping):
            raise ValueError("ticks must be a mapping of tick to liquidity_net")
        frozen: dict[int, int] = {}
        for key, net in self.ticks.items():
            initialized = _check_tick(key)
            if initialized % self.tick_spacing != 0:
                raise ValueError("initialized ticks must be multiples of tick_spacing")
            frozen[initialized] = _require_int("liquidity_net", net)
        object.__setattr__(self, "ticks", MappingProxyType(frozen))
        object.__setattr__(self, "_sorted_ticks", tuple(sorted(frozen)))

    def _next_initialized_tick(self, tick: int, zero_for_one: bool) -> tuple[int, bool]:
        """Next initialized tick in the swap direction, or the range bound if none is left."""
        ticks = self._sorted_ticks
        if zero_for_one:
            index = bisect_right(ticks, tick)
            return (ticks[index - 1], True) if index > 0 else (MIN_TICK, False)
        index = bisect_left(ticks, tick + 1)
        return (ticks[index], True) if index < len(ticks) else (MAX_TICK, False)

    def quote_exact_input(
        self,
        zero_for_one: bool,
        amount_in: int,
        sqrt_price_limit_x96: int | None = None,
    ) -> V3SwapResult:
        """Simulate an exact-input swap, crossing initialized ticks until the input is used up
        or the price reaches ``sqrt_price_limit_x96``.

        ``zero_for_one`` swaps token0 for token1 (price moves down). The default limit is the
        far end of the price range.
        """
        amount = _require_int("amount_in", amount_in)
        if amount <= 0:
            raise ValueError("amount_in must be > 0")
        if sqrt_price_limit_x96 is None:
            limit = MIN_SQRT_RATIO + 1 if zero_for_one else MAX_SQRT_RATIO - 1
        else:
            limit = _require_int("sqrt_price_limit_x96", sqrt_price_limit_x96)
        if zero_for_one and not MIN_SQRT_RATIO < limit < self.sqrt_price_x96:
            raise ValueError("sqrt_price_limit_x96 must be below the price and above the minimum")
        if not zero_for_one and not self.sqrt_price_x96 < limit < MAX_SQRT_RATIO:
            raise ValueError("sqrt_price_limit_x96 must be above the price and below the maximum")

        remaining = amount
        sqrt_price = self.sqrt_price_x96
        tick = self.tick
        liquidity = self.liquidity
        amount_out = 0
        fees = 0
        crossed: list[int] = []

        while remaining > 0 and sqrt_price != limit:
            next_tick, initialized = self._next_initialized_tick(tick, zero_for_one)
            sqrt_at_next = _sqrt_ratio_at_tick(next_tick)
            target = max(sqrt_at_next, limit) if zero_for_one else min(sqrt_at_next, limit)
            step = compute_swap_step(sqrt_price, target, liquidity, remaining, self.fee_pips)
            remaining -= step.amount_in + step.fee_amount
            amount_out += step.amount_out
            fees += step.fee_amount
            previous = sqrt_price
            sqrt_price = step.sqrt_price_next_x96
            if sqrt_price == sqrt_at_next:
                if initialized:
                    net = self.ticks[next_tick]
                    liquidity += -net if zero_for_one else net
                    if liquidity < 0:
                        raise ValueError("liquidity_net values drive liquidity below zero")
                    crossed.append(next_tick)
                tick = next_tick - 1 if zero_for_one else next_tick
            elif sqrt_price != previous:
                tick = sqrt_price_x96_to_tick(sqrt_price)

        return V3SwapResult(
            zero_for_one=zero_for_one,
            amount_in=amount - remaining,
            amount_out=amount_out,
            fee_amount=fees,
            amount_remaining=remaining,
            sqrt_price_x96=sqrt_price,
            tick=tick,
            liquidity=liquidity,
            ticks_crossed=tuple(crossed),
            price=price_from_sqrt_x96(sqrt_price, self.decimals0, self.decimals1),
        )


# ---------------------------------------------------------------------------------------------
# Costs and protection
# ---------------------------------------------------------------------------------------------

_GWEI = Decimal("1e-9")


@dataclass(frozen=True, slots=True)
class GasModel:
    """EIP-1559 style gas cost: ``gas_units * (base + priority) gwei`` in the native coin."""

    gas_units: int
    base_fee_gwei: Decimal
    priority_fee_gwei: Decimal
    native_price_quote: Decimal

    def __post_init__(self) -> None:
        if _require_int("gas_units", self.gas_units) < 0:
            raise ValueError("gas_units must be >= 0")
        for name in ("base_fee_gwei", "priority_fee_gwei", "native_price_quote"):
            if _require_decimal(name, getattr(self, name)) < 0:
                raise ValueError(f"{name} cannot be negative")

    def cost_native(self) -> Decimal:
        """Gas cost in the chain's native coin (for example ETH)."""
        return self.gas_units * (self.base_fee_gwei + self.priority_fee_gwei) * _GWEI

    def cost_quote(self) -> Decimal:
        """Gas cost converted to the quote currency."""
        return self.cost_native() * self.native_price_quote


def min_amount_out(quote: SwapQuote, slippage_bps: int) -> Decimal:
    """Minimum acceptable output for a slippage tolerance, rounded down to token units."""
    bps = _require_int("slippage_bps", slippage_bps)
    if not 0 <= bps <= BPS_DENOMINATOR:
        raise ValueError(f"slippage_bps must be in [0, {BPS_DENOMINATOR}]")
    raw = quote.amount_out_raw * (BPS_DENOMINATOR - bps) // BPS_DENOMINATOR
    return _from_raw(raw, quote.decimals_out)


def net_proceeds(quote: SwapQuote, gas: GasModel) -> Decimal:
    """Output minus gas, assuming the output token is the gas model's quote currency.

    The result can be negative when gas costs more than the trade returns.
    """
    return quote.amount_out - gas.cost_quote()


@dataclass(frozen=True, slots=True)
class SandwichExposure:
    """Worst-case sandwich outcome. Amounts are human units; ``front_run_in`` is in the input
    token and the rest in the output token."""

    front_run_in: Decimal
    victim_out_clean: Decimal
    victim_out_attacked: Decimal
    extra_loss: Decimal
    extra_loss_bps: Decimal


def sandwich_exposure(
    pool: V2Pool, amount_in: Decimal, slippage_bps: int, *, token_in: int = 0
) -> SandwichExposure:
    """Largest extra loss a front-runner can force while the victim's swap still clears its
    ``min_amount_out``.

    Assumptions: one attacker, one v2 pool exactly as quoted, nothing else in the block; the
    attacker front-runs in the victim's direction and pays the pool fee; gas and the attacker's
    profit are ignored, so this is an upper bound on harm, not a forecast of attacker
    behaviour. The victim's output falls monotonically with the front-run size, so a doubling
    search plus integer bisection finds the largest front-run that still clears the minimum.
    """
    if not isinstance(pool, V2Pool):
        raise ValueError("pool must be a V2Pool")
    bps = _require_int("slippage_bps", slippage_bps)
    if not 0 <= bps < BPS_DENOMINATOR:
        raise ValueError(f"slippage_bps must be in [0, {BPS_DENOMINATOR})")
    r_in, r_out, d_in, d_out = pool._sides(token_in)
    victim_in = pool._raw_in(amount_in, d_in)
    fee = pool.fee_bps
    clean_out = v2_get_amount_out(victim_in, r_in, r_out, fee)
    min_out = clean_out * (BPS_DENOMINATOR - bps) // BPS_DENOMINATOR

    def victim_out(front_run: int) -> int:
        if front_run == 0:
            return clean_out
        attacker_out = v2_get_amount_out(front_run, r_in, r_out, fee)
        return v2_get_amount_out(victim_in, r_in + front_run, r_out - attacker_out, fee)

    high = max(1, r_in)
    while victim_out(high) >= min_out and victim_out(high) > 0:
        high *= 2
    if victim_out(high) >= min_out:
        best = high  # min_out is zero and the attacker can push the output to zero
    else:
        low = 0
        while high - low > 1:
            middle = (low + high) // 2
            if victim_out(middle) >= min_out:
                low = middle
            else:
                high = middle
        best = low

    attacked_out = victim_out(best)
    clean = _from_raw(clean_out, d_out)
    loss = _from_raw(clean_out - attacked_out, d_out)
    with localcontext() as ctx:
        ctx.prec = _PRICE_PRECISION
        loss_bps = loss / clean * BPS_DENOMINATOR if clean > 0 else Decimal(0)
    return SandwichExposure(
        front_run_in=_from_raw(best, d_in),
        victim_out_clean=clean,
        victim_out_attacked=_from_raw(attacked_out, d_out),
        extra_loss=loss,
        extra_loss_bps=loss_bps,
    )


# ---------------------------------------------------------------------------------------------
# Venue choice
# ---------------------------------------------------------------------------------------------


class VenueKind(StrEnum):
    CEX = "cex"
    DEX = "dex"


@dataclass(frozen=True, slots=True)
class VenueQuote:
    """Output a venue delivers for the same order, net of its fees and gas (quote currency)."""

    venue: str
    amount_out_net: Decimal
    kind: VenueKind = VenueKind.DEX
    fees: Decimal = Decimal("0")
    gas: Decimal = Decimal("0")

    def __post_init__(self) -> None:
        if not isinstance(self.venue, str) or not self.venue.strip():
            raise ValueError("venue must be a non-empty string")
        _require_decimal("amount_out_net", self.amount_out_net)
        if not isinstance(self.kind, VenueKind):
            raise ValueError("kind must be a VenueKind")
        for name in ("fees", "gas"):
            if _require_decimal(name, getattr(self, name)) < 0:
                raise ValueError(f"{name} cannot be negative")

    @classmethod
    def from_gross(
        cls,
        venue: str,
        amount_out_gross: Decimal,
        *,
        kind: VenueKind = VenueKind.DEX,
        fees: Decimal = Decimal("0"),
        gas: Decimal = Decimal("0"),
    ) -> VenueQuote:
        """Build a quote from the gross output: ``net = gross - fees - gas``."""
        gross = _require_decimal("amount_out_gross", amount_out_gross)
        fee_value = _require_decimal("fees", fees)
        gas_value = _require_decimal("gas", gas)
        return cls(venue, gross - fee_value - gas_value, kind, fee_value, gas_value)


def best_execution(quotes: Sequence[VenueQuote]) -> VenueQuote:
    """Pick the venue with the highest net output.

    Ties go to the lower total cost (fees plus gas), then to the alphabetically first venue
    name, so the choice never depends on input order.
    """
    if not quotes:
        raise ValueError("quotes must not be empty")
    if not all(isinstance(quote, VenueQuote) for quote in quotes):
        raise ValueError("quotes must be VenueQuote instances")
    names = [quote.venue for quote in quotes]
    if len(set(names)) != len(names):
        raise ValueError("venue names must be unique")
    return min(quotes, key=lambda q: (-q.amount_out_net, q.fees + q.gas, q.venue))


__all__ = [
    "BPS_DENOMINATOR",
    "MAX_SQRT_RATIO",
    "MAX_TICK",
    "MIN_SQRT_RATIO",
    "MIN_TICK",
    "PIPS_DENOMINATOR",
    "Q96",
    "GasModel",
    "SandwichExposure",
    "SwapQuote",
    "SwapStep",
    "V2Pool",
    "V3Pool",
    "V3SwapResult",
    "VenueKind",
    "VenueQuote",
    "best_execution",
    "compute_swap_step",
    "get_amount0_delta",
    "get_amount1_delta",
    "min_amount_out",
    "net_proceeds",
    "price_from_sqrt_x96",
    "sandwich_exposure",
    "sqrt_price_x96_to_tick",
    "tick_to_sqrt_price_x96",
    "v2_get_amount_in",
    "v2_get_amount_out",
]
