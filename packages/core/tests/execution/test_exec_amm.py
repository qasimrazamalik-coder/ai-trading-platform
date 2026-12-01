"""Tests for the simulated DEX/AMM execution math (Uniswap v2 and v3).

Expected values are worked out by hand from the whitepaper formulas, or from an independent
high-precision Decimal reference, never from the implementation under test.
"""

from decimal import Decimal, localcontext

import pytest

from quant_os_core.execution.amm import (
    MAX_SQRT_RATIO,
    MAX_TICK,
    MIN_SQRT_RATIO,
    MIN_TICK,
    Q96,
    GasModel,
    V2Pool,
    V3Pool,
    VenueKind,
    VenueQuote,
    best_execution,
    compute_swap_step,
    get_amount0_delta,
    get_amount1_delta,
    min_amount_out,
    net_proceeds,
    price_from_sqrt_x96,
    sandwich_exposure,
    sqrt_price_x96_to_tick,
    tick_to_sqrt_price_x96,
    v2_get_amount_in,
    v2_get_amount_out,
)

ETH = 10**18
USDC = 10**6


def _eth_usdc_pool() -> V2Pool:
    # 100 ETH (18 decimals) against 200,000 USDC (6 decimals): mid price 2000 USDC per ETH.
    return V2Pool(100 * ETH, 200_000 * USDC, decimals0=18, decimals1=6, fee_bps=30)


def _reference_sqrt_x96(tick: int) -> Decimal:
    """Independent reference: sqrt(1.0001 ** tick) * 2**96 via integer power and sqrt."""
    with localcontext() as ctx:
        ctx.prec = 150
        return (Decimal("1.0001") ** tick).sqrt() * Q96


# --------------------------------------------------------------------------------- Uniswap v2


def test_v2_amount_out_matches_contract_formula():
    # 1 ETH in: 997e18 * 2e11 // (100e18 * 1000 + 997e18) = 1.994e32 / 1.00997e23
    # = 1974.316068... USDC, floored to 1974316068 raw units.
    out = v2_get_amount_out(ETH, 100 * ETH, 200_000 * USDC)
    assert out == 1_974_316_068
    assert out == 997 * ETH * 200_000 * USDC // (100 * ETH * 1000 + 997 * ETH)


def test_v2_amount_in_matches_contract_formula():
    # Buy exactly 1000 USDC: 100e18 * 1000e6 * 1000 // ((200000e6 - 1000e6) * 997) + 1.
    amount_in = v2_get_amount_in(1000 * USDC, 100 * ETH, 200_000 * USDC)
    expected = 100 * ETH * 1000 * USDC * 1000 // ((200_000 - 1000) * USDC * 997) + 1
    assert amount_in == expected
    # 1e23 / 198403 = 504024636724243081.99..., floored, plus one.
    assert amount_in == 504_024_636_724_243_082


def test_v2_zero_fee_is_pure_constant_product():
    # x*y=k with no fee: 10 in to 100/100 gives floor(10*100/110) = 9.
    assert v2_get_amount_out(10, 100, 100, fee_bps=0) == 9


def test_v2_round_trip_consistency():
    reserves = (100 * ETH, 200_000 * USDC)
    out = v2_get_amount_out(ETH, *reserves)
    # Asking for that output never costs more than the original input ...
    assert v2_get_amount_in(out, *reserves) <= ETH
    # ... and paying the quoted input always delivers at least the requested output.
    wanted = 1234 * USDC
    assert v2_get_amount_out(v2_get_amount_in(wanted, *reserves), *reserves) >= wanted


def test_v2_k_never_decreases_after_swaps():
    pool = _eth_usdc_pool()
    k_before = pool.reserve0 * pool.reserve1
    after = pool.swap(0, Decimal("3.5"))
    assert after.reserve0 * after.reserve1 > k_before
    back = after.swap(1, Decimal("5000"))
    assert back.reserve0 * back.reserve1 > after.reserve0 * after.reserve1
    # The original snapshot is untouched.
    assert pool.reserve0 * pool.reserve1 == k_before


def test_v2_swap_updates_reserves_by_quoted_amounts():
    pool = _eth_usdc_pool()
    after = pool.swap(0, Decimal("1"))
    assert after.reserve0 == 101 * ETH
    assert after.reserve1 == 200_000 * USDC - 1_974_316_068
    reverse = pool.swap(1, Decimal("2000"))
    assert reverse.reserve1 == 202_000 * USDC
    assert reverse.reserve0 == 100 * ETH - v2_get_amount_out(2000 * USDC, 200_000 * USDC, 100 * ETH)


def test_v2_quote_handles_decimals():
    quote = _eth_usdc_pool().quote(0, Decimal("1"))
    assert quote.amount_in == Decimal("1")
    assert quote.amount_in_raw == ETH
    assert quote.amount_out == Decimal("1974.316068")
    assert quote.amount_out_raw == 1_974_316_068
    assert quote.mid_price == Decimal("2000")
    assert quote.execution_price == Decimal("1974.316068")
    # (1 - 1974.316068 / 2000) * 10000 = 128.41966 bps, fee included.
    assert quote.price_impact_bps == Decimal("128.41966")
    assert quote.fee_paid == Decimal("0.003")
    assert quote.decimals_out == 6


def test_v2_quote_reverse_direction_and_input_rounding():
    pool = _eth_usdc_pool()
    # USDC has 6 decimals, so the 7th decimal is dropped (rounded down).
    quote = pool.quote(1, Decimal("2000.0000009"))
    assert quote.amount_in_raw == 2000 * USDC
    assert quote.mid_price == Decimal("0.0005")
    assert quote.amount_out_raw == v2_get_amount_out(2000 * USDC, 200_000 * USDC, 100 * ETH)


def test_v2_price_impact_grows_with_size():
    pool = _eth_usdc_pool()
    impacts = [pool.quote(0, Decimal(size)).price_impact_bps for size in ("0.01", "1", "10")]
    assert impacts[0] < impacts[1] < impacts[2]
    # A tiny trade costs about the 30 bps fee and almost no curve impact.
    assert Decimal("30") < impacts[0] < Decimal("31.1")


# --------------------------------------------------------------------------------- v3 tick math


def test_tick_zero_is_exactly_q96():
    assert tick_to_sqrt_price_x96(0) == Q96 == 79_228_162_514_264_337_593_543_950_336


def test_ticks_plus_minus_one():
    # sqrt(1.0001) * 2**96 = 1.0000499987500625 * 2**96
    assert tick_to_sqrt_price_x96(1) == 79_232_123_823_359_799_118_286_999_567
    assert tick_to_sqrt_price_x96(-1) == 79_224_201_403_219_477_170_569_942_573


@pytest.mark.parametrize(
    "tick",
    [MIN_TICK, -500_000, -100_000, -12_345, -1, 0, 1, 12_345, 100_000, 500_000, MAX_TICK],
)
def test_tick_math_within_one_unit_of_reference(tick):
    assert abs(tick_to_sqrt_price_x96(tick) - _reference_sqrt_x96(tick)) <= 1


def test_bounds_match_known_min_ratio():
    assert tick_to_sqrt_price_x96(MIN_TICK) == MIN_SQRT_RATIO
    assert tick_to_sqrt_price_x96(MAX_TICK) == MAX_SQRT_RATIO
    # The on-chain MIN_SQRT_RATIO is 4295128739 (the contract rounds up).
    assert abs(MIN_SQRT_RATIO - 4_295_128_739) <= 1


@pytest.mark.parametrize("tick", [MIN_TICK, -887_000, -60, -1, 0, 1, 60, 200_000, MAX_TICK - 1])
def test_sqrt_price_to_tick_round_trip(tick):
    sqrt_price = tick_to_sqrt_price_x96(tick)
    assert sqrt_price_x96_to_tick(sqrt_price) == tick
    # One unit above the boundary is still the same tick, one unit below is the tick before.
    assert sqrt_price_x96_to_tick(sqrt_price + 1) == tick
    if tick > MIN_TICK:
        assert sqrt_price_x96_to_tick(sqrt_price - 1) == tick - 1


def test_price_from_sqrt_with_decimals():
    assert price_from_sqrt_x96(Q96) == Decimal(1)
    assert price_from_sqrt_x96(2 * Q96) == Decimal(4)
    # Raw ratio 1 with WETH (18) as token0 and USDC (6) as token1 is 1e12 USDC per WETH.
    assert price_from_sqrt_x96(Q96, 18, 6) == Decimal("1e12")
    # 2000 USDC per WETH is a raw ratio of 2000e6 / 1e18 = 2e-9.
    with localcontext() as ctx:
        ctx.prec = 80
        sqrt_price = int((Decimal("2e-9").sqrt() * Q96).to_integral_value())
    assert abs(price_from_sqrt_x96(sqrt_price, 18, 6) - Decimal(2000)) < Decimal("1e-20")


# --------------------------------------------------------------------------------- amount deltas


def test_amount_deltas_exact_cases():
    # P from 1 to 4 (sqrt 1 -> 2) with L = 2**96: dy = L*(2-1) = 2**96, dx = L*(1 - 1/2) = 2**95.
    for round_up in (True, False):
        assert get_amount1_delta(Q96, 2 * Q96, Q96, round_up) == Q96
        assert get_amount0_delta(Q96, 2 * Q96, Q96, round_up) == Q96 // 2


def test_amount_deltas_match_closed_form_and_rounding():
    sqrt_a = Q96
    sqrt_b = tick_to_sqrt_price_x96(1000)
    liquidity = 10**18
    with localcontext() as ctx:
        ctx.prec = 80
        exact1 = Decimal(liquidity) * (sqrt_b - sqrt_a) / Q96
        exact0 = Decimal(liquidity) * Q96 * (sqrt_b - sqrt_a) / (Decimal(sqrt_a) * sqrt_b)
    down1 = get_amount1_delta(sqrt_a, sqrt_b, liquidity, False)
    up1 = get_amount1_delta(sqrt_a, sqrt_b, liquidity, True)
    down0 = get_amount0_delta(sqrt_a, sqrt_b, liquidity, False)
    up0 = get_amount0_delta(sqrt_a, sqrt_b, liquidity, True)
    assert down1 < exact1 < up1 == down1 + 1
    assert down0 < exact0 < up0 == down0 + 1
    # Argument order does not matter.
    assert get_amount1_delta(sqrt_b, sqrt_a, liquidity, True) == up1
    assert get_amount0_delta(sqrt_b, sqrt_a, liquidity, False) == down0


def test_amount_deltas_zero_liquidity():
    assert get_amount0_delta(Q96, 2 * Q96, 0, True) == 0
    assert get_amount1_delta(Q96, 2 * Q96, 0, True) == 0


# --------------------------------------------------------------------------------- swap step


def test_swap_step_zero_for_one_matches_closed_form():
    liquidity, amount, fee = 10**21, 10**18, 3000
    step = compute_swap_step(Q96, MIN_SQRT_RATIO + 1, liquidity, amount, fee)
    x_less_fee = amount * 997_000 // 1_000_000
    with localcontext() as ctx:
        ctx.prec = 80
        # sqrtP' = L*sqrtP / (L + x*sqrtP) in real numbers (sqrtP = 1 here).
        new_sqrt = Decimal(liquidity) / (liquidity + x_less_fee) * Q96
        out = Decimal(liquidity) * (Q96 - new_sqrt) / Q96
    assert abs(step.sqrt_price_next_x96 - new_sqrt) <= 1
    assert abs(step.amount_out - out) <= 1
    assert step.amount_out <= out  # output rounds down
    assert step.amount_in + step.fee_amount == amount
    assert abs(step.fee_amount - amount * fee // 1_000_000) <= 1


def test_swap_step_one_for_zero_matches_closed_form():
    liquidity, amount, fee = 10**21, 10**18, 500
    step = compute_swap_step(Q96, MAX_SQRT_RATIO - 1, liquidity, amount, fee)
    y_less_fee = amount * (1_000_000 - fee) // 1_000_000
    assert step.sqrt_price_next_x96 == Q96 + (y_less_fee << 96) // liquidity
    with localcontext() as ctx:
        ctx.prec = 80
        new_sqrt = Decimal(Q96 + y_less_fee * Decimal(Q96) / liquidity)
        out = Decimal(liquidity) * Q96 * (new_sqrt - Q96) / (new_sqrt * Q96)
    assert abs(step.amount_out - out) <= 1
    assert step.amount_in + step.fee_amount == amount
    assert abs(step.fee_amount - amount * fee // 1_000_000) <= 1


def test_swap_step_stops_at_target_and_charges_fee_on_used_input():
    liquidity, fee = 10**21, 3000
    target = tick_to_sqrt_price_x96(-10)
    step = compute_swap_step(Q96, target, liquidity, 10**24, fee)
    assert step.sqrt_price_next_x96 == target
    assert step.amount_in == get_amount0_delta(target, Q96, liquidity, True)
    assert step.amount_out == get_amount1_delta(target, Q96, liquidity, False)
    assert step.fee_amount == -(-step.amount_in * fee // (1_000_000 - fee))


def test_swap_step_zero_liquidity_moves_price_for_free():
    target = tick_to_sqrt_price_x96(60)
    step = compute_swap_step(Q96, target, 0, 1000, 3000)
    assert (step.sqrt_price_next_x96, step.amount_in, step.amount_out, step.fee_amount) == (
        target,
        0,
        0,
        0,
    )


# --------------------------------------------------------------------------------- v3 pool

A, B, C = 10**20, 2 * 10**20, 3 * 10**20
# Three positions: A on [-1800, 1800], B on [-600, 600], C on [-120, 120].
THREE_RANGE_TICKS = {-1800: A, -600: B, -120: C, 120: -C, 600: -B, 1800: -A}
FEE = 3000


def _three_range_pool(**overrides) -> V3Pool:
    params = {
        "sqrt_price_x96": Q96,
        "liquidity": A + B + C,
        "tick": 0,
        "tick_spacing": 60,
        "fee_pips": FEE,
        "ticks": THREE_RANGE_TICKS,
        "decimals0": 18,
        "decimals1": 18,
    }
    params.update(overrides)
    return V3Pool(**params)


def _segment_totals(segments, zero_for_one):
    """Sum the hand-built per-range amounts: (start_tick, end_tick, liquidity)."""
    amount_in = amount_out = fees = 0
    for start, end, liquidity in segments:
        s_start, s_end = tick_to_sqrt_price_x96(start), tick_to_sqrt_price_x96(end)
        if zero_for_one:
            used = get_amount0_delta(s_end, s_start, liquidity, True)
            got = get_amount1_delta(s_end, s_start, liquidity, False)
        else:
            used = get_amount1_delta(s_start, s_end, liquidity, True)
            got = get_amount0_delta(s_start, s_end, liquidity, False)
        fee = -(-used * FEE // (1_000_000 - FEE))
        amount_in += used + fee
        amount_out += got
        fees += fee
    return amount_in, amount_out, fees


def test_v3_multi_tick_crossing_down_updates_liquidity():
    pool = _three_range_pool()
    limit = tick_to_sqrt_price_x96(-1200)
    result = pool.quote_exact_input(True, 10**30, sqrt_price_limit_x96=limit)
    assert result.ticks_crossed == (-120, -600)
    # Moving down, crossing subtracts liquidity_net: A+B+C -> A+B -> A.
    assert result.liquidity == A
    assert result.sqrt_price_x96 == limit
    assert result.tick == -1200
    expected_in, expected_out, expected_fees = _segment_totals(
        [(0, -120, A + B + C), (-120, -600, A + B), (-600, -1200, A)], True
    )
    assert result.amount_in == expected_in
    assert result.amount_out == expected_out
    assert result.fee_amount == expected_fees
    assert result.amount_remaining == 10**30 - expected_in
    assert result.price == price_from_sqrt_x96(limit, 18, 18)


def test_v3_multi_tick_crossing_up_updates_liquidity():
    pool = _three_range_pool()
    limit = tick_to_sqrt_price_x96(900)
    result = pool.quote_exact_input(False, 10**30, sqrt_price_limit_x96=limit)
    assert result.ticks_crossed == (120, 600)
    # Moving up, crossing adds liquidity_net (negative at upper bounds): -> A+B -> A.
    assert result.liquidity == A
    assert result.tick == 900
    expected_in, expected_out, _ = _segment_totals(
        [(0, 120, A + B + C), (120, 600, A + B), (600, 900, A)], False
    )
    assert result.amount_in == expected_in
    assert result.amount_out == expected_out


def test_v3_small_swap_stays_in_range_and_matches_single_step():
    pool = _three_range_pool()
    result = pool.quote_exact_input(True, 10**15)
    step = compute_swap_step(Q96, tick_to_sqrt_price_x96(-120), A + B + C, 10**15, FEE)
    assert result.ticks_crossed == ()
    assert result.liquidity == A + B + C
    assert result.amount_out == step.amount_out
    assert result.amount_in == 10**15
    assert result.amount_remaining == 0
    assert result.sqrt_price_x96 == step.sqrt_price_next_x96
    assert result.tick == sqrt_price_x96_to_tick(step.sqrt_price_next_x96) == -1
    # fee ~= amount_in * fee_pips / 1e6
    assert abs(result.fee_amount - 10**15 * FEE // 1_000_000) <= 1


def test_v3_dust_input_is_all_fee_and_price_does_not_move():
    result = _three_range_pool().quote_exact_input(True, 1)
    assert (result.amount_out, result.fee_amount, result.sqrt_price_x96, result.tick) == (
        0,
        1,
        Q96,
        0,
    )


def test_v3_price_limit_stops_swap_inside_range():
    pool = _three_range_pool()
    limit = tick_to_sqrt_price_x96(-30)
    result = pool.quote_exact_input(True, 10**30, sqrt_price_limit_x96=limit)
    assert result.sqrt_price_x96 == limit
    assert result.ticks_crossed == ()
    assert result.amount_remaining > 0
    assert result.amount_in == _segment_totals([(0, -30, A + B + C)], True)[0]


def test_v3_runs_out_of_liquidity_downward():
    result = _three_range_pool().quote_exact_input(True, 10**30)
    assert result.ticks_crossed == (-120, -600, -1800)
    assert result.liquidity == 0
    assert result.sqrt_price_x96 == MIN_SQRT_RATIO + 1
    assert result.tick == MIN_TICK
    assert result.amount_remaining > 0
    assert (
        result.amount_out
        == _segment_totals([(0, -120, A + B + C), (-120, -600, A + B), (-600, -1800, A)], True)[1]
    )


def test_v3_runs_out_of_liquidity_upward():
    result = _three_range_pool().quote_exact_input(False, 10**30)
    assert result.ticks_crossed == (120, 600, 1800)
    assert result.liquidity == 0
    assert result.sqrt_price_x96 == MAX_SQRT_RATIO - 1
    assert result.amount_remaining > 0


def test_v3_starting_on_initialized_tick_crosses_it_first():
    # At tick -120 position C ([-120, 120]) is active, so L = A+B+C.
    sqrt_price = tick_to_sqrt_price_x96(-120)
    pool = _three_range_pool(sqrt_price_x96=sqrt_price, tick=-120)
    result = pool.quote_exact_input(True, 10**30, sqrt_price_limit_x96=tick_to_sqrt_price_x96(-300))
    assert result.ticks_crossed == (-120,)
    assert result.liquidity == A + B
    # The same boundary after a downward swap stores tick -121; that state is valid too.
    after = _three_range_pool(sqrt_price_x96=sqrt_price, tick=-121, liquidity=A + B)
    assert after.tick == -121


def test_v3_pool_is_immutable_snapshot():
    source = dict(THREE_RANGE_TICKS)
    pool = _three_range_pool(ticks=source)
    source[60] = 1
    assert 60 not in pool.ticks
    with pytest.raises(TypeError):
        pool.ticks[60] = 1  # type: ignore[index]


def test_v3_inconsistent_liquidity_net_raises():
    pool = _three_range_pool(ticks={-60: 5 * A}, liquidity=A)
    with pytest.raises(ValueError, match="below zero"):
        pool.quote_exact_input(True, 10**30)


# --------------------------------------------------------------------------------- costs


def test_gas_model_cost_in_decimal():
    gas = GasModel(
        gas_units=150_000,
        base_fee_gwei=Decimal("20"),
        priority_fee_gwei=Decimal("1.5"),
        native_price_quote=Decimal("2000"),
    )
    # 150000 * 21.5 gwei = 3,225,000 gwei = 0.003225 ETH; at 2000 that is 6.45.
    assert gas.cost_native() == Decimal("0.003225")
    assert gas.cost_quote() == Decimal("6.45")
    assert isinstance(gas.cost_quote(), Decimal)


def test_min_amount_out_and_net_proceeds():
    quote = _eth_usdc_pool().quote(0, Decimal("1"))
    # 1974316068 * 9950 // 10000 = 1964444487 raw -> 1964.444487 USDC.
    assert min_amount_out(quote, 50) == Decimal("1964.444487")
    assert min_amount_out(quote, 0) == quote.amount_out
    assert min_amount_out(quote, 10_000) == Decimal(0)
    gas = GasModel(21_000, Decimal("10"), Decimal("0"), Decimal("2000"))
    # 21000 * 10 gwei = 0.00021 ETH = 0.42 USDC.
    assert net_proceeds(quote, gas) == Decimal("1973.896068")


def test_sandwich_exposure_zero_at_zero_tolerance():
    exposure = sandwich_exposure(_eth_usdc_pool(), Decimal("1"), 0)
    assert exposure.extra_loss == 0
    assert exposure.victim_out_attacked == exposure.victim_out_clean == Decimal("1974.316068")
    assert exposure.extra_loss_bps == 0


def test_sandwich_exposure_grows_with_tolerance_and_stays_within_it():
    pool = _eth_usdc_pool()
    losses = []
    for bps in (10, 50, 100, 300):
        exposure = sandwich_exposure(pool, Decimal("1"), bps)
        quote = pool.quote(0, Decimal("1"))
        minimum = min_amount_out(quote, bps)
        # The attacked output still clears the user's minimum ...
        assert exposure.victim_out_attacked >= minimum
        assert exposure.extra_loss <= quote.amount_out - minimum
        # ... and the loss uses up almost the whole tolerance (the minimum is floored, so a
        # fraction of a raw unit can push it a hair above the nominal bps).
        assert Decimal(bps) - 1 < exposure.extra_loss_bps < Decimal(bps) + Decimal("0.01")
        assert exposure.front_run_in > 0
        losses.append(exposure.extra_loss)
    assert losses == sorted(losses) and len(set(losses)) == len(losses)


def test_sandwich_exposure_large_tolerance_needs_front_run_beyond_pool_size():
    # At 90% tolerance a front-run the size of the whole reserve is not enough; the search
    # has to grow past it.
    pool = _eth_usdc_pool()
    exposure = sandwich_exposure(pool, Decimal("1"), 9000)
    assert exposure.front_run_in > Decimal(100)
    assert Decimal(8999) < exposure.extra_loss_bps < Decimal("9000.01")


def test_sandwich_exposure_when_no_front_run_fits():
    # 10 in to a 100/100 pool gives 9 out; even a 1-unit front-run drops it to 8, so at zero
    # tolerance the attacker cannot trade at all.
    exposure = sandwich_exposure(V2Pool(100, 100, decimals0=0, decimals1=0), Decimal(10), 0)
    assert exposure.front_run_in == 0
    assert exposure.victim_out_attacked == exposure.victim_out_clean == 9
    assert exposure.extra_loss == 0


def test_sandwich_exposure_reverse_direction():
    exposure = sandwich_exposure(_eth_usdc_pool(), Decimal("2000"), 100, token_in=1)
    assert exposure.extra_loss > 0
    assert exposure.victim_out_clean > exposure.victim_out_attacked


def test_sandwich_exposure_when_minimum_rounds_to_zero():
    # 2 in to 1e6/1e6 (no decimals) gives 1 out; at 1% tolerance the minimum floors to 0,
    # so the attacker can push the victim's output all the way to zero.
    pool = V2Pool(10**6, 10**6, decimals0=0, decimals1=0)
    exposure = sandwich_exposure(pool, Decimal("2"), 100)
    assert exposure.victim_out_clean == 1
    assert exposure.victim_out_attacked == 0
    assert exposure.extra_loss_bps == 10_000


def test_sandwich_exposure_when_clean_output_is_zero():
    pool = V2Pool(10**6, 10**6, decimals0=0, decimals1=0)
    exposure = sandwich_exposure(pool, Decimal("1"), 0)
    assert exposure.victim_out_clean == 0
    assert exposure.extra_loss == 0
    assert exposure.extra_loss_bps == 0


# --------------------------------------------------------------------------------- venue choice


def test_best_execution_picks_higher_net():
    cex = VenueQuote.from_gross(
        "binance", Decimal("1990"), kind=VenueKind.CEX, fees=Decimal("1.99")
    )
    dex = VenueQuote.from_gross("uniswap-v2", Decimal("1974.316068"), gas=Decimal("6.45"))
    assert cex.amount_out_net == Decimal("1988.01")
    assert dex.amount_out_net == Decimal("1967.866068")
    assert best_execution([dex, cex]) is cex


def test_best_execution_ties_are_deterministic():
    cheap = VenueQuote("zeta", Decimal("100"), fees=Decimal("1"))
    costly = VenueQuote("alpha", Decimal("100"), fees=Decimal("2"))
    assert best_execution([costly, cheap]) is cheap
    assert best_execution([cheap, costly]) is cheap
    first = VenueQuote("alpha", Decimal("100"))
    second = VenueQuote("beta", Decimal("100"), kind=VenueKind.CEX)
    assert best_execution([second, first]) is first
    assert best_execution([first, second]) is first


# --------------------------------------------------------------------------------- errors


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: v2_get_amount_out(0, 1, 1), "amount_in must be > 0"),
        (lambda: v2_get_amount_out(1.0, 1, 1), "must be an int"),
        (lambda: v2_get_amount_out(True, 1, 1), "must be an int"),
        (lambda: v2_get_amount_out(1, 0, 1), "reserves must be > 0"),
        (lambda: v2_get_amount_out(1, 1, 1, fee_bps=10_000), "fee_bps"),
        (lambda: v2_get_amount_in(0, 1, 1), "amount_out must be > 0"),
        (lambda: v2_get_amount_in(5, 10, 5), "amount_out must be < reserve_out"),
        (lambda: V2Pool(0, 1), "reserves must be > 0"),
        (lambda: V2Pool(1, 1, decimals0=78), "decimals0"),
        (lambda: V2Pool(1, 1, fee_bps=-1), "fee_bps"),
        (lambda: _eth_usdc_pool().quote(2, Decimal(1)), "token_in"),
        (lambda: _eth_usdc_pool().quote(True, Decimal(1)), "token_in"),
        (lambda: _eth_usdc_pool().quote(0, 1.0), "must be a Decimal"),
        (lambda: _eth_usdc_pool().quote(0, Decimal("NaN")), "finite"),
        (lambda: _eth_usdc_pool().quote(0, Decimal(0)), "amount_in must be > 0"),
        (lambda: _eth_usdc_pool().quote(1, Decimal("1e-7")), "rounds to zero"),
        (lambda: tick_to_sqrt_price_x96(MAX_TICK + 1), "tick must be in"),
        (lambda: sqrt_price_x96_to_tick(MAX_SQRT_RATIO), "MIN_SQRT_RATIO"),
        (lambda: sqrt_price_x96_to_tick(MIN_SQRT_RATIO - 1), "MIN_SQRT_RATIO"),
        (lambda: price_from_sqrt_x96(0), "must be > 0"),
        (lambda: get_amount0_delta(Q96, Q96, -1, True), "liquidity must be >= 0"),
        (lambda: compute_swap_step(Q96, Q96, -1, 1, 0), "liquidity must be >= 0"),
        (lambda: compute_swap_step(Q96, Q96, 1, -1, 0), "amount_remaining"),
        (lambda: compute_swap_step(Q96, Q96, 1, 1, 1_000_000), "fee_pips"),
        (lambda: _three_range_pool(sqrt_price_x96=MAX_SQRT_RATIO), "MIN_SQRT_RATIO"),
        (lambda: _three_range_pool(liquidity=-1), "liquidity must be >= 0"),
        (lambda: _three_range_pool(tick=5), "inconsistent"),
        (
            lambda: _three_range_pool(sqrt_price_x96=MAX_SQRT_RATIO - 1, tick=MAX_TICK),
            "inconsistent",
        ),
        (lambda: _three_range_pool(tick_spacing=0), "tick_spacing"),
        (lambda: _three_range_pool(fee_pips=-1), "fee_pips"),
        (lambda: _three_range_pool(decimals1=-1), "decimals1"),
        (lambda: _three_range_pool(ticks=[(60, 1)]), "mapping"),
        (lambda: _three_range_pool(ticks={61: 1}), "multiples of tick_spacing"),
        (lambda: _three_range_pool(ticks={60: Decimal(1)}), "liquidity_net"),
        (lambda: _three_range_pool().quote_exact_input(True, 0), "amount_in must be > 0"),
        (
            lambda: _three_range_pool().quote_exact_input(True, 1, sqrt_price_limit_x96=2 * Q96),
            "below the price",
        ),
        (
            lambda: _three_range_pool().quote_exact_input(
                True, 1, sqrt_price_limit_x96=MIN_SQRT_RATIO
            ),
            "below the price",
        ),
        (
            lambda: _three_range_pool().quote_exact_input(False, 1, sqrt_price_limit_x96=Q96 // 2),
            "above the price",
        ),
        (lambda: GasModel(-1, Decimal(1), Decimal(0), Decimal(1)), "gas_units"),
        (lambda: GasModel(1, Decimal(-1), Decimal(0), Decimal(1)), "base_fee_gwei"),
        (lambda: GasModel(1, Decimal(1), 0.5, Decimal(1)), "must be a Decimal"),
        (lambda: GasModel(1, Decimal(1), Decimal(0), Decimal(-2)), "native_price_quote"),
        (lambda: min_amount_out(_eth_usdc_pool().quote(0, Decimal(1)), 10_001), "slippage_bps"),
        (lambda: min_amount_out(_eth_usdc_pool().quote(0, Decimal(1)), -1), "slippage_bps"),
        (lambda: sandwich_exposure("pool", Decimal(1), 0), "V2Pool"),  # type: ignore[arg-type]
        (lambda: sandwich_exposure(_eth_usdc_pool(), Decimal(1), 10_000), "slippage_bps"),
        (lambda: sandwich_exposure(_eth_usdc_pool(), Decimal(1), 0, token_in=3), "token_in"),
        (lambda: VenueQuote(" ", Decimal(1)), "venue"),
        (lambda: VenueQuote("x", 1.0), "must be a Decimal"),  # type: ignore[arg-type]
        (lambda: VenueQuote("x", Decimal(1), kind="cex"), "VenueKind"),  # type: ignore[arg-type]
        (lambda: VenueQuote("x", Decimal(1), fees=Decimal(-1)), "fees"),
        (lambda: VenueQuote("x", Decimal(1), gas=Decimal(-1)), "gas"),
        (lambda: VenueQuote.from_gross("x", Decimal(1), gas=1.0), "must be a Decimal"),
        (lambda: best_execution([]), "must not be empty"),
        (lambda: best_execution([Decimal(1)]), "VenueQuote"),  # type: ignore[list-item]
        (
            lambda: best_execution([VenueQuote("x", Decimal(1)), VenueQuote("x", Decimal(2))]),
            "unique",
        ),
    ],
)
def test_value_errors(call, match):
    with pytest.raises(ValueError, match=match):
        call()
