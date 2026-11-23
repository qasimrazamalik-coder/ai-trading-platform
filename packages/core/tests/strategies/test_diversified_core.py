from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from quant_os_core.strategies.diversified_core import (
    CoreMode,
    RebalanceOrder,
    is_rebalance_day,
    rebalance_orders,
    target_weights,
)


def _walk(seed: int, n: int = 260, vol: float = 0.01, drift: float = 0.0) -> list[float]:
    rng = np.random.default_rng(seed)
    return list(100 * np.exp(np.cumsum(rng.normal(drift, vol, n))))


def test_growth_weights_favour_low_volatility_and_sum_to_one() -> None:
    closes = {"CALM": _walk(1, vol=0.005), "WILD": _walk(2, vol=0.02)}
    w = target_weights(closes, CoreMode.GROWTH)
    assert w["CALM"] > 3 * w["WILD"]
    assert Decimal("0.999") <= sum(w.values()) <= 1
    assert all(v >= 0 for v in w.values())


def test_defensive_holds_cash_for_assets_below_their_average() -> None:
    up = [100.0 + i * 0.5 for i in range(260)]
    down = [230.0 - i * 0.5 for i in range(260)]
    noise = np.random.default_rng(3).normal(0, 0.2, 260)
    closes = {"UP": list(np.array(up) + noise), "DOWN": list(np.array(down) + noise)}
    w = target_weights(closes, CoreMode.DEFENSIVE)
    assert w["DOWN"] == 0
    assert 0 < w["UP"] < 1  # the down asset's share stays in cash, not levered into UP


def test_target_vol_scales_down_a_wild_book_and_never_levers() -> None:
    closes = {"A": _walk(4, vol=0.02), "B": _walk(5, vol=0.025)}  # ~30-40% a year
    plain = target_weights(closes, CoreMode.GROWTH)
    capped = target_weights(closes, CoreMode.GROWTH, target_vol=0.10)
    assert sum(capped.values()) < Decimal("0.5")  # most of the book moved to cash
    for symbol in closes:
        assert capped[symbol] < plain[symbol]
    ratio = float(capped["A"]) / float(capped["B"])
    assert ratio == pytest.approx(float(plain["A"]) / float(plain["B"]), rel=0.01)
    calm = {"A": _walk(6, vol=0.002), "B": _walk(7, vol=0.002)}  # ~3% a year
    assert target_weights(calm, CoreMode.GROWTH, target_vol=0.10) == target_weights(
        calm, CoreMode.GROWTH
    )  # below target: unchanged, never scaled above 100%


def test_target_vol_with_all_cash_and_bad_values() -> None:
    falling = {"A": [300.0 - i for i in range(260)]}
    assert target_weights(falling, CoreMode.DEFENSIVE, target_vol=0.10) == {"A": Decimal(0)}
    for bad in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="target_vol"):
            target_weights({"A": _walk(1)}, CoreMode.GROWTH, target_vol=bad)


def test_target_weights_rejects_short_or_bad_history() -> None:
    with pytest.raises(ValueError, match="at least 200"):
        target_weights({"A": _walk(1, n=100)}, CoreMode.DEFENSIVE)
    with pytest.raises(ValueError, match="positive"):
        target_weights({"A": [*_walk(1), -1.0]}, CoreMode.GROWTH)
    with pytest.raises(ValueError):
        target_weights({})


def test_rebalance_day_is_first_run_of_each_month() -> None:
    assert is_rebalance_day(date(2026, 12, 1), None)
    assert is_rebalance_day(date(2026, 12, 1), date(2026, 11, 28))
    assert not is_rebalance_day(date(2026, 12, 15), date(2026, 12, 1))
    assert is_rebalance_day(date(2027, 1, 4), date(2026, 12, 31))


def test_rebalance_from_cash_buys_targets_without_exceeding_cash() -> None:
    targets = {"SPY": Decimal("0.5"), "GLD": Decimal("0.3")}
    orders = rebalance_orders(targets, {}, Decimal("50"))
    assert orders == [
        RebalanceOrder("GLD", "buy", Decimal("15.00")),
        RebalanceOrder("SPY", "buy", Decimal("25.00")),
    ]
    assert sum(o.notional for o in orders) <= Decimal("50")


def test_rebalance_skips_small_drift_and_sells_before_buying() -> None:
    targets = {"SPY": Decimal("0.5"), "GLD": Decimal("0.5"), "XLE": Decimal("0")}
    holdings = {"SPY": Decimal("50.5"), "GLD": Decimal("30"), "XLE": Decimal("19.5")}
    orders = rebalance_orders(targets, holdings, Decimal("0"))
    assert [o.side for o in orders] == ["sell", "buy"]
    assert orders[0] == RebalanceOrder("XLE", "sell", Decimal("19.50"))
    assert orders[1].symbol == "GLD"
    assert "SPY" not in {o.symbol for o in orders}  # 0.5 point drift is inside the band


def test_rebalance_scales_buys_down_when_cash_is_short() -> None:
    targets = {"SPY": Decimal("1")}
    # equity 100, wants 100 in SPY, has 60 held and 40 cash: buy is exactly funded
    orders = rebalance_orders(targets, {"SPY": Decimal("60")}, Decimal("40"))
    assert orders == [RebalanceOrder("SPY", "buy", Decimal("40.00"))]


def test_rebalance_drops_dust_orders_and_rejects_leverage() -> None:
    assert rebalance_orders({"SPY": Decimal("1")}, {"SPY": Decimal("99.5")}, Decimal("0.5")) == []
    with pytest.raises(ValueError, match="long-only"):
        rebalance_orders({"A": Decimal("0.7"), "B": Decimal("0.7")}, {}, Decimal("10"))
    with pytest.raises(ValueError, match="no margin"):
        rebalance_orders({"A": Decimal("1")}, {}, Decimal("-1"))
    with pytest.raises(ValueError):
        RebalanceOrder("A", "short", Decimal("1"))


def _six() -> dict[str, list[float]]:
    vols = (0.002, 0.01, 0.012, 0.015, 0.018, 0.02)  # one very calm fund dominates
    return {f"F{i}": _walk(10 + i, vol=v, drift=0.0005) for i, v in enumerate(vols)}


def test_capped_weight_goes_to_the_other_funds_not_cash() -> None:
    plain = target_weights(_six(), CoreMode.GROWTH)
    assert plain["F0"] > Decimal("0.5")  # the calm fund would take most of the book
    capped = target_weights(_six(), CoreMode.GROWTH, max_weight=0.19)
    assert all(w <= Decimal("0.19") for w in capped.values())
    assert sum(capped.values()) >= Decimal("0.999") * min(Decimal(1), 6 * Decimal("0.19"))
    # the order of the others is kept: calmer still gets at least as much
    assert capped["F1"] >= capped["F5"]


def test_equal_weighting_and_cap_never_lever_or_revive_cash_funds() -> None:
    equal = target_weights(_six(), CoreMode.GROWTH, weighting="equal")
    assert len(set(equal.values())) == 1 and Decimal("0.99") <= sum(equal.values()) <= 1
    up = [100.0 + i * 0.5 for i in range(260)]
    down = [230.0 - i * 0.5 for i in range(260)]
    capped = target_weights(
        {"UP": up, "DOWN": down}, CoreMode.DEFENSIVE, weighting="equal", max_weight=0.3
    )
    assert capped["DOWN"] == 0 and capped["UP"] == Decimal("0.3")  # the rest stays cash
    with pytest.raises(ValueError):
        target_weights(_six(), weighting="carry")
    with pytest.raises(ValueError):
        target_weights(_six(), max_weight=1.5)


def test_momentum_weights_follow_six_month_gains_and_hold_cash_otherwise() -> None:
    n = 260
    fast = [100.0 * (1.002**i) for i in range(n)]
    slow = [100.0 * (1.0005**i) for i in range(n)]
    falling = [100.0 * (0.999**i) for i in range(n)]
    w = target_weights(
        {"FAST": fast, "SLOW": slow, "DOWN": falling}, CoreMode.GROWTH, weighting="momentum"
    )
    assert w["DOWN"] == 0 and w["FAST"] > 3 * w["SLOW"]
    assert Decimal("0.999") <= sum(w.values()) <= 1
    cash = target_weights({"DOWN": falling}, CoreMode.GROWTH, weighting="momentum")
    assert cash == {"DOWN": Decimal(0)}


def test_symbol_caps_keep_a_small_crypto_sleeve() -> None:
    closes = {
        "BTC/USD": [100.0 * (1.004**i) for i in range(260)],
        "FUND": [100.0 * (1.001**i) for i in range(260)],
    }
    w = target_weights(closes, CoreMode.GROWTH, weighting="momentum", symbol_caps={"BTC/USD": 0.10})
    assert w["BTC/USD"] == Decimal("0.1")  # capped; the excess goes to FUND
    assert w["FUND"] == Decimal("0.9")


def test_top_momentum_holds_the_best_risers_equally() -> None:
    n = 260
    closes = {
        "A": [100.0 * 1.003**i for i in range(n)],
        "B": [100.0 * 1.002**i for i in range(n)],
        "C": [100.0 * 1.001**i for i in range(n)],
        "D": [100.0 * 0.999**i for i in range(n)],
    }
    w = target_weights(closes, CoreMode.GROWTH, weighting="top_momentum", top_n=2)
    assert w["A"] == w["B"] == Decimal("0.5") and w["C"] == w["D"] == 0
    fallers = {"D": closes["D"]}
    assert target_weights(fallers, CoreMode.GROWTH, weighting="top_momentum") == {"D": Decimal(0)}
