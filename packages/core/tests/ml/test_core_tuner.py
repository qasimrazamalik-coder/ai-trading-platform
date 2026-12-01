import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from quant_os_core.ml import core_tuner
from quant_os_core.ml.champion import GateResult
from quant_os_core.ml.core_tuner import (
    DEFAULT_CANDIDATES,
    CoreCandidate,
    TuneResult,
    apply_to_config,
    fold_scores,
    load_prices,
    main,
    mc_drawdown_95,
    simulate,
    tune,
)
from quant_os_core.ops.state import StateStore
from quant_os_core.strategies.diversified_core import CoreMode


def _market(n: int = 1600, seed: int = 11) -> tuple[list[date], dict[str, list[float]]]:
    rng = np.random.default_rng(seed)
    days: list[date] = []
    d = date(2015, 1, 1)
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    vols = {"CALM": 0.006, "MID": 0.012, "WILD": 0.025}
    prices = {s: list(100 * np.exp(np.cumsum(rng.normal(0.0003, v, n)))) for s, v in vols.items()}
    return days, prices


def test_simulate_is_net_of_cost_and_vol_target_lowers_risk() -> None:
    days, prices = _market()
    plain = simulate(days, prices, CoreCandidate(CoreMode.GROWTH, None), cost=0.0)
    capped = simulate(days, prices, CoreCandidate(CoreMode.GROWTH, 0.05), cost=0.0)
    costly = simulate(days, prices, CoreCandidate(CoreMode.GROWTH, None), cost=0.01)
    assert len(plain) == len(days) - 1
    assert np.std(capped) < np.std(plain)
    assert costly.sum() < plain.sum()  # costs are charged on turnover


def test_each_decision_sees_only_the_previous_close(monkeypatch: pytest.MonkeyPatch) -> None:
    days, prices = _market(n=700)
    seen: list[dict[str, float]] = []
    real = core_tuner.target_weights

    def spy(window, mode, *, target_vol=None):  # type: ignore[no-untyped-def]
        seen.append({s: w[-1] for s, w in window.items()})
        return real(window, mode, target_vol=target_vol)

    monkeypatch.setattr(core_tuner, "target_weights", spy)
    simulate(days, prices, CoreCandidate(CoreMode.GROWTH, None))
    expected = [
        t
        for t in range(core_tuner.WARMUP, len(days))
        if t == core_tuner.WARMUP or days[t].month != days[t - 1].month
    ]
    assert len(seen) == len(expected)
    for last, t in zip(seen, expected, strict=True):
        assert last == {s: pytest.approx(p[t - 1]) for s, p in prices.items()}


def _tune_spy(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, float]]:
    """Make growth/off the deterministic winner and capture the gate's inputs."""

    calls: list[dict[str, float]] = []
    monkeypatch.setattr(core_tuner, "fold_scores", lambda r, fold_days=252: [float(np.std(r))] * 6)

    def gate(store, name, version, champ, chall, *, deflated_sharpe, pbo):  # type: ignore[no-untyped-def]
        calls.append({"dsr": deflated_sharpe, "pbo": pbo})
        return GateResult(True, "promoted in test", 1.0, 0.1)

    monkeypatch.setattr(core_tuner, "run_gate", gate)
    return calls


def test_tune_keeps_owner_mode_unless_allowed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _tune_spy(monkeypatch)
    days, prices = _market()
    champion = CoreCandidate(CoreMode.DEFENSIVE, None)
    store = StateStore(tmp_path / "s.db")
    locked = tune(days, prices, champion, DEFAULT_CANDIDATES, store, max_drawdown=1.0)
    assert locked.challenger.mode is CoreMode.DEFENSIVE
    free = tune(
        days,
        prices,
        champion,
        DEFAULT_CANDIDATES,
        store,
        max_drawdown=1.0,
        allow_mode_change=True,
    )
    assert free.challenger == CoreCandidate(CoreMode.GROWTH, None)
    assert free.gate is not None and free.gate.promote


def test_tune_rejects_over_budget_drawdown_before_the_gate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _tune_spy(monkeypatch)
    days, prices = _market()
    store = StateStore(tmp_path / "s.db")
    result = tune(
        days,
        prices,
        CoreCandidate(CoreMode.DEFENSIVE, None),
        DEFAULT_CANDIDATES,
        store,
        max_drawdown=0.0001,
        allow_mode_change=True,
    )
    assert calls == [] and result.gate is None
    assert "drawdown over budget" in result.reason
    assert store.champion(core_tuner.MODEL_NAME) is None
    assert json.loads(store.get_value(core_tuner.LAST_KEY))["promote"] is False


def test_tune_fails_closed_when_statistics_cannot_be_computed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _tune_spy(monkeypatch)

    def boom(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise ValueError("untestable")

    monkeypatch.setattr(core_tuner, "deflated_sharpe_ratio", boom)
    monkeypatch.setattr(core_tuner, "probability_backtest_overfitting", boom)
    days, prices = _market()
    tune(
        days,
        prices,
        CoreCandidate(CoreMode.DEFENSIVE, None),
        DEFAULT_CANDIDATES,
        StateStore(tmp_path / "s.db"),
        max_drawdown=1.0,
        allow_mode_change=True,
    )
    assert calls == [{"dsr": 0.0, "pbo": 1.0}]


def test_mc_drawdown_is_negative_and_fails_closed_on_short_history() -> None:
    rng = np.random.default_rng(1)
    calm = mc_drawdown_95(rng.normal(0.0003, 0.003, 2000))
    wild = mc_drawdown_95(rng.normal(0.0003, 0.03, 2000))
    assert wild < calm < 0
    assert mc_drawdown_95(np.zeros(5)) == -1.0


def test_fold_scores_drop_warmup_and_partial_tail() -> None:
    rets = np.concatenate([np.zeros(201), np.tile([0.01, -0.005], 300)])
    scores = fold_scores(rets, warmup=201, fold_days=252)
    assert len(scores) == 2  # 600 out-of-sample days -> two full 252-day folds
    assert all(s > 0 for s in scores)


def test_tune_records_a_gate_decision(tmp_path: Path) -> None:
    days, prices = _market()
    store = StateStore(tmp_path / "s.db")
    champion = CoreCandidate(CoreMode.DEFENSIVE, None)
    result = tune(days, prices, champion, DEFAULT_CANDIDATES, store, fold_days=126)
    assert result.champion == champion
    assert set(result.scores) == {c.label for c in DEFAULT_CANDIDATES}
    if result.challenger == champion:
        assert result.gate is None and "already best" in result.reason
    elif result.gate is None:
        assert "drawdown over budget" in result.reason
    else:
        assert result.reason == result.gate.reason
    assert json.loads(store.get_value("core_tuner:last"))["reason"] == result.reason


def test_apply_to_config_changes_only_mode_and_target_vol(tmp_path: Path) -> None:
    path = tmp_path / "paper_core.json"
    path.write_text(json.dumps({"strategy": "core", "core": {"mode": "defensive", "band": 0.02}}))
    apply_to_config(path, CoreCandidate(CoreMode.GROWTH, 0.10))
    saved = json.loads(path.read_text())
    assert saved == {
        "strategy": "core",
        "core": {"mode": "growth", "band": 0.02, "target_vol": 0.1},
    }


@pytest.mark.parametrize("promote", [True, False])
def test_apply_writes_only_a_promoted_setting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, promote: bool
) -> None:
    days, prices = _market(n=260)
    csv = tmp_path / "prices.csv"
    rows = ["date," + ",".join(prices)]
    rows += [
        f"{d.isoformat()}," + ",".join(str(prices[s][i]) for s in prices)
        for i, d in enumerate(days)
    ]
    csv.write_text("\n".join(rows))
    config = tmp_path / "paper_core.json"
    config.write_text(json.dumps({"core": {"mode": "defensive", "band": 0.02}}))
    before = config.read_bytes()
    champ = CoreCandidate(CoreMode.DEFENSIVE, None)
    chall = CoreCandidate(CoreMode.DEFENSIVE, 0.10)
    canned = TuneResult(
        champ,
        chall,
        GateResult(promote, "canned", 1.0, 0.1),
        "canned",
        {champ.label: [0.5], chall.label: [0.6]},
        {c.label: {"cagr": 0.0, "vol": 0.0, "max_dd": 0.0} for c in (champ, chall)},
    )
    monkeypatch.setattr(core_tuner, "tune", lambda *a, **k: canned)
    args = ["--csv", str(csv), "--config", str(config), "--state", str(tmp_path / "s.db")]
    args += ["--report", str(tmp_path / "r.md"), "--apply"]
    assert main(args) == 0
    if promote:
        saved = json.loads(config.read_text())
        assert saved == {"core": {"mode": "defensive", "band": 0.02, "target_vol": 0.1}}
    else:
        assert config.read_bytes() == before


def test_load_prices_rejects_unsorted_dates(tmp_path: Path) -> None:
    days, prices = _market(n=260)
    csv = tmp_path / "p.csv"
    order = [*range(259, -1, -1)]
    rows = ["date," + ",".join(prices)]
    rows += [f"{days[i].isoformat()}," + ",".join(str(prices[s][i]) for s in prices) for i in order]
    csv.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="increasing"):
        load_prices(csv)


def test_cli_writes_report_and_leaves_config_unless_apply(tmp_path: Path) -> None:
    days, prices = _market()
    csv = tmp_path / "prices.csv"
    rows = ["date," + ",".join(prices)]
    rows += [
        f"{d.isoformat()}," + ",".join(str(prices[s][i]) for s in prices)
        for i, d in enumerate(days)
    ]
    csv.write_text("\n".join(rows))
    loaded_days, loaded = load_prices(csv)
    assert loaded_days == days and loaded["MID"][5] == pytest.approx(prices["MID"][5])
    config = tmp_path / "paper_core.json"
    config.write_text(json.dumps({"core": {"mode": "defensive"}}))
    before = config.read_text()
    report = tmp_path / "core_tuner.md"
    code = main(
        [
            "--csv",
            str(csv),
            "--config",
            str(config),
            "--state",
            str(tmp_path / "s.db"),
            "--report",
            str(report),
            "--fold-days",
            "126",
        ]
    )
    assert code == 0
    assert "Champion" in report.read_text()
    assert config.read_text() == before  # no --apply: recommend only
