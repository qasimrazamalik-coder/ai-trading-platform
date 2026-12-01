"""Run the paper-trading loop against Alpaca's paper account.

    export APCA_API_KEY_ID=... APCA_API_SECRET_KEY=...          # paper keys
    python -m quant_os_core.ops.run_paper --config paper.json --once   # one step (cron)
    python -m quant_os_core.ops.run_paper --config paper.json          # loop forever

See ``docs/RUNBOOK.md`` for the config file, alerts, the kill switch and recovery.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from quant_os_core.agents.board import AgentBoard, AnalystRole, BoardAnalyst
from quant_os_core.agents.council import AnalystCouncil
from quant_os_core.agents.day_trading import day_trading_policy, market_for_venue
from quant_os_core.agents.exits import Bar
from quant_os_core.agents.pipeline import EntryPipeline
from quant_os_core.agents.profit_engine import CostModel, RiskDial, dial_policy
from quant_os_core.agents.simulator import ExitPolicy
from quant_os_core.agents.trade_plan import PlanGovernor, PlanPolicy
from quant_os_core.execution.contracts import load_contracts
from quant_os_core.execution.sim_derivatives import SimDerivativesBroker, stored_book
from quant_os_core.instruments import AssetClass, Instrument, InstrumentId, InstrumentType
from quant_os_core.market_data.free_sources import AlpacaBars, AlpacaCryptoBars
from quant_os_core.ops.alerts import AlertSink, MultiSink, NtfySink, StoreSink, WebhookSink
from quant_os_core.ops.alpaca_paper import AlpacaPaperBroker
from quant_os_core.ops.core_loop import CoreRebalancer
from quant_os_core.ops.ledger import Ledger
from quant_os_core.ops.paper_loop import PaperTrader, UniverseItem
from quant_os_core.ops.resilience import CircuitBreaker, retry
from quant_os_core.ops.signals import (
    CoreTrendSignal,
    DonchianBreakout,
    EnsembleVoteSignal,
    ForecastBreakout,
    VolTargetTrendSignal,
)
from quant_os_core.ops.state import StateStore
from quant_os_core.ops.watchdogs import default_watchdogs
from quant_os_core.risk_engine import RiskEngine, RiskLimits, default_protections
from quant_os_core.risk_engine.models import (
    UNRESTRICTED_DEFAULT_LEVERAGE,
    unrestricted_risk_limits,
)
from quant_os_core.shariah import (
    CompanyFinancials,
    CryptoAsset,
    Destination,
    ShariahGate,
    ShariahProfile,
    halal_risk_limits,
)
from quant_os_core.strategies.diversified_core import CoreMode


def _universe(config: dict[str, Any]) -> dict[str, UniverseItem]:
    items: dict[str, UniverseItem] = {}
    for row in config["universe"]:
        symbol = str(row["symbol"]).upper()
        asset = AssetClass(row["asset_class"])
        base, _, quote = symbol.partition("/")
        venue = str(row.get("venue", "ALPACA"))
        financials = row.get("financials")
        items[symbol] = UniverseItem(
            instrument=Instrument(
                instrument_id=InstrumentId(venue=venue, symbol=symbol),
                asset_class=asset,
                instrument_type=InstrumentType.SPOT,
                base_currency=(base or symbol)[:12].ljust(3, "X"),
                quote_currency=(quote or row.get("currency", "USD"))[:12],
                price_precision=8,
                quantity_precision=8,
            ),
            financials=(
                CompanyFinancials(
                    sector=str(financials["sector"]),
                    **{k: Decimal(str(v)) for k, v in financials.items() if k != "sector"},
                )
                if financials
                else None
            ),
            crypto_asset=(
                CryptoAsset(symbol, str(row["token_category"]))
                if row.get("token_category")
                else None
            ),
            market=market_for_venue(venue),
        )
    return items


def _signal(config: dict[str, Any], policy: PlanPolicy | None = None) -> Any:
    """Primary signal, optionally filtered by the trained neural confidence model.

    ``"agents": ["breakout", "grid", "dca"]`` runs those strategy agents together and keeps the
    plan with the best expected edge (``agents.strategy_agents``).

    A configured model that is missing or unreadable stops the loop from starting rather than
    silently trading without its filter.
    """

    if config.get("strategy") == "core":  # trade-plan mode of the diversified core
        return CoreTrendSignal()
    signals: dict[str, Any] = {
        "donchian": DonchianBreakout,
        "breakout": DonchianBreakout,
        "forecast": ForecastBreakout,
        "ensemble": EnsembleVoteSignal,  # matrix challenger, conventional ETFs
        "vol_target": VolTargetTrendSignal,  # matrix challenger, halal ETFs
    }
    choice = str(config.get("signal", "donchian"))
    if choice not in signals:
        raise ValueError(f"unknown signal {choice!r}; choose from {sorted(signals)}")
    breakout = signals[choice]()
    needed = {"ensemble": 300, "vol_target": 400}.get(choice, 0)  # calendar days of bars
    if needed and int(config.get("lookback_days", 150)) < needed:
        raise ValueError(
            f"signal {choice!r} needs lookback_days >= {needed} (it reads 202-272 bars)"
        )
    primary: Any = breakout
    names = config.get("agents")
    if names:  # strategy agents; every plan still goes through the entry pipeline
        from quant_os_core.agents.strategy_agents import (
            AgentCrew,
            DcaAgent,
            GoldenCross,
            GridAgent,
            Rsi2Pullback,
            TurtleBreakout,
        )

        known: dict[str, Any] = {
            "breakout": breakout,
            "grid": GridAgent(),
            "dca": DcaAgent(),
            "turtle": TurtleBreakout(),
            "golden_cross": GoldenCross(),
            "rsi2": Rsi2Pullback(),
        }
        unknown = [n for n in names if n not in known]
        if unknown:
            raise ValueError(f"unknown agents {unknown}; choose from {sorted(known)}")
        primary = AgentCrew(tuple((n, known[n]) for n in names), policy=policy)
    model_cfg = config.get("model")
    if not model_cfg:
        return primary
    from quant_os_core.ml.neural_signal import NeuralConfidenceSignal
    from quant_os_core.ml.nn import ConfidenceModel

    model = ConfidenceModel.load(Path(model_cfg["path"]))
    floor = float(model_cfg.get("min_probability", model.metadata.get("threshold", 0.55)))
    return NeuralConfidenceSignal(primary, model, min_probability=floor)


MODES = ("halal", "conventional", "unrestricted")


def shariah_mode(config: dict[str, Any]) -> str:
    mode = str(config.get("shariah_mode", "halal"))
    if mode not in MODES:
        raise ValueError(f"shariah_mode must be one of {MODES}")
    return mode


def state_path(config: dict[str, Any], mode: str | None = None) -> Path:
    """The state file for a mode: non-halal trades never share a file with halal ones,
    so zakat, purification and the halal track record stay clean."""

    base = Path(config.get("state", "state/trading.db"))
    chosen = mode or shariah_mode(config)
    if chosen != "halal":  # each non-halal mode keeps its own file
        return base.with_name(f"{base.stem}.{chosen}{base.suffix}")
    return base


def paper_destination(config: dict[str, Any]) -> Destination:
    """Where this config's orders go: the simulator for unrestricted, Alpaca paper otherwise."""

    if shariah_mode(config) == "unrestricted":
        return Destination.SIM_PAPER
    return Destination.BROKER_PAPER


def _mode_marker(config: dict[str, Any]) -> Path:
    """Which mode last traded this broker account (both modes share one account)."""

    base = state_path(config, "halal")
    return base.with_name(f"{base.stem}.mode")


def _previous_mode(config: dict[str, Any]) -> str:
    marker = _mode_marker(config)
    return marker.read_text("utf-8").strip() if marker.exists() else "halal"


def check_account_owner(config: dict[str, Any], broker: Any) -> None:
    """Fail closed on a mode switch: the broker account must be flat first.

    The diversified core keeps its holdings only at the broker, so a state-file check cannot
    see them. When the mode differs from the one that last traded the account (no record
    means halal, the default), the account must hold no positions and no open orders.
    """

    mode = shariah_mode(config)
    marker = _mode_marker(config)
    previous = _previous_mode(config)
    if previous != mode:
        if broker is None:  # nothing to check against: fail closed
            raise SystemExit(f"cannot switch from {previous} to {mode} mode: no broker to check")
        account = broker.account()
        working = broker.open_orders()
        if account.positions or working:
            held = sorted(p.instrument_id.symbol for p in account.positions)
            raise SystemExit(
                f"cannot switch from {previous} to {mode} mode: the broker account still "
                f"holds {held or 'nothing'} and {len(working)} open order(s). Close them in "
                f"{previous} mode first, or switch shariah_mode back."
            )
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(mode, "utf-8")


def owner_check_broker(config: dict[str, Any], trader: Any) -> Any:
    """The broker account ``check_account_owner`` must see for this start.

    Unrestricted trades only the simulated book, so on a switch into it the account to check
    is the Alpaca paper account the other modes share: their positions must be closed there
    first. The sim book itself is checked from its state file by ``check_mode_switch`` when
    leaving unrestricted.
    """

    broker = getattr(trader, "broker", None)
    if not isinstance(broker, SimDerivativesBroker):
        return broker
    previous = _previous_mode(config)
    if previous == shariah_mode(config):
        return broker  # no switch: check_account_owner looks at nothing
    try:
        return AlpacaPaperBroker(
            os.environ.get("APCA_API_KEY_ID", ""), os.environ.get("APCA_API_SECRET_KEY", "")
        )
    except ValueError as exc:
        raise SystemExit(
            f"cannot switch from {previous} to {shariah_mode(config)} mode: cannot check the "
            f"Alpaca paper account for {previous} positions ({exc})"
        ) from exc


def resolved_state(config_path: Path) -> Path:
    """The state file a paper config currently trades into, settings and mode applied."""

    from quant_os_core.ops.settings_store import settings_path_for

    raw = json.loads(config_path.read_text("utf-8"))
    base = Path(raw.get("state", "state/trading.db"))
    return state_path(apply_settings(raw, settings_path_for(config_path, base)))


def check_mode_switch(config: dict[str, Any]) -> None:
    """Refuse to start in one mode while the other still holds positions or open orders.

    Both modes trade the same broker account, so the other mode's positions would look like
    a mismatch here, and its orders like orphans. ``check_account_owner`` adds the broker-side
    check that also covers the diversified core.
    """

    mode = shariah_mode(config)
    for other_mode in MODES:
        if other_mode == mode:
            continue
        other = state_path(config, other_mode)
        if not other.exists():
            continue
        previous = StateStore(other)
        held = [s.position.plan.symbol for s in previous.open_positions()]
        waiting = [p["symbol"] for p in previous.pending()]
        if previous.get_value("core:pending") not in ("", "{}", "[]"):
            waiting.append("core rebalance")
        if other_mode == "unrestricted":  # the simulated book lives in the same file
            book_held, book_orders = stored_book(previous)
            held += [symbol for symbol in book_held if symbol not in held]
            if book_orders:
                waiting.append(f"{book_orders} simulated order(s)")
        if held or waiting:
            raise SystemExit(
                f"cannot start in {mode} mode: the {other_mode} mode still holds "
                f"{held or 'nothing'} and has open orders for {waiting or 'nothing'} "
                f"({other}). Close them in that mode first, or switch shariah_mode back."
            )


def _profile(config: dict[str, Any]) -> ShariahProfile:
    """Owner profile plus any funds the owner approved by name (``owner_approved_funds``).

    Each entry needs a symbol and an ``approved_on`` date, so the approval is on record.
    ``"shariah_mode": "conventional"`` selects the owner's conventional (non-halal) profile.
    """

    if shariah_mode(config) == "conventional":
        return ShariahProfile.conventional()
    if shariah_mode(config) == "unrestricted":
        return ShariahProfile.unrestricted()  # refuses itself when live trading is on

    approved: set[str] = set()
    for entry in config.get("owner_approved_funds") or []:
        symbol = str(entry.get("symbol", "")).strip().upper()
        if not symbol or not entry.get("approved_on"):
            raise ValueError("owner_approved_funds entries need a symbol and approved_on")
        approved.add(symbol)
    return replace(
        ShariahProfile.spot_crypto_and_day_trading(), owner_approved_funds=frozenset(approved)
    )


def unrestricted_max_leverage(config: dict[str, Any]) -> Decimal:
    """The one leverage value the broker and the risk limits both use in unrestricted mode.

    Read from ``unrestricted.max_leverage`` or the top-level ``max_leverage``; when both are
    set the lower one wins. Default 2.0; ``unrestricted_risk_limits`` and the simulated broker
    refuse anything above ``MAX_LEVERAGE_CEILING`` (4.0).
    """

    nested = config.get("unrestricted") or {}
    found = [where["max_leverage"] for where in (nested, config) if "max_leverage" in where]
    values: list[Decimal] = []
    for raw in found or [UNRESTRICTED_DEFAULT_LEVERAGE]:
        try:
            if isinstance(raw, bool) or raw is None:
                raise InvalidOperation
            value = Decimal(str(raw).strip())
            if not value.is_finite():
                raise InvalidOperation
        except InvalidOperation:
            raise ValueError(f"unrestricted.max_leverage must be a number, got {raw!r}") from None
        values.append(value)
    return min(values)


def _risk_limits(config: dict[str, Any]) -> RiskLimits:
    """Mode risk limits, tightened (never loosened) by the owner's settings.

    Unrestricted mode swaps in ``unrestricted_risk_limits`` (leverage from
    ``unrestricted_max_leverage``: default 2.0, at most 4.0; shorts allowed); halal and
    conventional are unchanged.
    """

    base = halal_risk_limits()
    tighter = config.get("risk_overrides") or {}
    daily = min(
        base.max_daily_loss_fraction,
        Decimal(str(tighter.get("max_daily_loss_fraction", base.max_daily_loss_fraction))),
    )
    drawdown = min(
        base.max_drawdown_fraction,
        Decimal(str(tighter.get("max_drawdown_fraction", base.max_drawdown_fraction))),
    )
    if shariah_mode(config) == "unrestricted":
        return replace(
            unrestricted_risk_limits(unrestricted_max_leverage(config)),
            max_daily_loss_fraction=daily,
            max_drawdown_fraction=drawdown,
        )
    return halal_risk_limits(max_daily_loss_fraction=daily, max_drawdown_fraction=drawdown)


def apply_settings(config: dict[str, Any], path: Path) -> dict[str, Any]:
    """Overlay the dashboard's validated settings file onto the config.

    ``SettingsStore`` already rejects locked keys and anything outside its tighten-only
    ranges; ``build_trader`` applies the risk numbers with ``min`` as a second guard.
    The one loosening choice is ``shariah_mode: "unrestricted"`` (owner decision, GUARDRAILS):
    it allows shorts and leverage up to the config's ``unrestricted.max_leverage``; the panel's
    ``unrestricted.max_leverage`` can only lower that value.
    """

    if not path.exists():
        return config
    from quant_os_core.ops.settings_store import SettingsStore

    values = SettingsStore(path).values()
    pct = Decimal("100")
    out = dict(config)
    out["shariah_mode"] = values["shariah_mode"]
    out["dial"] = values["dial"]
    out["day_trading"] = bool(values["day_trading"])
    out["signal"] = values["signal"]
    core = dict(out.get("core") or {})
    core.update(
        mode=values["core_mode"],
        gate=values["core_gate"],
        band=str(Decimal(str(values["core_band_pct"])) / pct),
        min_notional=str(values["core_min_notional"]),
        invest_new_cash_immediately=bool(values["invest_new_cash_immediately"]),
    )
    out["core"] = core
    out["policy_overrides"] = {
        "risk_per_trade": str(Decimal(str(values["risk_per_trade_pct"])) / pct),
        "max_position_fraction": str(Decimal(str(values["max_position_pct"])) / pct),
        "max_trades_per_day": int(values["max_trades_per_day"]),
    }
    unrestricted = dict(out.get("unrestricted") or {})
    unrestricted["max_leverage"] = str(  # the panel can only tighten the config's value
        min(
            unrestricted_max_leverage(out),
            Decimal(str(values["unrestricted.max_leverage"])),
        )
    )
    out["unrestricted"] = unrestricted
    out["risk_overrides"] = {
        "max_daily_loss_fraction": str(Decimal(str(values["daily_loss_limit_pct"])) / pct),
        "max_drawdown_fraction": str(Decimal(str(values["max_drawdown_pct"])) / pct),
    }
    return out


def _alerts(config: dict[str, Any], store: StateStore) -> AlertSink:
    sinks: list[AlertSink] = [StoreSink(store)]
    alert_cfg = config.get("alerts") or {}
    topic = os.environ.get("QUANT_OS_NTFY_TOPIC") or alert_cfg.get("ntfy_topic")
    if topic:
        sinks.append(NtfySink(str(topic)))
    webhook = os.environ.get("QUANT_OS_WEBHOOK_URL") or alert_cfg.get("webhook_url")
    if webhook:
        sinks.append(WebhookSink(str(webhook)))
    return MultiSink(sinks)


Trader = PaperTrader | CoreRebalancer


def _crypto_caps(config: dict[str, Any], value: Any) -> dict[str, float]:
    if value is None:
        return {}
    cap = float(value)
    if not 0 < cap <= 0.2:
        raise ValueError("core.crypto_max_weight must be in (0, 0.2]")
    return {
        str(row["symbol"]): cap
        for row in config.get("universe") or []
        if row.get("asset_class") == "crypto"
    }


def _weighting(value: Any) -> str:
    """Fail at startup on a bad ``core.weighting``, not silently at every rebalance."""

    from quant_os_core.strategies.diversified_core import WEIGHTINGS

    if value not in WEIGHTINGS:
        raise ValueError(f"core.weighting must be one of {WEIGHTINGS}, got {value!r}")
    return str(value)


def _target_vol(value: Any) -> float | None:
    """Fail at startup on a bad ``core.target_vol``, not silently at every rebalance."""

    if value is None:
        return None
    try:
        if isinstance(value, bool):
            raise TypeError
        vol = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"core.target_vol must be a number like 0.10, got {value!r}") from None
    if not (math.isfinite(vol) and 0 < vol <= 1):
        raise ValueError(f"core.target_vol must be between 0 and 1, got {value!r}")
    return vol


SIM_INITIAL_CASH = Decimal("100000")
SIM_FEE_RATE = Decimal("0.0005")
SIM_SLIPPAGE_BPS = Decimal("1")


def _require_unit_contracts(config: dict[str, Any], contracts: dict[str, Any]) -> None:
    """Fail closed: the risk engine sizes and caps on quantity x price, so a contract with a
    multiplier or price scale other than 1 would have its exposure understated."""

    by_symbol = {symbol.upper(): spec for symbol, spec in contracts.items()}
    for symbol in _universe(config):
        spec = by_symbol.get(symbol)
        if spec is not None and (spec.multiplier != 1 or spec.price_scale != 1):
            raise ValueError(
                f"{symbol}: multiplier {spec.multiplier}, price_scale {spec.price_scale}; "
                "risk engine is not multiplier-aware yet, so unrestricted mode refuses "
                "contracts whose multiplier or price_scale is not 1"
            )


def _paper_broker(
    config: dict[str, Any], store: StateStore
) -> AlpacaPaperBroker | SimDerivativesBroker:
    """Alpaca paper for halal and conventional; the simulated book for unrestricted.

    The simulated book is saved in the unrestricted state file, so a restart resumes it.
    ``unrestricted.max_leverage`` defaults to 2.0; the broker refuses anything above 4.0.
    """

    if shariah_mode(config) == "unrestricted":
        contracts = load_contracts(Path(config.get("contracts_path", "config/contracts.json")))
        _require_unit_contracts(config, contracts)
        return SimDerivativesBroker(
            contracts,
            SIM_INITIAL_CASH,
            SIM_FEE_RATE,
            SIM_SLIPPAGE_BPS,
            unrestricted_max_leverage(config),
            store=store,
        )
    return AlpacaPaperBroker(
        os.environ.get("APCA_API_KEY_ID", ""), os.environ.get("APCA_API_SECRET_KEY", "")
    )


def _core_rebalancer(
    config: dict[str, Any],
    store: StateStore,
    broker: AlpacaPaperBroker | SimDerivativesBroker,
) -> CoreRebalancer:
    core = config.get("core") or {}
    return CoreRebalancer(
        broker=broker,
        store=store,
        universe=_universe(config),
        shariah=ShariahGate(_profile(config)),
        protections=default_protections(),
        risk=RiskEngine(_risk_limits(config)),
        alerts=_alerts(config, store),
        mode=CoreMode(core.get("mode", "defensive")),
        target_vol=_target_vol(core.get("target_vol")),
        weighting=_weighting(core.get("weighting", "inverse_vol")),
        top_n=int(core.get("top_n", 5)),
        # "redistribute_capped": weights above the position cap go to the other funds, not
        # cash; capped a little under the risk engine's limit so price moves stay inside it.
        max_weight=(
            float(_risk_limits(config).max_position_fraction) * 0.97
            if core.get("redistribute_capped")
            else None
        ),
        # "crypto_max_weight": each crypto symbol's own cap, a small sleeve beside the funds.
        symbol_caps=_crypto_caps(config, core.get("crypto_max_weight")),
        # "crypto_trend_filter": crypto is held only above its 200-day average, in any mode.
        trend_filter_symbols=(
            frozenset(
                str(row["symbol"])
                for row in config.get("universe") or []
                if row.get("asset_class") == "crypto"
            )
            if core.get("crypto_trend_filter")
            else frozenset()
        ),
        band=Decimal(str(core.get("band", "0.02"))),
        min_notional=Decimal(str(core.get("min_notional", "1.00"))),
        ledger=Ledger(state_path(config)),
        invest_new_cash_immediately=bool(core.get("invest_new_cash_immediately", False)),
        destination=paper_destination(config),
    )


def build_trader(config: dict[str, Any]) -> tuple[Trader, dict[str, Any]]:
    """Breakout loop by default; ``"strategy": "core"`` runs the diversified core.

    The core's ``"gate"`` is ``"cost_guard"`` (monthly rebalancing, see ``core_loop``) or
    ``"trade_plan"`` (each fund as a trend plan through the full entry pipeline).
    """

    check_mode_switch(config)
    store = StateStore(state_path(config))
    store.set_value("shariah_mode", shariah_mode(config))
    broker = _paper_broker(config, store)
    core = config.get("core") or {}
    if config.get("strategy") == "core" and core.get("gate", "cost_guard") == "cost_guard":
        return _core_rebalancer(config, store, broker), config
    if core.get("gate", "cost_guard") not in ("cost_guard", "trade_plan"):
        raise ValueError("core.gate must be 'cost_guard' or 'trade_plan'")
    board = AgentBoard(Path(config.get("board", "state/board.db")))
    dial = RiskDial(config.get("dial", "balanced"))
    day = bool(config.get("day_trading", False))
    policy = dial_policy(dial, day_trading_policy() if day else None)
    if day:  # intraday trades risk half of the dial's per-trade budget
        policy = replace(policy, risk_per_trade=policy.risk_per_trade / 2)
    tighter = config.get("policy_overrides") or {}
    policy = replace(  # owner settings can only tighten the dial
        policy,
        risk_per_trade=min(
            policy.risk_per_trade,
            Decimal(str(tighter.get("risk_per_trade", policy.risk_per_trade))),
        ),
        max_position_fraction=min(
            policy.max_position_fraction,
            Decimal(str(tighter.get("max_position_fraction", policy.max_position_fraction))),
        ),
        max_trades_per_day=min(
            policy.max_trades_per_day,
            int(tighter.get("max_trades_per_day", policy.max_trades_per_day)),
        ),
    )
    pipeline = EntryPipeline(
        shariah=ShariahGate(_profile(config)),
        protections=default_protections(),
        governor=PlanGovernor(policy),
        council=AnalystCouncil([BoardAnalyst(board, role) for role in AnalystRole]),
        risk=RiskEngine(_risk_limits(config)),
        strategy_id="paper-loop",
        cost_model=CostModel(),
    )
    trader = PaperTrader(
        broker=broker,
        store=store,
        pipeline=pipeline,
        universe=_universe(config),
        signal=_signal(config, policy),
        alerts=_alerts(config, store),
        exit_policy=ExitPolicy(
            trail_fraction=None if day else Decimal("0.08"),
            max_holding=timedelta(hours=8) if day else timedelta(days=60),
            flatten_before_close=day,
        ),
        board=board,
        ledger=Ledger(state_path(config)),
        watchdogs=default_watchdogs(),
        # A stop order resting at Alpaca protects stock and ETF positions while the loop is
        # down; Alpaca has no plain stop for crypto. "broker_stops": false turns it off.
        broker_stops=(
            frozenset({AssetClass.EQUITY, AssetClass.ETF})
            if config.get("broker_stops", True)
            else frozenset()
        ),
        destination=paper_destination(config),
    )
    return trader, config


def load_csv_bars(path: Path) -> list[Bar]:
    """CSV with a header row: time (ISO 8601 with timezone), high, low, close."""

    import csv

    with path.open(newline="", encoding="utf-8") as handle:
        return [
            Bar(
                datetime.fromisoformat(r["time"]),
                Decimal(r["high"]),
                Decimal(r["low"]),
                Decimal(r["close"]),
            )
            for r in csv.DictReader(handle)
        ]


def fetch_bars(
    trader: Trader,
    timeframe: str,
    lookback_days: int,
    breaker: CircuitBreaker,
    csv_paths: dict[str, str] | None = None,
) -> dict[str, Sequence[Bar]]:
    end = datetime.now(UTC)
    start = (end - timedelta(days=lookback_days)).date().isoformat()
    stop = end.date().isoformat()
    key, secret = os.environ.get("APCA_API_KEY_ID", ""), os.environ.get("APCA_API_SECRET_KEY", "")
    stocks, crypto = AlpacaBars(key, secret), AlpacaCryptoBars(key, secret)
    sim = getattr(trader, "broker", None)
    out: dict[str, Sequence[Bar]] = {}  # keyed by universe symbol, whatever series priced it
    for symbol, item in trader.universe.items():
        if csv_paths and symbol in csv_paths:  # e.g. PSX bars exported from your broker
            try:
                out[symbol] = load_csv_bars(Path(csv_paths[symbol]))
            except (OSError, KeyError, ValueError) as exc:
                trader.store.log("warning", "data", f"{symbol} csv: {exc!r}")
            continue
        is_crypto = item.instrument.asset_class is AssetClass.CRYPTO
        source = crypto if is_crypto else stocks
        series = symbol
        if isinstance(sim, SimDerivativesBroker):  # unrestricted: price from the spec's series
            try:
                series = sim.data_symbol(symbol)
            except ValueError as exc:
                trader.store.log("warning", "data", f"{symbol}: {exc}")
                continue
            if is_crypto:  # Alpaca's crypto feed names BTC-USD as BTC/USD
                series = series.replace("-", "/")

        def load(source: Any = source, series: str = series) -> list[Bar]:
            return retry(lambda: source.bars(series, start, stop, timeframe))

        try:
            out[symbol] = breaker.call(load)
        except Exception as exc:
            trader.store.log("warning", "data", f"{symbol}: {exc!r}")
    return out


def feed_marks(trader: Trader, bars: dict[str, Sequence[Bar]]) -> None:
    """Give the simulated book each symbol's latest close (Alpaca prices its own orders).

    A symbol with no tradable contract spec gets no mark and is logged; its orders are
    rejected by the broker rather than priced from a guess.
    """

    broker = getattr(trader, "broker", None)
    if not isinstance(broker, SimDerivativesBroker):
        return
    for symbol, series in bars.items():
        item = trader.universe.get(symbol)
        if item is None or not series:
            continue
        try:
            broker.update_mark(item.instrument.instrument_id, series[-1].close, series[-1].time)
        except ValueError as exc:
            trader.store.log("warning", "data", f"{symbol}: no simulated mark: {exc}")


def refuse_unrestricted_if_live(config: dict[str, Any]) -> None:
    """Unrestricted mode is paper and backtest only: refuse to start while live is switched on.

    A live-trading setting that fails its own interlock still counts as live being requested.
    """

    if shariah_mode(config) != "unrestricted":
        return
    from pydantic import ValidationError

    from quant_os_core.settings import Settings

    try:
        live = Settings().live_trading_enabled
    except ValidationError:
        live = True
    if live:
        raise SystemExit(
            "cannot start in unrestricted mode while live trading is enabled: unrestricted "
            "is paper and backtest only. Turn live trading off first."
        )


EXIT_REFUSED = 3  # a deliberate start-up refusal (mode switch, bad config), not a crash

LAST_STEP_KEY = "loop.last_step_at"
NEXT_STEP_KEY = "loop.next_step_at"


def stop_file_for(config_path: Path) -> Path:
    """The file whose appearance asks the loop to stop (Windows has no SIGTERM)."""

    return resolved_state(config_path).parent / f"{config_path.stem}.stop"


def wait_or_stop(
    seconds: float,
    stop_file: Path,
    *,
    poll: float = 5.0,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Wait ``seconds``, checking for the stop file; True (and the file deleted) if it showed."""

    def stopped() -> bool:
        if stop_file.exists():
            stop_file.unlink(missing_ok=True)
            return True
        return False

    if stopped():
        return True
    remaining = seconds
    while remaining > 0:
        chunk = min(poll, remaining)
        sleep(chunk)
        remaining -= chunk
        if stopped():
            return True
    return False


def _stored_time(store: StateStore, key: str) -> datetime | None:
    raw = store.get_value(key)
    if not raw:
        return None
    try:
        when = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=UTC)


def due_now(store: StateStore, now: datetime, interval: timedelta) -> bool:
    """True when no step has run yet, or the last one is at least ``interval`` old."""

    last = _stored_time(store, LAST_STEP_KEY)
    return last is None or now - last >= interval


def _record_step(store: StateStore, now: datetime, interval: timedelta) -> None:
    store.set_value(LAST_STEP_KEY, now.astimezone(UTC).isoformat())
    store.set_value(NEXT_STEP_KEY, (now.astimezone(UTC) + interval).isoformat())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quant OS paper-trading loop (Alpaca paper)")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--once", action="store_true", help="run one step and exit")
    args = parser.parse_args(argv)
    try:
        try:
            raw = json.loads(args.config.read_text("utf-8"))
            from quant_os_core.ops.settings_store import settings_path_for

            raw = apply_settings(
                raw, settings_path_for(args.config, Path(raw.get("state", "state/trading.db")))
            )
            refuse_unrestricted_if_live(raw)  # unrestricted never runs live (owner, 1 Dec 2026)
            trader, config = build_trader(raw)
        except ValueError as exc:  # config problems only; broker errors below must crash
            print(f"invalid config: {exc}", file=sys.stderr)
            return EXIT_REFUSED
        check_account_owner(config, owner_check_broker(config, trader))
    except SystemExit as exc:
        if not isinstance(exc.code, str):
            raise
        print(exc.code, file=sys.stderr)
        return EXIT_REFUSED
    if shariah_mode(config) == "unrestricted":
        trader.alerts.send(
            "warning",
            "unrestricted mode",
            "started in unrestricted mode: derivatives, shorts and margin are enabled and "
            "trades are NOT halal; paper only, live trading stays blocked "
            f"(state file {state_path(config)})",
        )
    elif shariah_mode(config) == "conventional":
        trader.alerts.send(
            "warning",
            "conventional mode",
            "started in conventional mode: buys skip the Shariah screens and are NOT halal "
            f"(state file {state_path(config)})",
        )
    timeframe = str(config.get("timeframe", "1Day"))
    interval = timedelta(minutes=int(config.get("interval_minutes", 1440)))
    lookback = int(config.get("lookback_days", 150))
    data_breaker = CircuitBreaker("market-data", failure_threshold=3)
    stop_file = stop_file_for(args.config)
    trader.store.log("info", "loop", f"started: {len(trader.universe)} symbols, {timeframe}")
    while True:
        now = datetime.now(UTC)
        # --once always steps; the loop skips the step after a restart inside the interval
        if args.once or due_now(trader.store, now, interval):
            try:
                bars = fetch_bars(trader, timeframe, lookback, data_breaker, config.get("bars_csv"))
                feed_marks(trader, bars)
                report = trader.step(now, bars)
                print(
                    f"{now:%Y-%m-%d %H:%M} entries={report.entries_submitted} "
                    f"fills={report.fills} exits={report.exits} blocked={report.blocked} "
                    f"issues={len(report.issues)}",
                    file=sys.stderr,
                )
            except Exception as exc:  # keep the loop alive; the next step fails closed if needed
                trader.store.log("critical", "loop", f"step crashed: {exc!r}")
                trader.alerts.send("critical", "loop step crashed", repr(exc))
            _record_step(trader.store, now, interval)
        if args.once:
            return 0
        last = _stored_time(trader.store, LAST_STEP_KEY) or now
        wait = max(0.0, (last + interval - datetime.now(UTC)).total_seconds())
        if wait_or_stop(wait, stop_file):
            trader.store.log("info", "loop", "stop requested")
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
