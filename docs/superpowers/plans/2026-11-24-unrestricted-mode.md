# Unrestricted Non-Halal Mode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `shariah_mode` of `unrestricted` in which backtests and paper trading may use futures, options, CFDs, perpetuals, forex, short selling and margin through a simulated broker, while every path to live stays blocked.

**Architecture:** Each Shariah order context carries a `Destination`; the gate relaxes the hard rules only for `unrestricted` and a non-`LIVE` destination. A settings-free live wall in `execution/` refuses non-spot, short and margin orders on any live adapter. A new `SimDerivativesBroker` (same `ExecutionBroker` protocol) handles every unrestricted order with signed positions, margin, carry costs and liquidation, driven by a contract-spec table.

**Tech Stack:** Python 3.12, pydantic, `Decimal`, pytest, SQLite state files.

**Spec:** `docs/superpowers/specs/2026-11-24-unrestricted-mode-design.md`

## Global Constraints

- Money is `Decimal`; timestamps timezone-aware (`datetime.now(UTC)`); no network calls in tests.
- `pytest -q` stays green after every task; `cd packages/core && ruff check src tests && mypy src` must not raise the mypy error count above 55.
- Run `ruff format` only on files you changed.
- Halal and conventional behaviour must not change; existing tests in `tests/shariah`, `tests/ops/test_shariah_mode.py`, `tests/execution/test_paper_broker.py` pass unmodified except for adding `destination=` to `ShariahOrderContext(...)` calls.
- `PaperBroker`, the backtest broker and `AlpacaPaperBroker` are not modified (spec call 2).
- Unrestricted state file: `state/trading.unrestricted.db` (derived from the config's base state path, like `.conventional`).
- Leverage setting `unrestricted.max_leverage`: default `Decimal("2.0")`, hard ceiling `Decimal("5.0")` in code.
- Rule-ID string returned by the gate for an allowed unrestricted order: `"UNR"`, reason `"unrestricted paper/backtest: not halal"`.
- Commit after each task; messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Do not commit the pre-existing uncommitted files unless the owner says so.

## Review Focus

1. A config with `shariah_mode: unrestricted` and `live_trading_enabled: true` — expected: refuse to start (Task 3 test `test_unrestricted_refuses_when_live_enabled`).
2. A short position whose price gaps through the maintenance level in one bar — expected: liquidated at the gap price, loss can exceed the stop distance, equity never goes below zero silently (Task 6 test `test_gap_through_maintenance_liquidates_at_gap_price`).
3. A futures contract reaching expiry with no roll configured — expected: position closed at the last mark on the roll day, not carried past expiry (Task 6 test `test_expiry_without_roll_closes_position`).
4. An unrestricted order for a symbol missing from `contracts.json` — expected: rejected with a clear reason, never priced with a guessed multiplier (Task 5 test `test_unknown_symbol_rejected`).
5. A hand-edited settings file setting `unrestricted.max_leverage` to `10` — expected: refused by the settings store (Task 7 test `test_max_leverage_above_ceiling_refused`).

---

### Task 1: Destination and the unrestricted gate

**Files:**
- Modify: `packages/core/src/quant_os_core/shariah/rules.py` (`ShariahProfile`, `ShariahOrderContext`, `ShariahGate.check_instrument`, `ShariahGate.check_order`)
- Modify: `packages/core/src/quant_os_core/shariah/__init__.py` (export `Destination`)
- Modify call sites: `agents/simulator.py`, `mcp_board_tools.py`, `ops/core_loop.py` (2), `ops/paper_loop.py`, and tests `tests/agents/test_agents.py`, `tests/agents/test_profit_engine.py`, `tests/agents/test_signal_intake.py`, `tests/ops/test_shariah_mode.py`, `tests/shariah/test_shariah_rules.py`
- Test: `packages/core/tests/shariah/test_unrestricted.py`

**Interfaces:**
- Produces: `class Destination(StrEnum)` with `BACKTEST="backtest"`, `SIM_PAPER="sim_paper"`, `BROKER_PAPER="broker_paper"`, `LIVE="live"`.
- Produces: `ShariahOrderContext.destination: Destination` — required, placed after `free_cash`, before defaulted fields.
- Produces: `ShariahProfile.unrestricted: bool = False`; `ShariahProfile.unrestricted_mode() -> ShariahProfile` returning `halal=False, unrestricted=True`, madhhab `PERMISSIVE_SPOT_CRYPTO`.
- Produces: `ShariahGate.check_instrument(instrument, destination: Destination = Destination.LIVE)`.

- [ ] **Step 1: Write failing tests** in `test_unrestricted.py`:
  - `test_unrestricted_allows_everything_off_live` — parametrize over destinations `BACKTEST, SIM_PAPER, BROKER_PAPER` × instruments of type `FUTURE, OPTION, CFD, PERPETUAL, BINARY` and asset class `FOREX` spot; plus a short sell (`is_sell=True, quantity=5, owned_quantity=0`), `margin_enabled=True`, `financing_charge_rate=Decimal("0.05")`, `venue_licensed=False`, and a buy with `notional > free_cash`. Each: `decision.allowed is True and decision.rule_id == "UNR"`.
  - `test_unrestricted_live_blocks_like_conventional` — same cases with `Destination.LIVE`: each `allowed is False` and `rule_id` equals what `ShariahProfile.conventional()` returns for the same case.
  - `test_halal_and_conventional_ignore_destination` — for halal and conventional profiles, the decision for a futures buy and a short sell is identical across all four destinations.
- [ ] **Step 2: Run** `pytest packages/core/tests/shariah/test_unrestricted.py -v` — expect FAIL (`Destination` not defined).
- [ ] **Step 3: Implement.** Add `Destination`, the profile flag and factory, the required context field. In `check_order`, first line: if `self.profile.unrestricted and context.destination is not Destination.LIVE`, return the `UNR` decision. In `check_instrument`, same early return using the `destination` argument. When unrestricted and `LIVE`, fall through to the conventional path (profile has `halal=False`).
- [ ] **Step 4: Thread destination.** `ops/paper_loop.py` and `ops/core_loop.py` pass `Destination.BROKER_PAPER` (they trade Alpaca paper today); `agents/simulator.py` and `mcp_board_tools.py` pass `Destination.LIVE` (spec call 5); tests pass `Destination.LIVE` unless the test is about paper.
- [ ] **Step 5: Run** `pytest -q` — expect all pass.
- [ ] **Step 6: Commit** `feat(shariah): destination-aware unrestricted profile`.

### Task 2: Live wall

**Files:**
- Create: `packages/core/src/quant_os_core/execution/live_wall.py`
- Modify: `packages/core/src/quant_os_core/execution/adapters.py` (docstring on `AdapterCapability` stating live adapters must call the wall)
- Test: `packages/core/tests/execution/test_live_wall.py`

**Interfaces:**
- Produces: `class LiveOrderRefused(Exception)`.
- Produces: `assert_live_order_permitted(instrument: Instrument, *, is_sell: bool, quantity: Decimal, owned_quantity: Decimal, margin: bool) -> None` — raises `LiveOrderRefused` when `instrument.instrument_type is not InstrumentType.SPOT`, or `instrument.asset_class` is in `{FUTURE, OPTION, CFD, BINARY, PREDICTION, INDEX, FOREX}`, or `is_sell and quantity > owned_quantity`, or `margin`. Imports nothing from `settings`, `ops` or `shariah`.
- Produces: `class LiveAdapterBase` with abstract `_send(request) -> BrokerOrderState` and concrete `submit(request, *, instrument, owned_quantity, margin)` that calls the wall then `_send`.

- [ ] **Step 1: Write failing tests:** `test_wall_refuses_each_non_spot_type` (parametrized), `test_wall_refuses_forex_spot`, `test_wall_refuses_short`, `test_wall_refuses_margin`, `test_wall_allows_spot_equity_buy_and_owned_sell`, `test_fake_live_adapter_never_sends_refused_order` (subclass `LiveAdapterBase` with a `_send` that records calls; assert zero calls after refused submits), `test_wall_module_reads_no_settings` (inspect `live_wall` module source: no `import` of `quant_os_core.settings`, `quant_os_core.ops`, `quant_os_core.shariah`).
- [ ] **Step 2: Run** `pytest packages/core/tests/execution/test_live_wall.py -v` — expect FAIL.
- [ ] **Step 3: Implement** the module per the interfaces.
- [ ] **Step 4: Run** the test file and `pytest -q` — expect PASS.
- [ ] **Step 5: Commit** `feat(execution): settings-free live wall`.

### Task 3: Mode plumbing

**Files:**
- Modify: `packages/core/src/quant_os_core/ops/run_paper.py` (`MODES`, `state_path`, `check_account_owner`, the other-mode position check near line 211, `_profile`, startup alert near line 537, `build_trader`)
- Modify: `packages/core/src/quant_os_core/ops/settings_store.py` (`shariah_mode` choices and help text)
- Test: `packages/core/tests/ops/test_unrestricted_mode.py`

**Interfaces:**
- Consumes: `ShariahProfile.unrestricted_mode()` (Task 1); `SimDerivativesBroker` (Task 5) — until Task 5 lands, `build_trader` raises `NotImplementedError` for unrestricted; Task 5 replaces it.
- Produces: `MODES = ("halal", "conventional", "unrestricted")`; `state_path(config, "unrestricted")` → `<stem>.unrestricted<suffix>`; `paper_destination(config) -> Destination` returning `SIM_PAPER` for unrestricted, `BROKER_PAPER` otherwise.

- [ ] **Step 1: Write failing tests:** `test_unrestricted_state_file_is_separate`, `test_unrestricted_profile_selected`, `test_unrestricted_refuses_when_live_enabled` (config/settings with `live_trading_enabled` true → `SystemExit` mentioning "unrestricted"), `test_switch_out_of_unrestricted_needs_flat_sim_book` (a non-flat `trading.unrestricted.db` blocks starting conventional), `test_switch_into_unrestricted_needs_flat_alpaca` (existing flat-account rule applies), `test_unrestricted_start_sends_warning_alert` (alert text contains "NOT halal" and "paper only"), `test_settings_store_accepts_unrestricted_choice`, `test_unrestricted_never_writes_halal_state` (after a step in unrestricted, `trading.db` is byte-identical / absent).
- [ ] **Step 2: Run** the test file — expect FAIL.
- [ ] **Step 3: Implement.** Generalise the two-mode "other mode" checks to loop over every other mode's state file. The live-enabled refusal reads `Settings().live_trading_enabled` in `main` before building the trader.
- [ ] **Step 4: Run** test file and `pytest -q` — expect PASS.
- [ ] **Step 5: Commit** `feat(ops): unrestricted shariah_mode with own state file`.

### Task 4: Contract specs

**Files:**
- Create: `config/contracts.json` (repo root)
- Create: `packages/core/src/quant_os_core/execution/contracts.py`
- Test: `packages/core/tests/execution/test_contracts.py`

**Interfaces:**
- Produces: frozen dataclass `ContractSpec(symbol: str, asset_class: AssetClass, instrument_type: InstrumentType, multiplier: Decimal, tick_size: Decimal, initial_margin: Decimal, maintenance_margin: Decimal, expiry: date | None, roll_days_before_expiry: int | None, funding_rate_daily: Decimal, financing_rate_annual: Decimal, borrow_rate_annual: Decimal, data_symbol: str)`. Margins are fractions of notional.
- Produces: `load_contracts(path: Path) -> dict[str, ContractSpec]` — validates `0 < maintenance_margin <= initial_margin <= 1`, `multiplier > 0`, `tick_size > 0`; rejects floats in JSON (parse with `parse_float=Decimal`).
- Seed rows (values documented in the JSON, builder may tune): `ES` and `GC` and `CL` futures, `BTC-PERP` perpetual, `EURUSD` and `XAUUSD` forex/CFD spot, `SPY-SHORT` (equity, borrow only). Each row's `data_symbol` names the series in `data/alpaca` or the free source.

- [ ] **Step 1: Write failing tests:** `test_loads_seed_file`, `test_rejects_maintenance_above_initial`, `test_rejects_float_values`, `test_rejects_zero_multiplier`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(execution): contract spec table`.

### Task 5: Simulated derivatives broker — fills and margin

**Files:**
- Create: `packages/core/src/quant_os_core/execution/sim_derivatives.py`
- Modify: `packages/core/src/quant_os_core/ops/run_paper.py` (`build_trader` uses it for unrestricted, state persisted in the unrestricted state file)
- Test: `packages/core/tests/execution/test_sim_derivatives.py`

**Interfaces:**
- Consumes: `ContractSpec`, `load_contracts` (Task 4); `ExecutionBroker` protocol and models in `execution/models.py`.
- Produces: `class SimDerivativesBroker` implementing `ExecutionBroker` plus `update_mark(instrument_id: InstrumentId, price: Decimal, at: datetime) -> None`, `positions() -> tuple[BrokerPosition, ...]` with signed quantity (negative = short), `margin_used() -> Decimal`, `fills() -> tuple[ExecutionFill, ...]`. Constructor: `(contracts: dict[str, ContractSpec], initial_cash: Decimal, fee_rate: Decimal, slippage_bps: Decimal, max_leverage: Decimal)`.
- `AccountSnapshot.equity` = cash + Σ unrealised P&L (multiplier-aware); `buying_power` = equity × max_leverage − gross notional.

- [ ] **Step 1: Write failing tests** with worked numbers:
  - `test_short_open_and_cover_pnl`: short 10 `SPY-SHORT` at 500, cover at 480, fee 0, slippage 0 → realised P&L `Decimal("200")`.
  - `test_future_multiplier_pnl`: buy 1 `ES` (multiplier 50) at 5000, mark 5010 → unrealised `Decimal("500")`.
  - `test_order_over_buying_power_rejected`: equity 10000, max_leverage 2, order notional 25000 → status `REJECTED`.
  - `test_unknown_symbol_rejected` (Review Focus 4).
  - `test_slippage_applied_against_trader` for buy and sell.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement** fills at mark ± `slippage_bps`, fees on notional, signed position averaging, rejection reasons in the order state. **Step 4: Run** — PASS, then `pytest -q`.
- [ ] **Step 5: Commit** `feat(execution): simulated derivatives broker`.

### Task 6: Carry costs, expiry and liquidation

**Files:**
- Modify: `packages/core/src/quant_os_core/execution/sim_derivatives.py`
- Test: `packages/core/tests/execution/test_sim_carry.py`

**Interfaces:**
- Produces: `SimDerivativesBroker.accrue(now: datetime) -> tuple[CarryCharge, ...]` where frozen dataclass `CarryCharge(symbol: str, kind: Literal["funding","financing","borrow","roll","liquidation"], amount: Decimal, at: datetime)`. Called once per bar by the loop and the backtester; charges once per UTC day for daily items.

- [ ] **Step 1: Write failing tests:**
  - `test_perp_funding_long_pays`: long `BTC-PERP` notional 10000, funding 0.0001/day, one day → charge `Decimal("-1.00")`; short receives `+1.00`.
  - `test_cfd_financing_daily`: notional 10000, 5%/year → one day `Decimal("-1.3699")` (quantise to 4 dp, ROUND_HALF_EVEN; ACT/365).
  - `test_short_borrow_fee`: SPY short notional 5000, borrow 3%/year, one day → `Decimal("-0.4110")`.
  - `test_roll_before_expiry` and `test_expiry_without_roll_closes_position` (Review Focus 3).
  - `test_margin_call_liquidates_at_maintenance` and `test_gap_through_maintenance_liquidates_at_gap_price` (Review Focus 2); cash may go negative only by the gap loss and the snapshot reports it.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(execution): carry costs, roll and liquidation in sim broker`.

### Task 7: Risk limits for unrestricted

**Files:**
- Modify: `packages/core/src/quant_os_core/risk_engine/models.py`, `risk_engine/engine.py`
- Modify: `packages/core/src/quant_os_core/ops/settings_store.py` (new key `unrestricted.max_leverage`)
- Test: `packages/core/tests/risk_engine/test_unrestricted_limits.py`

**Interfaces:**
- Produces: `MAX_LEVERAGE_CEILING = Decimal("5.0")`; `unrestricted_risk_limits(max_leverage: Decimal) -> RiskLimits` — `max_gross_leverage = max_leverage`, `max_net_leverage = max_leverage`, position cap 0.20 of equity on notional exposure, risk per trade 1% (0.5% day trading); raises `ValueError` above the ceiling.
- Risk context equity for unrestricted = `SimDerivativesBroker.account().equity` after `accrue` (spec call 4).

- [ ] **Step 1: Write failing tests:** `test_default_leverage_two`, `test_max_leverage_above_ceiling_refused` (settings store and factory), `test_position_cap_on_notional_for_short`, `test_daily_loss_lock_counts_unrealised_short_loss`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(risk): unrestricted leverage and notional caps`.

### Task 8: Short entries in the paper loop

**Files:**
- Modify: `packages/core/src/quant_os_core/agents/trade_plan.py` (`TradePlan`)
- Modify: `packages/core/src/quant_os_core/ops/paper_loop.py` (entry and exit paths)
- Test: `packages/core/tests/ops/test_unrestricted_shorts.py`

**Interfaces:**
- Produces: `TradePlan.direction: Literal["long","short"] = "long"`; validator: long needs `stop_loss < entry_price < profit_target`, short needs `profit_target < entry_price < stop_loss`.
- Paper loop accepts `direction="short"` only when the trader's profile is unrestricted; otherwise the plan is dropped with event reason `"short plans need unrestricted mode"`.

- [ ] **Step 1: Write failing tests:** `test_short_plan_validation`, `test_short_plan_dropped_in_conventional`, `test_short_plan_opens_and_stops_out_in_unrestricted` (sim broker, mark rises through stop → covered, loss recorded), `test_short_plan_hits_target`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement** mirrored exits; existing long paths unchanged. **Step 4: Run** — PASS and `pytest -q`.
- [ ] **Step 5: Commit** `feat(ops): short trade plans in unrestricted paper mode`.

### Task 9: Backtests in unrestricted mode

**Files:**
- Modify: `packages/core/src/quant_os_core/ops/bot_backtest.py` (lines ~216–300: broker choice and report fields)
- Test: `packages/core/tests/ops/test_bot_backtest_unrestricted.py`

**Interfaces:**
- Consumes: `SimDerivativesBroker` (Tasks 5–6), `paper_destination` (Task 3).
- Produces: report fields `destination` (`"backtest"`) and `unmodelled_costs: tuple[str, ...]` added to the existing summary dict next to `shariah_mode`.

- [ ] **Step 1: Write failing tests:** `test_unrestricted_backtest_uses_sim_broker`, `test_report_records_mode_and_destination`, `test_carry_costs_reduce_backtest_equity` (same bars, perp long, funding on vs off → lower final equity with funding), `test_halal_backtest_unchanged` (existing fixture, identical result to before).
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement**, calling `accrue` once per bar. **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(backtest): unrestricted backtests with carry costs`.

### Task 10: Dashboard, docs and guardrails

**Files:**
- Modify: `packages/core/src/quant_os_core/ops/dashboard_page.py`, `ops/i18n.py` (banner text key `banner_unrestricted`: "Unrestricted — not halal, paper only")
- Modify: `GUARDRAILS.md` (new section "Unrestricted mode (owner decision, 24 Nov 2026)"; scope rule 8 and rule 10's cash basis to halal and conventional; restate rules 1–7 absolute for live in every mode)
- Modify: `CHANGELOG.md`, `docs/RUNBOOK.md` (how to start, which symbols are available — list the `contracts.json` rows that have data)
- Test: `packages/core/tests/ops/test_dashboard_unrestricted.py`

- [ ] **Step 1: Write failing tests:** `test_banner_shown_in_unrestricted`, `test_banner_absent_in_halal`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement** banner; write the doc sections. **Step 4: Run** `pytest -q`, `ruff check src tests`, `mypy src` (≤ 55 errors) — PASS.
- [ ] **Step 5: Commit** `docs: unrestricted mode guardrails, runbook and dashboard banner`.
