# Unrestricted non-halal mode (backtest and paper only) — design

Date: 2026-11-24. Status: approved by owner, 2026-11-24.

## Intent

The owner wants the non-halal side of the bot to trade anything — futures, options, CFDs,
perpetuals, forex, short selling, margin — in **backtests and paper trading**, so strategies
can be tested and compared on every market. Live trading stays fully blocked for all of it.
The halal mode is not touched.

Owner decision, recorded in chat on 2026-11-24: "in non halal mode it can trade on anything,
futures and anything in backtesting and paper trading", confirmed "yes" to "anything goes in
backtests and paper; Alpaca where it can, a simulated broker for the rest; never live", and
chose approach A below.

## Goals

- A third value for `shariah_mode`: `unrestricted` (alongside `halal` and `conventional`).
- In `unrestricted`, the Shariah gate allows every instrument type and asset class, short
  selling, margin and financing charges — **only when the order's destination is not live**.
- Orders reach paper through the right venue: Alpaca paper for what Alpaca supports (stock and
  ETF shorts, margin, options); a new simulated paper broker for the rest (futures,
  perpetuals, forex, CFDs).
- Backtests model the costs these products carry: borrow fees on shorts, margin interest,
  perpetual funding, futures roll, maintenance margin and liquidation.
- Results carry their mode, so halal, conventional and unrestricted runs compare side by side.

## Non-goals

- Live trading of anything new. No live adapter for futures, CFDs, forex or options.
- Any change to the halal profile, its screens or its track record.
- Real broker connections beyond Alpaca paper (no OANDA, Binance futures, CME, IBKR).
- New strategies, frontend redesign, deployment. Those are separate projects that follow.

## Anti-goals (failure even if it works)

- An unrestricted order reaches a live account through any path.
- An unrestricted trade lands in `trading.db` or touches zakat, purification or the halal
  record.
- A setting, config file, environment variable or agent can turn live derivatives on.
- Paper results that look better than reality because liquidation, funding or borrow costs
  were left out.

## Constraints

- GUARDRAILS.md is changed with a code change, tests and a CHANGELOG reason (its own rule).
  The new section states the owner decision and keeps rules 1–7 absolute for live.
- Money is `Decimal`; timestamps timezone-aware; no network in tests; `pytest -q` stays green;
  mypy error count (55) does not rise.
- Mode switching keeps the existing safeguards: applies at next start, refuses while the other
  mode holds positions or open orders, each mode has its own state file.

## Approaches considered

- **A. One gate that knows the order's destination (chosen by owner).** Every order context
  carries a `Destination` (`BACKTEST`, `SIM_PAPER`, `BROKER_PAPER`, `LIVE`). The gate's
  `unrestricted` profile relaxes R1–R5, R10 and R14 only when destination is not `LIVE`. Live
  is refused twice: in the gate and in the broker adapter layer. Reuses strategies, risk
  engine and reports, so modes compare like for like.
- **B. A separate lab package** that never imports the live path. Strongest physical
  isolation, but duplicates strategy and risk logic, and comparisons drift. Rejected for the
  duplication.
- **C. Backtest-only flags.** Rejected: the owner wants paper trading too.

## Design

### 1. Mode and profile

- `shariah_mode` accepts `unrestricted`. `ShariahProfile.unrestricted()` returns
  `halal=False, unrestricted=True`.
- State file `state/trading.unrestricted.db`; dashboard shows a red "Unrestricted — not halal,
  paper only" banner; starting in this mode sends a warning alert.

### 2. Destination and the gate

- `ShariahOrderContext` gains `destination: Destination` (required; no default, so every call
  site must say where the order goes).
- `ShariahGate.check_order` / `check_instrument`: when `profile.unrestricted` and destination
  is not `LIVE`, skip R1, R2, R3, R4, R5, R10, R14 and the screens, and return
  `ShariahDecision(True, "UNR", "unrestricted paper/backtest: not halal")`.
- When destination is `LIVE`, `unrestricted` behaves exactly like `conventional` (all hard
  rules apply). The live loop also refuses to start in `unrestricted` mode at all.

### 3. Second wall at the broker layer

- `AdapterCapability` (or the order router) rejects any order whose instrument type is not
  spot, or that is a short or a margin order, when the adapter is a live adapter. This check
  does not read settings or the profile; it is unconditional code with its own tests.
- `alpaca_paper.py` already accepts only the paper host; keep that and add a test that the
  unrestricted router can only produce paper-host or simulated adapters.

### 4. Simulated paper broker

- New `execution/sim_derivatives.py`: a paper broker for futures, perpetuals, forex and CFDs,
  priced from market data the bot already fetches. Fills at mark ± modelled slippage; tracks
  initial and maintenance margin, funding (perps), daily financing (CFD, forex swap), contract
  multipliers and expiries (futures roll on a configurable day before expiry), margin calls and
  forced liquidation at maintenance.
- Same `ExecutionBroker` protocol as `PaperBroker`, so the paper loop and backtester use it
  unchanged.
- Venue routing: stock/ETF shorts, margin and options go to Alpaca paper; everything else to
  the simulated broker. When Alpaca paper lacks a symbol, the order goes to the simulated
  broker and the result is marked "simulated venue".

### 5. Backtester costs

- `backtesting/costs.py` already has a short rate; add borrow fee, margin interest, funding,
  roll cost and liquidation into the backtest engine and broker, all `Decimal`.
- Every backtest report records `shariah_mode` and `destination`, and names any costs it could
  not model.

### 6. Risk engine in unrestricted mode

- Kept: stop, target and invalidation on every entry (rule 9), risk per trade ≤ 1% (0.5% day
  trading), daily loss, drawdown and stop-streak locks (rule 11), no pyramiding and daily cap
  (rule 12), unknown state blocks entries (rule 13).
- Changed: leverage cap comes from a new setting `unrestricted.max_leverage`, default 2.0,
  hard ceiling 4.0 in code (reconciled with main, 1 Dec 2026). Position cap measured on notional exposure, not cash.
- Shorts use the same stop/target rules, mirrored.

### 7. Data and markets

- Futures, forex and CFD price history: free sources the project already has
  (`market_data/free_sources.py`) where available; the plan lists which symbols have data and
  marks the rest unavailable rather than inventing prices.

### 8. GUARDRAILS.md and CHANGELOG

- New section "Unrestricted mode (owner decision, 24 Nov 2026)": what it allows, that it is
  paper and backtest only, the two walls against live, the separate state file, and that it is
  not halal. Rules 1–7 restated as absolute for live in every mode.
- CHANGELOG entry with the reason.

## Builder's calls (settled after review, owner may override)

1. **Live wall without a live adapter.** No live adapter or loop exists today. Add
   `execution/live_wall.py` with `assert_live_order_permitted(instrument, side, quantity,
   owned, margin)`: unconditional, reads no settings. `AdapterCapability` with
   `live_trading=True` must call it in its submit path; a test builds a fake live adapter and
   proves every non-spot, short and margin order is rejected. The `run_paper` entry point
   refuses `unrestricted` whenever `Settings.live_trading_enabled` is true.
2. **Phase 1 sends every unrestricted order to the simulated broker**, stock shorts and options
   included, in both backtest and paper. `PaperBroker`, the backtest broker and the Alpaca
   adapter are not changed, so halal and conventional paths stay untouched. Alpaca paper
   routing for stock shorts and options is phase 2, a separate change.
3. **State.** Sim-broker positions, orders and margin live in `state/trading.unrestricted.db`.
   Phase 1 never touches the Alpaca account, so the "flat shared account" rule applies only
   when switching into or out of `unrestricted` from a mode that holds Alpaca positions;
   leaving `unrestricted` also needs the sim book flat.
4. **Rules 8 and 10.** GUARDRAILS scopes rule 8 (leverage 1.0) and the cash basis of rule 10
   to `halal` and `conventional`. In `unrestricted`, the 20% position cap is on notional
   exposure; the risk engine owns equity, marked to market with unrealised P&L (shorts
   included), accrued funding, financing and borrow, and the daily-loss and drawdown locks use
   that equity.
5. **`destination` at existing call sites.** Each site passes its real destination; any site
   that is not a backtest or a paper loop (MCP board tools, agents' simulator if unsure)
   passes `LIVE`, the strictest. Halal and conventional decisions do not depend on it.
6. **Sim broker scope.** One `submit` per contract on the existing `ExecutionBroker`
   protocol. Contract specs (multiplier, tick size, initial and maintenance margin, expiry
   calendar, funding or swap source) come from a config table `config/contracts.json`,
   keyed by symbol. Phase 1 ships only symbols that have both a spec row and price history;
   the plan lists them and the rest are reported unavailable.

## Tests (must exist before the code they cover)

- Gate: unrestricted + each non-live destination allows futures, options, CFD, perps, forex,
  short, margin; unrestricted + `LIVE` blocks every one of them; halal and conventional
  unchanged (existing tests keep passing).
- Broker wall: a live adapter rejects every non-spot, short or margin order regardless of
  profile or settings.
- Live loop refuses to start in `unrestricted`.
- Simulated broker: margin call, liquidation, funding, roll, swap — each with a worked number.
- State isolation: unrestricted trades never write to `trading.db`.

## Left to the builder

- Exact module names and how `Destination` threads through existing call sites.
- Which free data sources back which futures and forex symbols.
- Slippage and margin parameter defaults per asset class (documented in the config).
