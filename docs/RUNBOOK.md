# Runbook: paper trading, alerts, dashboard, kill switch, recovery

Everything here runs on paper money. Live trading stays disabled behind the two-key interlock.

## 1. One-time setup

1. `pip install -e '.[dev]'` from the repo root.
2. Create a free Alpaca account, open the **paper** dashboard and generate paper API keys.
3. Phone alerts: install the **ntfy** app (Android/iOS), subscribe to a long private topic name
   (anyone who knows the topic can read it). Discord or Slack webhooks also work.
4. Copy `examples/paper.json` to `paper.json` and edit:
   - `universe`: symbols to trade. Shares need `financials` from the latest filing for the
     AAOIFI screen (the example AAPL numbers are placeholders - replace them). Crypto needs a
     `token_category` (e.g. `layer1`; meme, lending, leveraged and gambling tokens are blocked).
   - `dial`: `conservative`, `balanced` or `growth` (growth = 2% risk per trade, opt-in).
   - `day_trading`: `true` switches to intraday limits, flatten-before-close and `5Min` bars
     (also set `timeframe` and `interval_minutes`, e.g. `"5Min"` and `5`).

### 1b. Keys, small-balance backtests and paper trading in two commands

```powershell
.\scripts\setup_alpaca.ps1
.\scripts\run_backtest_and_paper.ps1
```

`setup_alpaca.ps1` asks for your paper key ID and secret (hidden input), refuses live keys,
checks them against the Alpaca paper API and saves them as user environment variables.
`run_backtest_and_paper.ps1` backtests the core and the breakout loop at $50 and $100
(`-Cash` to change), then runs one paper step and saves its report. Use `-Paper loop` to keep
it running, or `-Paper none` to backtest only.

To paper trade a small account for real, reset the Alpaca paper balance to $50 or $100 in the
Alpaca dashboard first: the bot sizes every trade from the account's equity.

What is kept for learning:

- `reports/backtests/<time>/` - each backtest's summary, settings, closed trades and equity
  curve; `reports/backtests/history.csv` - one row per run, to compare runs over time;
- the state file (`state/core.db` or `state/trading.db`) - every paper fill, decision, closed
  trade (net and cautious profit, planned prices, confidence) and equity snapshot;
- `reports/paper/<date>.md` - the paper report saved by each run.

Backtest on Alpaca's own data with `--alpaca-days 1500` (bars are saved to `data/alpaca`). `scripts/setup_schedule.ps1` also registers **QuantOS-WeeklyLearning** (Sundays 08:00): an Alpaca-data backtest at $50 and $100, then the core tuner with `--apply`.

The weekly report compares paper fills with the plan and shows calibration; the core tuner
(`python -m quant_os_core.ml.core_tuner --csv data/halal_prices.csv`) replays the core's
settings and proposes a better one only through the promotion gate.

## 2. Run

```bash
export APCA_API_KEY_ID=...  APCA_API_SECRET_KEY=...      # paper keys only
export QUANT_OS_NTFY_TOPIC=your-long-private-topic         # optional, overrides the file
python -m quant_os_core.ops.run_paper --config paper.json            # loops forever
python -m quant_os_core.ops.run_paper --config paper.json --once     # one step, for cron
```

Each step: kill switch check -> broker snapshot (circuit breaker) -> reconcile positions ->
pending fills -> exits -> new entries (signal -> analyst tasks -> full pipeline -> patient limit
order) -> equity snapshot -> daily summary after the US close.

Windows Task Scheduler or cron can run `--once` on a schedule instead of a forever loop.

### 2b. Diversified core (monthly allocation)

Use a **separate** Alpaca paper account (its own keys) and its own state file.

- `examples/paper_core.json`: Shariah ETFs (SPUS, HLAL, UMMA, SPRE, SPSK, AAAU).
- `examples/paper_core_original.json`: the 11 backtested ETFs (SPY, QQQ, GLD, sectors).

Both need a `financials` block per ETF; without it the Shariah gate blocks the fund with R6.
Fill them from SEC filings with `python -m quant_os_core.shariah.fund_screen <tickers>
--user-agent "Name email" --config <file> --write` (look-through of N-PORT holdings).
`core.mode` is `defensive` (cash for funds below their 200-day average; 2019-2026 worst
drawdown -13.6%) or `growth` (inverse-volatility weights; -30.7%). `core.gate` is
`cost_guard` (monthly rebalancing) or `trade_plan` (each fund as a trend plan through the
full pipeline). See `GUARDRAILS.md`, "Diversified core".

```bash
python -m quant_os_core.ops.run_paper --config paper_core.json --once   # daily, after close
```

## 3. Dashboard and kill switch

```bash
export QUANT_OS_DASHBOARD_TOKEN=$(python -c "import secrets;print(secrets.token_urlsafe(24))")
python -m quant_os_core.ops.dashboard --state state/trading.db --data data/ohlc  # http://127.0.0.1:8780
```

Shows equity, drawdown, win rate, open positions, why trades were blocked, recent decisions and
events. **Kill switch**: the button asks for the token. When on, the next step cancels pending
entries and sells every open position at market, then stops trading until switched off.

## 4. Analysts (Claude, ChatGPT, local Qwen)

The loop posts review tasks to `state/board.db` for every new trade idea. Start the MCP server
on the same board file (see `docs/MASTER_PLAN.md` section 1c) and ask Claude or ChatGPT to "do
your analyst shift". For the free local analyst:

```python
from pathlib import Path
from quant_os_core.agents.board import AgentBoard
from quant_os_core.agents.board_worker import ollama_json_generate, run_local_shift
run_local_shift(AgentBoard(Path("state/board.db")), ollama_json_generate("qwen3:8b"))
```

Every closed trade grades the analysts who called it; council weights follow the record
(`get_analyst_leaderboard` over MCP).

## 5. When something goes wrong

| Symptom | What the bot does | What you do |
|---|---|---|
| Broker or data API down | Circuit breaker opens; no new entries; critical alert | Wait; it retries after 5 minutes |
| Position mismatch (bot vs broker) | New entries paused; exits continue for agreeing symbols | Compare the Alpaca dashboard with the dashboard positions; fix the record or close the position by hand, then restart |
| Step crashes | Logged and alerted; next step runs normally | Read `events` in the dashboard |
| Machine restarts | Positions, trailed stops, pending orders and history reload from `state/trading.db` | Start the loop again |
| Bad week | Protections lock entries after stop-loss streaks and drawdowns | Do nothing; review the decisions table |

Back up `state/` daily (copy the folder while the loop is stopped, or use `sqlite3 .backup`).

### 4b. Halal or conventional mode

The bot starts in halal mode. To paper trade without the Shariah screens:

1. Close every position and cancel every open order in the current mode (or let them exit).
2. In the dashboard settings panel, set `shariah_mode` to `conventional` and save.
3. Restart the loop. It refuses to start while the other mode still holds positions.
4. Start the dashboard with `--config paper_core.json` and no `--state`: it opens the state
   file of the current mode, so the kill switch reaches the running loop.

Conventional trades are not halal. Derivatives, margin and short selling stay blocked in both
modes. Switch back the same way.

### 4c. Unrestricted mode (not halal, paper and backtest only)

Unrestricted mode allows derivatives, short selling and margin in simulation. It never
reaches a live account. All its orders go to a simulated broker, not Alpaca.

Switch to it:

1. Close every position and cancel every open order in the current mode. Leaving
   unrestricted later needs its simulated book flat too.
2. Set `"shariah_mode": "unrestricted"` in the config, or set `shariah_mode` to
   `unrestricted` in the dashboard settings panel, and save.
3. Put only tradable symbols in the universe (below). The loop refuses to start if the
   universe holds a contract with a multiplier other than 1, or if live trading is enabled.
4. Restart the loop. It uses its own state file, `state/trading.unrestricted.db`, and sends a
   warning alert at start.
5. Start the dashboard with `--config paper_core.json` and no `--state`. It follows the mode
   and shows the banner "Unrestricted — not halal, paper only".

Leverage: `unrestricted.max_leverage` defaults to 2.0 and cannot go above 4.0. The settings
panel can only lower the config value (applies at the next start). Each position is capped
at 20% of equity on notional, long or short.

Run an unrestricted backtest with the example config (BTC-PERP and SPY; `paper_core.json`
has no contract symbols, so it cannot be used here):

```bash
python -m quant_os_core.ops.bot_backtest --config examples/unrestricted_backtest.example.json --cash 1000 --data data/ohlc
```

It needs `data/ohlc/BTC-USD.csv` and `data/ohlc/SPY.csv` (or `--alpaca-days 900`).

It replays on the simulated broker with funding, financing, borrow, roll and liquidation.
The saved report adds `destination`, `unmodelled_costs`, `carry_total` and `forced_closes`,
so read it next to halal and conventional runs. Bars are loaded by each contract's
`data_symbol` (BTC-PERP from `BTC-USD`, SPY from `SPY`).

Symbols (`config/contracts.json`):

| Symbol | Status | Why |
|---|---|---|
| BTC-PERP | tradable | Perpetual, multiplier 1; marked from the BTC-USD spot series (perp basis ignored). Funding is charged at a fixed rate. |
| SPY | tradable | Spot shares, used for stock shorts; borrow fee accrues on shorts only. |
| ES | refused | No futures series, and multiplier 50 (the risk engine is not multiplier-aware yet). |
| GC | refused | No gold futures series (an ETF is only a proxy), and multiplier 100. |
| CL | refused | No crude oil series, and multiplier 1000. |
| EURUSD | refused | No forex series, and multiplier 100000. |
| XAUUSD | refused | No spot gold series, and multiplier 100. |

A symbol becomes tradable only with a usable price series and a multiplier of 1. The bot
never invents a price or rescales an ETF into a futures price. One approximation is used on
purpose: BTC-PERP is marked from BTC-USD spot, so the perp's basis to spot is ignored. The
backtest report lists it under `unmodelled_costs` as "perp marked from spot (basis ignored)".

### 5a. Watchdog alerts and broker stops

| Alert | Meaning | What you do |
|---|---|---|
| `orphan orders` (critical) | Alpaca holds a working order the bot does not track; new entries pause | Cancel it in the Alpaca dashboard if you did not place it on purpose |
| `fill quality` (warning) | Recent fills were more than 20 bp per round trip worse than planned | Check the weekly report; the cost learner raises the cost model by itself |
| `cost learner` (info) | The cost model's slippage was raised to match real fills | Nothing; it never lowers costs. To undo it after a one-off bad week, stop the loop and delete the `cost_learned:<asset>` key from the `kv` table |
| `exit waiting` (warning) | A market exit is held until the broker stop is cancelled | Nothing; it retries next step. If it repeats, cancel the stop by hand |

Each stock or ETF position has a stop order at Alpaca named `qos-<SYMBOL>-sell-...-stop-<n>`.
Do not cancel it by hand while the loop runs; the loop replaces it when the stop trails up.

### 5b. First week on Alpaca paper: check partial fills

The built-in `PaperBroker` never fills an order in parts, so the partial-fill code only runs
against Alpaca. During the first week:

1. In the Alpaca dashboard, filter orders by status `partially_filled` and `canceled`. For each
   canceled order with a non-zero filled quantity, find the matching row in the dashboard's
   positions or closed trades: the filled shares must be there, not lost.
2. In `events`, look for `exit partly filled`, `exit not filled` and `cancel failed`. Each one
   should be followed by a later `closed` or `filled` event for the same symbol.
3. Confirm a cancel reports the shares already filled: place a small limit buy far from the
   price by hand, let part of it fill if you can, cancel it, and check that Alpaca's order shows
   `filled_qty` above zero. The bot reads that field.
4. Any `position mismatch` alert in this week is a bug report: note the symbol, both quantities
   and the order ids, then stop the loop before fixing the record.

The weekly report also shows how far fills landed from the planned prices and the profit after
fees next to a cautious profit (spread and slippage taken off both fills). Judge the strategy on
the cautious figure; a round trip more than 20 bp worse than planned means the cost model in
`profit_engine.DEFAULT_COSTS` is too kind.

## 6. Train the neural confidence model

```bash
python -m quant_os_core.ml.train_confidence --csv data/AAPL.csv data/BTCUSD.csv \
    --signal donchian --out models/confidence.npz --state state/trading.db \
    --report reports/confidence.md
```

CSV columns: `time,high,low,close` (ISO times with timezone; 5+ years of daily bars per symbol
works best). The command writes a data-science report and saves the model only if it passes
every gate and beats the current champion. Then add to `paper.json`:
`"model": {"path": "models/confidence.npz"}` (optional `"min_probability": 0.55`) and,
for forecast-based stops, `"signal": "forecast"`. Re-run weekly; the old model stays unless
the new one wins.

## 6b. Weekly model retraining (other models)

Score the current and retrained meta-labeller on the same walk-forward folds, compute the
Deflated Sharpe and PBO, then call `quant_os_core.ml.champion.run_gate(...)`. The new model
replaces the old one only if it wins on most folds and passes both gates; every decision is
stored in the `models` table.

## 7. Securing the MCP connectors

The token and secret-path options are for testing. For regular use, put an OAuth gateway in
front of the tunnel so Claude and ChatGPT sign in properly:

- **Cloudflare Access** (free tier) on the tunnel hostname, with an OAuth/OIDC identity provider;
- or **Auth0** as the authorization server, following the MCP authorization spec.

Rotate `QUANT_OS_MCP_TOKEN` immediately if a connector URL leaks.

## 8. PSX

Set `"venue": "PSX"` on a universe row to use Pakistan Stock Exchange hours (Mon-Thu close
15:30, Friday 16:30, Karachi time) and T+1 settlement (since 9 Feb 2026). Ramadan and special
sessions are not modelled. There is no free official PSX market-data API, so give PSX bars as
CSV files (`time,high,low,close`, ISO times with timezone) exported from your broker:
`"bars_csv": {"MEBL": "data/psx/MEBL.csv"}` in `paper.json`. Order placement still needs a
PSX broker adapter; until then PSX runs in research and backtests only.
