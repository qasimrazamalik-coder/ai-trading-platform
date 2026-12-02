# Changelog

## Unreleased - unrestricted mode (branch feat/unrestricted-mode)

### Added

- `shariah_mode` = `unrestricted`, owner decision 2026-11-24. Reason: the owner asked to
  trade futures, perpetuals, CFDs, forex, short selling and margin in backtests and paper
  trading, to compare strategies on every market. Not halal; paper and backtest only.
- Shariah gate `Destination`: unrestricted orders pass only when the destination is not live
  (rule `UNR`); on live the profile behaves like conventional mode.
- `execution/live_wall.py`: a settings-free wall in every live adapter that refuses non-spot,
  short and margin orders. The loop refuses to start in unrestricted mode while live trading
  is enabled.
- `execution/sim_derivatives.py`: simulated broker with signed positions, margin, funding,
  financing, borrow fees, roll and expiry, and liquidation. All unrestricted orders go here.
- `config/contracts.json`: contract specs. Only BTC-PERP and SPY are tradable now (price data
  and multiplier 1); ES, GC, CL, EURUSD and XAUUSD are listed but refused.
- Risk limits for unrestricted mode: `unrestricted.max_leverage` (default 2.0, ceiling 4.0),
  20% position cap on absolute notional, short plans, marked-to-market loss locks.
- Unrestricted backtests with carry costs; the report adds destination, unmodelled costs,
  carry total and forced closes.
- Separate state file `state/trading.unrestricted.db`. Dashboard banner, short positions
  shown as short, leverage setting label (English, Urdu, Arabic).

### Rollback note

- `TradePlan.direction` (`"long"` or `"short"`) is now written into every stored plan,
  halal and conventional included. Older code reads plans with `extra="forbid"`, so after
  rolling back to a commit before this branch it refuses those rows (open positions and
  pending entries in the state files). Before rolling back, close every position and let
  pending entries finish or cancel them, or strip `"direction"` from the stored plan JSON.
  The new `closed_trades.carry` column and `carry_booked:*` keys are ignored by older code.

### Merged with main's unrestricted simulation mode (1 Dec 2026)

- One unrestricted design: main's `ShariahProfile.unrestricted()` / `simulation_unrestricted`
  names and `trading.unrestricted.db` state file, with this branch's destination-aware gate
  (relaxed only off `Destination.LIVE`, R14 kept), simulated broker and live wall.
- One leverage ceiling, 4.0 (`MAX_LEVERAGE_CEILING`, main's stricter cap); default 2.0. The
  config may give `unrestricted.max_leverage` or the top-level `max_leverage`; the lower wins.
- **Removed:** the third key for live unrestricted trading (`QUANT_OS_LIVE_UNRESTRICTED_ACK`,
  `Settings.live_unrestricted_ack`, `LIVE_UNRESTRICTED_ACK`, GUARDRAILS rule 17a as written
  on 1 Dec 2026). **Reason:** owner decision in chat, 1 Dec 2026: unrestricted mode is "not
  live for now". Rule 17a now says unrestricted is paper and backtest only; rule 17b (DEX
  signing) is scoped to halal and conventional modes. Tests:
  `test_unrestricted_stays_refused_live_even_with_the_old_third_key`.

### Changed

- GUARDRAILS.md: new section "Unrestricted mode (owner decisions, 24 Nov and 1 Dec 2026)". Rule 8
  (leverage 1.0) and the cash basis of rule 10 are scoped to halal and conventional mode.
  On live, rules 1-3, 6 and 7 hold in every mode; the rule 4 and 5 screens apply in halal
  mode only (conventional skips them, unrestricted on live behaves like conventional). No
  halal rule was changed.
- Dashboard note: futures, margin and short selling are blocked on live in every mode;
  only unrestricted mode allows them, in simulation.

## Unreleased — halal agent layer (branch feat/halal-council-protections)

### Added

- Agent OS (`quant_os_core.agentos`), owner decision 2026-12-02: **paper now, live-ready**:
  - Deterministic agents (no language model in charge) under a chief orchestrator with a
    research team (backtest, research, strategist) and a trading team (risk, operator).
    Every agent declares a permission (`read`, `propose`, `operate`) and the event log
    refuses any action above it; no agent sizes, approves or sends an order.
  - Each cycle backtests five allocators (strategy lab), tests alpha signals with a
    multiple-testing correction, and proposes a champion switch only when the challenger's
    walk-forward Sharpe beats the champion's by 0.10 and its drawdown is at most 10 points
    deeper. The risk agent vetoes when the Monte Carlo 95% max drawdown exceeds 25%; only an
    approved switch is applied. The operator then ticks a simulated paper executor (no broker
    calls).
  - Live mode returns a `refuse` event, never an error: the two-key interlock must hold and,
    even then, no live executor is built yet. A live executor is a drop-in later.
  - Append-only audit log with a deterministic simulated clock (`t_ms`), JSONL export and a
    per-run budget that emits `budget` events.
  - API `GET /agents`, `POST /agents/cycle`, `GET /agents/events`; `scripts/export_agents.py`
    writes `agents.json` (three paper cycles and one refused live cycle) for the static demo.
  - Web terminal "Agents" view: a three.js constellation of the chain of command with GSAP
    pulses replaying each cycle's events up to the chief, a timeline that steps in sync, the
    strategy decision and the champion's equity curve drawing in. Reduced motion shows the
    whole cycle without movement; without WebGL an SVG constellation is shown.
  - The web terminal now builds with Vite; three.js and GSAP load in a lazy chunk only when
    the Agents view opens (initial bundle about 11 kB gzipped). Playwright covers the view at
    375 px and 1440 px, including reduced motion.
- Open-source docs site, roadmap phase 8 (`quant_os_core.docs_site`):
  - `python -m quant_os_core.docs_site.build OUT` generates an overview with quick start and
    FAQ, a reading list and a contributor guide, published under `/docs/` on GitHub Pages.
  - Search and answer-engine files: `sitemap.xml`, `robots.txt`, `llms.txt`, `llms-full.txt`;
    every page has a canonical URL, Open Graph tags and schema.org JSON-LD
    (SoftwareSourceCode, FAQPage, ItemList, HowTo, BreadcrumbList). The terminal page gains
    the same tags and a Docs link.
  - Reading list (`docs_site/reading_list.py`, mirrored to `docs/READING_LIST.md`): books,
    papers and projects with the module that applies each idea and each project's licence.
  - `docs/CONTRIBUTING.md`: how to add a technique to the model zoo.
- Strategy lab, roadmap phase 7:
  - `quant_os_core.lab`: synthetic strategy scenarios (trending, choppy, crash) and a
    walk-forward comparison of five allocators with drift detection and a Monte Carlo
    drawdown band; `lab_grid` precomputes every control combination.
  - API `GET /lab/scenarios` and `POST /lab/run`; `scripts/export_lab.py` writes the grid
    for the static demo.
  - Web terminal "Strategy lab" view: market, cost and rebalance controls, equity curves with
    the winner highlighted, ranking table, final weights and a drawdown-risk band. It works
    offline from the precomputed grid and uses the engine when the page sets `data-api="on"`.
  - The terminal now calls the engine API only when `data-api="on"`, so the static demo makes
    no failing network requests.
  - Web tests: vitest unit tests and Playwright end-to-end tests at 375 px and 1440 px
    (console errors, horizontal overflow, keyboard use), both in CI.
- Data, MCP and API access, roadmap phase 6:
  - `market_data.onchain`: read-only EVM JSON-RPC client with a method allowlist (write
    methods such as `eth_sendRawTransaction` raise before any I/O; the RPC URL comes from
    `QUANT_OS_EVM_RPC_URL` and is redacted from errors), hand-written Keccak and ABI helpers,
    and ERC-20, Uniswap v2 and v3 readers that build `execution.amm` pools plus a gas model.
    It never signs, sends or holds keys (GUARDRAILS 16, 17b, 18).
  - `market_data.macro`: FRED (`QUANT_OS_FRED_API_KEY`), World Bank and CoinGecko spot
    adapters, a publication-lag as-of join that never uses macro data before it was
    published, and a yield-curve regime label.
  - `mcp_research_tools`: six read-only MCP tools (`zoo_catalog`, `dex_quote_v2`,
    `monte_carlo_drawdown`, `conformal_interval`, `drift_check`, `compare_allocators`).
    Pure calculations on size-capped arguments; no state, secrets, network or orders.
  - Zoo catalog gains a `data` family.
- Microstructure and execution, roadmap phase 5:
  - `execution.lob`: L2 order book (`Decimal`), microprice, imbalance, order-flow imbalance,
    DeepLOB features, market orders that walk the book with partial fills and a slippage stop,
    passive-order queue models (pessimistic, proportional, probabilistic), seeded latency,
    exchange rules (tick, lot, minimum notional) and a CEX execution simulator with maker and
    taker fees and stale-quote latency.
  - `execution.amm`: Uniswap v2 and v3 swap math with contract-exact integer rounding,
    concentrated-liquidity tick crossing, gas cost, minimum-out protection, sandwich exposure
    and best-venue selection across CEX and DEX quotes. Pure math on supplied pool state: it
    never signs, sends or broadcasts a transaction and holds no keys (GUARDRAILS 17b).
  - `portfolio.allocation`: dynamic capital allocation across strategy sleeves (inverse
    volatility, risk parity, fractional Kelly with shrinkage, volatility targeting, drawdown
    throttle, Thompson-sampling and regime-conditional allocators), turnover budgets and
    no-trade bands, and a causal walk-forward comparison net of costs. It proposes target
    weights only; the risk engine and protections still decide orders.
- Reinforcement learning, roadmap phase 4 (`quant_os_core.rl`, PyTorch extra for agents):
  - `env`: gym-style `PortfolioEnv` over historical returns (long-only softmax weights by
    default; shorts and up to 4x gross only with `allow_short`), proportional costs, log-return
    or differential-Sharpe reward, drawdown-increase constraint cost; `rollout`.
  - `ppo`: PPO with GAE and synchronous data-parallel rollouts over several envs, and
    PPO-Lagrangian constrained RL with a cost critic and dual ascent on a drawdown budget.
  - `off_policy`: replay buffer, SAC (tanh-squashed, twin critics, auto entropy), TD3.
  - `model_based`: PETS-style probabilistic dynamics ensemble and a CEM model-predictive
    planner with risk aversion and turnover cost.
  - `multi_agent`: a Kyle-style permanent-impact market for several agents, independent
    Q-learners and a crowding/herding report.
  - `evolution`, `nas`, `hyper`: OpenAI-ES and genetic neuro-evolution of policy weights,
    regularised-evolution and random-search architecture search on validation data only,
    and a context-conditioned hypernetwork forecaster.
  Agents learn target weights in a research simulator only; a learned policy can trade only
  by becoming a `TradePlan` and passing the full entry pipeline.
- Deep forecasting zoo, roadmap phase 3 (`quant_os_core.forecasting.deep_zoo`, PyTorch extra):
  - `attention`: Temporal Fusion Transformer (variable selection, interpretable attention,
    quantiles), TimesNet, TimeMixer.
  - `mlp`: N-HiTS, KAN (Gaussian-RBF "FastKAN"), noisy top-k mixture of experts with a
    load-balancing loss, multi-task forecaster with uncertainty-weighted losses.
  - `probabilistic`: DeepAR (Gaussian or Student-t), Bayes-by-backprop and MC-dropout
    networks, a conditional diffusion forecaster, an ODE-RNN neural ODE (RK4).
  - `structured`: causal 1-D CNN, Gramian-angular-field 2-D CNN, GCN/GAT asset-graph
    forecaster with optional learned adjacency, 3-D CNN over asset panels, DeepLOB with
    mid-price labels.
  - `learning`: masked-reconstruction and contrastive self-supervised pretraining, frozen or
    partial fine-tuning, elastic weight consolidation, reservoir replay, continual training
    with a backward-transfer matrix.
  - `registry`: `zoo_specs()` lists the 14 single-series models as `ModelSpec`s for the
    existing walk-forward comparison against naive, AR, EWMA and GARCH baselines;
    `train_nll` fits probabilistic models on their own likelihood.
- Automated alpha discovery, roadmap phase 2 (`quant_os_core.advanced`):
  - `alpha`: backward-looking formulaic operators (Qlib/101-Alphas style, reimplemented),
    `alpha158_lite` features, cross-sectional IC/RankIC, IC summary, turnover, quantile spread.
  - `symbolic`: genetic-programming symbolic regression with protected operators, parsimony
    pressure and a hall of fame.
  - `stacking`: purged expanding-window folds, stacking (NNLS or ridge meta) and blending.
  - `conformal`: split conformal, adaptive conformal inference for time series, CQR.
  - `online`: recursive least squares, Hedge and Fixed Share expert weighting, uncertainty
    sampling for active learning.
  - `discovery.discover_alphas`: train / validation / sealed holdout split with label gaps,
    next-bar labels by default (`execution_lag=1`), IC t-stats on non-overlapping label
    windows, formulaic plus symbolic candidates, Bonferroni t-stat bar, rank-based
    near-duplicate removal, a one-shot holdout that must clear its own t-stat (`holdout_z`),
    and registration of confirmed alphas as `proposed` hypotheses in the research desk
    ledger (the breaker and champion/challenger gate still decide). It proposes research only.
- Advanced quant toolkit, roadmap phase 1 (`quant_os_core.advanced`): FFT cycles and
  band-pass, Haar/db2 wavelets with denoising, Kalman local-level and dynamic hedge ratio,
  particle filter for stochastic volatility, ADWIN and Page-Hinkley drift detectors, Gaussian
  and Student-t copulas, quantile regression, Monte Carlo (GBM, stationary block bootstrap,
  drawdown distribution), bandits (UCB1, Thompson, discounted Thompson, LinUCB) and Gaussian
  process Bayesian optimisation. Research tools only: they rank, filter or tune; none can size
  or send an order. Roadmap: `docs/superpowers/specs/2026-12-01-state-of-the-art-roadmap-design.md`.
- Model zoo catalog (`quant_os_core.zoo`) of every implemented and planned technique, served at
  `GET /zoo`, shown in a new "Model zoo" view of the web terminal, and published as a static
  demo to GitHub Pages (`.github/workflows/pages.yml`, `scripts/export_zoo.py`).
- Third key for live unrestricted trading (GUARDRAILS rules 17a and 17b, owner decision
  2026-12-01). `Settings.live_unrestricted_ack` must equal `LIVE_UNRESTRICTED_ACK` before
  `ShariahProfile.unrestricted()` accepts live trading; the two-key interlock, the 4.0
  leverage cap, R14 and risk rules 9-13 still apply. On-chain execution is simulated by
  default and signs only behind the same interlock with a key from the environment.
  **Reason:** the owner is releasing the project as open-source research and wants every
  method testable live, while an install that sets no keys stays paper only. Halal and
  conventional modes are unchanged. Test:
  `test_unrestricted_live_needs_the_exact_third_key`. **Superseded and removed on 1 Dec 2026**
  (owner: unrestricted is "not live for now"); see the unrestricted-mode section above.
- Research desk (`quant_os_core.desk`, design in `docs/AGENT_ORG.md`): hypothesis ledger with
  fingerprint and embedding dedup so a dead idea is never retested, trial counter for the
  deflated Sharpe, rewrite budget (3) and a holdout that can be opened once; a curator that
  enforces a URL allowlist and quarantines prompt-injected sources; a `StrategySpec` schema
  that language models fill instead of writing code, a fixed-template coder and a static
  import guard; a breaker with a repeatable screen (in-sample, 2x costs, stress windows) and a
  one-shot sealed-holdout final (DSR, Monte Carlo); a critic whose rewrites may only add
  filters, tighten stops or lower confidence; an orchestrator (schedule, router, admission
  cap, daily token and backtest budgets); a reporter (morning report, weekly scorecard via
  ntfy/webhook/email); a regime switcher that only shrinks risky sleeves and an execution
  timer that quotes maker-first. **Reason:** owner asked for a self-improving multi-agent
  desk. No desk component can size, approve or send an order; every plan still passes the
  entry pipeline. Tests: `packages/core/tests/desk/`.
- Unrestricted simulation mode (`shariah_mode: "unrestricted"`, owner decision 2026-12-01).
  **Reason:** the owner asked for backtesting, paper trading and strategy testing across every
  kind of trading (margin, leverage, short selling, futures, options, forex) to compare against
  the halal book. The mode is NOT halal and needs no scholar sign-off because it claims no
  halal status; halal and conventional modes are unchanged. Only R14 (licensed venue) stays in
  the gate; the risk engine allows shorts and gross/net leverage up to `max_leverage` (default
  2.0, hard cap 4.0); position, daily-loss, drawdown, stop and kill-switch rules stay. The
  paper loop refuses the mode when live trading is enabled, it keeps its own state file
  (`trading.unrestricted.db`), and starts send a warning alert. Tests:
  `tests/ops/test_shariah_mode.py`.
- `research/backtests/fetch_intraday.py` and `research/backtests/strategy_matrix.py`: ten
  strategies x five timeframes x seven account sizes, halal, conventional and crypto baskets,
  with holdout, deflated Sharpe and PBO gates.
- Strategy-matrix challengers as paper signals: `signal: "ensemble"` (four-way trend vote,
  passed the gate on conventional daily ETFs) and `signal: "vol_target"` (trend with a calm-
  volatility filter, best halal daily pick). Configs: `examples/paper_challenger_halal.json`
  (six halal funds) and `examples/paper_challenger_conventional.json`, each for its own Alpaca
  paper account. Tests: `tests/ops/test_matrix_signals.py`.
- Changed: an unknown `signal` value now refuses to start (it used to fall back to Donchian
  silently), and `ensemble` / `vol_target` refuse a `lookback_days` too short for their
  202-272 bars. `ops.bot_backtest` hands the bot 300 bars per step (was 260).
- `research/backtests/cross_asset.py` (dual momentum, Faber 10-month SMA, protective breadth,
  turn of the month, 12-month time-series momentum, volatility targeting, weekly momentum) and
  `research/backtests/matrix_unrestricted.py` (long/short, 2x leverage, margin and borrow
  costs, Black-Scholes option overlays) for the unrestricted mode.
- Dashboard Backtests tab: every run saved by `ops.bot_backtest` (picker that follows the
  newest run, 20-second refresh), KPIs, equity, drawdown and monthly-return charts, yearly
  returns, results by symbol, exit reasons, a histogram of trade results, buy-and-hold
  comparison, blocked ideas, closed trades and an all-runs table (`GET /api/backtests`,
  `GET /api/backtests/run?id=`; ids checked so no other file can be read). The Overview adds
  the same breakdowns and a closed-trades table for paper trading. English, Urdu and Arabic.
- Shariah gate (AAOIFI SS21 screen, purification, no derivatives/margin/shorting), Freqtrade-style
  protections, pre-registered trade plans, analyst council and entry pipeline.
- Exit manager, trade simulator, Alpaca/EDGAR/KMI adapters, Ollama analysts, meta-labelling and
  the reproducible halal backtest with Deflated Sharpe / PBO gate.
- Spot crypto (token screen) and day trading (flatten before close, T+1 settlement, intraday and
  24/7 crypto bars) under the owner-selected profile. Futures stay blocked (IIFA Resolution 63).
- Local knowledge base and cited RAG chatbot, read-only dual-era MCP server, `docs/MASTER_PLAN.md`,
  `GUARDRAILS.md` and `AGENTS.md`.
- Forecasting and neural layer: EWMA and GARCH(1,1) volatility forecasts, AR and Holt
  forecasts with rolling-origin evaluation and Diebold-Mariano tests, leakage-free features,
  data-science reports, a NumPy neural network with calibration, the neural confidence layer
  (walk-forward, purged, gated) feeding plan confidence, a forecast-volatility breakout signal
  and the `train_confidence` command.
- Operations layer: durable SQLite state with crash recovery, retries and circuit breakers,
  Alpaca paper adapter, paper-trading loop (reconciliation, fail-closed, kill switch, patient
  limit entries), ntfy/webhook/email alerts, local dashboard, champion/challenger model gate,
  analyst grading with reliability-weighted council seats, PSX sessions and T+1 settlement,
  hybrid BM25 + embedding retrieval with a 45-question eval set, `docs/RUNBOOK.md`.
- Agent board and two-way MCP: research tasks, seven analyst roles filled by Claude, ChatGPT or
  local Qwen, paper proposals with two-source consensus, Streamable HTTP transport with token
  auth for remote connectors.
- Profit engine: edge-over-cost pipeline stage, maker-first cost model, risk dial
  (conservative / balanced / growth), risk-parity sleeve allocator, deposit planner and an MCP
  `deposit_projection` tool. Guardrail 10 now allows 2% risk per trade, but only when the owner
  selects the Growth dial; the default stays 1%.

- Conventional (non-halal) paper mode, owner decision 2026-11-23: the `shariah_mode`
  setting switches between `halal` (default) and `conventional`. Conventional skips only the
  sector, AAOIFI ratio and crypto token screens; derivatives, leveraged tokens, margin, short
  selling and every risk limit stay blocked. It applies at the next start, is refused while
  the other mode holds positions or the shared broker account is not flat, keeps its own
  state file (the dashboard, report and readiness check follow it), and shows on the
  dashboard. Crypto in conventional mode still needs a token profile, and leveraged or
  derivative tokens stay blocked by category or name. Recorded in GUARDRAILS.md.

- Small-balance backtests of the bot itself (`ops/bot_backtest.py`): replays the real paper
  decision path (core or breakout, Shariah gate in the configured mode, risk engine, edge
  filter, exits) over `data/ohlc` with the in-memory broker at any starting balance, offline,
  and saves every run (summary, closed trades, equity curve, `history.csv`).
- `scripts/setup_alpaca.ps1` saves Alpaca paper keys from hidden input as user environment
  variables after checking them (live keys refused); `scripts/run_backtest_and_paper.ps1`
  backtests at $50 and $100, runs paper trading and saves the paper report.
- `bot_backtest --alpaca-days N` backtests on Alpaca daily bars (saved to `data/alpaca`), and
  `setup_schedule.ps1` registers a Sunday learning task: an Alpaca-data backtest at $50 and
  $100, then the core tuner with `--apply`, which changes the config only through its
  promotion gate.
- Backtest summaries now break returns down by day, week, month and year (count, mean, best,
  worst, share of up periods, and the per-year returns), saved with every run.
- The diversified core rebalances once when its mode changes (new targets), then returns to
  its monthly schedule; before, a mode change waited for the next month.
- Core weighting options: `core.weighting` (`inverse_vol`, the default, or `equal`) and
  `core.redistribute_capped` (a fund's weight above the position cap goes to the other held
  funds instead of cash; capped at 97% of the risk engine's limit). Both are off by default;
  the position cap, settled-cash rule and Shariah gate are unchanged.
- `core.weighting: "momentum"` weights funds by their six-month gain (a fund that fell gets
  none; if nothing rose, the core holds cash), and `core.crypto_max_weight` (up to 0.2) caps
  each crypto symbol in the universe, so spot BTC/ETH can sit in the core as a small sleeve
  (token screen and every other check unchanged).
- `bot_backtest`: `--label` names a variant in `history.csv`, `--start` measures every run
  over the same window, `--compare` ranks the latest run of each label into
  `reports/backtests/comparison.md`, and mixed crypto/stock universes step once per day.
  `--end` stops a run at a date, so a strategy can be chosen on one window and checked on a
  later, held-out one.
- `core.crypto_trend_filter`: crypto is held only above its 200-day average, in any mode.
- Published traders' strategies as plan agents (`"agents"`): `turtle` (Turtle system 2,
  55-day breakout), `golden_cross` (50/200-day average cross) and `rsi2` (Connors RSI(2) dip
  inside an uptrend), each with an ATR stop and target; and a `top_momentum` core weighting
  (dual momentum: equal weights in the `core.top_n` funds with the best nine-month gain).
- The core rebalances once when its setup changes (mode, weighting, caps, trend filter or
  universe), not only its mode.
- `bot_backtest --compare` ranks runs by Sharpe and adds Calmar, a deflated Sharpe (every
  strategy label counts as a trial) and a buy-and-hold benchmark (`--benchmark`, default SPUS)
  measured over each run's own window. Stats come from the saved equity curves, so earlier
  runs are scored too; `history.csv` is unchanged.
- `bot_backtest --blend CORE BOTS` scores two saved runs held as separate accounts (no
  rebalancing) at core/bots splits from 100/0 to 0/100, written to
  `reports/backtests/blend_<core>_<bots>_<cash>.md`. Analysis only; no trading rule changes.

### Fixed

- Web terminal paper API: buys now pass the Shariah gate (screening data required), may not
  spend more than free cash less open buys (no margin), and respect the 20% position cap,
  counting open buys; market and stop buys are priced at the worse of mark and stop plus
  fees and slippage.
- Dashboard: fees are summed in SQLite instead of loading every closed trade; unwanted request
  bodies are drained only up to 64 KB.

- Paper loop accuracy: trade profit is now measured from the actual entry fill price, not the
  planned entry; an entry that times out or is cancelled after a partial fill keeps the shares
  already bought as a position (and the kill switch flattens them); shares bought by a still
  working entry no longer trigger a false position mismatch; an exit whose market fill is
  reported late is looked up once more so the broker's real exit price is recorded.
- Paper loop exits are tracked until the broker fills them: a sell that fills in part books only
  the shares sold and keeps the rest open; a rejected sell books nothing and is retried with a
  new order id; an asynchronous cancel (Alpaca's `pending_cancel`) is followed until it is
  final.
- Trade profit is now net of fees from the pipeline's cost model (taker fee on both sides: entry
  limits are priced at the last trade and usually fill at once), and fees are written to the
  ledger. Every sell is recorded before it is sent and gets a unique order id, so a submit that
  times out cannot lead to a second sell. Each closed trade also
  stores a cautious profit (spread plus slippage taken off both fills, taker fees on both
  sides), the planned entry and exit prices and the plan's confidence.
- The weekly report shows profit after fees next to the cautious profit, how far fills landed
  from the planned prices (warning above 20 bp per round trip), and the hit rate by confidence
  band. An analyst's weight can rise above neutral only after 30 graded calls.
- Broker-side protective stops: each stock or ETF position keeps a stop order resting at the
  broker, at the position's current stop, so it stays protected while the loop is down. A
  trailed stop replaces the order; a market exit cancels the stop first and never sells while
  it may still fire; a stop never covers more than the broker holds or a disputed quantity;
  stops are good-till-cancelled whole shares; no stop is placed before settlement on the
  strict profile.
  `"broker_stops": false` turns it off.
- Watchdog agents run inside each step (`ops/watchdogs.py`): an orphan-order watch pauses
  entries when the broker holds a working order the bot does not track; a fill-quality watch
  warns when fills land far from plan; a cost learner raises (never lowers) the cost model's
  slippage to what real fills cost, which only makes the edge filter stricter.
- Strategy agents (`agents/strategy_agents.py`): grid and DCA agents carry the spot bots into
  paper trading as trade plans, and `AgentCrew` keeps the best expected edge across agents
  (`"agents": ["breakout", "grid", "dca"]`). Every plan still passes the full entry pipeline.
- A position sold in parts counts as one position for analyst grading and calibration (the
  protections still count every part, which keeps them at least as strict). `PaperBroker(fill_fraction=...)` fills orders in parts for offline tests. The
  SEC Section 31 sell fee is in the stock and ETF cost model; the daily summary shows the
  cautious mean trade.
- Dashboard and web terminal: cautious mean trade and fees paid on the dashboard; fixed a
  Windows connection reset on rejected requests, piling-up charts, unescaped server text, the
  hidden mobile navigation and wrong-sign price changes; the API paper session refuses sells
  above the quantity held (no short selling).

## 1.0.0 — 2026-09-14

First research + paper-trading release.

### Added

- Multi-asset market-data contracts and validation.
- Quant mathematics, portfolio analytics and realistic backtesting.
- Right-Fit anti-overfitting engine.
- Multi-family strategy factory.
- ML/DL/foundation-model research lab.
- Regime intelligence and dynamic strategy weighting.
- Portfolio optimization and independent risk engine.
- Heatmaps, analytics and responsive trading terminal.
- Paper broker, OMS, reconciliation and paper-order API.
- News credibility/sentiment baseline and Academy surface.
- Adversarial release suite, static safety gate, CI vulnerability scanning configuration and Dependabot.

### Safety

- Live adapters remain disabled.
- Live-mode configuration requires production mode plus explicit risk acknowledgement.
