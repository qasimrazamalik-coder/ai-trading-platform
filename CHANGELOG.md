# Changelog

## Unreleased — halal agent layer (branch feat/halal-council-protections)

### Added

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

### Fixed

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
