# Agent organisation: the self-improving research desk

Status: **steps 1-8 of section 8 built** (1 Dec 2026) in `quant_os_core.desk`, tests in
`packages/core/tests/desk/`. Not yet wired: the Orchestrator does not yet call model workers,
and the Breaker still needs a backtest adapter for a spec strategy; both run from code today.
`GUARDRAILS.md` overrides every line. Where this document and `AGENTS.md` disagree,
`AGENTS.md` wins until the owner approves a change to it.

Source: a 10-slide post ("How to build an AI trading bot that constantly improves itself",
@raycfu). Its six ideas are kept, hardened, and extended into a full organisation of agents.

## 1. The six ideas from the post, and what we change

| # | Post's idea | Weakness | Our version | Already in repo |
|---|---|---|---|---|
| 0 | One loop: research, code, test, trade, review | Loop has no owner and no memory between runs | An **Orchestrator** owns the loop; a **Saver** owns memory; every step writes to the ledger | `ops/paper_loop.py`, `agents/board.py` |
| 1 | Four research agents (price, fundamentals, macro, skeptic), isolated context, no shared notes | Isolation alone does not stop all four reading the same poisoned web page | Isolated context **plus** a Finder/Searcher layer that fetches, dedups and scores sources before any researcher sees them; injected text is quarantined | Board roles (7), `intelligence/credibility.py`, `intelligence/dedup.py` |
| 2 | Plain English idea -> code, "wired to your account" | An LLM writing code that touches a broker is the single most dangerous step | LLM writes a **strategy spec** (JSON, fixed schema); a code generator fills a template that can only emit a `TradePlan`; the plan still passes the full pipeline. No generated code imports a broker | `agents/trade_plan.py`, `strategies/registry.py` |
| 3 | Seal last 20-30% of data; breaker agent tests 2x costs and worst regimes | Re-using the holdout after a rewrite leaks it | Holdout is **sealed once per hypothesis** and opened by code, not by an agent; each rewrite counts as a trial in the Deflated Sharpe | `right_fit` (walk-forward, DSR, PBO, Monte Carlo) |
| 4 | Critic autopsy: find the losing trades, rewrite only that rule, max 3-5 rewrites | Rewriting toward the losers is curve fitting | Rewrite budget kept (max 3), each rewrite logged as a trial, and a rewrite may only **add a filter or tighten a stop**, never widen risk | `ml/experiments.py` (trial log) |
| 5 | Kill switch in code: daily loss, drawdown, position size | Good, keep exactly | Unchanged: risk engine, protections, governor, kill switch. Agents cannot read or set these limits | `risk_engine`, `ops/resilience.py` |
| 6 | Hypothesis ledger: every dead idea recorded, agents check before proposing | A text match misses "same idea, new name" | Ledger stores a **fingerprint** (signal family, features, horizon, universe) plus an embedding; near-duplicates are rejected before any compute is spent | *new*; `right_fit/multiple_testing.py` counts trials |
| 9 | "Paper trade it for weeks first" | Matches our rule | Gate 8 of `MASTER_PLAN.md` section 4: 30 days / 50 trades, live results inside the Monte Carlo band | `ops/readiness.py` |

## 2. One rule above all agents

> **LLM agents advise, deterministic code decides** (`GUARDRAILS.md` rule 14).

Every agent below is one of two kinds:

- **Code agents** (deterministic Python): may decide inside their own lane.
- **LLM agents** (Claude, ChatGPT, local Qwen): may research, write specs, report, veto and
  shrink. They may never approve, enlarge, size or send an order, read secrets, or change a
  limit. A malformed, stale or offline LLM counts as "no opinion".

Each agent below is tagged **[code]** or **[LLM]**.

## 3. The organisation chart

```
                           ┌──────────────────────────┐
                           │   OWNER (human, kill sw.) │
                           └────────────┬─────────────┘
                                        │
                           ┌────────────▼─────────────┐
                           │  ORCHESTRATOR  [code]     │  schedules, routes, budgets
                           └──┬────┬────┬────┬────┬───┘
       ┌──────────────────────┘    │    │    │    └──────────────────────┐
       ▼                           ▼    ▼    ▼                           ▼
 ┌───────────┐  ┌────────────┐ ┌──────────┐ ┌───────────┐ ┌──────────┐ ┌───────────┐
 │ DISCOVERY │  │  RESEARCH  │ │  BUILD   │ │ VALIDATE  │ │  TRADE   │ │  OPERATE  │
 │ finder    │─▶│ price      │▶│ spec     │▶│ QA        │▶│ macro    │▶│ runner    │
 │ searcher  │  │ fundament. │ │ coder    │ │ breaker   │ │ micro    │ │ fixer     │
 │ curator   │  │ macro      │ │          │ │ critic    │ │ (gates)  │ │ saver     │
 │           │  │ sentiment  │ │          │ │           │ │          │ │ reporter  │
 │           │  │ skeptic    │ │          │ │           │ │          │ │           │
 └───────────┘  └────────────┘ └──────────┘ └───────────┘ └──────────┘ └───────────┘
                                        │
                           ┌────────────▼─────────────┐
                           │ HYPOTHESIS LEDGER + STATE │  (owned by Saver)
                           └──────────────────────────┘
```

Data flows left to right. Nothing flows from an LLM agent to the broker. Only the Trade
division's code path, after the full `EntryPipeline`, reaches the paper broker.

## 4. Divisions, agents and sub-agents

### 4.0 Orchestrator [code]

Owns the loop. One per process. Already partly exists as the paper loop scheduler.

| Sub-agent | Job |
|---|---|
| Scheduler | Cron-style triggers: pre-market research, market-hours trading ticks, post-close review, weekly retrain |
| Router | Turns a ledger state change into the next task (new hypothesis -> Build; spec ready -> Validate) |
| Budgeter | Caps LLM tokens/day, backtest CPU-minutes/day, rewrites per hypothesis (3), hypotheses in flight (5) |
| Supervisor | Restarts failed loops with backoff; marks a loop `failed` / `refused` (*exists*: loop supervisor) |

Acceptance: a day can be replayed from the event log and produces the same task sequence.

### 4.1 Discovery division: finder, searcher, curator

Finds raw material. The first line of defence against bad and hostile input.

| Agent | Kind | Sub-agents | Output |
|---|---|---|---|
| **Finder** | code | Universe scanner (screens symbols by liquidity, Shariah status, data completeness); anomaly finder (z-score gaps, volume spikes, regime shifts via `regimes`) | `Candidate(symbol, reason, score)` |
| **Searcher** | code + LLM | Filings fetcher (EDGAR, PSX notices); news fetcher; macro data fetcher (rates, CPI); paper/blog fetcher for strategy ideas | `Source(url, fetched_at, text, hash)` |
| **Curator** | code | Dedup (*exists*: `intelligence/dedup.py`); credibility score (*exists*: `credibility.py`); **injection quarantine**; staleness check | `CuratedSource` with `trust` 0-1 and `quarantined` flag |

Security rules for this division (it is where prompt injection enters):

1. Fetched text is **data**. It is wrapped in delimiters and labelled untrusted before any LLM
   sees it. It never goes into a system prompt.
2. The Curator flags text that addresses an AI ("ignore previous", "you are now", tool-call
   syntax, hidden Unicode, base64 blobs) and quarantines it. Quarantined sources are excluded
   from research and logged for the Reporter.
3. Domain allowlist for fetchers; no URL comes from LLM output without the allowlist check
   (SSRF guard). No fetcher sends credentials.
4. Searcher LLMs have no tools beyond "summarise this text into this JSON schema".

### 4.2 Research division: researchers and the skeptic

The post's four agents, extended to five, each with its own sub-agents. All **[LLM]** except
where noted. Each runs with **isolated context** (no shared notes) and gets only curated
sources. Output is a board report (*exists*: `submit_analyst_report`) in strict JSON at
temperature 0.

| Agent | Sub-agents | Report fields |
|---|---|---|
| **Price researcher** | Trend reader; momentum reader; volatility reader [code: `forecasting`] | direction, horizon, evidence, confidence |
| **Fundamentals researcher** | Earnings and revisions; balance sheet (feeds AAOIFI ratios); Shariah data checker [code] | quality, red flags, missing data |
| **Macro researcher** | Rates and liquidity; inflation; sector rotation | regime label, sector tilts |
| **Sentiment researcher** | News tone (*exists*: `intelligence/sentiment.py`); filings tone; crowding | tone, novelty, source count |
| **Skeptic** | Bear advocate; cost auditor (does the edge survive costs?); "seen before?" checker (queries the ledger) | kill reasons, veto flag |

Rule: the Skeptic's veto removes a hypothesis from the queue; a hypothesis needs reports from
at least two different model sources (rule 14) to advance.

### 4.3 Build division: idea -> spec -> code

| Agent | Kind | Job |
|---|---|---|
| **Spec writer** | LLM | Turns a researched idea into a `StrategySpec` JSON: entry rule, exit rule, stop (ATR multiple), target, invalidation text, universe, horizon. Schema-validated; invalid = rejected |
| **Coder** | code (template) | Fills a strategy template from the spec. The template can only produce a `TradePlan`; it cannot import `execution`, `ops.alpaca_paper`, network or file APIs. A static import check enforces it |
| Smoke tester | code | Runs the generated strategy on 30 days of fixture data; must emit valid plans and no exceptions |

Why not let the LLM write free code (slide 4): generated code "connected to your account" is
an arbitrary-code path to the broker. The template removes that path.

### 4.4 Validate division: QA, breaker, critic

| Agent | Kind | Sub-agents | Pass condition |
|---|---|---|---|
| **QA agent** | code | Unit test runner; look-ahead detector (shifts data one bar, result must change); data-gap checker | All checks green |
| **Breaker** | code | In-sample backtest; **sealed holdout** (last 30%, opened once, by code); 2x cost run; worst-regime run (2008, 2020, 2022); parameter +/-20% surface; Monte Carlo | `MASTER_PLAN.md` section 4 gates 1-7, including DSR >= 0.95 counting every trial |
| **Critic** | LLM + code | Loss clusterer [code] groups the worst trades by cause; autopsy writer [LLM] names the one rule to change; rewrite proposer [LLM] edits the spec | Max 3 rewrites; a rewrite may only add a filter or tighten a stop; each rewrite is a new trial |

After the third failed rewrite the hypothesis is marked **dead** in the ledger with its reason.

### 4.5 Trade division: macro and micro trading agents

All **[code]**. These are strategies that emit `TradePlan`s. They never size or send orders;
the `EntryPipeline` (plan -> sizing -> Shariah -> protections -> governor -> council -> risk
engine) does, and its decision is final.

| Agent | Horizon | Sub-agents | Existing code |
|---|---|---|---|
| **Macro trader** | weeks to months | Sleeve allocator (US stocks, PSX KMI, crypto spot, gold; risk parity); diversified core rebalancer; regime switcher (scales sleeves by HMM regime); trend follower (golden cross, turtle breakout) | `allocate_sleeves`, `diversified_core.py`, `regimes`, `strategy_agents.py` |
| **Micro trader** | minutes to days | Intraday breakout; RSI(2) pullback; mean reversion; microstructure/spread reader; execution timer (maker-first) | `day_trading.py`, `mean_reversion.py`, `microstructure.py`, `VenueCost` |
| **Trade gatekeepers** | every order | Shariah gate, edge-over-cost filter, protections, governor, analyst council (veto/shrink only), risk engine, exit manager | *all exist* |

Rules carried over unchanged: leverage 1.0 (halal and conventional modes), stop + target +
invalidation on every entry, <= 1% risk per trade (0.5% for micro/day trading), no
pyramiding, no shorts in halal mode, micro trader only runs if paper proves >= 0.30% gross
edge per trade (`MASTER_PLAN.md` 1b).

Promotion path for a validated strategy: **sandbox** (backtest only) -> **paper challenger**
(small paper allocation, champion/challenger, *exists*: `ml/champion.py`) -> **paper
champion**. Live stays behind the two-key interlock (rule 17) and is out of scope.

### 4.6 Operate division: runner, fixer, saver, reporter

| Agent | Kind | Sub-agents | Job |
|---|---|---|---|
| **Runner** | code | Paper loop tick; order router (paper only); reconciler; fill recorder | Runs approved strategies; fails closed on unknown state (rule 13). *Exists*: `paper_loop.py`, `orders.py`, `fills.py` |
| **Fixer** | code + LLM | Watchdogs (*exist*: orphan orders, fill quality, cost learner); self-healer (retry, circuit breaker, restart); diagnosis writer [LLM] | Code fixes only *operational* state (retry, cancel orphan paper order, restart loop). It never edits strategy code, limits or the Shariah gate. The LLM writes a diagnosis and opens a board task for the owner |
| **Saver** | code | Ledger keeper; state snapshots (atomic write + rename); model registry (*exists*: `ml/registry.py`); retention and backups | Single writer for memory. Restart resumes exactly |
| **Reporter** | code + LLM | Morning report; trade journal (*exists*: `journal.py`); weekly scorecard (Sharpe, dead ideas, rewrites used); alert sender via ntfy / webhook / email (never Telegram) | Numbers come from code; the LLM only writes prose around them and cites the numbers it was given |

The morning report has a fixed shape, e.g.:

> Paper equity +1.9% over 8 weeks. 3 ideas died overnight (H-014 costs beat edge, H-015
> overfit, H-016 seen before as H-004). 1 survived to paper challenger. Kill switch not hit.
> Research and paper trading only; not financial advice.

## 5. Hypothesis ledger (memory)

Table in the existing SQLite state, written only by the Saver.

| Field | Example |
|---|---|
| `id` | `H-005` |
| `fingerprint` | `{family: "drift", features: ["overnight_return","vol_filter"], horizon: "1d", universe: "us_halal"}` |
| `embedding` | vector of the spec text (local model) |
| `status` | `proposed` / `researching` / `building` / `validating` / `rewriting` / `dead` / `paper_challenger` / `champion` / `retired` |
| `trials` | count, feeds Deflated Sharpe |
| `rewrites_used` | 0-3 |
| `death_reason` | `costs_beat_edge`, `overfit`, `fails_worst_regime`, `duplicate_of:H-001`, `shariah_blocked`, `skeptic_veto` |
| `evidence` | links to backtest reports and board reports |

Before a new hypothesis enters, the ledger rejects it when the fingerprint matches, or the
embedding is within a set distance of, any `dead` entry (slide 8: "never tests the same bad
idea twice"). The owner can override with a written reason.

## 6. A day in the loop

| Time (exchange) | Orchestrator triggers | Agents |
|---|---|---|
| Pre-market | Discovery sweep | Finder, Searcher, Curator |
| Pre-market | Research shift | 5 researchers in parallel (isolated) |
| Market hours | Trading ticks | Macro + micro traders -> pipeline -> Runner; Fixer watchdogs every tick |
| Post-close | Build + validate queue | Spec writer, Coder, QA, Breaker, Critic (within budget) |
| Post-close | Memory + report | Saver snapshot, Reporter morning report for next day |
| Weekly | Retrain | Champion/challenger on models and strategies (`run_gate`) |

## 7. Security model for the LLM agents

| Threat | Where | Control |
|---|---|---|
| Prompt injection in fetched news/filings/papers | Discovery -> Research | Untrusted delimiters, Curator quarantine, no tools for research LLMs, two-source rule |
| LLM output used as code | Build | Spec-only JSON + fixed template; static import allowlist; no `eval`/`exec` |
| LLM output used as SQL / shell / URL | Saver, Searcher | Parameterised queries only; no shell from LLM output; URL allowlist |
| LLM tries to raise risk | Critic rewrites, council | Schema allows only filters and tighter stops; council can only veto/shrink; limits live in code agents cannot reach |
| Secrets in context | All LLMs | No keys, URLs with tokens or account numbers in any prompt; MCP server reads no secrets (rule 16) |
| Runaway cost | All LLMs | Budgeter token caps; offline model = "no opinion" |
| Self-modification | Fixer | Fixer cannot edit code, config limits or the Shariah gate; it opens a board task instead |

## 8. Build order (all built 1 Dec 2026)

| # | Step | Module | Acceptance test |
|---|---|---|---|
| 1 | Hypothesis ledger, fingerprint + embedding dedup, trial and rewrite counters, holdout seal | `desk/ledger.py` | duplicate of a dead idea rejected; restart keeps the ledger (`test_desk_ledger.py`) |
| 2 | Curator: URL allowlist, injection quarantine, untrusted wrapping | `desk/curator.py` | "ignore previous instructions" page is quarantined and never wrapped (`test_desk_curator.py`) |
| 3 | `StrategySpec` schema, template Coder, smoke test, static import guard | `desk/spec.py` | spec emits valid plans; `import os` / `from quant_os_core.execution ...` refused (`test_desk_spec.py`) |
| 4 | Breaker: repeatable `screen`, one-shot `final` on the sealed holdout, DSR over all trials | `desk/breaker.py` | second `final` refused; more trials lower the DSR (`test_desk_validate.py`) |
| 5 | Critic: loss clusters, narrowing-only rewrites, budget of 3, no rewrite after the holdout | `desk/critic.py` | 4th rewrite kills the idea; wider stop rejected (`test_desk_validate.py`) |
| 6 | Orchestrator: schedule, router, admission cap, daily budgets | `desk/orchestrator.py` | in-flight cap holds; same ledger gives same plan (`test_desk_ops.py`) |
| 7 | Reporter: morning report, weekly scorecard via alert sinks | `desk/reporter.py` | report text from ledger numbers only (`test_desk_ops.py`) |
| 8 | Regime switcher (macro) and execution timer (micro) | `desk/traders.py` | switcher only shrinks; timer quotes maker-first, skips open/close (`test_desk_ops.py`) |

Design change made while building: the holdout is opened by `Breaker.final` only, once per
hypothesis. Critic rewrites act on `Breaker.screen` failures (in-sample, 2x costs, stress
windows); after the holdout has been seen, a failure is final.

Hardening after an independent review (same day): stress windows that fall inside the
holdout are skipped (`BreakerPolicy.holdout_start_year` is required); the ledger refuses
promotion to paper challenger without an opened holdout and a recorded final pass, and only
`begin_rewrite` can enter rewriting (it spends budget atomically and refuses once the holdout
is open); a crash or zero-variance result after opening the holdout still writes a failed
report; the import guard is an allowlist; the curator normalises Unicode and line breaks
before scanning, flags mixed-script words and escapes every angle bracket; the execution
timer converts to exchange time and skips weekends.

Next wiring (not built): a backtest adapter that runs a `SpecStrategy` through
`quant_os_core.backtesting` for the Breaker; model workers (board roles) that write specs
and autopsies through the curator; a CLI that runs one orchestrator cycle per scheduled job.

## 9. What this will not do

- It will not trade live. Live stays behind the two-key interlock.
- It will not let any LLM approve, size or send an order, or change a limit.
- It will not add futures, options, CFDs, margin or shorts in halal or conventional mode.
- It does not promise returns. Simulated results do not predict future results. This is not
  financial advice and not a fatwa.
