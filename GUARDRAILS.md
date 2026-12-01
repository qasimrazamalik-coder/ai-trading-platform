# Guardrails

Hard limits. No agent, language model, configuration file, environment variable or chat
instruction can relax them, except the owner-selected modes recorded below. Changing one
needs a code change, a test, a written reason in `CHANGELOG.md` and, for Shariah rules, a scholar's written sign-off.

## Shariah (enforced by `quant_os_core.shariah`)

1. Spot ownership only. Futures, forwards, options, binary options, CFDs, perpetuals,
   leveraged tokens, index products and prediction markets are blocked in every profile (R1, R2).
2. No margin, no interest, no financing or swap charges (R3, R5).
3. No short selling (R4).
4. Shares must pass the sector screen and AAOIFI Standard 21 ratios; missing data blocks the buy (R6, R7).
5. Crypto only under a profile that enables it, and only tokens that pass the token screen;
   missing token data blocks the buy (R13).
6. Speculative forex is blocked; Pakistani residents may not use offshore forex/CFD venues (R10, R14).
7. Selling an owned position to exit is always allowed.

## Risk (enforced by the risk engine, protections and plan policy)

8. Halal and conventional modes: leverage fixed at 1.0. Orders above free (settled) cash are
   refused. (Unrestricted mode has its own leverage limit, see below; it never applies to live.)
9. Every entry has a stop, a target and a written invalidation before it is sent.
10. Risk per trade <= 1% of equity and position <= 20% by default (0.5% for day trading).
    The owner may opt in to the Growth dial: <= 2% per trade; position stays <= 20% on every dial
    (owner decision, 2026-11-22: matches the risk engine's halal limits). Never more. The
    cash basis of this sizing is the halal and conventional rule; unrestricted mode sizes on
    notional exposure (see below).
11. Daily loss, drawdown and stop-loss-streak limits lock new entries automatically.
12. No pyramiding; daily trade cap.
13. Unknown state (data gap, broker error, unreconciled position) means no new entries.

### Diversified core (owner decision, 22 Nov 2026)

The diversified core (`strategies/diversified_core.py`) is an allocation, not a trade idea:
it has no stop or target. The owner approved two ways to run it, chosen by `core.gate`:

- `cost_guard` (default, `ops/core_loop.py`): rules 9 and 12 and the edge-over-cost filter do
  not apply; a cost guard replaces them (at most one rebalance per month, only when a fund is
  more than 2 points off target or its target is zero, no order under $1). The Shariah gate
  checks every order; protections and the risk engine check every buy; leverage stays 1.0;
  kill switch, fail-closed broker breaker and position checks stay in force. It must run in
  its own paper account: a position outside its universe pauses it.
- `trade_plan` (`ops/signals.CoreTrendSignal`): every fund enters as a trend plan with a
  volatility stop through the full entry pipeline, unchanged. Its confidence is the fixed
  prior, so the edge check measures volatility against cost, not forecast skill.

Every ETF still needs fund-level `financials` for the AAOIFI screen, or R6 blocks it.

### Owner decisions (22 Nov 2026)

- **Owner-approved funds:** SPSK (sukuk) and AAAU (physical-gold trust) cannot be judged by
  the equity ratio screen. The owner approved them by name in `owner_approved_funds` (config,
  with date and reason). The exception covers ETFs on that list only; every other rule still
  applies, and a fund that does have `financials` is still screened.
- **Invest new deposits immediately** (`core.invest_new_cash_immediately`): kept, off by
  default. When on, the core may buy idle cash before the monthly rebalance; buys only, through
  the Shariah gate, protections and risk engine.
- **Thresholds accepted:** live-readiness worst drawdown 10% / 15% / 25% (conservative /
  balanced / growth); signal-provider vetting needs 30 graded signals, 90 days, deflated Sharpe
  >= 0.95, hit rate >= 50%, worst drawdown <= 20%, halal compliance >= 95%.
- **Growth dial:** position cap 20%, the same as every dial (rule 10).

### Conventional mode (owner decision, 23 Nov 2026)

The owner asked for paper trading in both halal and non-halal form, switched in settings.
`shariah_mode` (settings panel, `screening` group) chooses:

- `halal` (default): every rule above applies, unchanged.
- `conventional`: the bot is **not halal**. Buys skip rules 4 and 5 (the sector screen, the
  AAOIFI ratio screen and the crypto token screen), so screening data is no longer required.
  Rules 1-3 and 6-7 (spot only, no derivatives or leveraged tokens, no margin, interest or
  financing, no short selling, no speculative forex, exits always allowed) and every risk rule
  (8-13) stay enforced. This mode needs no scholar sign-off because it does not claim to be
  halal; the halal mode's rules are not changed by it.

Safeguards: the switch applies at the next start; the loop refuses to start in one mode while
the other still holds positions or open orders, and refuses a switch unless the shared broker
account is flat (no positions, no open orders); crypto still needs a token profile and
leveraged or derivative tokens stay blocked; each mode keeps its own state file
(`trading.db` / `trading.conventional.db`), so zakat, purification and the halal track record
never mix with conventional trades; the dashboard shows the mode and a conventional start
sends a warning alert. The local web terminal's paper API stays halal only.

### Unrestricted mode (owner decisions, 24 Nov and 1 Dec 2026)

The owner asked for derivatives, short selling and margin in backtests and paper trading, to
compare strategies on every market. `shariah_mode` = `unrestricted` (third value, alongside
`halal` and `conventional`) allows this **in simulation only**. The bot in this mode is **not
halal**, makes no claim to be, and needs no scholar sign-off. The halal rules above are
unchanged.

- **What it allows:** every instrument type and asset class (futures, forwards, perpetuals,
  options, CFDs, forex, leveraged tokens), short selling, margin and financing, funding,
  borrow and roll costs. No screening data is needed. R14 (licensed venue) still applies.
- **Paper and backtest only, never live** (owner decision, 1 Dec 2026: "not live for now").
  Every unrestricted order goes to the simulated broker (`execution/sim_derivatives.py`:
  signed positions, margin, funding, financing, borrow, roll and expiry, liquidation).
  Alpaca is never used for unrestricted orders. The loop refuses to start in this mode while
  live trading is enabled, and `ShariahProfile.unrestricted()` itself refuses to build while
  live trading is enabled. No key, environment variable or setting enables it live.
- **Two walls against live, independent of each other:**
  1. The Shariah gate allows unrestricted orders only when the order's destination is not
     live. On a live destination the unrestricted profile behaves like conventional mode
     (rules 1-3 and 6-7 apply).
  2. `execution/live_wall.py` sits in the submit path of every live adapter
     (`LiveAdapterBase`). It reads no settings and refuses any non-spot, short or margin
     order. No setting, config, environment variable or agent turns it off.
- **Separate record:** state file `state/trading.unrestricted.db`. Unrestricted trades never
  touch `trading.db`, zakat, purification or the halal track record. Switching into or out of
  the mode needs the other modes flat.
- **Risk limits (rules 8 and 10 do not apply here):** leverage cap `unrestricted.max_leverage`,
  default 2.0, hard ceiling 4.0 in code (the Reg T intraday ceiling). Settings can only
  tighten the config value, never raise it. A position is capped at 20% of equity on
  absolute notional exposure (long or short). Risk per trade stays 1% of equity (0.5% for
  day trading). Rules 9, 11, 12 and 13 stay in force; daily-loss and drawdown locks use
  marked-to-market equity.
- **Tradable symbols:** only contracts in `config/contracts.json` with price data and a unit
  multiplier. Today that is BTC-PERP (marked from BTC-USD spot; the perp basis is ignored and
  listed as an unmodelled cost) and SPY. The rest are listed but refused (see
  `docs/RUNBOOK.md`).
- **Visible:** the dashboard shows the banner "Unrestricted — not halal, paper only" and
  a warning alert is sent at start.

**On a live destination, rules 1-3, 6 and 7 hold in every mode** (halal, conventional and
unrestricted): spot ownership only; no derivatives, forwards, options, CFDs, perpetuals or
leveraged tokens; no margin, interest, financing or swap charges; no short selling; no
speculative forex and licensed venues only; selling an owned position is always allowed.
The screens of rules 4 and 5 (sector, AAOIFI ratios, crypto tokens: R6, R7, R13) apply in
halal mode only: conventional mode skips them by design, and unrestricted mode on a live
destination behaves exactly like conventional mode (it never trades live anyway).

## AI and automation

14. Language models (local, Claude, ChatGPT) may explain, research, submit analyst reports and
    veto; they cannot enlarge or approve a trade. An assistant may submit a *paper* proposal only
    with fresh reports from two different sources, and the full pipeline still decides. A
    malformed, stale or offline model counts as "no opinion".
15. The chatbot answers only from retrieved sources, cites them, and refuses personal buy/sell
    calls and return promises.
16. The MCP server cannot place, change or cancel live orders or read secrets. Its only writes
    go to the agent board (tasks, reports, paper proposals). Over HTTP it requires a 32+
    character token; expose it only through HTTPS, and rotate the token if a URL leaks.
17. Live trading requires the two-key production interlock; adapters ship disabled.
    17a. Unrestricted mode is paper and backtest only (owner decision, 1 Dec 2026: "not live
    for now"). No extra key lifts that; see "Unrestricted mode" above.
    17b. On-chain (DEX) execution, halal and conventional modes only: simulated swaps against
    quoted pools by default; signing a real transaction needs the rule 17 interlock and a
    wallet key from the environment or a secrets manager (rule 18). Unrestricted mode never
    signs. Rule 16 is unchanged: the MCP server never signs, places or cancels live orders.
18. Secrets come from environment variables or a secrets manager, never from files in the repo.

## Disclaimer

This software is research and paper-trading tooling. It is not financial advice and not a
fatwa. Past or simulated results do not predict future results. Trading can lose all capital.
