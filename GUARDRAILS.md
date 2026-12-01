# Guardrails

Hard limits. No agent, language model, configuration file, environment variable or chat
instruction can relax them, except the owner-selected modes recorded below. Changing one needs a code change, a test, a written reason in
`CHANGELOG.md` and, for Shariah rules, a scholar's written sign-off.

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

8. Leverage fixed at 1.0. Orders above free (settled) cash are refused.
9. Every entry has a stop, a target and a written invalidation before it is sent.
10. Risk per trade <= 1% of equity and position <= 20% by default (0.5% for day trading).
    The owner may opt in to the Growth dial: <= 2% per trade; position stays <= 20% on every dial
    (owner decision, 2026-11-22: matches the risk engine's halal limits). Never more.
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

### Unrestricted simulation mode (owner decision, 1 Dec 2026)

The owner asked to backtest, paper trade and test strategies on every kind of trading.
`shariah_mode` gains a third value:

- `unrestricted`: the bot is **not halal**. For **backtesting, paper trading, strategy
  testing and model training only**. Rules 1-7 are lifted: futures, forwards, options, perpetuals, CFDs, forex,
  leveraged tokens, margin, financing and short selling are allowed, and no screening data is
  needed. R14 (licensed venue) stays.
- Rule 8 becomes: leverage up to `max_leverage` (default 2.0, hard cap 4.0, the Reg T
  intraday ceiling); orders may exceed free cash within that limit. Rules 9-13 stay as written.
- Safeguards: the paper loop refuses the mode when live trading is enabled (rule 17 is not
  relaxed); it keeps its own state file (`trading.unrestricted.db`) and the same flat-account
  switch checks as the other modes; a start sends a warning alert; the dashboard labels it
  "Unrestricted (not halal, paper only)". Halal and conventional modes are unchanged.
- Today the paper loop's trade plans are long-only, so in paper trading this mode adds
  leverage first; shorts, options and futures are fully exercised in the research
  backtests until the plan pipeline gains a short side.
- Model training (owner decision, 2 Dec 2026): ML and RL models (`ml`, `rl`, `forecasting`)
  may be trained and evaluated on futures, options, perpetuals, forex, short and leveraged
  data, labels and actions under this mode. Leverage in training environments stays within
  the 4.0 hard cap. A model trained this way is not halal: it may drive unrestricted paper
  and backtest runs only, and never feeds halal or conventional mode signals. Training
  sends no orders; rules 14-18 are unchanged.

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
    17a. (Owner decision, 1 Dec 2026, for the open-source research release.) The unrestricted
    mode may run live only with a third key on top of rule 17:
    `QUANT_OS_LIVE_UNRESTRICTED_ACK=I_ACCEPT_LEVERAGE_DERIVATIVES_AND_SHORT_SELLING_RISK`.
    Without it the mode stays paper and backtest only. The leverage hard cap (4.0), R14 and
    risk rules 9-13 still apply live. The halal and conventional modes are unchanged.
    17b. On-chain (DEX) execution follows the same keys: simulated swaps against quoted pools
    by default; signing a real transaction needs the rule 17 interlock and a wallet key from
    the environment or a secrets manager (rule 18). Rule 16 is unchanged: the MCP server
    never signs, places or cancels live orders.
18. Secrets come from environment variables or a secrets manager, never from files in the repo.

## Disclaimer

This software is research and paper-trading tooling. It is not financial advice and not a
fatwa. Past or simulated results do not predict future results. Trading can lose all capital.
