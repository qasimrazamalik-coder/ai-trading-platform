# Project 1: Engine service and app shell

Date: 2026-11-24. Status: draft for owner approval.

Part 1 of 6 in the "self-running engine" programme:

1. **Engine service and app shell** (this document)
2. Real-time market data and charts (1s to 1Y)
3. Strategy library: save, backtest, compare
4. Paper and live trading screens
5. Reports and alerts centre
6. MCP and AI agents control panel

Each later project gets its own design. This one lays the foundation they all plug into.

## Intent

The owner wants to run the bot without opening Claude or a terminal. Today it takes command
lines (`run_paper --config ...`) and a plain-Python dashboard (`ops/dashboard.py`). After this
project:

- the engine starts on its own when the owner logs in to the laptop;
- one local web app at `http://127.0.0.1:8765` shows what the engine is doing, live;
- the owner can start, stop and kill loops from that app;
- the app has the full navigation in place, so projects 2 to 6 only add pages.

## Goals

- `quant-os up`: one command that starts the supervisor, the API, the MCP HTTP server and
  the web UI, and opens the browser.
- Auto-start at Windows login through Task Scheduler (`quant-os install-autostart` /
  `uninstall-autostart`).
- A supervisor that runs each trading loop (halal paper loop, diversified core loop) as a
  child process: start, stop, restart with backoff on crash, shows status.
- A FastAPI backend with REST for actions and one WebSocket (`/ws`) that pushes live updates:
  loop status, equity, positions, recent decisions, logs, alerts, kill switch.
- A React app shell: left navigation, a top status bar (mode, engine health, kill switch,
  halal or conventional), and these pages:
  - **Overview** (built now): engine status, equity curve, open positions, latest decisions
    and logs, live over the WebSocket.
  - **Engine** (built now): every loop with start, stop and restart, last step time, next
    step time, crash count, recent log lines.
  - **Settings** (built now): the existing `settings_store` groups (risk, core, signals,
    alerts, display, screening) rendered as forms. `hard_limits` shown read-only.
  - Charts, Strategies, Backtests, Trading, Reports, Alerts, MCP, Agents: placeholders
    labelled with the project that fills them.
- Feature parity with the old dashboard's kill switch, settings, journal and ledger reads,
  so the old dashboard can be retired at the end of project 4.

## Non-goals

- Live candles, multi-timeframe charts (project 2).
- Strategy saving and backtest runner UI (project 3).
- Order tickets, live broker adapter (project 4). A real-money broker does not exist yet:
  `alpaca_paper.py` accepts only the paper host.
- Report and alert pages (project 5).
- MCP and agent pages (project 6). The existing MCP HTTP server is started by `quant-os up`,
  but has no screen yet.
- Remote access, multi-user login, HTTPS, cloud hosting. The owner chose laptop only.
- A desktop wrapper (Tauri). It can wrap this app later without loss.

## Anti-goals (a failure even if it works)

- Any path that sends an order without going through the Shariah gate, risk engine,
  edge-over-cost filter and protections.
- Any switch, button or setting that weakens the live-trading interlock
  (`Settings.enforce_live_trading_interlock`) or the hard limits in `GUARDRAILS.md`.
- The API reachable from another machine on the network.
- A crash in the UI or API stopping a trading loop, or a crashed loop being silently
  restarted with unreconciled state.

## Constraints

- Python 3.12, FastAPI and uvicorn (already dependencies). `pytest -q` stays green; no
  network calls in tests; mypy count stays at or under 55; ruff clean on changed files.
- Money is `Decimal` and travels as strings in JSON; timestamps are timezone-aware.
- Laptop sleep stops everything. On wake the loops must reconcile with Alpaca before any new
  entry (guardrail 13: unknown state means no new entries). The supervisor does not try to
  "catch up" missed steps.
- Halal and conventional modes keep their own state files and the switch rules in
  `GUARDRAILS.md` (flat account, applies at next start). The UI shows the mode at all times.
- The local web terminal's paper API stays halal only (existing owner decision).

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A | Grow the current stdlib dashboard and its inline HTML | Fewest new tools, but one 400-line HTML string will not carry about 12 pages |
| **B** | **FastAPI + WebSocket backend, React (Vite) frontend served by FastAPI** | **New frontend toolchain (Node for builds only); scales to every later page; builds on `apps/api`** |
| C | B wrapped in a Tauri desktop app | Tray icon and native notifications, but more Windows packaging; can be added on top of B later |

**Owner picked B** (2026-11-24).

## Design

### Processes

```
quant-os up
 └─ supervisor (one Python process, the parent)
     ├─ API server: uvicorn, FastAPI app, 127.0.0.1:8765, serves /api, /ws and the React build
     ├─ MCP HTTP server: existing mcp_http, moved to 127.0.0.1:8766 (8765 is now the API)
     ├─ loop "halal": python -m quant_os_core.ops.run_paper --config examples/paper.json
     └─ loop "core":  python -m quant_os_core.ops.run_paper --config examples/paper_core.json
```

- Loops run as **child processes**, not threads, so a crash in a loop cannot take down the
  API and the UI cannot take down a loop. Both loops use the existing `run_paper` entry point
  (the core loop is `run_paper` with `"strategy": "core"`) and their existing SQLite state
  files; no trading logic moves.
- **Several loops, several state files.** Each loop has its own state file (`trading.db` or
  `trading.conventional.db`, `core.db`), its own kill switch, mode and settings file
  (`settings_path_for`). Every loop-scoped endpoint and WebSocket event carries a loop name.
  The top bar shows one badge per loop (name, halal or conventional, health).
- **Secrets per loop.** `state/engine.json` names an env file per loop (for example
  `state/secrets/halal.env`, `state/secrets/core.env`), holding that loop's
  `APCA_API_KEY_ID` / `APCA_API_SECRET_KEY`. The core loop needs its own Alpaca paper account
  (existing rule in `paper_core.json`). The supervisor loads each file only into its child's
  environment, so a Task Scheduler start works without shell variables. `QUANT_OS_MCP_TOKEN`
  and the UI token live in `state/secrets/engine.env`. Secret files are git-ignored and never
  served by the API or shown in the UI. (Builder's call, reviewer question 3.)
- **Small `run_paper` changes allowed** (control only, no trading logic): an interruptible
  sleep that checks a stop file (`state/<loop>.stop`) every few seconds, so stop works on
  Windows without signals; the loop writes `last_step_at` and `next_step_at` into its `kv`
  table; on start it skips the immediate step when the last step is younger than its
  interval, so logins, restarts and backoff do not add extra trading steps; distinct exit
  codes for deliberate refusals (mode-switch refusal, owner check, missing model).
- A deliberate refusal exit code marks the loop `refused` with the reason and is **not**
  retried; only unexpected exits count as crashes.
- The supervisor reads a loop list from `state/engine.json` (which loops exist, which config
  each uses, enabled or not). The Engine page edits enabled/disabled; config paths are edited
  in the file.
- Restart policy: exponential backoff (10 s, 30 s, 2 min, 10 min); after 5 crashes in an hour
  the loop is marked `failed`, not restarted, and a critical alert goes out. The kill switch
  is not touched by the supervisor; it stays the trader's decision.
- Stop is graceful: the supervisor signals the child to finish its current step, waits up to
  60 s, then terminates. The loop's existing crash recovery handles a hard stop.
- On Windows, `quant-os up` takes a lock file (`state/engine.lock`) so a second copy refuses
  to start.

### How live data reaches the UI

- The loops already write positions, pending orders, decisions, equity, logs and the kill
  switch into their SQLite state files (`StateStore`). The API reads those files. It never
  writes positions or orders; it writes only what the old dashboard already writes: the kill
  switch (`StateStore.set_kill_switch`), journal entries and ledger records (fills, cash,
  dividends, payments, zakat), which zakat and purification depend on.
- `alerts` events come from `events` rows at level `warning` or above; no new table.
- The API runs a small poller (every 1 s) that checks each state file for changes and pushes
  a typed event over `/ws`: `engine.status`, `equity`, `positions`, `decisions`, `logs`,
  `alerts`, `kill_switch`. Clients get a full snapshot on connect, then deltas.
- Supervisor status (loop running, pid, last start, crash count) is shared with the API
  through the supervisor itself (same process tree; the API runs inside the supervisor as an
  asyncio task, so it reads the in-memory status directly).
- Project 2 will add a market-data stream onto the same WebSocket; the event envelope is
  `{"type": str, "ts": ISO-8601, "data": {...}}` so new types slot in.

### API surface (this project)

All under `/api/v1`, JSON, money as strings:

- `GET /engine` loops and their status; `POST /engine/loops/{loop}/start|stop|restart`
- `GET /loops/{loop}/overview` snapshot (equity curve, positions, decisions, logs, mode)
- `GET /loops/{loop}/settings`, `PUT /loops/{loop}/settings` (wraps
  `settings_store.describe/save`; `hard_limits` rejected on write)
- `POST /loops/{loop}/kill`, `DELETE /loops/{loop}/kill`, `POST /kill-all`
  (see "Kill switch" below)
- `GET|POST /loops/{loop}/journal`, `GET /loops/{loop}/ledger`,
  `POST /loops/{loop}/ledger/{fill|cash|dividend|payment|zakat}` (ported from the old
  dashboard)
- `WS /ws`

`/health` stays at the root where it already is. The existing `apps/api` FastAPI app
(`quant_os_api.main`) is extended, not replaced. Its current routes (`/paper/*`,
`/terminal/*`, `/ws/demo/market`, `*/capabilities`) stay, but now sit behind the same token
and Host check as `/api/v1`; the existing `CORSMiddleware` is removed (same-origin only).

### Kill switch

Each loop has its own kill switch, and both loops flatten on kill (`flatten_on_kill=True`
in `paper_loop.py` and `core_loop.py`): turning it on **sells every position** of that loop
at the next step. The UI says so in the confirm dialog.

**Top-bar button kills every loop at once** (owner decision, 2026-11-24): an emergency stop
that turns on the kill switch in every loop's state file (`POST /kill-all`), with one
confirm dialog that lists each loop and says all positions will be sold. Turning loops back
on is per loop, on the Engine page. Per-loop kill buttons also live on the Engine page.

### Settings page and `shariah_mode`

`shariah_mode` (in the `screening` group) is shown, but not as a plain dropdown: changing it
opens a dedicated confirmation that states the mode is not halal, that the switch applies at
the next start, and that the account must be flat (existing rules in `GUARDRAILS.md`). The
loop's existing start-up refusal still enforces those rules. (Builder's call.)

### Local security

The engine is local, but it controls a trading account, so:

- Bind to `127.0.0.1` only. Refuse to start if configured otherwise.
- On first run, generate a random token into `state/ui_token` (owner-only file). `quant-os up`
  opens the browser at `http://127.0.0.1:8765/#token=...`; the app moves it to
  `sessionStorage` and strips it from the URL.
- Every `/api/v1` call and the WebSocket need the token (header for REST, first message for
  WS). Missing or wrong token: 401.
- Reject requests whose `Host` header is not `127.0.0.1:8765` or `localhost:8765`
  (DNS-rebinding guard). No CORS.
- State-changing calls are logged into the state file's log with the action and reason.

### Frontend

- `apps/web` is replaced: React 18 + TypeScript + Vite, React Router, TanStack Query for
  REST, one shared WebSocket hook, TradingView lightweight-charts for the equity curve (and
  later all candles), Tailwind for styling. Dark theme by default, light theme toggle.
- Node is needed only to build. `quant-os up` serves the built files from
  `apps/web/dist`; a missing build gives a clear message with the build command.
- Layout works from 375 px to 1440 px+. Zero console errors, Lighthouse 90 or above.
- The top bar always shows: halal/conventional badge, engine health (green/amber/red), kill
  switch button (confirm dialog), and "Paper" or "Live (locked)" badge.
- Existing i18n strings (`ops/i18n.py`) are served to the app so translations carry over.

### Commands

- `quant-os up [--no-browser]` start everything
- `quant-os down` stop gracefully
- `quant-os status` print loop status
- `quant-os install-autostart` / `uninstall-autostart` Windows Task Scheduler entry
  ("at log on", current user, no admin rights needed)

Added as a `[project.scripts]` entry (`quant-os = "quant_os_core.engine.cli:main"`) in the
root `pyproject.toml`; none exists yet.

The MCP HTTP server keeps its cloudflared tunnel option from `docs/RUNBOOK.md` section 7, but
`quant-os up` never starts a tunnel; it stays a manual, opt-in step.

### Testing

- Supervisor: start/stop/restart, backoff, `failed` after repeated crashes, lock file,
  graceful stop timeout, with a fake child process.
- API: token required, Host check, settings write refuses `hard_limits`, kill switch
  round-trip, overview snapshot from a temp `StateStore`, WS snapshot then delta.
- No network: Alpaca and alerts are faked as in the existing suite.
- Frontend: TypeScript type check and a build in CI; a Playwright smoke test at 375 px and
  1440 px against a test API (Overview renders, kill switch dialog opens).

## Left to the builder

- Exact module layout inside `apps/api` and the new `quant_os_core.engine` package.
- The change-detection method for SQLite files (file mtime plus a row counter is enough).
- Component library choices inside the React app beyond those named above.
- Port for the MCP HTTP server if none is configured.
