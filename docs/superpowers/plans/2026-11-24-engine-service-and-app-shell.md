# Engine Service and App Shell Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One command (`quant-os up`, also run at Windows login) starts a supervisor that runs the trading loops as child processes, the MCP HTTP server, and a token-protected FastAPI + WebSocket backend serving a React app with Overview, Engine and Settings pages.

**Architecture:** A new `quant_os_core.engine` package (config, secrets, lock, supervisor, CLI) owns processes. The existing `apps/api` FastAPI app gains a local guard (token + Host check), a `/api/v1` router and a `/ws` event stream that reads each loop's SQLite `StateStore`. `apps/web` is replaced by a Vite + React + TypeScript app that FastAPI serves from `apps/web/dist`.

**Tech Stack:** Python 3.12, FastAPI, uvicorn, SQLite (`StateStore`), pytest; React 18, TypeScript, Vite, React Router, TanStack Query, lightweight-charts, Tailwind, Playwright.

**Spec:** `docs/superpowers/specs/2026-11-24-engine-service-and-app-shell-design.md`

## Global Constraints

- `pytest -q` stays green; no network calls in tests; mypy error count stays at or under 55; `ruff check` clean and `ruff format` on changed files only.
- Money is `Decimal` in Python and a string in JSON; every timestamp is timezone-aware (UTC, ISO-8601).
- API binds `127.0.0.1` only; refuse to start on any other host. API port `8765`, MCP HTTP port `8766`.
- Allowed `Host` headers: `127.0.0.1:8765`, `localhost:8765`. No CORS middleware.
- No change to trading logic, Shariah gate, risk engine, edge-over-cost filter, protections or `Settings.enforce_live_trading_interlock`. `hard_limits` settings are never writable through the API.
- The API writes only: kill switch, journal entries, ledger records. Never positions or orders.
- Restart backoff: 10 s, 30 s, 120 s, 600 s; 5 crashes within 3600 s marks the loop `failed` and sends a critical alert. Graceful stop waits up to 60 s, then terminates.
- Secrets live under `state/secrets/` (already git-ignored via `/state/`); never served or logged.
- Node versions: use the current stable releases at build time and commit the lockfile; check versions with Context7, do not guess.
- Frontend: works 375 px to 1440 px+, zero console errors, Lighthouse 90 or above.

## Review Focus

1. **Laptop wakes from sleep mid-interval** — the loop must not run an extra step, and must not run a step later than due either; `next_step_at` from `kv` decides. (Task 1 test `test_wake_runs_when_due`.)
2. **Engine started twice** (login autostart plus a manual `quant-os up`) — the second copy must exit with a clear message, not double-trade. A stale lock from a crashed engine must not block forever. (Task 2 test `test_stale_lock_is_reclaimed`.)
3. **Loop state file missing** (loop never ran, or mode just switched) — overview and WebSocket must return an empty snapshot for that loop, not 500. (Task 5 test `test_overview_missing_state_file`.)
4. **Kill-all while one loop is stopped** — the kill switch must still be set in that loop's state file so it starts killed. (Task 5 test `test_kill_all_includes_stopped_loops`.)
5. **Browser opened without the token fragment** (bookmark to `http://127.0.0.1:8765/`) — the app must show "Open the app with `quant-os up`" rather than blank errors. (Task 8 Playwright test `no token shows hint`.)

---

### Task 1: Loop control in `run_paper`

**Files:**
- Modify: `packages/core/src/quant_os_core/ops/run_paper.py:524-568`
- Test: `packages/core/tests/ops/test_run_paper_control.py`

**Interfaces:**
- Produces:
  - `EXIT_REFUSED: int = 3` (module constant)
  - `stop_file_for(config_path: Path) -> Path` — `state/<config stem>.stop` next to the resolved state file's folder (`resolved_state(config_path).parent / f"{config_path.stem}.stop"`)
  - `wait_or_stop(seconds: float, stop_file: Path, *, poll: float = 5.0, sleep: Callable[[float], None] = time.sleep) -> bool` — True if stop file appeared (and deletes it)
  - `due_now(store: StateStore, now: datetime, interval: timedelta) -> bool`
  - kv keys written each step: `loop.last_step_at`, `loop.next_step_at` (ISO-8601 UTC)

- [ ] **Step 1: Write failing tests**

```python
def test_wait_or_stop_returns_true_when_stop_file_appears(tmp_path): ...
    # sleep fake creates the stop file on 2nd call; assert result is True and file deleted
def test_wait_or_stop_returns_false_after_full_wait(tmp_path): ...
    # fake sleep records calls; sum(calls) == 30 with poll=5; result False
def test_due_now_true_when_no_previous_step(tmp_path): ...
def test_due_now_false_when_last_step_younger_than_interval(tmp_path): ...
    # last_step_at = now - 10 min, interval 1 day -> False
def test_wake_runs_when_due(tmp_path): ...
    # last_step_at = now - 25 h, interval 1 day -> True
def test_main_writes_step_times(tmp_path, monkeypatch): ...
    # --once with bars_csv config fixture used in test_run_paper_cli.py; kv has both keys, next = last + interval
def test_main_refusal_exits_3(tmp_path, monkeypatch): ...
    # monkeypatch check_mode_switch to raise SystemExit("cannot switch"); main(...) == 3, stderr contains "cannot switch"
```

- [ ] **Step 2: Run** `pytest packages/core/tests/ops/test_run_paper_control.py -v` — expect FAIL (names not defined).

- [ ] **Step 3: Implement.** In `main`: wrap everything before the `while` loop so `SystemExit` with a string message and `ValueError` print the reason to stderr and `return EXIT_REFUSED`. In the loop: run a step only when `due_now(...)` (skip the immediate step otherwise), write the two kv keys after each step, then `wait_or_stop(seconds_until_next_step, stop_file)`; on True log `"stop requested"` and `return 0`. `--once` keeps today's behaviour (always steps).

- [ ] **Step 4: Run** the new file plus `packages/core/tests/ops/test_run_paper_cli.py` — expect PASS.

- [ ] **Step 5: Commit** `feat(ops): stop file, step schedule and refusal exit code for run_paper`

### Task 2: Engine config, secrets and lock

**Files:**
- Create: `packages/core/src/quant_os_core/engine/__init__.py`, `config.py`, `secrets.py`, `lock.py`
- Test: `packages/core/tests/engine/test_config.py`, `test_lock.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) LoopSpec(name: str, config: Path, env_file: Path | None, enabled: bool)`
  - `@dataclass(frozen=True) EngineConfig(loops: tuple[LoopSpec, ...], api_port: int = 8765, mcp_port: int = 8766, state_dir: Path = Path("state"))`
  - `load_engine_config(path: Path) -> EngineConfig` — creates the default file when missing: loops `halal` (`examples/paper.json`, `state/secrets/halal.env`) and `core` (`examples/paper_core.json`, `state/secrets/core.env`), both `enabled: false`
  - `save_loop_enabled(path: Path, name: str, enabled: bool) -> EngineConfig`
  - `read_env_file(path: Path) -> dict[str, str]` — `KEY=value` lines, `#` comments, no shell expansion; missing file -> `{}`
  - `ensure_secret(path: Path, key: str, nbytes: int = 32) -> str` — returns existing value or writes `secrets.token_urlsafe(nbytes)`; file created with owner-only permissions where the OS supports it
  - `class EngineLock(path: Path)` with `acquire() -> None` (raises `EngineAlreadyRunning(pid: int)`), `release() -> None`; writes pid; a lock whose pid is not alive is reclaimed

- [ ] **Step 1: Write failing tests**

```python
def test_default_config_created_with_both_loops_disabled(tmp_path)
def test_loop_names_must_be_unique_and_slug(tmp_path)     # "Halal Loop" -> ValueError
def test_save_loop_enabled_round_trip(tmp_path)
def test_read_env_file_ignores_comments_and_blank(tmp_path)
def test_ensure_secret_is_stable(tmp_path)                 # second call returns same value, len >= 32
def test_second_acquire_raises(tmp_path)
def test_stale_lock_is_reclaimed(tmp_path)                 # pid 999999 in file -> acquire succeeds
```

- [ ] **Step 2: Run** `pytest packages/core/tests/engine -v` — expect FAIL.
- [ ] **Step 3: Implement** the signatures above; pid liveness via `psutil` only if already a dependency, else `os.kill(pid, 0)` on POSIX and `OpenProcess` through `ctypes` on Windows.
- [ ] **Step 4: Run** — expect PASS; `mypy packages/core/src/quant_os_core/engine` clean.
- [ ] **Step 5: Commit** `feat(engine): engine config, secret files and single-instance lock`

### Task 3: Supervisor

**Files:**
- Create: `packages/core/src/quant_os_core/engine/supervisor.py`
- Test: `packages/core/tests/engine/test_supervisor.py`

**Interfaces:**
- Consumes: `LoopSpec`, `EngineConfig`, `read_env_file`, `stop_file_for`, `EXIT_REFUSED`
- Produces:
  - `LoopState = Literal["stopped", "starting", "running", "stopping", "backoff", "failed", "refused"]`
  - `@dataclass LoopStatus(name, state: LoopState, pid: int | None, started_at: datetime | None, crashes_last_hour: int, last_exit_code: int | None, reason: str, next_restart_at: datetime | None)`
  - `class Supervisor(config: EngineConfig, *, spawn: Spawn = spawn_process, clock: Callable[[], datetime] = utc_now, alert: Callable[[str, str, str], None] = noop_alert)`
    - `start(name) / stop(name) / restart(name) -> LoopStatus`, `start_enabled() -> None`, `stop_all() -> None`
    - `tick() -> None` — reaps exits, applies backoff/failed/refused, restarts when due; called every second by the CLI
    - `snapshot() -> list[LoopStatus]`
  - `Spawn = Callable[[LoopSpec, dict[str, str]], ChildHandle]`; `ChildHandle` protocol: `pid: int`, `poll() -> int | None`, `terminate() -> None`
  - `spawn_process` runs `[sys.executable, "-m", "quant_os_core.ops.run_paper", "--config", str(spec.config)]` with `os.environ` plus the env file

- [ ] **Step 1: Write failing tests** with a fake `Spawn` and fake clock:

```python
def test_start_spawns_with_env_file_values(tmp_path)        # env passed to spawn contains APCA_API_KEY_ID from file
def test_crash_goes_to_backoff_10s_then_restarts()
def test_backoff_sequence_10_30_120_600()
def test_five_crashes_in_hour_marks_failed_and_alerts()     # alert called with level "critical"
def test_exit_3_marks_refused_and_never_restarts()
def test_stop_writes_stop_file_then_terminates_after_60s()  # child ignores stop: terminate() called at t+60
def test_stop_clean_exit_is_stopped_not_crash()
def test_snapshot_lists_disabled_loops_as_stopped()
```

- [ ] **Step 2: Run** `pytest packages/core/tests/engine/test_supervisor.py -v` — expect FAIL.
- [ ] **Step 3: Implement.** Thread-safe (one `threading.Lock`) because the API thread calls `start/stop/snapshot` while the CLI thread calls `tick`. Never touch kill switches.
- [ ] **Step 4: Run** — expect PASS.
- [ ] **Step 5: Commit** `feat(engine): loop supervisor with backoff, failed and refused states`

### Task 4: Local guard on the API

**Files:**
- Create: `apps/api/src/quant_os_api/security.py`
- Modify: `apps/api/src/quant_os_api/main.py:227-241` (remove `CORSMiddleware`, add guard)
- Modify: existing tests under `apps/api/tests/` that call protected routes (send the token)
- Test: `apps/api/tests/test_security.py`

**Interfaces:**
- Produces:
  - `class LocalGuardMiddleware(app, token_provider: Callable[[], str | None], allowed_hosts: frozenset[str])` — pure ASGI middleware; public paths: `/health`, static files and `/` (the SPA); everything else needs `Authorization: Bearer <token>` (HTTP) or a first WS message `{"type": "auth", "token": ...}` handled by the WS route itself; bad Host -> 400 for every path
  - token source: engine context when set (Task 7), else env `QUANT_OS_UI_TOKEN`; no token configured -> every protected path 401
  - `hmac.compare_digest` for comparison

- [ ] **Step 1: Write failing tests**

```python
def test_health_public(client)
def test_protected_route_401_without_token(client)          # GET /paper/orders
def test_protected_route_ok_with_token(client)
def test_wrong_host_rejected(client)                         # Host: evil.example:8765 -> 400
def test_no_cors_headers(client)                             # Origin header -> no access-control-allow-origin
def test_no_token_configured_refuses(monkeypatch, client)
```

- [ ] **Step 2: Run** `pytest apps/api/tests -v` — expect new tests FAIL.
- [ ] **Step 3: Implement**; add a shared `conftest.py` fixture in `apps/api/tests/` that sets `QUANT_OS_UI_TOKEN` and the Host header for existing tests.
- [ ] **Step 4: Run** `pytest apps/api/tests -v` — expect all PASS.
- [ ] **Step 5: Commit** `feat(api): token and Host guard on every route; drop CORS`

### Task 5: `/api/v1` routes

**Files:**
- Create: `apps/api/src/quant_os_api/engine_context.py`, `apps/api/src/quant_os_api/v1.py`
- Modify: `apps/api/src/quant_os_api/main.py` (include router)
- Test: `apps/api/tests/test_v1.py`

**Interfaces:**
- Consumes: `Supervisor`, `EngineConfig`, `save_loop_enabled`, `resolved_state`, `settings_path_for`, `SettingsStore`, `StateStore`, `Ledger`, `Journal`, `dashboard.snapshot`
- Produces:
  - `@dataclass EngineContext(config_path: Path, config: EngineConfig, supervisor: Supervisor, token: str)`; `set_engine_context(ctx) / get_engine_context() -> EngineContext` (raises 503 via dependency when unset)
  - `loop_paths(spec: LoopSpec) -> tuple[Path, Path]` — (state file via `resolved_state`, settings file via `settings_path_for`)
  - Routes exactly as the spec's "API surface" list, prefix `/api/v1`. Bodies: kill `{"reason": str}` (required, 1-200 chars); start/stop/restart also persist `enabled` via `save_loop_enabled`. Journal/ledger payload fields identical to `ops/dashboard.py` `_routes` (reuse its helpers by moving `_when/_text/_flag/_items` into `ops/payloads.py` and importing them from both).
  - Overview payload also carries `last_step_at` / `next_step_at` from the loop's `kv` table (Task 1 keys), `null` when absent.
  - `GET /api/v1/i18n` serves the existing `ops/i18n.py` strings so translations carry over.
  - Unknown loop -> 404. `PUT settings` with any `hard_limits` key -> 400 `{"error": "hard limits are not editable"}`. `SettingsError` -> 400 with `errors`.

- [ ] **Step 1: Write failing tests** (temp state files built with `StateStore`, fake supervisor):

```python
def test_engine_lists_loops_with_status(client)
def test_start_persists_enabled(client, tmp_path)
def test_overview_returns_positions_equity_decisions_mode(client)
def test_overview_missing_state_file(client)                # 200, empty lists
def test_settings_get_and_put(client)
def test_settings_put_hard_limits_rejected(client)
def test_kill_sets_switch_with_reason(client)
def test_kill_requires_reason(client)                        # 422
def test_kill_all_includes_stopped_loops(client)            # both state files report kill_switch_on()
def test_unkill_one_loop(client)
def test_ledger_fill_money_as_string(client)                 # quantity "1.5", price "10.10" round-trip exactly
def test_journal_add_and_list(client)
def test_overview_includes_step_times(client)
def test_i18n_served(client)
def test_unknown_loop_404(client)
```

- [ ] **Step 2: Run** `pytest apps/api/tests/test_v1.py -v` — expect FAIL.
- [ ] **Step 3: Implement.** Every state-changing call writes `store.log("info", "api", "<action>: <reason>")`.
- [ ] **Step 4: Run** `pytest apps/api/tests packages/core/tests/ops -v` — expect PASS (dashboard tests still green after the helper move).
- [ ] **Step 5: Commit** `feat(api): v1 engine, overview, settings, kill, journal and ledger routes`

### Task 6: WebSocket event stream

**Files:**
- Create: `apps/api/src/quant_os_api/events.py`
- Modify: `apps/api/src/quant_os_api/v1.py` (register `/ws`)
- Test: `apps/api/tests/test_ws.py`

**Interfaces:**
- Consumes: `EngineContext`, `loop_paths`, `dashboard.snapshot`
- Produces:
  - envelope `{"type": str, "ts": str, "loop": str | None, "data": dict}`
  - types: `engine.status`, `equity`, `positions`, `decisions`, `logs`, `alerts`, `kill_switch`, `snapshot`
  - `class ChangeWatcher(paths: Mapping[str, Path])` with `changed() -> set[str]` — mtime plus `SELECT max(rowid)` of `decisions`, `equity`, `events`, `positions` count, and kill switch value
  - `/ws`: first message must be `{"type": "auth", "token": ...}` within 5 s else close 4401; then send one `snapshot` per loop plus `engine.status`; then every 1 s push typed deltas for changed loops and `engine.status` when the supervisor snapshot changes
  - `alerts` = `events` rows with level in `warning`, `error`, `critical`

- [ ] **Step 1: Write failing tests** (FastAPI `TestClient.websocket_connect`, fake clock not needed; poll interval injectable, set 0.05 s in tests):

```python
def test_ws_rejects_without_auth()                           # close code 4401
def test_ws_sends_snapshot_after_auth()
def test_ws_pushes_kill_switch_change()                      # set switch in StateStore -> receive kill_switch event
def test_ws_pushes_alert_for_warning_event()
def test_ws_engine_status_on_supervisor_change()
```

- [ ] **Step 2: Run** `pytest apps/api/tests/test_ws.py -v` — expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — expect PASS.
- [ ] **Step 5: Commit** `feat(api): live WebSocket stream of engine and loop state`

### Task 7: `quant-os` CLI

**Files:**
- Create: `packages/core/src/quant_os_core/engine/cli.py`, `packages/core/src/quant_os_core/engine/autostart.py`
- Modify: `pyproject.toml` (add `[project.scripts] quant-os = "quant_os_core.engine.cli:main"`)
- Modify: `apps/api/src/quant_os_api/main.py` (serve `apps/web/dist` at `/` with SPA fallback; missing build -> plain page with `cd apps/web && npm install && npm run build`)
- Modify: `packages/core/src/quant_os_core/mcp_server.py:14`, `mcp_http.py:5` docstrings (port 8766)
- Test: `packages/core/tests/engine/test_cli.py`, `test_autostart.py`

**Interfaces:**
- Consumes: everything from Tasks 2–6
- Produces:
  - `main(argv: list[str] | None = None) -> int` with subcommands `up [--no-browser] [--engine-config state/engine.json]`, `down`, `status`, `install-autostart`, `uninstall-autostart`
  - `up`: acquire `EngineLock(state/engine.lock)`; token via `ensure_secret(state/secrets/engine.env, "QUANT_OS_UI_TOKEN")`; MCP token via `ensure_secret(..., "QUANT_OS_MCP_TOKEN")`; `set_engine_context`; start uvicorn on `127.0.0.1:8765` in a thread; start MCP HTTP (`mcp_server.main(["--http", "127.0.0.1:8766", ...])`) as a child process; `supervisor.start_enabled()`; every 1 s `supervisor.tick()`, write `state/engine.status.json` (snapshot), check `state/engine.stop`; on stop -> `stop_all()`, stop MCP, release lock; open browser at `http://127.0.0.1:8765/#token=<token>` unless `--no-browser`
  - `down`: create `state/engine.stop`, wait up to 90 s for lock release, print result
  - `status`: print `state/engine.status.json` as a table; "engine not running" when lock absent
  - `autostart.task_xml(command: str) -> str` and `install(command)` / `uninstall()` via `schtasks /Create /TN QuantOS /XML <file> /F` — trigger "at log on" of current user, no highest privileges, command `quant-os up --no-browser`
  - Refuses `--host` other than `127.0.0.1` (option exists only to fail loudly)

- [ ] **Step 1: Write failing tests** (no real uvicorn or schtasks: inject runners):

```python
def test_up_refuses_when_already_running(tmp_path)          # exit code 2, message names the pid
def test_up_refuses_non_loopback_host()
def test_down_writes_stop_file(tmp_path)
def test_status_when_not_running(tmp_path, capsys)
def test_task_xml_logon_trigger_no_elevation()               # contains <LogonTrigger>, <RunLevel>LeastPrivilege</RunLevel>, "up --no-browser"
def test_spa_served_and_missing_build_message(client, tmp_path)
```

- [ ] **Step 2: Run** `pytest packages/core/tests/engine/test_cli.py packages/core/tests/engine/test_autostart.py apps/api/tests -v` — expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** full `pytest -q` — expect all PASS; `pip install -e '.[dev]'` then `quant-os status` prints "engine not running".
- [ ] **Step 5: Commit** `feat(engine): quant-os up/down/status and Windows autostart`

### Task 8: React app shell

**Files:**
- Delete: `apps/web/src/*.ts`, `apps/web/dist/*`, `apps/web/index.html`, `apps/web/styles.css`, `apps/web/pnpm-lock.yaml` (old demo; `npm` is the one package manager)
- Create: `apps/web/` Vite React TS project: `package.json`, `vite.config.ts`, `tailwind.config.ts`, `index.html`, `src/main.tsx`, `src/App.tsx`, `src/lib/auth.ts`, `src/lib/api.ts`, `src/lib/ws.ts`, `src/lib/types.ts`, `src/components/{Layout,TopBar,LoopBadge,KillAllDialog,Placeholder}.tsx`, `e2e/smoke.spec.ts`, `playwright.config.ts`
- Modify: `.gitignore` (keep `apps/web/dist` ignored — already covered by `dist/`)

**Interfaces:**
- Consumes: `/api/v1/*`, `/ws` envelope from Tasks 5–6
- Produces:
  - `auth.ts`: `takeTokenFromHash(): void` (moves `#token=` into `sessionStorage["qos.token"]`, `history.replaceState` to strip it), `getToken(): string | null`
  - `api.ts`: `apiGet<T>(path)`, `apiSend<T>(method, path, body?)` adding `Authorization: Bearer`
  - `ws.ts`: `useEngineStream(): { connected: boolean; status: LoopStatus[]; loops: Record<string, LoopSnapshot>; alerts: AlertEvent[] }` — reconnect with backoff 1, 2, 5, 10 s
  - routes: `/` Overview, `/engine`, `/settings`, and placeholders `/charts` (project 2), `/strategies`, `/backtests` (3), `/trading` (4), `/reports`, `/alerts` (5), `/mcp`, `/agents` (6)
  - TopBar: per-loop `LoopBadge` (name, halal/conventional, health colour), "Paper" badge plus "Live (locked)", Kill all button -> `KillAllDialog` (lists each loop, text "Every position in these loops will be sold at the next step.", reason input required, calls `POST /api/v1/kill-all`)
  - No token -> full-page hint "Open the app with `quant-os up`."
  - Dark theme default, light toggle stored in `localStorage` (try/catch)

- [ ] **Step 1: Write failing Playwright tests** against a test API (`QUANT_OS_UI_TOKEN=test`, fixture engine context started by `e2e/serve_fixture.py`):

```ts
test('no token shows hint', ...)                    // goto '/' -> text "Open the app with quant-os up"
test('shell renders at 375 and 1440', ...)           // goto '/#token=test'; nav links visible (menu button at 375); no console errors
test('kill all dialog lists loops and needs reason') // confirm disabled until reason typed
test('placeholder names its project')                // '/mcp' shows "Project 6"
```

- [ ] **Step 2: Run** `cd apps/web && npx playwright test` — expect FAIL.
- [ ] **Step 3: Implement** shell, auth, api, ws, routing, TopBar, dialog, placeholders.
- [ ] **Step 4: Run** `npm run check && npm run build && npx playwright test` — expect PASS.
- [ ] **Step 5: Commit** `feat(web): React app shell with live engine stream and kill-all`

### Task 9: Overview, Engine and Settings pages

**Files:**
- Create: `apps/web/src/pages/{Overview,Engine,Settings}.tsx`, `apps/web/src/components/{EquityChart,PositionsTable,DecisionsList,LogList,LoopCard,SettingsGroup,ShariahModeDialog}.tsx`
- Modify: `apps/web/e2e/smoke.spec.ts`

**Interfaces:**
- Consumes: `useEngineStream`, `apiGet/apiSend`, `/api/v1/loops/{loop}/overview|settings|kill`, `/api/v1/engine/loops/{loop}/start|stop|restart`
- Produces:
  - Overview: loop selector; `EquityChart` (lightweight-charts line series from equity curve, values parsed from strings for display only); positions, latest 20 decisions, latest 50 logs; updates from WS without refetch
  - Engine: `LoopCard` per loop — state, pid, started, last/next step (`loop.last_step_at` / `loop.next_step_at` included in overview payload), crashes last hour, reason; Start/Stop/Restart; per-loop Kill / Un-kill (reason required; kill dialog text as in Task 8)
  - Settings: loop selector; one `SettingsGroup` form per group from `describe()`; `hard_limits` read-only; save shows server `errors` per field; changing `shariah_mode` opens `ShariahModeDialog` with exact text: "Conventional mode is not halal. The switch applies at the next start, and only when the broker account is flat (no positions, no open orders)." Confirm required before the value is sent

- [ ] **Step 1: Add failing Playwright tests:**

```ts
test('overview shows equity chart and positions from fixture')
test('engine page start button calls start and shows running')
test('settings rejects hard limits edit (inputs disabled)')
test('changing shariah_mode requires confirmation')
test('pages have no console errors at 375 and 1440')
```

- [ ] **Step 2: Run** `npx playwright test` — expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `npm run check && npm run build && npx playwright test` — expect PASS; Lighthouse on `/#token=test` >= 90 for performance, accessibility, best practices.
- [ ] **Step 5: Commit** `feat(web): overview, engine and settings pages`

### Task 10: Docs and end-to-end check

**Files:**
- Modify: `docs/RUNBOOK.md` (new section "0. Start everything with `quant-os up`", secrets files, autostart, MCP port 8766), `docs/HANDOFF.md` (state and next project), `CHANGELOG.md`, `README.md` (quick start)

- [ ] **Step 1:** Update docs as listed; RUNBOOK names the env files `state/secrets/halal.env`, `core.env`, `engine.env` and their keys.
- [ ] **Step 2:** Manual check on the owner's laptop: `quant-os up` opens the app; enable `halal` loop with paper keys; Overview updates; Kill all then un-kill; `quant-os down` stops everything; `quant-os install-autostart`, log out and in, engine running.
- [ ] **Step 3:** `pytest -q`, `ruff check` on changed files, mypy count <= 55.
- [ ] **Step 4: Commit** `docs: runbook and handoff for the engine service`
