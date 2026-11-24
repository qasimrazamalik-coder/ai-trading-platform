"""Loop supervisor: runs each paper loop as a child process and keeps it alive.

Each loop is `python -m quant_os_core.ops.run_paper --config <file>`. The supervisor reaps exits
on `tick()` (the CLI calls it every second) and decides what happens next:

- stop requested, any exit: `stopped` (a non-zero code is kept in `last_exit_code`);
- exit 3 (`EXIT_REFUSED`, a deliberate refusal): `refused`, never restarted, warning alert;
- exit 0 nobody asked for: `stopped`, never restarted;
- any other exit: a crash. Restart after 10 s, 30 s, 120 s, 600 s; the fifth crash within an
  hour marks the loop `failed` (critical alert) until someone starts it again.

A graceful stop creates the loop's stop file and waits up to 60 s for it to exit, then calls
`terminate()`. The waiting happens across `tick()` calls, so no lock is held while waiting.
One lock guards all state because the API thread calls `start/stop/snapshot` while the CLI
thread calls `tick`. Alerts are sent after the lock is released. Kill switches are never
touched here.
"""

from __future__ import annotations

import contextlib
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Literal, Protocol

from quant_os_core.engine.config import EngineConfig, LoopSpec, read_env_file
from quant_os_core.ops.run_paper import EXIT_REFUSED, stop_file_for

log = logging.getLogger(__name__)

LoopState = Literal["stopped", "starting", "running", "stopping", "backoff", "failed", "refused"]

_BACKOFF_SECONDS = (10, 30, 120, 600)
_CRASH_WINDOW = timedelta(hours=1)
_MAX_CRASHES = 5
_STOP_GRACE = timedelta(seconds=60)
_STOP_ALL_GIVE_UP = timedelta(seconds=75)


class ChildHandle(Protocol):
    pid: int

    def poll(self) -> int | None: ...

    def terminate(self) -> None: ...


Spawn = Callable[[LoopSpec, dict[str, str]], ChildHandle]


@dataclass
class LoopStatus:
    name: str
    state: LoopState
    pid: int | None
    started_at: datetime | None
    crashes_last_hour: int
    last_exit_code: int | None
    reason: str
    next_restart_at: datetime | None


def utc_now() -> datetime:
    return datetime.now(UTC)


def noop_alert(level: str, title: str, message: str) -> None:
    return None


class _ProcessHandle:
    def __init__(self, process: subprocess.Popen[bytes]) -> None:
        self._process = process
        self.pid = process.pid

    def poll(self) -> int | None:
        return self._process.poll()

    def terminate(self) -> None:
        self._process.terminate()


def spawn_process(
    spec: LoopSpec, env: dict[str, str], log_dir: Path = Path("state") / "logs"
) -> ChildHandle:
    """Start the loop. Output goes to `<log_dir>/<name>.log` (append): a file never blocks."""
    log_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "quant_os_core.ops.run_paper", "--config", str(spec.config)]
    with (log_dir / f"{spec.name}.log").open("ab") as sink:
        process = subprocess.Popen(
            command, env=env, stdin=subprocess.DEVNULL, stdout=sink, stderr=sink
        )
    return _ProcessHandle(process)


@dataclass
class _Loop:
    spec: LoopSpec
    state: LoopState = "stopped"
    handle: ChildHandle | None = None
    started_at: datetime | None = None
    crashes: list[datetime] = field(default_factory=list)
    last_exit_code: int | None = None
    reason: str = ""
    next_restart_at: datetime | None = None
    stop_requested_at: datetime | None = None
    terminated: bool = False
    restart_after_stop: bool = False


_Alert = tuple[str, str, str]


class Supervisor:
    def __init__(
        self,
        config: EngineConfig,
        *,
        spawn: Spawn | None = None,
        clock: Callable[[], datetime] = utc_now,
        alert: Callable[[str, str, str], None] = noop_alert,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._config = config
        self._spawn: Spawn = spawn or partial(spawn_process, log_dir=config.state_dir / "logs")
        self._clock = clock
        self._alert = alert
        self._sleep = sleep
        self._lock = threading.Lock()
        self._loops = {spec.name: _Loop(spec) for spec in config.loops}

    # --- public API ---------------------------------------------------------------------

    def start(self, name: str) -> LoopStatus:
        alerts: list[_Alert] = []
        with self._lock:
            loop = self._get(name)
            now = self._clock()
            if loop.handle is None:
                if loop.state in ("failed", "refused"):
                    loop.crashes.clear()
                self._launch(loop, now, alerts)
            elif loop.state == "stopping":
                loop.restart_after_stop = True
            status = self._status(loop, now)
        self._send(alerts)
        return status

    def stop(self, name: str) -> LoopStatus:
        with self._lock:
            loop = self._get(name)
            now = self._clock()
            self._request_stop(loop, now)
            return self._status(loop, now)

    def restart(self, name: str) -> LoopStatus:
        alerts: list[_Alert] = []
        with self._lock:
            loop = self._get(name)
            now = self._clock()
            if loop.handle is None:
                loop.crashes.clear()
                self._launch(loop, now, alerts)
            else:
                self._request_stop(loop, now)
                loop.restart_after_stop = True
            status = self._status(loop, now)
        self._send(alerts)
        return status

    def start_enabled(self) -> None:
        for spec in self._config.loops:
            if spec.enabled:
                self.start(spec.name)

    def stop_all(self) -> None:
        """Ask every loop to stop and wait (up to 60 s, then terminate) until they are gone."""
        with self._lock:
            begin = self._clock()
            for loop in self._loops.values():
                self._request_stop(loop, begin)
        while True:
            self.tick()
            with self._lock:
                alive = any(loop.handle is not None for loop in self._loops.values())
                waited = self._clock() - begin
            if not alive or waited > _STOP_ALL_GIVE_UP:
                return
            self._sleep(0.25)

    def tick(self) -> None:
        alerts: list[_Alert] = []
        with self._lock:
            now = self._clock()
            for loop in self._loops.values():
                try:
                    self._advance(loop, now, alerts)
                except Exception as exc:  # one loop must never stop the others
                    log.error("supervisor error on loop %s: %s", loop.spec.name, type(exc).__name__)
        self._send(alerts)

    def snapshot(self) -> list[LoopStatus]:
        with self._lock:
            now = self._clock()
            return [self._status(self._loops[spec.name], now) for spec in self._config.loops]

    # --- internals (call with the lock held) --------------------------------------------

    def _get(self, name: str) -> _Loop:
        try:
            return self._loops[name]
        except KeyError:
            raise KeyError(name) from None

    def _status(self, loop: _Loop, now: datetime) -> LoopStatus:
        return LoopStatus(
            name=loop.spec.name,
            state=loop.state,
            pid=loop.handle.pid if loop.handle else None,
            started_at=loop.started_at if loop.handle else None,
            crashes_last_hour=len(self._recent(loop, now)),
            last_exit_code=loop.last_exit_code,
            reason=loop.reason,
            next_restart_at=loop.next_restart_at,
        )

    @staticmethod
    def _recent(loop: _Loop, now: datetime) -> list[datetime]:
        return [at for at in loop.crashes if now - at < _CRASH_WINDOW]

    def _launch(self, loop: _Loop, now: datetime, alerts: list[_Alert]) -> None:
        spec = loop.spec
        _remove_stop_file(spec)  # a leftover file would stop the fresh loop at once
        loop.next_restart_at = None
        loop.stop_requested_at = None
        loop.terminated = False
        loop.restart_after_stop = False
        env = dict(os.environ)
        try:
            if spec.env_file is not None:
                env.update(read_env_file(spec.env_file))
        except (OSError, ValueError) as exc:
            # Only the type is reported: the message of a decode error can quote file content.
            loop.handle = None
            self._crash(loop, now, None, f"failed to read env file: {type(exc).__name__}", alerts)
            return
        try:
            loop.handle = self._spawn(spec, env)
        except Exception as exc:
            loop.handle = None
            self._crash(loop, now, None, f"failed to spawn: {exc}", alerts)
            return
        loop.state = "starting"
        loop.started_at = now
        loop.reason = ""

    def _request_stop(self, loop: _Loop, now: datetime) -> None:
        loop.restart_after_stop = False
        loop.next_restart_at = None
        if loop.handle is None:
            loop.state = "stopped"
            loop.reason = ""
            return
        if loop.state == "stopping":
            return
        loop.state = "stopping"
        loop.stop_requested_at = now
        loop.terminated = False
        if not _write_stop_file(loop.spec):
            self._terminate(loop)  # no stop file to write: nothing graceful is possible

    @staticmethod
    def _terminate(loop: _Loop) -> None:
        loop.terminated = True
        if loop.handle is not None:
            try:
                loop.handle.terminate()
            except OSError:
                log.exception("terminate failed for loop %s", loop.spec.name)

    def _advance(self, loop: _Loop, now: datetime, alerts: list[_Alert]) -> None:
        if loop.handle is None:
            if (
                loop.state == "backoff"
                and loop.next_restart_at is not None
                and now >= loop.next_restart_at
            ):
                self._launch(loop, now, alerts)
            return
        code = loop.handle.poll()
        if code is None:
            if loop.state == "starting":
                loop.state = "running"
            elif (
                loop.state == "stopping"
                and not loop.terminated
                and loop.stop_requested_at is not None
                and now - loop.stop_requested_at >= _STOP_GRACE
            ):
                self._terminate(loop)
            return
        loop.handle = None
        loop.started_at = None
        loop.last_exit_code = code
        if loop.stop_requested_at is not None:
            relaunch = loop.restart_after_stop
            loop.state = "stopped"
            loop.reason = ""
            loop.stop_requested_at = None
            if relaunch:
                loop.crashes.clear()
                self._launch(loop, now, alerts)
        elif code == EXIT_REFUSED:
            loop.state = "refused"
            loop.reason = self._refusal_reason(loop.spec)
            alerts.append(("warning", f"loop {loop.spec.name} refused to start", loop.reason))
        elif code == 0:
            loop.state = "stopped"
            loop.reason = "exited cleanly (exit 0)"
        else:
            self._crash(loop, now, code, f"exited with code {code}", alerts)

    def _crash(
        self, loop: _Loop, now: datetime, code: int | None, reason: str, alerts: list[_Alert]
    ) -> None:
        loop.crashes = self._recent(loop, now)
        loop.crashes.append(now)
        if len(loop.crashes) >= _MAX_CRASHES:
            loop.state = "failed"
            loop.next_restart_at = None
            loop.reason = f"{_MAX_CRASHES} crashes within an hour"
            alerts.append(
                (
                    "critical",
                    f"loop {loop.spec.name} failed",
                    f"{loop.reason}; last problem: {reason}. Restarts stopped: "
                    "fix the cause, then start it again.",
                )
            )
            return
        delay = _BACKOFF_SECONDS[min(len(loop.crashes), len(_BACKOFF_SECONDS)) - 1]
        loop.state = "backoff"
        loop.reason = reason
        loop.next_restart_at = now + timedelta(seconds=delay)

    def _refusal_reason(self, spec: LoopSpec) -> str:
        line = _last_log_line(self._config.state_dir / "logs" / f"{spec.name}.log")
        return line or f"refused to start (exit {EXIT_REFUSED})"

    def _send(self, alerts: list[_Alert]) -> None:
        for level, title, message in alerts:
            try:
                self._alert(level, title, message)
            except Exception:
                log.exception("alert callback failed: %s", title)


def _write_stop_file(spec: LoopSpec) -> bool:
    try:
        path = stop_file_for(spec.config)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    except (OSError, ValueError):
        log.exception("could not write the stop file for loop %s", spec.name)
        return False
    return True


def _remove_stop_file(spec: LoopSpec) -> None:
    # An unreadable config is ignored here: the loop will refuse to start and say why.
    with contextlib.suppress(OSError, ValueError):
        stop_file_for(spec.config).unlink(missing_ok=True)


def _last_log_line(path: Path) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - 4096))
            tail = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    lines = [line.strip() for line in tail.splitlines() if line.strip()]
    return lines[-1] if lines else ""
