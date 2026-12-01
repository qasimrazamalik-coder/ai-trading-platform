from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from quant_os_core.engine.config import EngineConfig, LoopSpec
from quant_os_core.engine.supervisor import LoopStatus, Supervisor
from quant_os_core.ops.run_paper import EXIT_REFUSED, stop_file_for

BAD_UTF8 = bytes([0xFF, 0xFE])


class FakeClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


class FakeChild:
    _next_pid = 1000

    def __init__(self, spec: LoopSpec, env: dict[str, str]) -> None:
        FakeChild._next_pid += 1
        self.pid = FakeChild._next_pid
        self.spec = spec
        self.env = env
        self.code: int | None = None
        self.terminated = 0
        self.stop_file = stop_file_for(spec.config)
        self.stop_file_seen_at_spawn = self.stop_file.exists()

    def poll(self) -> int | None:
        return self.code

    def terminate(self) -> None:
        self.terminated += 1
        self.code = 1

    def exit(self, code: int) -> None:
        self.code = code


class Harness:
    def __init__(self, tmp_path: Path) -> None:
        self.clock = FakeClock()
        self.children: list[FakeChild] = []
        self.alerts: list[tuple[str, str, str]] = []
        cfg = tmp_path / "paper.json"
        cfg.write_text(json.dumps({"state": str(tmp_path / "trading.db")}), encoding="utf-8")
        cfg2 = tmp_path / "paper_core.json"
        cfg2.write_text(json.dumps({"state": str(tmp_path / "core.db")}), encoding="utf-8")
        env_file = tmp_path / "halal.env"
        env_file.write_text("APCA_API_KEY_ID=key-from-file\n", encoding="utf-8")
        self.spec = LoopSpec("halal", cfg, env_file, True)
        off = LoopSpec("core", cfg2, None, False)
        self.config = EngineConfig(loops=(self.spec, off), state_dir=tmp_path / "state")
        self.sup = Supervisor(
            self.config,
            spawn=self._spawn,
            clock=self.clock,
            alert=lambda *a: self.alerts.append(a),
            sleep=self.clock.advance,
        )

    def _spawn(self, spec: LoopSpec, env: dict[str, str]) -> FakeChild:
        child = FakeChild(spec, env)
        self.children.append(child)
        return child

    @property
    def child(self) -> FakeChild:
        return self.children[-1]

    def status(self, name: str = "halal") -> LoopStatus:
        return next(s for s in self.sup.snapshot() if s.name == name)

    def crash_and_restart(self, wait: float) -> None:
        self.child.exit(1)
        self.sup.tick()
        assert self.status().state == "backoff"
        self.clock.advance(wait)
        self.sup.tick()


@pytest.fixture
def h(tmp_path: Path) -> Harness:
    return Harness(tmp_path)


def test_start_spawns_with_env_file_values(h: Harness) -> None:
    status = h.sup.start("halal")
    assert status.state == "starting"
    assert status.pid == h.child.pid
    assert status.started_at == h.clock.now
    assert h.child.env["APCA_API_KEY_ID"] == "key-from-file"
    assert "PATH" in h.child.env or "Path" in h.child.env  # os.environ is inherited
    h.sup.tick()
    assert h.status().state == "running"


def test_crash_goes_to_backoff_10s_then_restarts(h: Harness) -> None:
    h.sup.start("halal")
    h.sup.tick()
    h.child.exit(1)
    h.sup.tick()
    st = h.status()
    assert (st.state, st.last_exit_code, st.crashes_last_hour, st.pid) == ("backoff", 1, 1, None)
    assert st.next_restart_at == h.clock.now + timedelta(seconds=10)
    h.clock.advance(9)
    h.sup.tick()
    assert len(h.children) == 1
    h.clock.advance(1)
    h.sup.tick()
    assert len(h.children) == 2
    assert h.status().state in ("starting", "running")


def test_backoff_sequence_10_30_120_600(h: Harness) -> None:
    h.sup.start("halal")
    seen = []
    for _ in range(4):
        h.child.exit(1)
        h.sup.tick()
        st = h.status()
        assert st.next_restart_at is not None
        wait = (st.next_restart_at - h.clock.now).total_seconds()
        seen.append(wait)
        h.clock.advance(wait)
        h.sup.tick()
    assert seen == [10, 30, 120, 600]


def test_crashes_older_than_an_hour_do_not_count(h: Harness) -> None:
    h.sup.start("halal")
    h.child.exit(1)
    h.sup.tick()
    h.clock.advance(3601)
    h.sup.tick()  # restarts the loop
    assert h.status().crashes_last_hour == 0
    h.child.exit(1)
    h.sup.tick()
    st = h.status()
    assert st.crashes_last_hour == 1
    assert st.next_restart_at == h.clock.now + timedelta(seconds=10)


def test_five_crashes_in_hour_marks_failed_and_alerts(h: Harness) -> None:
    h.sup.start("halal")
    for wait in (10, 30, 120, 600):
        h.crash_and_restart(wait)
    h.child.exit(2)
    h.sup.tick()
    st = h.status()
    assert st.state == "failed"
    assert st.reason == "5 crashes within an hour"
    assert st.next_restart_at is None
    assert [a[0] for a in h.alerts] == ["critical"]
    assert "halal" in h.alerts[0][1] + h.alerts[0][2]
    n = len(h.children)
    h.clock.advance(10_000)
    h.sup.tick()
    assert len(h.children) == n  # failed is terminal until an explicit start


def test_explicit_start_after_failed_resets_history(h: Harness) -> None:
    h.sup.start("halal")
    for wait in (10, 30, 120, 600):
        h.crash_and_restart(wait)
    h.child.exit(2)
    h.sup.tick()
    assert h.status().state == "failed"
    h.sup.start("halal")
    st = h.status()
    assert st.state == "starting"
    assert st.crashes_last_hour == 0


def test_exit_3_marks_refused_and_never_restarts(h: Harness) -> None:
    h.sup.start("halal")
    h.child.exit(EXIT_REFUSED)
    h.sup.tick()
    st = h.status()
    assert st.state == "refused"
    assert st.last_exit_code == EXIT_REFUSED
    assert st.crashes_last_hour == 0
    assert st.reason == "refused to start (exit 3)"
    assert [a[0] for a in h.alerts] == ["warning"]
    h.clock.advance(10_000)
    h.sup.tick()
    assert len(h.children) == 1


def test_refused_reason_uses_last_stderr_line(h: Harness) -> None:
    log = h.config.state_dir / "logs" / "halal.log"
    log.parent.mkdir(parents=True)
    log.write_text("noise\nmode switch refused: positions open\n\n", encoding="utf-8")
    h.sup.start("halal")
    h.child.exit(EXIT_REFUSED)
    h.sup.tick()
    assert h.status().reason == "mode switch refused: positions open"


def test_stop_writes_stop_file_then_terminates_after_60s(h: Harness) -> None:
    h.sup.start("halal")
    h.sup.tick()
    child = h.child
    status = h.sup.stop("halal")
    assert status.state == "stopping"
    assert child.stop_file.exists()
    h.clock.advance(59)
    h.sup.tick()
    assert child.terminated == 0
    assert h.status().state == "stopping"
    h.clock.advance(1)
    h.sup.tick()
    assert child.terminated == 1
    h.sup.tick()
    st = h.status()
    assert st.state == "stopped"
    assert st.last_exit_code == 1
    assert st.crashes_last_hour == 0
    assert len(h.children) == 1
    assert h.alerts == []


def test_stop_clean_exit_is_stopped_not_crash(h: Harness) -> None:
    h.sup.start("halal")
    h.sup.tick()
    h.sup.stop("halal")
    h.child.stop_file.unlink()  # the loop deletes it, then exits 0
    h.child.exit(0)
    h.sup.tick()
    st = h.status()
    assert (st.state, st.last_exit_code, st.crashes_last_hour) == ("stopped", 0, 0)
    assert h.child.terminated == 0
    h.clock.advance(10_000)
    h.sup.tick()
    assert len(h.children) == 1


def test_stale_stop_file_deleted_before_spawn(h: Harness) -> None:
    stop_file_for(h.spec.config).write_text("", encoding="utf-8")
    h.sup.start("halal")
    assert h.child.stop_file_seen_at_spawn is False


def test_unrequested_exit_0_is_stopped_and_not_restarted(h: Harness) -> None:
    h.sup.start("halal")
    h.child.exit(0)
    h.sup.tick()
    assert h.status().state == "stopped"
    h.clock.advance(10_000)
    h.sup.tick()
    assert len(h.children) == 1


def test_stop_cancels_backoff(h: Harness) -> None:
    h.sup.start("halal")
    h.child.exit(1)
    h.sup.tick()
    st = h.sup.stop("halal")
    assert (st.state, st.next_restart_at) == ("stopped", None)
    h.clock.advance(10_000)
    h.sup.tick()
    assert len(h.children) == 1


def test_restart_stops_then_spawns_again(h: Harness) -> None:
    h.sup.start("halal")
    h.sup.tick()
    first = h.child
    assert h.sup.restart("halal").state == "stopping"
    first.exit(0)
    h.sup.tick()
    assert len(h.children) == 2
    assert h.status().pid == h.child.pid != first.pid
    assert h.status().crashes_last_hour == 0


def test_spawn_failure_counts_as_crash(tmp_path: Path) -> None:
    h = Harness(tmp_path)

    def boom(spec: LoopSpec, env: dict[str, str]) -> FakeChild:
        raise OSError("no such interpreter")

    sup = Supervisor(h.config, spawn=boom, clock=h.clock, alert=lambda *a: None)
    st = sup.start("halal")
    assert st.state == "backoff"
    assert "no such interpreter" in st.reason


def test_snapshot_lists_disabled_loops_as_stopped(h: Harness) -> None:
    snap = {s.name: s for s in h.sup.snapshot()}
    assert snap["core"].state == "stopped"
    assert snap["core"].pid is None
    assert snap["halal"].state == "stopped"


def test_start_enabled_starts_only_enabled(h: Harness) -> None:
    h.sup.start_enabled()
    assert [c.spec.name for c in h.children] == ["halal"]
    assert h.status("core").state == "stopped"


def test_explicit_start_works_on_disabled_loop(h: Harness) -> None:
    assert h.sup.start("core").state == "starting"


def test_start_running_loop_is_a_noop(h: Harness) -> None:
    h.sup.start("halal")
    h.sup.start("halal")
    assert len(h.children) == 1


def test_unknown_loop_raises_key_error(h: Harness) -> None:
    for call in (h.sup.start, h.sup.stop, h.sup.restart):
        with pytest.raises(KeyError):
            call("nope")


def test_stop_all_waits_for_children_and_terminates_stragglers(h: Harness) -> None:
    h.sup.start("halal")
    h.sup.start("core")
    polite, stubborn = h.children
    terminated_at: list[datetime] = []
    original = stubborn.terminate

    def record() -> None:
        terminated_at.append(h.clock.now)
        original()

    stubborn.terminate = record  # type: ignore[method-assign]
    begin = h.clock.now
    polite.exit(0)
    h.sup.stop_all()
    assert stubborn.terminated == 1
    assert terminated_at[0] - begin >= timedelta(seconds=60)
    assert {s.state for s in h.sup.snapshot()} == {"stopped"}


def test_alert_callback_runs_outside_the_lock(h: Harness) -> None:
    seen: list[str] = []

    def alert(level: str, title: str, message: str) -> None:
        # snapshot() takes the lock: this would deadlock if tick() still held it
        seen.append(next(s.state for s in sup.snapshot() if s.name == "halal"))

    sup = Supervisor(h.config, spawn=h._spawn, clock=h.clock, alert=alert)
    sup.start("halal")
    h.child.exit(EXIT_REFUSED)
    sup.tick()
    assert seen == ["refused"]


def test_unreadable_env_file_is_a_crash_not_an_exception(h: Harness) -> None:
    h.spec.env_file.write_bytes(b"APCA_API_KEY_ID=" + BAD_UTF8)  # type: ignore[union-attr]
    st = h.sup.start("halal")
    assert st.state == "backoff"
    assert st.reason == "failed to read env file: UnicodeDecodeError"
    assert h.children == []
    h.clock.advance(10)
    h.sup.tick()  # relaunch hits the same bad file: still no exception
    assert h.status().crashes_last_hour == 2


def test_env_file_that_is_a_directory_is_a_crash(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    h.spec.env_file.unlink()  # type: ignore[union-attr]
    h.spec.env_file.mkdir()  # type: ignore[union-attr]
    assert h.sup.start("halal").reason.startswith("failed to read env file")


def test_bad_loop_in_tick_does_not_block_other_loops_or_alerts(h: Harness) -> None:
    # core (second) is running and gets a stop request; halal (first) is due for a relaunch
    # whose env file is unreadable.
    h.sup.start("halal")
    h.child.exit(1)
    h.sup.tick()
    h.sup.start("core")
    core = h.child
    h.sup.stop("core")
    h.spec.env_file.write_bytes(BAD_UTF8)  # type: ignore[union-attr]
    h.clock.advance(60)
    h.sup.tick()
    assert core.terminated == 1  # processed after the failing loop
    assert h.status().state == "backoff"
    assert h.status().crashes_last_hour == 2


def test_unexpected_error_in_one_loop_does_not_stop_tick(h: Harness) -> None:
    h.sup.start("halal")
    h.sup.start("core")
    halal, core = h.children

    def explode() -> int | None:
        raise RuntimeError("boom")

    halal.poll = explode  # type: ignore[method-assign]
    core.exit(EXIT_REFUSED)
    h.sup.tick()
    assert h.status("core").state == "refused"
    assert [a[0] for a in h.alerts] == ["warning"]
