"""Loop control for the paper runner: stop file, step schedule and refusal exit code."""

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from quant_os_core.ops import run_paper
from quant_os_core.ops.paper_loop import StepReport
from quant_os_core.ops.state import StateStore

NOW = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)
DAY = timedelta(days=1)


def test_wait_or_stop_returns_true_when_stop_file_appears(tmp_path: Path) -> None:
    stop = tmp_path / "paper.stop"
    calls: list[float] = []

    def sleep(seconds: float) -> None:
        calls.append(seconds)
        if len(calls) == 2:
            stop.write_text("stop")

    assert run_paper.wait_or_stop(60, stop, poll=5, sleep=sleep) is True
    assert len(calls) == 2
    assert not stop.exists()


def test_wait_or_stop_returns_false_after_full_wait(tmp_path: Path) -> None:
    calls: list[float] = []
    result = run_paper.wait_or_stop(30, tmp_path / "x.stop", poll=5, sleep=calls.append)
    assert result is False
    assert sum(calls) == 30


def test_wait_or_stop_sees_a_stop_file_that_is_already_there(tmp_path: Path) -> None:
    stop = tmp_path / "paper.stop"
    stop.write_text("stop")
    calls: list[float] = []
    assert run_paper.wait_or_stop(30, stop, poll=5, sleep=calls.append) is True
    assert calls == []
    assert not stop.exists()


def test_stop_file_sits_next_to_the_state_file(tmp_path: Path) -> None:
    config = tmp_path / "paper_x.json"
    config.write_text(json.dumps({"state": str(tmp_path / "state" / "t.db")}))
    assert run_paper.stop_file_for(config) == tmp_path / "state" / "paper_x.stop"


def test_due_now_true_when_no_previous_step(tmp_path: Path) -> None:
    assert run_paper.due_now(StateStore(tmp_path / "t.db"), NOW, DAY) is True


def test_due_now_false_when_last_step_younger_than_interval(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "t.db")
    store.set_value("loop.last_step_at", (NOW - timedelta(minutes=10)).isoformat())
    assert run_paper.due_now(store, NOW, DAY) is False


def test_wake_runs_when_due(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "t.db")
    store.set_value("loop.last_step_at", (NOW - timedelta(hours=25)).isoformat())
    assert run_paper.due_now(store, NOW, DAY) is True


@dataclass
class _FakeTrader:
    store: StateStore
    universe: dict[str, Any] = field(default_factory=lambda: {"AAPL": object()})
    steps: int = 0

    @property
    def alerts(self) -> "_FakeTrader":
        return self

    def send(self, level: str, title: str, body: str) -> None:
        pass

    def step(self, now: datetime, bars: dict[str, Any]) -> StepReport:
        self.steps += 1
        return StepReport(time=now)


def test_main_writes_step_times(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeTrader(StateStore(tmp_path / "t.db"))
    monkeypatch.setattr(run_paper, "build_trader", lambda cfg: (fake, cfg))
    monkeypatch.setattr(run_paper, "fetch_bars", lambda *a, **k: {})
    config_file = tmp_path / "paper.json"
    config_file.write_text(json.dumps({"bars_csv": {"AAPL": "x.csv"}, "interval_minutes": 60}))

    assert run_paper.main(["--config", str(config_file), "--once"]) == 0

    last = datetime.fromisoformat(fake.store.get_value("loop.last_step_at"))
    nxt = datetime.fromisoformat(fake.store.get_value("loop.next_step_at"))
    assert last.tzinfo is not None
    assert nxt - last == timedelta(minutes=60)


def test_loop_skips_step_when_not_due_and_stops_on_stop_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = StateStore(tmp_path / "t.db")
    store.set_value("loop.last_step_at", datetime.now(UTC).isoformat())
    fake = _FakeTrader(store)
    monkeypatch.setattr(run_paper, "build_trader", lambda cfg: (fake, cfg))
    monkeypatch.setattr(run_paper, "fetch_bars", lambda *a, **k: {})
    waits: list[float] = []

    def fake_wait(seconds: float, stop_file: Path, **kwargs: Any) -> bool:
        waits.append(seconds)
        return True

    monkeypatch.setattr(run_paper, "wait_or_stop", fake_wait)
    config_file = tmp_path / "paper.json"
    config_file.write_text(json.dumps({"state": str(tmp_path / "t.db")}))

    assert run_paper.main(["--config", str(config_file)]) == 0
    assert fake.steps == 0  # restart inside the interval: no extra trading step
    assert 0 < waits[0] <= 1440 * 60
    assert any(r["message"] == "stop requested" for r in store.recent("events"))


def test_main_refusal_exits_3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(config: dict[str, Any]) -> None:
        raise SystemExit("cannot switch")

    monkeypatch.setattr(run_paper, "check_mode_switch", refuse)
    config_file = tmp_path / "paper.json"
    config_file.write_text(json.dumps({"state": str(tmp_path / "t.db")}))

    assert run_paper.main(["--config", str(config_file), "--once"]) == 3
    assert "cannot switch" in capsys.readouterr().err


def test_main_bad_config_exits_3(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config_file = tmp_path / "paper.json"
    config_file.write_text(json.dumps({"state": str(tmp_path / "t.db"), "shariah_mode": "bogus"}))

    assert run_paper.main(["--config", str(config_file), "--once"]) == 3
    assert "shariah_mode" in capsys.readouterr().err


def test_broker_value_error_at_startup_is_a_crash_not_a_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _FakeTrader(StateStore(tmp_path / "t.db"))
    monkeypatch.setattr(run_paper, "build_trader", lambda cfg: (fake, cfg))

    def broker_blip(config: dict[str, Any], broker: Any) -> None:
        raise ValueError("502 html instead of json")  # e.g. requests' JSONDecodeError

    monkeypatch.setattr(run_paper, "check_account_owner", broker_blip)
    config_file = tmp_path / "paper.json"
    config_file.write_text(json.dumps({"state": str(tmp_path / "t.db")}))

    with pytest.raises(ValueError, match="502"):
        run_paper.main(["--config", str(config_file), "--once"])


def test_account_owner_refusal_exits_3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = _FakeTrader(StateStore(tmp_path / "t.db"))
    monkeypatch.setattr(run_paper, "build_trader", lambda cfg: (fake, cfg))

    def refuse(config: dict[str, Any], broker: Any) -> None:
        raise SystemExit("account still holds positions")

    monkeypatch.setattr(run_paper, "check_account_owner", refuse)
    config_file = tmp_path / "paper.json"
    config_file.write_text(json.dumps({"state": str(tmp_path / "t.db")}))

    assert run_paper.main(["--config", str(config_file), "--once"]) == 3
    assert "still holds" in capsys.readouterr().err
