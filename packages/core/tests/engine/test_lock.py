from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from quant_os_core.engine.lock import EngineAlreadyRunning, EngineLock

_HOLDER = (
    "import os, sys, time\n"
    "from pathlib import Path\n"
    "from quant_os_core.engine.lock import EngineLock\n"
    "EngineLock(Path(sys.argv[1])).acquire()\n"
    "print('held', os.getpid(), flush=True)\n"
    "time.sleep(60)\n"
)
_CONTENDER = (
    "import sys\n"
    "from pathlib import Path\n"
    "from quant_os_core.engine.lock import EngineAlreadyRunning, EngineLock\n"
    "try:\n"
    "    EngineLock(Path(sys.argv[1])).acquire()\n"
    "except EngineAlreadyRunning as exc:\n"
    "    print('blocked', exc.pid)\n"
    "else:\n"
    "    print('acquired')\n"
)


def _env() -> dict[str, str]:
    src = str(Path(__file__).resolve().parents[2] / "src")
    return {**os.environ, "PYTHONPATH": src}


def test_second_acquire_raises(tmp_path: Path) -> None:
    path = tmp_path / "engine.lock"
    first = EngineLock(path)
    first.acquire()
    try:
        with pytest.raises(EngineAlreadyRunning) as info:
            EngineLock(path).acquire()
        assert info.value.pid == os.getpid()
        assert path.read_text(encoding="utf-8").strip() == str(os.getpid())
    finally:
        first.release()
    second = EngineLock(path)
    second.acquire()
    second.release()


def test_stale_pid_file_is_taken_over(tmp_path: Path) -> None:
    path = tmp_path / "engine.lock"
    path.write_text("999999", encoding="utf-8")
    lock = EngineLock(path)
    lock.acquire()
    assert path.read_text(encoding="utf-8").strip() == str(os.getpid())
    lock.release()


def test_garbage_or_empty_file_is_taken_over(tmp_path: Path) -> None:
    for content in ("not-a-pid", ""):
        path = tmp_path / "engine.lock"
        path.write_text(content, encoding="utf-8")
        lock = EngineLock(path)
        lock.acquire()
        lock.release()


def test_release_without_acquire_is_noop(tmp_path: Path) -> None:
    EngineLock(tmp_path / "engine.lock").release()


def test_lock_held_by_other_process_blocks_then_frees_when_it_dies(tmp_path: Path) -> None:
    path = tmp_path / "engine.lock"
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLDER, str(path)],
        stdout=subprocess.PIPE,
        text=True,
        env=_env(),
    )
    try:
        assert holder.stdout is not None
        tag, real_pid = holder.stdout.readline().split()
        assert tag == "held"
        with pytest.raises(EngineAlreadyRunning) as info:
            EngineLock(path).acquire()
        assert info.value.pid == int(real_pid)
        out = subprocess.run(
            [sys.executable, "-c", _CONTENDER, str(path)],
            capture_output=True,
            text=True,
            env=_env(),
            check=True,
        ).stdout.split()
        assert out == ["blocked", real_pid]
    finally:
        # Crash without release(). Kill the real interpreter too: a venv launcher can be a stub.
        with contextlib.suppress(OSError, NameError):
            os.kill(int(real_pid), signal.SIGTERM)
        holder.kill()
        holder.wait()
    lock = EngineLock(path)
    lock.acquire()
    lock.release()
