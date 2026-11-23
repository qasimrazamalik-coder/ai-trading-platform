from __future__ import annotations

import os
from pathlib import Path

import pytest

from quant_os_core.engine.lock import EngineAlreadyRunning, EngineLock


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
    assert not path.exists()
    EngineLock(path).acquire()


def test_stale_lock_is_reclaimed(tmp_path: Path) -> None:
    path = tmp_path / "engine.lock"
    path.write_text("999999", encoding="utf-8")
    lock = EngineLock(path)
    lock.acquire()
    assert path.read_text(encoding="utf-8").strip() == str(os.getpid())
    lock.release()


def test_garbage_lock_is_reclaimed(tmp_path: Path) -> None:
    path = tmp_path / "engine.lock"
    path.write_text("not-a-pid", encoding="utf-8")
    EngineLock(path).acquire()


def test_release_does_not_remove_foreign_lock(tmp_path: Path) -> None:
    path = tmp_path / "engine.lock"
    lock = EngineLock(path)
    lock.release()  # never acquired: no-op
    path.write_text("999999", encoding="utf-8")
    lock.release()
    assert path.exists()
