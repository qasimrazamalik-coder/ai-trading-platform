"""Single-instance lock backed by an OS-level file lock held for the process lifetime.

The OS drops the lock when the holder exits or crashes, so no stale-pid reclaim logic is
needed for correctness. The holder's pid is written into the file only for the
"already running (pid N)" message.

On Windows the lock covers one byte at `_LOCK_OFFSET`, past the pid text, because byte
ranges locked with `msvcrt.locking` cannot be read by other processes.
"""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

_LOCK_OFFSET = 1024


class EngineAlreadyRunning(RuntimeError):
    def __init__(self, pid: int) -> None:
        message = f"engine already running (pid {pid})" if pid else "engine already running"
        super().__init__(message)
        self.pid = pid


def _try_lock(fd: int) -> bool:
    if sys.platform == "win32":
        import msvcrt

        os.lseek(fd, _LOCK_OFFSET, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock(fd: int) -> None:
    if sys.platform == "win32":
        import msvcrt

        os.lseek(fd, _LOCK_OFFSET, os.SEEK_SET)
        with contextlib.suppress(OSError):
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        return
    import fcntl

    with contextlib.suppress(OSError):
        fcntl.flock(fd, fcntl.LOCK_UN)


def _read_pid(path: Path) -> int:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return 0


class EngineLock:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._fd: int | None = None

    def acquire(self) -> None:
        if self._fd is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT)
        if not _try_lock(fd):
            os.close(fd)
            raise EngineAlreadyRunning(_read_pid(self.path))
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            os.ftruncate(fd, 0)
            os.write(fd, str(os.getpid()).encode("ascii"))
        except OSError:
            _unlock(fd)
            os.close(fd)
            raise
        self._fd = fd

    def release(self) -> None:
        # The file stays on disk: unlinking a lock file races with a concurrent acquirer.
        if self._fd is None:
            return
        _unlock(self._fd)
        os.close(self._fd)
        self._fd = None
