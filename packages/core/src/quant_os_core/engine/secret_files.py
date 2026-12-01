"""Generated secrets kept in `KEY=value` env files.

Named `secret_files` so it does not shadow the stdlib `secrets` module.
"""

from __future__ import annotations

import contextlib
import os
import secrets
from pathlib import Path

from quant_os_core.engine.config import read_env_file


def ensure_secret(path: Path, key: str, nbytes: int = 32) -> str:
    """Return `key` from the env file, generating and storing a random value when absent.

    On POSIX the file is chmod 0o600. On Windows the default ACLs are kept: the file sits
    under the user's own project `state/` folder, which is git-ignored.
    """
    existing = read_env_file(path).get(key)
    if existing:
        return existing
    value = secrets.token_urlsafe(nbytes)
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_newline = path.exists() and not path.read_text(encoding="utf-8").endswith("\n")
    if not path.exists():
        path.touch()
        if os.name == "posix":
            with contextlib.suppress(OSError):
                path.chmod(0o600)
    with path.open("a", encoding="utf-8") as handle:
        if needs_newline:
            handle.write("\n")
        handle.write(f"{key}={value}\n")
    return value
