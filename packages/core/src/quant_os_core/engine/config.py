"""Engine configuration: which paper loops the supervisor runs, and on which ports.

The file is JSON (`state/engine.json`). Paths are stored as strings relative to the working
directory. A missing file is created with both loops disabled, so nothing starts by accident.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

_SLUG = re.compile(r"^[a-z][a-z0-9_-]*$")


@dataclass(frozen=True)
class LoopSpec:
    name: str
    config: Path
    env_file: Path | None
    enabled: bool


@dataclass(frozen=True)
class EngineConfig:
    loops: tuple[LoopSpec, ...]
    api_port: int = 8765
    mcp_port: int = 8766
    state_dir: Path = Path("state")


def _default_config() -> EngineConfig:
    return EngineConfig(
        loops=(
            LoopSpec("halal", Path("examples/paper.json"), Path("state/secrets/halal.env"), False),
            LoopSpec(
                "core", Path("examples/paper_core.json"), Path("state/secrets/core.env"), False
            ),
        )
    )


def _validate(config: EngineConfig) -> EngineConfig:
    names = [loop.name for loop in config.loops]
    for name in names:
        if not _SLUG.fullmatch(name):
            raise ValueError(f"loop name {name!r} is not a slug (lowercase letters, digits, - _)")
    if len(set(names)) != len(names):
        raise ValueError("loop names must be unique")
    return config


def _to_dict(config: EngineConfig) -> dict[str, Any]:
    return {
        "loops": [
            {
                "name": loop.name,
                "config": loop.config.as_posix(),
                "env_file": loop.env_file.as_posix() if loop.env_file else None,
                "enabled": loop.enabled,
            }
            for loop in config.loops
        ],
        "api_port": config.api_port,
        "mcp_port": config.mcp_port,
        "state_dir": config.state_dir.as_posix(),
    }


def _from_dict(raw: dict[str, Any]) -> EngineConfig:
    defaults = EngineConfig(loops=())
    loops = tuple(
        LoopSpec(
            name=str(item["name"]),
            config=Path(item["config"]),
            env_file=Path(item["env_file"]) if item.get("env_file") else None,
            enabled=bool(item.get("enabled", False)),
        )
        for item in raw.get("loops", [])
    )
    return _validate(
        EngineConfig(
            loops=loops,
            api_port=int(raw.get("api_port", defaults.api_port)),
            mcp_port=int(raw.get("mcp_port", defaults.mcp_port)),
            state_dir=Path(raw.get("state_dir", defaults.state_dir)),
        )
    )


def _write(path: Path, config: EngineConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_to_dict(config), indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_engine_config(path: Path) -> EngineConfig:
    """Read the config, creating the default file (both loops disabled) when missing."""
    if not path.exists():
        config = _default_config()
        _write(path, config)
        return config
    return _from_dict(json.loads(path.read_text(encoding="utf-8")))


def save_loop_enabled(path: Path, name: str, enabled: bool) -> EngineConfig:
    config = load_engine_config(path)
    if name not in {loop.name for loop in config.loops}:
        raise ValueError(f"unknown loop {name!r}")
    updated = replace(
        config,
        loops=tuple(
            replace(loop, enabled=enabled) if loop.name == name else loop for loop in config.loops
        ),
    )
    _write(path, updated)
    return updated


def read_env_file(path: Path) -> dict[str, str]:
    """Parse `KEY=value` lines. `#` comments and blanks are skipped; no shell expansion."""
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        key = key.strip()
        if key:
            values[key] = value.strip()
    return values
