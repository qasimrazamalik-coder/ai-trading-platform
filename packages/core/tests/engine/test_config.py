from __future__ import annotations

import json
from pathlib import Path

import pytest

from quant_os_core.engine.config import (
    EngineConfig,
    LoopSpec,
    load_engine_config,
    read_env_file,
    save_loop_enabled,
)
from quant_os_core.engine.secret_files import ensure_secret


def test_default_config_created_with_both_loops_disabled(tmp_path: Path) -> None:
    path = tmp_path / "state" / "engine.json"
    config = load_engine_config(path)
    assert path.exists()
    assert [loop.name for loop in config.loops] == ["halal", "core"]
    assert all(loop.enabled is False for loop in config.loops)
    halal, core = config.loops
    assert halal.config == Path("examples/paper.json")
    assert halal.env_file == Path("state/secrets/halal.env")
    assert core.config == Path("examples/paper_core.json")
    assert core.env_file == Path("state/secrets/core.env")
    assert (config.api_port, config.mcp_port, config.state_dir) == (8765, 8766, Path("state"))
    assert load_engine_config(path) == config


def test_loop_names_must_be_unique_and_slug(tmp_path: Path) -> None:
    path = tmp_path / "engine.json"
    base = {"config": "a.json", "env_file": None, "enabled": False}
    path.write_text(json.dumps({"loops": [{"name": "Halal Loop", **base}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="slug"):
        load_engine_config(path)
    dup = [{"name": "halal", **base}, {"name": "halal", **base}]
    path.write_text(json.dumps({"loops": dup}), encoding="utf-8")
    with pytest.raises(ValueError, match="unique"):
        load_engine_config(path)


def test_save_loop_enabled_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "engine.json"
    load_engine_config(path)
    updated = save_loop_enabled(path, "core", True)
    assert isinstance(updated, EngineConfig)
    assert [loop.enabled for loop in updated.loops] == [False, True]
    assert load_engine_config(path) == updated
    with pytest.raises(ValueError, match="unknown loop"):
        save_loop_enabled(path, "nope", True)


def test_loop_spec_is_frozen() -> None:
    spec = LoopSpec(name="x", config=Path("a"), env_file=None, enabled=False)
    with pytest.raises(AttributeError):
        spec.enabled = True  # type: ignore[misc]


def test_read_env_file_ignores_comments_and_blank(tmp_path: Path) -> None:
    env = tmp_path / "x.env"
    env.write_text(
        "# comment\n\nKEY=value\nTOKEN = a=b$HOME \nBAD LINE\n  # indented\n", encoding="utf-8"
    )
    assert read_env_file(env) == {"KEY": "value", "TOKEN": "a=b$HOME"}
    assert read_env_file(tmp_path / "missing.env") == {}


def test_ensure_secret_is_stable(tmp_path: Path) -> None:
    path = tmp_path / "secrets" / "engine.env"
    first = ensure_secret(path, "ENGINE_TOKEN")
    assert len(first) >= 32
    assert ensure_secret(path, "ENGINE_TOKEN") == first
    other = ensure_secret(path, "OTHER")
    assert other != first
    assert read_env_file(path) == {"ENGINE_TOKEN": first, "OTHER": other}
