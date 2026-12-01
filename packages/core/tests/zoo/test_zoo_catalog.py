from __future__ import annotations

import importlib

import pytest

from quant_os_core.zoo import CATALOG, catalog, summary
from quant_os_core.zoo.catalog import FAMILIES


def test_keys_are_unique_and_families_known() -> None:
    keys = [entry.key for entry in CATALOG]
    assert len(keys) == len(set(keys))
    assert all(entry.family in FAMILIES for entry in CATALOG)


def test_every_implemented_entry_points_at_a_real_module() -> None:
    for entry in catalog(status="implemented"):
        assert entry.module is not None
        importlib.import_module(entry.module)


def test_planned_entries_carry_a_phase_and_no_module() -> None:
    for entry in catalog(status="planned"):
        assert entry.module is None
        assert 2 <= entry.phase <= 8


def test_filters_and_summary_agree() -> None:
    info = summary()
    assert info["total"] == len(CATALOG)
    assert info["implemented"] == len(catalog(status="implemented"))
    assert info["planned"] == len(catalog(status="planned"))
    assert len(catalog(family="state_space")) == 2
    assert catalog(family="state_space")[0].to_dict()["key"] == "kalman"


def test_unknown_family_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown family"):
        catalog(family="astrology")
