"""Dashboard in unrestricted mode: the banner, short positions and the leverage label."""

import json
import re
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from quant_os_core.agents.exits import OpenPosition
from quant_os_core.agents.trade_plan import TradePlan
from quant_os_core.ops import i18n
from quant_os_core.ops.dashboard import snapshot
from quant_os_core.ops.dashboard_page import PAGE
from quant_os_core.ops.state import StateStore

T0 = datetime(2026, 11, 24, 15, tzinfo=UTC)
BANNER = "Unrestricted \u2014 not halal, paper only"


def _plan(direction: str) -> TradePlan:
    short = direction == "short"
    return TradePlan(
        symbol="SPY",
        direction=direction,  # type: ignore[arg-type]
        entry_price=Decimal("100"),
        profit_target=Decimal("94" if short else "110"),
        stop_loss=Decimal("103" if short else "95"),
        invalidation_condition="close back through the stop",
        confidence=Decimal("0.6"),
        justification="test",
    )


def test_banner_shown_in_unrestricted() -> None:
    assert i18n.EN["banner_unrestricted"] == BANNER
    assert 'id="banner"' in PAGE and "hidden" in PAGE.split('id="banner"')[1][:80]
    # the page shows it for this mode and no other
    assert re.search(r'banner"\)\.hidden=s\.shariah_mode!=="unrestricted"', PAGE)


def test_banner_text_in_every_language() -> None:
    for lang in i18n.LANGUAGES:
        assert i18n.STRINGS[lang]["banner_unrestricted"].strip()


def test_banner_absent_in_halal(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "trading.db")
    assert snapshot(store)["shariah_mode"] == "halal"  # the page hides the banner for this
    assert 'banner").hidden=s.shariah_mode!=="unrestricted"' in PAGE


def test_snapshot_reports_unrestricted_mode(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "trading.unrestricted.db")
    store.set_value("shariah_mode", "unrestricted")
    assert snapshot(store)["shariah_mode"] == "unrestricted"


def test_short_position_renders_as_short(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "trading.unrestricted.db")
    short = OpenPosition(_plan("short"), Decimal("5"), T0)
    short.highest = Decimal("97")  # for a short this is the lowest low seen
    store.save_position(short, "equity")
    row = json.loads(json.dumps(snapshot(store), default=str))["positions"][0]
    assert row["direction"] == "short"
    assert row["extreme"] == "97"
    assert row["extreme_kind"] == "low"


def test_long_position_still_renders_as_long(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "trading.db")
    long_ = OpenPosition(_plan("long"), Decimal("5"), T0)
    long_.highest = Decimal("104")
    store.save_position(long_, "equity")
    row = snapshot(store)["positions"][0]
    assert row["direction"] == "long"
    assert row["extreme"] == "104" and row["extreme_kind"] == "high"


def test_positions_table_shows_the_side_and_the_labelled_extreme() -> None:
    assert '"th_side"' in PAGE and "p.direction" in PAGE and "p.extreme" in PAGE
    assert i18n.EN["side_short"] == "Short" and i18n.EN["side_long"] == "Long"
    assert i18n.EN["extreme_low"] != i18n.EN["extreme_high"]


def test_leverage_setting_has_a_label_in_every_language() -> None:
    for lang in i18n.LANGUAGES:
        assert i18n.STRINGS[lang]["s_unrestricted.max_leverage"].strip()
    assert i18n.EN["s_unrestricted.max_leverage"] != i18n.EN["s_max_leverage"]


def test_guide_note_is_true_in_every_mode() -> None:
    en = i18n.EN["note_guide"]
    assert "blocked on live in every mode" in en
    assert "only unrestricted mode (not halal)" in en
    for lang in i18n.LANGUAGES:
        assert i18n.STRINGS[lang]["note_guide"] != "", lang


def test_kpi_mode_names_unrestricted_not_halal() -> None:
    assert '"mode_"+md' in PAGE and i18n.EN["mode_unrestricted"] == "Unrestricted (not halal)"


def _luminance(hex_colour: str) -> float:
    channels = [int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def test_banner_text_meets_wcag_aa_contrast_in_both_themes() -> None:
    assert "nav p.banner{background:var(--banner);color:#fff" in PAGE
    light, dark = re.findall(r"--banner:(#[0-9a-fA-F]{6})", PAGE)[:2]
    dark_block = PAGE.split("prefers-color-scheme:dark")[1].split("}}")[0]
    assert f"--banner:{dark}" in dark_block
    for background in (light, dark):
        ratio = (1.0 + 0.05) / (_luminance(background) + 0.05)  # white text
        assert ratio >= 4.5, (background, ratio)
