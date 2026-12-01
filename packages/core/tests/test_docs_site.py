from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

import pytest

from quant_os_core.docs_site.build import (
    DEFAULT_BASE_URL,
    FAQ,
    build_site,
    main,
    reading_list_markdown,
)
from quant_os_core.docs_site.reading_list import READING_LIST, TOPICS, by_topic

BASE = "https://example.org/qos"
REPO_ROOT = Path(__file__).resolve().parents[3]


class _Collector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []
        self.ld: list[str] = []
        self.meta: dict[str, str] = {}
        self.canonical = ""
        self.h1 = 0
        self._in_ld = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: v or "" for k, v in attrs}
        if tag == "a":
            self.links.append(a.get("href", ""))
        if tag == "script" and a.get("type") == "application/ld+json":
            self._in_ld = True
        if tag == "meta":
            key = a.get("name") or a.get("property")
            if key:
                self.meta[key] = a.get("content", "")
        if tag == "link" and a.get("rel") == "canonical":
            self.canonical = a.get("href", "")
        if tag == "h1":
            self.h1 += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._in_ld = False

    def handle_data(self, data: str) -> None:
        if self._in_ld:
            self.ld.append(data)


@pytest.fixture(scope="module")
def site() -> dict[str, str]:
    return build_site(BASE, today=date(2026, 12, 2))


def _parse(html: str) -> _Collector:
    collector = _Collector()
    collector.feed(html)
    return collector


def test_every_page_has_seo_basics(site: dict[str, str]) -> None:
    pages = [p for p in site if p.endswith(".html")]
    assert set(pages) == {"docs/index.html", "docs/reading-list.html", "docs/contributing.html"}
    descriptions = set()
    for path in pages:
        page = _parse(site[path])
        assert page.h1 == 1, path
        assert page.canonical.startswith(BASE + "/docs/"), path
        assert 50 <= len(page.meta["description"]) <= 170, path
        assert page.meta["og:url"] == page.canonical
        descriptions.add(page.meta["description"])
        assert '<html lang="en">' in site[path]
    assert len(descriptions) == len(pages)


def test_structured_data_is_valid_json_ld(site: dict[str, str]) -> None:
    types: set[str] = set()
    for path in [p for p in site if p.endswith(".html")]:
        for block in _parse(site[path]).ld:
            data = json.loads(block.replace("<\\/", "</"))
            assert data["@context"] == "https://schema.org"
            types.add(data["@type"])
    assert {"SoftwareSourceCode", "FAQPage", "ItemList", "BreadcrumbList", "HowTo"} <= types
    faq = next(
        json.loads(b)
        for b in _parse(site["docs/index.html"]).ld
        if json.loads(b)["@type"] == "FAQPage"
    )
    assert len(faq["mainEntity"]) == len(FAQ)


def test_internal_links_resolve(site: dict[str, str]) -> None:
    known = {f"{BASE}/{path}" for path in site} | {f"{BASE}/docs/", f"{BASE}/"}
    for path in [p for p in site if p.endswith(".html")]:
        for href in _parse(site[path]).links:
            if href.startswith(BASE):
                assert href in known, (path, href)
            elif href.startswith("#"):
                assert href == "#main"
            else:
                assert href.startswith("https://github.com/"), (path, href)


def test_sitemap_robots_and_llms(site: dict[str, str]) -> None:
    root = ET.fromstring(site["sitemap.xml"])
    ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    locs = [loc.text for loc in root.findall("s:url/s:loc", ns)]
    assert f"{BASE}/" in locs and f"{BASE}/docs/reading-list.html" in locs
    assert all(lm.text == "2026-12-02" for lm in root.findall("s:url/s:lastmod", ns))
    assert f"Sitemap: {BASE}/sitemap.xml" in site["robots.txt"]
    assert site["llms.txt"].startswith("# Quant OS\n\n> ")
    assert re.search(r"\[Reading list\]\(" + re.escape(BASE), site["llms.txt"])
    full = site["llms-full.txt"]
    assert "## Model zoo" in full and "## Reading list" in full and FAQ[0][0] in full


def test_content_is_escaped(monkeypatch: pytest.MonkeyPatch) -> None:
    from quant_os_core.docs_site import build as builder
    from quant_os_core.docs_site.reading_list import Reference

    evil = Reference(
        "book", "Foundations", "<script>alert(1)</script>", "A & B", 2020, "x</script>"
    )
    monkeypatch.setattr(builder, "READING_LIST", (evil,))
    monkeypatch.setattr(builder, "by_topic", lambda: {"Foundations": [evil]})
    page = builder.build_site(BASE)["docs/reading-list.html"]
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "x</script>" not in page.split("</head>")[0]


def test_reading_list_is_well_formed() -> None:
    titles = [r.title for r in READING_LIST]
    assert len(titles) == len(set(titles))
    assert all(r.topic in TOPICS for r in READING_LIST)
    assert all(1900 < r.year <= 2026 for r in READING_LIST)
    assert all(r.licence for r in READING_LIST if r.kind == "project")
    grouped = by_topic()
    assert list(grouped) == list(TOPICS)
    for refs in grouped.values():
        kinds = [r.kind == "project" for r in refs]
        assert kinds == sorted(kinds)  # literature before projects


def test_used_in_modules_exist() -> None:
    import importlib

    for ref in READING_LIST:
        if ref.used_in:
            importlib.import_module(ref.used_in)


def test_committed_markdown_matches_the_data() -> None:
    committed = (REPO_ROOT / "docs" / "READING_LIST.md").read_text(encoding="utf-8")
    assert committed == reading_list_markdown()


def test_cli_writes_files(tmp_path: Path) -> None:
    assert main([str(tmp_path), "--base-url", BASE]) == 0
    assert (tmp_path / "docs" / "index.html").is_file()
    assert (tmp_path / "llms.txt").is_file()
    assert DEFAULT_BASE_URL.startswith("https://")


def test_rejects_relative_base_url() -> None:
    with pytest.raises(ValueError, match="absolute"):
        build_site("example.org")


def test_family_labels_keep_acronyms() -> None:
    from quant_os_core.docs_site.build import family_label

    assert family_label("classical_ml") == "Classical ML"
    assert family_label("reinforcement_learning") == "Reinforcement learning"
    assert family_label("ml") == "ML"
