"""Generate the static documentation site published next to the web terminal on GitHub Pages.

Usage: python -m quant_os_core.docs_site.build OUT_DIR [--base-url URL]

Writes ``index.html`` (what the platform is, quick start, FAQ), ``reading-list.html``,
``contributing.html``, a shared stylesheet, plus the search and answer-engine files:
``sitemap.xml``, ``robots.txt``, ``llms.txt`` and ``llms-full.txt``. Every page carries a
canonical URL, Open Graph tags and schema.org JSON-LD (SoftwareSourceCode, FAQPage, ItemList,
BreadcrumbList). Pure standard library; content comes from the zoo catalog and the reading
list so the site cannot drift from the code.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from html import escape
from pathlib import Path

from quant_os_core.docs_site.reading_list import READING_LIST, Reference, by_topic
from quant_os_core.zoo import catalog, summary

DEFAULT_BASE_URL = "https://qasimrazamalik-coder.github.io/ai-trading-platform"
REPO_URL = "https://github.com/qasimrazamalik-coder/ai-trading-platform"
SITE_NAME = "Quant OS"
TAGLINE = "Open-source research platform for halal and conventional quantitative trading"

FAQ: tuple[tuple[str, str], ...] = (
    (
        "What is Quant OS?",
        "Quant OS is an open-source Python platform for researching, backtesting and paper "
        "trading systematic strategies. It bundles classical quant methods, machine learning, "
        "deep learning and reinforcement learning behind one model zoo, and every technique "
        "has to beat the current champion out of sample before it can trade.",
    ),
    (
        "Is it halal?",
        "The default mode is halal: spot ownership only, no interest, margin, short selling, "
        "futures or options, and every share and token passes a Shariah screen based on AAOIFI "
        "Standard 21. A conventional mode skips the screens, and an unrestricted mode for "
        "backtesting, paper trading and research allows every instrument. It is not a fatwa; "
        "ask a qualified scholar.",
    ),
    (
        "Can it trade with real money?",
        "It ships in paper mode. Live trading needs a two-key interlock (production mode plus "
        "a written risk acknowledgement), and the not-halal unrestricted mode needs a third key. "
        "Language models and research tools can never size, approve or send an order.",
    ),
    (
        "Which models are included?",
        "Kalman and particle filters, wavelets, copulas, quantile regression, conformal "
        "intervals, drift detectors, gradient boosting, Temporal Fusion Transformer, TimesNet, "
        "N-HiTS, DeepAR, KAN, mixtures of experts, graph networks, DeepLOB, PPO, SAC, TD3, "
        "model-based and multi-agent RL, neuro-evolution and more. The live model zoo lists "
        "each one with the module that holds it.",
    ),
    (
        "Does it make money?",
        "No software can promise that. The platform is built to stop you fooling yourself: "
        "walk-forward tests, a sealed holdout, the deflated Sharpe ratio, realistic costs and "
        "a Bonferroni bar on automated alpha search. Past or simulated results do not predict "
        "future results, and trading can lose all capital.",
    ),
    (
        "How do I contribute a new model?",
        "Add the module with tests at full coverage, register it in the zoo catalog, add a "
        "changelog entry and open a pull request. Reimplement ideas from papers; never paste "
        "code from GPL or other copyleft projects.",
    ),
)

QUICKSTART = """python -m venv .venv
.venv/bin/activate            # Windows: .venv\\Scripts\\activate
pip install -e '.[dev,ml,dl]'
pytest -q
python scripts/export_lab.py apps/web/lab.json
python -m http.server 8080 --directory apps/web"""


@dataclass(frozen=True, slots=True)
class Page:
    path: str
    title: str
    description: str
    body: str
    json_ld: Sequence[Mapping[str, object]]


def _url(base: str, path: str) -> str:
    return f"{base.rstrip('/')}/{path}" if path else f"{base.rstrip('/')}/"


def _ld(data: Mapping[str, object]) -> str:
    # "</" cannot appear inside a script element; escape it so content can never close it.
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return f'<script type="application/ld+json">{text}</script>'


def _breadcrumbs(base: str, trail: Sequence[tuple[str, str]]) -> dict[str, object]:
    return {
        "@context": "https://schema.org",
        "@type": "BreadcrumbList",
        "itemListElement": [
            {"@type": "ListItem", "position": i + 1, "name": name, "item": _url(base, path)}
            for i, (name, path) in enumerate(trail)
        ],
    }


NAV = (
    ("Overview", "docs/"),
    ("Reading list", "docs/reading-list.html"),
    ("Contribute", "docs/contributing.html"),
)


def _layout(page: Page, base: str) -> str:
    canonical = _url(base, page.path)
    nav = "".join(
        f'<a href="{escape(_url(base, href))}"'
        f"{' aria-current="page"' if href == page.path else ''}>{escape(name)}</a>"
        for name, href in NAV
    )
    scripts = "".join(_ld(item) for item in page.json_ld)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(page.title)}</title>
<meta name="description" content="{escape(page.description)}">
<link rel="canonical" href="{escape(canonical)}">
<meta property="og:type" content="website">
<meta property="og:site_name" content="{SITE_NAME}">
<meta property="og:title" content="{escape(page.title)}">
<meta property="og:description" content="{escape(page.description)}">
<meta property="og:url" content="{escape(canonical)}">
<meta name="twitter:card" content="summary">
<meta name="theme-color" content="#07090d">
<link rel="stylesheet" href="{escape(_url(base, "docs/docs.css"))}">
{scripts}
</head>
<body>
<a class="skip" href="#main">Skip to content</a>
<header class="top"><a class="brand" href="{escape(_url(base, "docs/"))}">{SITE_NAME}</a>
<nav aria-label="Documentation">{nav}
<a href="{escape(_url(base, ""))}">Open the terminal</a></nav></header>
<main id="main">
{page.body}
</main>
<footer>Research and paper-trading software. Not financial advice and not a fatwa. Past or
simulated results do not predict future results. <a href="{REPO_URL}">Source on GitHub</a>
(Apache-2.0).</footer>
</body>
</html>
"""


_ACRONYMS = {"ml": "ML", "rl": "RL", "dl": "DL"}


def family_label(family: str) -> str:
    """``classical_ml`` -> ``Classical ML``: sentence case that keeps acronyms upper case."""
    words = [_ACRONYMS.get(w, w) for w in family.split("_")]
    first = words[0] if words[0].isupper() else words[0].capitalize()
    return " ".join([first, *words[1:]])


def _family_rows() -> str:
    info = summary()
    built: dict[str, int] = {}
    for entry in catalog(status="implemented"):
        built[entry.family] = built.get(entry.family, 0) + 1
    rows = "".join(
        f"<tr><td>{escape(family_label(family))}</td>"
        f'<td class="num">{built.get(family, 0)}</td><td class="num">{total}</td></tr>'
        for family, total in sorted(info["families"].items(), key=lambda kv: -kv[1])
    )
    return (
        "<table><caption>Techniques in the model zoo, built and listed, by family</caption>"
        '<tr><th>Family</th><th class="num">Built</th><th class="num">Listed</th></tr>'
        f"{rows}</table>"
    )


def _index(base: str) -> Page:
    info = summary()
    faq_html = "".join(
        f"<details><summary>{escape(q)}</summary><p>{escape(a)}</p></details>" for q, a in FAQ
    )
    body = f"""
<section class="hero">
<h1>Research trading strategies without fooling yourself.</h1>
<p class="lede">{SITE_NAME} is an open-source Python platform with {info["implemented"]} quant,
machine-learning and reinforcement-learning techniques behind one model zoo. Each one has to
beat the current champion out of sample, after costs, before it is allowed near a trade.</p>
<p class="actions"><a class="primary" href="{escape(_url(base, ""))}">
Try the terminal and strategy lab</a>
<a href="{REPO_URL}">Read the code</a></p>
</section>
<section>
<h2>What you can research</h2>
{_family_rows()}
<p>The terminal's Model zoo view lists every technique with the module that implements it.</p>
</section>
<section>
<h2>Start in five minutes</h2>
<p>Python 3.12 or newer. The <code>ml</code> and <code>dl</code> extras add gradient boosting
and PyTorch.</p>
<pre><code>{escape(QUICKSTART)}</code></pre>
</section>
<section>
<h2>Three trading modes</h2>
<dl>
<dt>Halal (default)</dt><dd>Spot ownership only; Shariah screens on every buy; no interest,
margin, shorting or derivatives.</dd>
<dt>Conventional</dt><dd>Screens off; still spot only, no margin or shorting.</dd>
<dt>Unrestricted</dt><dd>Every instrument for backtests, paper trading and research; live use
needs a third key.</dd>
</dl>
<p>The full limits are in <a href="{REPO_URL}/blob/main/GUARDRAILS.md">GUARDRAILS.md</a>.</p>
</section>
<section>
<h2>Questions</h2>
{faq_html}
</section>
"""
    software = {
        "@context": "https://schema.org",
        "@type": "SoftwareSourceCode",
        "name": SITE_NAME,
        "description": TAGLINE,
        "codeRepository": REPO_URL,
        "programmingLanguage": ["Python", "TypeScript"],
        "license": "https://www.apache.org/licenses/LICENSE-2.0",
        "url": _url(base, "docs/"),
        "keywords": "quantitative trading, halal investing, machine learning, reinforcement "
        "learning, backtesting, model zoo",
    }
    faq = {
        "@context": "https://schema.org",
        "@type": "FAQPage",
        "mainEntity": [
            {"@type": "Question", "name": q, "acceptedAnswer": {"@type": "Answer", "text": a}}
            for q, a in FAQ
        ],
    }
    return Page(
        "docs/",
        f"{SITE_NAME}: {TAGLINE}",
        "Open-source Python platform for halal and conventional quant research: model zoo, "
        "strategy lab, walk-forward validation and paper trading.",
        body,
        (software, faq, _breadcrumbs(base, [("Overview", "docs/")])),
    )


def _ref_html(ref: Reference) -> str:
    meta = f"{escape(ref.authors)}, {ref.year}"
    if ref.licence:
        meta += f" · licence {escape(ref.licence)}"
    used = f'<p class="used">Used in <code>{escape(ref.used_in)}</code></p>' if ref.used_in else ""
    return (
        f'<li><p class="ref-title">{escape(ref.title)}</p><p class="meta">{meta}</p>'
        f"<p>{escape(ref.why)}</p>{used}</li>"
    )


def _reading(base: str) -> Page:
    sections = "".join(
        f'<section><h2>{escape(topic)}</h2><ul class="refs">'
        + "".join(_ref_html(r) for r in refs)
        + "</ul></section>"
        for topic, refs in by_topic().items()
        if refs
    )
    body = f"""
<section class="hero small"><h1>Reading list</h1>
<p class="lede">The books, papers and open-source projects behind the platform, each with the
module that puts the idea to work. Copyleft projects are listed for their ideas only; their
code is never copied.</p></section>
{sections}
"""
    types = {"book": "Book", "paper": "ScholarlyArticle", "project": "SoftwareSourceCode"}
    items = {
        "@context": "https://schema.org",
        "@type": "ItemList",
        "name": f"{SITE_NAME} reading list",
        "itemListElement": [
            {
                "@type": "ListItem",
                "position": i + 1,
                "item": {
                    "@type": types[ref.kind],
                    "name": ref.title,
                    "author": ref.authors,
                    "datePublished": str(ref.year),
                },
            }
            for i, ref in enumerate(READING_LIST)
        ],
    }
    return Page(
        "docs/reading-list.html",
        f"Reading list for quantitative trading and ML | {SITE_NAME}",
        "Books, papers and open-source projects on quant trading, machine learning, deep "
        "learning, reinforcement learning, market microstructure and Islamic finance.",
        body,
        (
            items,
            _breadcrumbs(base, [("Overview", "docs/"), ("Reading list", "docs/reading-list.html")]),
        ),
    )


CONTRIBUTING_STEPS: tuple[tuple[str, str], ...] = (
    (
        "Read the limits first",
        "GUARDRAILS.md and AGENTS.md set what code may and may not do. "
        "No model, agent or tool may size, approve or send an order.",
    ),
    (
        "Pick a technique",
        "Choose a planned entry in the model zoo, or propose a new one in an "
        "issue with the paper or book it comes from.",
    ),
    (
        "Write it from the source",
        "Reimplement from the paper. Permissive projects may be "
        "credited; never paste code from GPL, LGPL or Commons-Clause projects.",
    ),
    (
        "Test it honestly",
        "Tests use synthetic data with known answers, fixed seeds and no network. "
        "New modules need full coverage; CI fails below 94% overall.",
    ),
    (
        "Register and document",
        "Add a catalog entry in quant_os_core/zoo/catalog.py, a CHANGELOG "
        "entry and, for a paper, a reading-list entry.",
    ),
    (
        "Open a pull request",
        "Run pytest, ruff check and mypy. Describe what the technique is "
        "for and how the tests show it works.",
    ),
)


def _contributing(base: str) -> Page:
    steps = "".join(
        f"<li><h3>{escape(title)}</h3><p>{escape(text)}</p></li>"
        for title, text in CONTRIBUTING_STEPS
    )
    planned = "".join(
        f'<li>{escape(e.name)} <span class="meta">phase {e.phase}</span></li>'
        for e in catalog(status="planned")
    )
    body = f"""
<section class="hero small"><h1>Contribute a technique</h1>
<p class="lede">Contributions that add a model, a data source or a better test are welcome.
These steps keep the platform honest and its licence clean.</p></section>
<section><h2>From idea to merged pull request</h2><ol class="steps">{steps}</ol></section>
<section><h2>Open items</h2><ul>{planned}</ul></section>
<section><h2>Checks before you push</h2>
<pre><code>pytest -q
ruff check .
cd packages/core &amp;&amp; mypy src
npm --prefix apps/web test</code></pre></section>
"""
    howto = {
        "@context": "https://schema.org",
        "@type": "HowTo",
        "name": f"Contribute a technique to {SITE_NAME}",
        "step": [
            {"@type": "HowToStep", "position": i + 1, "name": t, "text": x}
            for i, (t, x) in enumerate(CONTRIBUTING_STEPS)
        ],
    }
    return Page(
        "docs/contributing.html",
        f"Contribute a model or data source | {SITE_NAME}",
        "How to add a quant, ML or RL technique to the open-source model zoo: tests, catalog "
        "entry, licences and pull request checks.",
        body,
        (
            howto,
            _breadcrumbs(base, [("Overview", "docs/"), ("Contribute", "docs/contributing.html")]),
        ),
    )


CSS = """:root{color-scheme:dark;--bg:#07090d;--surface:#0d1117;--line:#1d2632;--muted:#8a96a6;
--text:#edf2f7;--accent:#6ee7b7;--accent-2:#60a5fa;font-family:Inter,ui-sans-serif,system-ui,
-apple-system,"Segoe UI",sans-serif}*{box-sizing:border-box}body{margin:0;background:var(--bg);
color:var(--text);line-height:1.6;font-size:16px}a{color:var(--accent-2)}a:focus-visible,
summary:focus-visible{outline:2px solid var(--accent-2);outline-offset:2px}.skip{position:absolute;
left:-999px}.skip:focus{left:16px;top:8px;background:var(--surface);padding:6px 10px}
.top{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;
padding:16px 24px;border-bottom:1px solid var(--line)}.brand{color:var(--text);font-weight:750;
text-decoration:none}nav{display:flex;gap:16px;flex-wrap:wrap}nav a{color:var(--muted);
text-decoration:none;font-size:14px}nav a:hover,nav a[aria-current=page]{color:var(--text)}
main{max-width:72ch;margin:0 auto;padding:24px 20px 56px}section{margin:40px 0}
.hero{margin-top:32px}.hero h1{font-size:clamp(28px,5vw,44px);line-height:1.15;
letter-spacing:-.03em;margin:0 0 16px}.hero.small h1{font-size:clamp(26px,4vw,34px)}
.lede{color:#c9d3df;font-size:18px}.actions{display:flex;gap:16px;flex-wrap:wrap;align-items:center}
.primary{background:var(--accent);color:#04120d;padding:10px 16px;border-radius:8px;
text-decoration:none;font-weight:650}h2{font-size:22px;letter-spacing:-.01em;margin:0 0 12px}
h3{font-size:16px;margin:0 0 4px}table{width:100%;border-collapse:collapse;font-size:15px}
caption{text-align:left;color:var(--muted);font-size:14px;padding-bottom:8px}th,td{padding:6px 8px;
border-bottom:1px solid var(--line);text-align:left}.num{text-align:right;
font-variant-numeric:tabular-nums}pre{background:var(--surface);border:1px solid var(--line);
border-radius:8px;padding:14px;overflow-x:auto;font-size:14px}code{font-family:ui-monospace,
SFMono-Regular,Consolas,monospace;font-size:.92em}dt{font-weight:650;margin-top:12px}
dd{margin:2px 0 0;
color:#c9d3df}details{border-bottom:1px solid var(--line);padding:12px 0}summary{cursor:pointer;
font-weight:600}.refs{list-style:none;padding:0}.refs li{padding:12px 0;border-bottom:1px solid
var(--line)}.refs p{margin:2px 0}.ref-title{font-weight:650}.meta,.used{color:var(--muted);
font-size:14px}.steps{padding-left:20px}.steps li{margin-bottom:14px}footer{max-width:72ch;
margin:0 auto;padding:24px 20px 40px;color:var(--muted);font-size:14px;border-top:1px solid
var(--line)}@media (max-width:480px){.top{padding:12px 16px}main{padding:16px 16px 40px}}
"""


def _sitemap(base: str, pages: Sequence[Page], today: date) -> str:
    urls = [_url(base, ""), *(_url(base, p.path) for p in pages)]
    body = "".join(
        f"<url><loc>{escape(u)}</loc><lastmod>{today.isoformat()}</lastmod></url>" for u in urls
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{body}</urlset>\n'
    )


def _llms(base: str) -> str:
    info = summary()
    lines = [
        f"# {SITE_NAME}",
        "",
        f"> {TAGLINE}. Python research, backtesting and paper-trading platform with "
        f"{info['implemented']} implemented techniques in a model zoo, halal-by-default "
        "guardrails, and a browser terminal with a strategy lab.",
        "",
        "Key facts: paper trading by default; live trading needs a two-key interlock; language "
        "models and research tools cannot size, approve or send orders; not financial advice.",
        "",
        "## Docs",
        f"- [Overview and FAQ]({_url(base, 'docs/')}): what it is, quick start, trading modes",
        f"- [Reading list]({_url(base, 'docs/reading-list.html')}): books, papers, projects",
        f"- [Contributing]({_url(base, 'docs/contributing.html')}): add a technique",
        f"- [Full text for language models]({_url(base, 'llms-full.txt')})",
        "",
        "## Live",
        f"- [Terminal, model zoo and strategy lab]({_url(base, '')})",
        f"- [Model zoo data]({_url(base, 'zoo.json')})",
        "",
        "## Source",
        f"- [Repository]({REPO_URL})",
        f"- [Guardrails]({REPO_URL}/blob/main/GUARDRAILS.md)",
    ]
    return "\n".join(lines) + "\n"


def _llms_full(base: str) -> str:
    parts = [_llms(base), "## FAQ", ""]
    for q, a in FAQ:
        parts += [f"### {q}", a, ""]
    parts += ["## Model zoo", ""]
    for entry in catalog():
        where = entry.module or f"planned, phase {entry.phase}"
        parts.append(f"- {entry.name} ({entry.family.replace('_', ' ')}): {where}")
    parts += ["", "## Reading list", ""]
    for ref in READING_LIST:
        parts.append(f"- {ref.title} ({ref.authors}, {ref.year}): {ref.why}")
    return "\n".join(parts) + "\n"


def reading_list_markdown() -> str:
    """The reading list as Markdown for docs/READING_LIST.md (kept in sync by a test)."""
    out = ["# Reading list", "", "Generated from `quant_os_core/docs_site/reading_list.py`.", ""]
    for topic, refs in [(t, r) for t, r in by_topic().items() if r]:
        out += [f"## {topic}", ""]
        for ref in refs:
            extra = f" Licence: {ref.licence}." if ref.licence else ""
            used = f" Used in `{ref.used_in}`." if ref.used_in else ""
            out.append(f"- **{ref.title}**, {ref.authors} ({ref.year}). {ref.why}{used}{extra}")
        out.append("")
    return "\n".join(out)


def build_site(base_url: str = DEFAULT_BASE_URL, today: date | None = None) -> dict[str, str]:
    """Every generated file, keyed by its path relative to the site root."""
    if not base_url.startswith(("https://", "http://")):
        raise ValueError("base_url must be an absolute http(s) URL")
    base = base_url.rstrip("/")
    pages = [_index(base), _reading(base), _contributing(base)]
    files = {("docs/index.html" if p.path == "docs/" else p.path): _layout(p, base) for p in pages}
    files["docs/docs.css"] = CSS
    files["sitemap.xml"] = _sitemap(base, pages, today or date.today())
    files["robots.txt"] = f"User-agent: *\nAllow: /\nSitemap: {_url(base, 'sitemap.xml')}\n"
    files["llms.txt"] = _llms(base)
    files["llms-full.txt"] = _llms_full(base)
    return files


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args = parser.parse_args(argv)
    for rel, content in build_site(args.base_url).items():
        target = args.out_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
