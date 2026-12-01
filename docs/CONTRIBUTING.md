# Contributing

## Required quality gates

- `ruff check .`
- `mypy packages/core/src apps/api/src`
- `pytest`

## Rules

- No strategy may call a broker directly.
- No floats in future money/accounting implementations.
- No hidden global mutable state.
- No untyped public APIs in the financial core.
- Add regression tests for every fixed bug.
- Keep modules cohesive; do not create catch-all `utils.py` files.

## Adding a technique to the model zoo

1. Read `GUARDRAILS.md` and `AGENTS.md`. No model, agent or tool may size, approve or send an
   order; techniques only propose, rank, filter or tune.
2. Pick a `planned` entry in `quant_os_core/zoo/catalog.py`, or open an issue proposing a new
   one with the paper or book it comes from.
3. Reimplement from the source. Permissive projects (MIT, Apache-2.0) may be credited; never
   paste code from GPL, LGPL or Commons-Clause projects (for example Freqtrade,
   NautilusTrader, vectorbt).
4. Test on synthetic data with known answers, fixed seeds and no network calls. New modules
   need full coverage; CI fails below 94% overall. Money stays `Decimal`.
5. Mark the catalog entry `_done(...)` with its module, add a `CHANGELOG.md` entry and, for a
   paper or book, a `docs_site/reading_list.py` entry. Regenerate `docs/READING_LIST.md`:
   `python -c "from quant_os_core.docs_site.build import reading_list_markdown as m; open('docs/READING_LIST.md','w',encoding='utf-8').write(m())"`.
6. Run the checks below plus `npm --prefix apps/web test` if you touched the web terminal,
   then open a pull request that says what the technique is for and how the tests show it
   works.

The published contributor page is generated from the same steps:
`python -m quant_os_core.docs_site.build site`.
