"""The self-improving research desk (docs/AGENT_ORG.md).

Code agents that run the research loop around the existing trading engine:

* :mod:`.ledger` - hypothesis ledger (memory, dedup, trial and rewrite counters, holdout seal)
* :mod:`.curator` - URL allowlist and prompt-injection quarantine for fetched sources
* :mod:`.spec` - strategy spec schema, template coder, smoke test, static import guard
* :mod:`.breaker` - repeatable screen and one-shot sealed-holdout final
* :mod:`.critic` - loss clustering and budgeted, risk-narrowing rewrites
* :mod:`.orchestrator` - schedule, router, admission and daily budgets
* :mod:`.reporter` - morning report and weekly scorecard through the alert sinks
* :mod:`.traders` - regime switcher (macro) and execution timer (micro)

Nothing in this package can size, approve or send an order. Every plan still goes through
the entry pipeline (Shariah gate, protections, governor, council, risk engine).
"""
