"""Write the agent roster and recorded cycles as JSON for the static web demo (GitHub Pages).

Three paper cycles (trending, choppy, crash; seed 7) keep the champion across cycles, then one
live-mode cycle shows the refusal (no live executor yet; owner decision 2026-12-02).

Usage: python scripts/export_agents.py apps/web/agents.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from quant_os_core.agentos import Budget, ChiefOrchestrator, contract

SCENARIOS = ("trending", "choppy", "crash")
SEED = 7


def build() -> dict[str, object]:
    chief = ChiefOrchestrator(budget=Budget(max_cycles=4, max_backtests=4))
    reports = chief.run_cycles(SCENARIOS, SEED, "paper")
    reports.append(chief.run_cycle(SCENARIOS[0], SEED, "live"))
    return contract(reports)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: export_agents.py OUTPUT.json", file=sys.stderr)
        return 2
    Path(argv[1]).write_text(json.dumps(build(), separators=(",", ":")) + "\n", "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
