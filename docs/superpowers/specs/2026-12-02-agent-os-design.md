# Agent OS: orchestrated agents for backtesting, strategy changes and paper trading

Date: 2026-12-02. Owner request: agents that backtest, trade and change strategies, organised
as sub-agents under orchestrators, shown in a dynamic frontend (three.js, GSAP, charts).
Owner decision: **paper now, live-ready** (no live broker adapter in this change).

## Intent

One visible chain of command for automated work: a chief orchestrator runs a research team
and a trading team every cycle, every step is audited, and the browser shows the chain
working in real time.

## Constraints (GUARDRAILS, AGENTS.md)

- No agent sizes, approves or sends an order. Agents read, propose or operate.
- A strategy change takes effect only by beating the champion out of sample (existing gate).
- The operator may tick the paper loop. Live mode needs the two-key interlock (rule 17) and
  a live executor, which does not exist yet; asking for live returns a refusal event.

## Approaches considered

1. **LLM agents in charge** (an LLM decides each step). Flexible but non-deterministic and
   against rule 14 for anything beyond proposals.
2. **Deterministic agents with an LLM-free orchestrator** (chosen). Reproducible, testable,
   auditable; LLM analysts can still plug in later as proposal sources.
3. **Reuse the desk orchestrator only.** It schedules research but has no trading team, no
   permissions model and no event stream for the UI.

## Design

`quant_os_core.agentos`:

- `core`: `Permission` (read, propose, operate), `AgentSpec`, `AgentEvent`, `EventLog`
  (append-only, JSONL-exportable), `Budget`.
- `agents`: `BacktestAgent` (lab walk-forward), `ResearchAgent` (alpha discovery on a
  synthetic panel), `StrategistAgent` (champion vs challengers, writes a `Proposal`),
  `RiskAgent` (vetoes proposals whose drawdown risk exceeds a limit), `OperatorAgent`
  (ticks the paper executor; refuses live unless the interlock holds and a live executor
  exists).
- `executor`: `Executor` protocol, `PaperExecutor`, `executor_for(mode)`; a live executor is
  a drop-in later.
- `orchestrator`: `ChiefOrchestrator` with `ResearchTeam` and `TradingTeam` sub-orchestrators;
  `run_cycle(scenario, seed)` returns a `CycleReport`.
- API: `GET /agents`, `POST /agents/cycle`, `GET /agents/events`.
- `scripts/export_agents.py` writes `agents.json` (three recorded cycles) for the static demo.

## Data contract (`agents.json` and the API)

```json
{
  "roster": [{"id": "chief", "name": "Chief orchestrator", "team": "command",
              "role": "orchestrator", "permission": "operate", "parent": null,
              "description": "..."}],
  "cycles": [{
    "cycle": 1, "scenario": "trending", "mode": "paper",
    "champion_before": "Risk parity", "champion_after": "Fractional Kelly",
    "decision": "switched", "equity": [1.0, 1.01],
    "events": [{"seq": 1, "t_ms": 0, "agent": "backtest", "kind": "task",
                "summary": "Backtest five allocators on a trending market", "detail": {}}]
  }]
}
```

Event `kind` is one of `task`, `result`, `proposal`, `veto`, `approve`, `switch`, `tick`,
`refuse`, `budget`.

## Frontend

- Vite bundles `src/dashboard.ts` to `dist/dashboard.js`; the agents view is a lazy chunk so
  three.js and GSAP load only when opened.
- Agents view: a three.js constellation (chief in the centre, team hubs, sub-agents around
  them) with GSAP-animated pulses along the links replaying each cycle's events, a timeline
  that highlights in step, and an equity chart that draws itself in.
- Reduced motion: static scene, no pulses. No WebGL: an SVG constellation instead.

## Left to the builder

Visual details within the existing tokens; agent thresholds documented in code.
