import { describe, expect, it, vi } from "vitest";
import type { AgentsData } from "../../src/agents-core";

vi.mock("../../src/agents-scene", () => ({ webglAvailable: () => false, createConstellation: vi.fn() }));

const data: AgentsData = {
  roster: [
    { id: "chief", name: "Chief orchestrator", team: "command", role: "orchestrator", permission: "operate", parent: null, description: "" },
    { id: "research_lead", name: "Research lead", team: "research", role: "orchestrator", permission: "propose", parent: "chief", description: "" },
    { id: "strategist", name: "Strategist", team: "research", role: "agent", permission: "propose", parent: "research_lead", description: "" }
  ],
  cycles: [
    {
      cycle: 1,
      scenario: "trending",
      mode: "paper",
      champion_before: "Risk parity",
      champion_after: "Fractional Kelly",
      decision: "switched",
      equity: [1, 1.05, 1.1],
      events: [
        { seq: 1, t_ms: 0, agent: "strategist", kind: "proposal", summary: "Switch to Fractional Kelly", detail: {} },
        { seq: 2, t_ms: 5, agent: "chief", kind: "switch", summary: "Fractional Kelly takes over", detail: {} }
      ]
    },
    {
      cycle: 2,
      scenario: "crash",
      mode: "live",
      champion_before: "Fractional Kelly",
      champion_after: "Fractional Kelly",
      decision: "refused",
      equity: [1, 0.98],
      events: [{ seq: 1, t_ms: 0, agent: "chief", kind: "refuse", summary: "Live trading is not available", detail: {} }]
    }
  ]
};

const frame = () => new Promise((resolve) => setTimeout(resolve, 30));

describe("renderAgents", () => {
  it("falls back to an SVG constellation and lists the cycle timeline", async () => {
    const { renderAgents } = await import("../../src/agents-view");
    const { root, dispose } = renderAgents(data);
    document.body.append(root);
    await frame();
    expect(root.querySelector(".agents-svg")).not.toBeNull();
    expect(root.querySelectorAll(".agents-svg circle")).toHaveLength(3);
    expect(root.querySelectorAll(".agents-step")).toHaveLength(2);
    expect(root.querySelector(".agents-decision h3")?.textContent).toBe("Strategy switched");
    expect(root.querySelector(".agents-step.is-current")?.textContent).toContain("Fractional Kelly takes over");
    dispose();
    root.remove();
  });

  it("switches cycles and explains a refused live run", async () => {
    const { renderAgents } = await import("../../src/agents-view");
    const { root } = renderAgents(data);
    document.body.append(root);
    await frame();
    const live = root.querySelectorAll<HTMLButtonElement>(".agents-cycles button")[1];
    expect(live?.textContent).toBe("Live?");
    live?.click();
    expect(live?.getAttribute("aria-checked")).toBe("true");
    expect(root.querySelector(".agents-decision h3")?.textContent).toBe("Live run refused");
    expect(root.querySelector(".agents-step.kind-refuse")).not.toBeNull();
    root.querySelector<HTMLButtonElement>(".agents-replay")?.click();
    expect(root.querySelectorAll(".agents-step")).toHaveLength(1);
    root.remove();
  });
});
