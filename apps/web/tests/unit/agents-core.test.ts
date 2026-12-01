import { describe, expect, it } from "vitest";
import {
  EASE_IN_OUT,
  EASE_OUT,
  chainToRoot,
  cubicBezier,
  layoutConstellation,
  links,
  playbackTimes,
  sparkPath,
  teamColor,
  type AgentEvent,
  type AgentInfo
} from "../../src/agents-core";

const agent = (id: string, parent: string | null, team = "research", role = "agent"): AgentInfo => ({
  id,
  name: id,
  team,
  role,
  permission: "read",
  parent,
  description: ""
});

const roster: AgentInfo[] = [
  agent("chief", null, "command", "orchestrator"),
  agent("research_lead", "chief", "research", "orchestrator"),
  agent("trading_lead", "chief", "trading", "orchestrator"),
  agent("backtest", "research_lead"),
  agent("strategist", "research_lead"),
  agent("operator", "trading_lead", "trading"),
  agent("orphan_child", "operator", "trading")
];

const ev = (seq: number, agentId: string): AgentEvent => ({
  seq,
  t_ms: seq * 10,
  agent: agentId,
  kind: "task",
  summary: "",
  detail: {}
});

describe("constellation layout", () => {
  it("puts the root at the origin and gives every agent a position", () => {
    const pos = layoutConstellation(roster);
    expect(pos.get("chief")).toEqual({ x: 0, y: 0, z: 0 });
    expect(pos.size).toBe(roster.length);
    const lead = pos.get("research_lead");
    const child = pos.get("backtest");
    expect(lead && child && Math.hypot(child.x - lead.x, child.y - lead.y)).toBeGreaterThan(1);
  });

  it("handles an empty or rootless roster", () => {
    expect(layoutConstellation([]).size).toBe(0);
    expect(layoutConstellation([agent("a", "missing")]).size).toBe(0);
  });

  it("links agents to parents and walks the chain to the root", () => {
    expect(links(roster)).toContainEqual(["backtest", "research_lead"]);
    expect(links([agent("x", "ghost")])).toEqual([]);
    expect(chainToRoot(roster, "backtest")).toEqual(["backtest", "research_lead", "chief"]);
    expect(chainToRoot(roster, "nobody")).toEqual([]);
  });
});

describe("timing and easing", () => {
  it("spreads events over the playback window in seq order", () => {
    expect(playbackTimes([ev(2, "a"), ev(1, "b"), ev(3, "c")], 4)).toEqual([0, 2, 4]);
    expect(playbackTimes([ev(1, "a")], 4)).toEqual([0]);
    expect(playbackTimes([], 4)).toEqual([]);
  });

  it("matches CSS cubic-bezier endpoints and shape", () => {
    const linear = cubicBezier(0, 0, 1, 1);
    expect(linear(0.5)).toBeCloseTo(0.5, 3);
    expect(EASE_OUT(0)).toBe(0);
    expect(EASE_OUT(1)).toBe(1);
    expect(EASE_OUT(0.2)).toBeGreaterThan(0.5); // strong ease-out front-loads progress
    expect(EASE_IN_OUT(0.5)).toBeGreaterThan(0.4);
    expect(EASE_IN_OUT(0.5)).toBeLessThan(0.7);
    expect(EASE_IN_OUT(0.1)).toBeLessThan(0.05);
    expect(cubicBezier(0, 0, 0, 0)(0.5)).toBeGreaterThan(0);
  });
});

describe("drawing helpers", () => {
  it("builds a sparkline path and a team colour", () => {
    expect(sparkPath([1, 2], 100, 50, 0)).toBe("M0.0,50.0 L100.0,0.0");
    expect(sparkPath([1], 100, 50)).toBe("");
    expect(sparkPath([1, 1], 100, 50, 0)).toBe("M0.0,50.0 L100.0,50.0");
    expect(teamColor("trading")).toBe("#6ee7b7");
    expect(teamColor("unknown")).toBe("#c4b5fd");
  });
});
