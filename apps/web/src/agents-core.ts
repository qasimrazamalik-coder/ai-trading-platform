// Pure helpers for the agents view: data contract, constellation layout, timing and easing.
// No DOM and no three.js, so vitest can cover them directly.

export type Permission = "read" | "propose" | "operate";
export type EventKind =
  | "task"
  | "result"
  | "proposal"
  | "veto"
  | "approve"
  | "switch"
  | "tick"
  | "refuse"
  | "budget";

export interface AgentInfo {
  readonly id: string;
  readonly name: string;
  readonly team: string;
  readonly role: string;
  readonly permission: Permission;
  readonly parent: string | null;
  readonly description: string;
}

export interface AgentEvent {
  readonly seq: number;
  readonly t_ms: number;
  readonly agent: string;
  readonly kind: EventKind;
  readonly summary: string;
  readonly detail: Readonly<Record<string, unknown>>;
}

export interface AgentCycle {
  readonly cycle: number;
  readonly scenario: string;
  readonly mode: "paper" | "live";
  readonly champion_before: string;
  readonly champion_after: string;
  readonly decision: string;
  readonly equity: readonly number[];
  readonly events: readonly AgentEvent[];
}

export interface AgentsData {
  readonly roster: readonly AgentInfo[];
  readonly cycles: readonly AgentCycle[];
}

export interface Point3 {
  readonly x: number;
  readonly y: number;
  readonly z: number;
}

/** Chief at the centre, team leads on a ring, each lead's agents on a smaller ring around it. */
export function layoutConstellation(roster: readonly AgentInfo[]): Map<string, Point3> {
  const positions = new Map<string, Point3>();
  const root = roster.find((a) => a.parent === null);
  if (!root) return positions;
  positions.set(root.id, { x: 0, y: 0, z: 0 });
  const leads = roster.filter((a) => a.parent === root.id);
  leads.forEach((lead, i) => {
    const angle = (i / Math.max(leads.length, 1)) * Math.PI * 2 + Math.PI / 2;
    const leadPos = { x: Math.cos(angle) * 3.2, y: Math.sin(angle) * 1.6, z: Math.sin(angle) * 0.6 };
    positions.set(lead.id, leadPos);
    const children = roster.filter((a) => a.parent === lead.id);
    children.forEach((child, j) => {
      const spread = Math.PI * 0.9;
      const start = angle - spread / 2;
      const a = children.length === 1 ? angle : start + (j / (children.length - 1)) * spread;
      positions.set(child.id, {
        x: leadPos.x + Math.cos(a) * 1.9,
        y: leadPos.y + Math.sin(a) * 1.3,
        z: leadPos.z + Math.cos(a * 2) * 0.5
      });
    });
  });
  // Anything not reached (a deeper level) sits near its parent so it is never lost.
  for (const agent of roster) {
    if (positions.has(agent.id)) continue;
    const parent = agent.parent ? positions.get(agent.parent) : undefined;
    positions.set(agent.id, parent ? { x: parent.x + 0.8, y: parent.y - 0.8, z: parent.z } : { x: 0, y: -3, z: 0 });
  }
  return positions;
}

/** Links from every agent to its parent: the routes pulses travel along. */
export function links(roster: readonly AgentInfo[]): [string, string][] {
  const ids = new Set(roster.map((a) => a.id));
  return roster
    .filter((a): a is AgentInfo & { parent: string } => a.parent !== null && ids.has(a.parent))
    .map((a) => [a.id, a.parent]);
}

/** Path from an agent up to the root, used to send a pulse up the chain of command. */
export function chainToRoot(roster: readonly AgentInfo[], id: string): string[] {
  const byId = new Map(roster.map((a) => [a.id, a]));
  const chain: string[] = [];
  let current = byId.get(id);
  const seen = new Set<string>();
  while (current && !seen.has(current.id)) {
    seen.add(current.id);
    chain.push(current.id);
    current = current.parent ? byId.get(current.parent) : undefined;
  }
  return chain;
}

/** Spread events evenly over ``totalSeconds`` while keeping their order (seq). */
export function playbackTimes(events: readonly AgentEvent[], totalSeconds: number): number[] {
  if (events.length === 0) return [];
  const sorted = [...events].sort((a, b) => a.seq - b.seq);
  const step = events.length > 1 ? totalSeconds / (events.length - 1) : 0;
  return sorted.map((_, i) => Number((i * step).toFixed(4)));
}

/** Cubic-bezier easing as a function of progress, matching CSS ``cubic-bezier()``. */
export function cubicBezier(x1: number, y1: number, x2: number, y2: number): (t: number) => number {
  const sample = (a1: number, a2: number, t: number) =>
    ((1 - 3 * a2 + 3 * a1) * t + (3 * a2 - 6 * a1)) * t * t + 3 * a1 * t;
  const slope = (a1: number, a2: number, t: number) =>
    3 * (1 - 3 * a2 + 3 * a1) * t * t + 2 * (3 * a2 - 6 * a1) * t + 3 * a1;
  return (x: number) => {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    let t = x;
    for (let i = 0; i < 8; i++) {
      const err = sample(x1, x2, t) - x;
      const d = slope(x1, x2, t);
      if (Math.abs(err) < 1e-6 || Math.abs(d) < 1e-6) break;
      t -= err / d;
    }
    t = Math.min(1, Math.max(0, t));
    return sample(y1, y2, t);
  };
}

// The codebase's motion tokens (Emil Kowalski's strong curves).
export const EASE_OUT = cubicBezier(0.23, 1, 0.32, 1);
export const EASE_IN_OUT = cubicBezier(0.77, 0, 0.175, 1);

export const KIND_LABEL: Record<EventKind, string> = {
  task: "Task",
  result: "Result",
  proposal: "Proposal",
  veto: "Veto",
  approve: "Approved",
  switch: "Strategy switched",
  tick: "Paper tick",
  refuse: "Refused",
  budget: "Budget"
};

export const TEAM_COLOR: Record<string, string> = {
  command: "#edf2f7",
  research: "#60a5fa",
  trading: "#6ee7b7"
};

export function teamColor(team: string): string {
  return TEAM_COLOR[team] ?? "#c4b5fd";
}

/** Sparkline path for the equity chart, scaled into a width x height box. */
export function sparkPath(values: readonly number[], width: number, height: number, pad = 4): string {
  if (values.length < 2) return "";
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const span = hi - lo || 1;
  const step = (width - pad * 2) / (values.length - 1);
  return values
    .map((v, i) => {
      const x = pad + i * step;
      const y = pad + (height - pad * 2) * (1 - (v - lo) / span);
      return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}
