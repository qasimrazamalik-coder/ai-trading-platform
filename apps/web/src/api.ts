import { fallbackTerminalState } from "./demo.js";
import type { AgentsData } from "./agents-core.js";
import { pickResult, type LabGrid, type LabParams, type LabResult } from "./lab-core.js";
import type {
  PaperOrderCommand,
  PaperOrderResponse,
  TerminalState,
  ZooResponse
} from "./types.js";

const API_BASE = document.documentElement.dataset.apiBase ?? "http://127.0.0.1:8000";
/** The terminal calls the engine API only when the page opts in with data-api="on";
 * otherwise (static demo, GitHub Pages) it stays offline and makes no network errors. */
export const API_ENABLED = document.documentElement.dataset.api === "on";

export interface LoadResult<T> {
  readonly data: T;
  readonly source: "api" | "offline-demo";
}

export async function loadTerminalState(): Promise<LoadResult<TerminalState>> {
  if (!API_ENABLED) return { data: fallbackTerminalState, source: "offline-demo" };
  try {
    const response = await fetch(`${API_BASE}/terminal/demo-state`, {
      headers: { Accept: "application/json" }
    });
    if (!response.ok) throw new Error(`terminal API returned ${response.status}`);
    const data = (await response.json()) as TerminalState;
    return { data, source: "api" };
  } catch {
    return { data: fallbackTerminalState, source: "offline-demo" };
  }
}

export async function loadHealth(): Promise<boolean> {
  if (!API_ENABLED) return false;
  try {
    const response = await fetch(`${API_BASE}/health`, { headers: { Accept: "application/json" } });
    if (!response.ok) return false;
    const data = (await response.json()) as { status?: string };
    return data.status === "ok";
  } catch {
    return false;
  }
}

export async function submitPaperOrder(
  command: PaperOrderCommand
): Promise<PaperOrderResponse> {
  const response = await fetch(`${API_BASE}/paper/orders`, {
    method: "POST",
    headers: {
      Accept: "application/json",
      "Content-Type": "application/json"
    },
    body: JSON.stringify(command)
  });
  if (!response.ok) {
    const detail = (await response.json().catch(() => ({}))) as { detail?: unknown };
    const message = typeof detail.detail === "string" ? detail.detail : `HTTP ${response.status}`;
    throw new Error(`paper order rejected: ${message}`);
  }
  return (await response.json()) as PaperOrderResponse;
}

async function fetchZoo(url: string): Promise<ZooResponse | null> {
  try {
    const response = await fetch(url, { headers: { Accept: "application/json" } });
    if (!response.ok) return null;
    return (await response.json()) as ZooResponse;
  } catch {
    return null;
  }
}

/** Live API first; the static demo (GitHub Pages) ships a zoo.json snapshot instead. */
export async function loadZoo(): Promise<ZooResponse | null> {
  const live = API_ENABLED ? await fetchZoo(`${API_BASE}/zoo`) : null;
  return live ?? (await fetchZoo("./zoo.json"));
}

export interface LabData {
  readonly grid: LabGrid;
  readonly source: (params: LabParams) => Promise<LabResult>;
  readonly live: boolean;
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T | null> {
  try {
    const response = await fetch(url, { headers: { Accept: "application/json" }, ...init });
    if (!response.ok) return null;
    return (await response.json()) as T;
  } catch {
    return null;
  }
}

/** Precomputed grid always; the live engine too when the API answers. */
export async function loadLab(): Promise<LabData | null> {
  const grid = await fetchJson<LabGrid>("./lab.json");
  if (!grid) return null;
  const probe = API_ENABLED ? await fetchJson<unknown>(`${API_BASE}/lab/scenarios`) : null;
  if (!probe) {
    return { grid, live: false, source: async (params) => pickResult(grid, params) };
  }
  const source = async (params: LabParams): Promise<LabResult> => {
    const result = await fetchJson<LabResult>(`${API_BASE}/lab/run`, {
      method: "POST",
      headers: { Accept: "application/json", "Content-Type": "application/json" },
      body: JSON.stringify(params)
    });
    return result ?? pickResult(grid, params);
  };
  return { grid, live: true, source };
}

/** Agents cycles: the live engine when enabled, otherwise the recorded demo (agents.json). */
export async function loadAgents(): Promise<AgentsData | null> {
  if (API_ENABLED) {
    const live = await fetchJson<AgentsData>(`${API_BASE}/agents/cycle`, {
      method: "POST",
      headers: { Accept: "application/json", "Content-Type": "application/json" },
      body: JSON.stringify({ scenario: "trending", seed: 7, cycles: 3, mode: "paper" })
    });
    if (live) return live;
  }
  return fetchJson<AgentsData>("./agents.json");
}
