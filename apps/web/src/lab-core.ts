// Pure helpers for the Strategy lab: no DOM, so vitest can test them directly.

export type LabScenario = "trending" | "choppy" | "crash";

export interface LabParams {
  readonly scenario: LabScenario;
  readonly cost_bps: number;
  readonly rebalance_every: number;
}

export interface LabRun {
  readonly allocator: string;
  readonly sharpe: number;
  readonly max_drawdown: number;
  readonly total_return: number;
  readonly turnover: number;
  readonly final_weights: readonly number[];
  readonly equity: readonly number[];
}

export interface LabResult {
  readonly params: LabParams & { readonly seed: number };
  readonly strategies: readonly string[];
  readonly periods: number;
  readonly runs: readonly LabRun[];
  readonly best: string;
  readonly drift_points: readonly number[];
  readonly drawdown_risk: Readonly<Record<string, number>>;
}

export interface LabGrid {
  readonly scenarios: Readonly<Record<LabScenario, string>>;
  readonly costs_bps: readonly number[];
  readonly rebalance_days: readonly number[];
  readonly allocators: readonly string[];
  readonly results: Readonly<Record<string, LabResult>>;
}

export const DEFAULT_PARAMS: LabParams = { scenario: "trending", cost_bps: 10, rebalance_every: 21 };

export function gridKey(params: LabParams): string {
  return `${params.scenario}|${params.cost_bps}|${params.rebalance_every}`;
}

export function pickResult(grid: LabGrid, params: LabParams): LabResult {
  const result = grid.results[gridKey(params)];
  if (!result) throw new Error(`no precomputed result for ${gridKey(params)}`);
  return result;
}

export interface ChartBox {
  readonly width: number;
  readonly height: number;
  readonly pad: number;
}

export function equityRange(runs: readonly LabRun[]): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const run of runs) {
    for (const value of run.equity) {
      if (value < lo) lo = value;
      if (value > hi) hi = value;
    }
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [0.9, 1.1];
  if (hi - lo < 1e-9) return [lo - 0.05, hi + 0.05];
  const margin = (hi - lo) * 0.06;
  return [lo - margin, hi + margin];
}

/** SVG path for one equity curve inside ``box``, scaled to ``range``. */
export function linePath(values: readonly number[], range: [number, number], box: ChartBox): string {
  if (values.length === 0) return "";
  const [lo, hi] = range;
  const innerW = box.width - box.pad * 2;
  const innerH = box.height - box.pad * 2;
  const step = values.length > 1 ? innerW / (values.length - 1) : 0;
  return values
    .map((value, i) => {
      const x = box.pad + i * step;
      const y = box.pad + innerH * (1 - (value - lo) / (hi - lo));
      return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

export function percent(value: number, digits = 1): string {
  const sign = value > 0 ? "+" : "";
  return `${sign}${(value * 100).toFixed(digits)}%`;
}

export function drawdown(value: number, digits = 1): string {
  return `${(Math.abs(value) * 100).toFixed(digits)}%`;
}

export function costLabel(bps: number): string {
  return bps === 0 ? "No costs" : `${bps} bps`;
}

export function rebalanceLabel(days: number): string {
  return days === 5 ? "Weekly" : days === 21 ? "Monthly" : `Every ${days} days`;
}
