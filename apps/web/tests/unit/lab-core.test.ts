import { describe, expect, it } from "vitest";
import {
  DEFAULT_PARAMS,
  costLabel,
  drawdown,
  equityRange,
  gridKey,
  linePath,
  percent,
  pickResult,
  rebalanceLabel,
  type LabGrid,
  type LabResult,
  type LabRun
} from "../../src/lab-core";

const run = (allocator: string, equity: number[]): LabRun => ({
  allocator,
  sharpe: 1,
  max_drawdown: -0.1,
  total_return: (equity.at(-1) ?? 1) - 1,
  turnover: 2,
  final_weights: [0.5, 0.5],
  equity
});

const result = (scenario: "trending" | "choppy" | "crash"): LabResult => ({
  params: { scenario, cost_bps: 10, rebalance_every: 21, seed: 7 },
  strategies: ["A", "B"],
  periods: 504,
  runs: [run("Kelly", [1, 1.1, 1.2])],
  best: "Kelly",
  drift_points: [],
  drawdown_risk: { "q0.05": 0.05, "q0.5": 0.1, "q0.95": 0.2 }
});

describe("grid lookup", () => {
  it("keys results by scenario, cost and rebalance", () => {
    expect(gridKey(DEFAULT_PARAMS)).toBe("trending|10|21");
  });

  it("picks the precomputed result or explains what is missing", () => {
    const grid: LabGrid = {
      scenarios: { trending: "t", choppy: "c", crash: "x" },
      costs_bps: [10],
      rebalance_days: [21],
      allocators: ["Kelly"],
      results: { "trending|10|21": result("trending") }
    };
    expect(pickResult(grid, DEFAULT_PARAMS).best).toBe("Kelly");
    expect(() => pickResult(grid, { ...DEFAULT_PARAMS, scenario: "crash" })).toThrow(
      /no precomputed result for crash\|10\|21/
    );
  });
});

describe("chart geometry", () => {
  it("pads the equity range and handles flat or empty input", () => {
    const [lo, hi] = equityRange([run("a", [1, 2])]);
    expect(lo).toBeLessThan(1);
    expect(hi).toBeGreaterThan(2);
    expect(equityRange([run("flat", [1, 1])])).toEqual([0.95, 1.05]);
    expect(equityRange([])).toEqual([0.9, 1.1]);
  });

  it("maps the first point to the left edge and higher values upward", () => {
    const box = { width: 100, height: 100, pad: 10 };
    const path = linePath([0, 1], [0, 1], box);
    expect(path).toBe("M10.0,90.0 L90.0,10.0");
    expect(linePath([], [0, 1], box)).toBe("");
    expect(linePath([0.5], [0, 1], box)).toBe("M10.0,50.0");
  });
});

describe("labels", () => {
  it("formats returns, drawdowns, costs and schedules for people", () => {
    expect(percent(0.1234)).toBe("+12.3%");
    expect(percent(-0.05)).toBe("-5.0%");
    expect(percent(0)).toBe("0.0%");
    expect(drawdown(-0.147)).toBe("14.7%");
    expect(costLabel(0)).toBe("No costs");
    expect(costLabel(30)).toBe("30 bps");
    expect(rebalanceLabel(5)).toBe("Weekly");
    expect(rebalanceLabel(21)).toBe("Monthly");
    expect(rebalanceLabel(10)).toBe("Every 10 days");
  });
});
