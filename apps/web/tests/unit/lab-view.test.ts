import { describe, expect, it, vi } from "vitest";
import type { LabGrid, LabParams, LabResult } from "../../src/lab-core";
import { renderLab } from "../../src/lab";

function makeResult(params: LabParams, best: string): LabResult {
  return {
    params: { ...params, seed: 7 },
    strategies: ["Trend", "Carry"],
    periods: 504,
    runs: [
      {
        allocator: best,
        sharpe: 1.2,
        max_drawdown: -0.12,
        total_return: 0.3,
        turnover: 3.4,
        final_weights: [0.6, 0.3],
        equity: [1, 1.1, 1.3]
      },
      {
        allocator: "Risk parity",
        sharpe: 0.4,
        max_drawdown: -0.08,
        total_return: -0.02,
        turnover: 1.1,
        final_weights: [0.5, 0.5],
        equity: [1, 0.99, 0.98]
      }
    ],
    best,
    drift_points: [100],
    drawdown_risk: { "q0.05": 0.06, "q0.5": 0.11, "q0.95": 0.2 }
  };
}

const grid: LabGrid = {
  scenarios: { trending: "Trends.", choppy: "Switches.", crash: "A crash." },
  costs_bps: [0, 10],
  rebalance_days: [5, 21],
  allocators: ["Kelly", "Risk parity"],
  results: { "trending|10|21": makeResult({ scenario: "trending", cost_bps: 10, rebalance_every: 21 }, "Kelly") }
};

const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

describe("renderLab", () => {
  it("renders the default scenario from the grid", () => {
    const root = renderLab(grid, vi.fn(), false);
    expect(root.querySelector(".lab-main h2")?.textContent).toBe(
      "Trending market, 10 bps, monthly rebalancing"
    );
    expect(root.querySelectorAll(".lab-line")).toHaveLength(2);
    expect(root.querySelectorAll(".lab-table tr")).toHaveLength(3);
    expect(root.querySelector(".lab-line-best")?.getAttribute("data-allocator")).toBe("Kelly");
    expect(root.querySelector(".lab-source")?.textContent).toContain("precomputed");
    expect(root.querySelector(".lab-risk .lab-note")?.textContent).toContain("changed 1 time");
  });

  it("asks the source again when a control changes and marks the choice", async () => {
    const source = vi.fn(async (params: LabParams) => makeResult(params, "Thompson"));
    const root = renderLab(grid, source, true);
    const crash = root.querySelector<HTMLButtonElement>('[aria-label="Market"] [data-value="crash"]');
    crash?.click();
    await flush();
    expect(source).toHaveBeenCalledWith({ scenario: "crash", cost_bps: 10, rebalance_every: 21 });
    expect(root.querySelector(".lab-main h2")?.textContent).toContain("Crash market");
    expect(root.querySelector('[data-value="crash"]')?.getAttribute("aria-checked")).toBe("true");
    expect(root.querySelector(".lab-source")?.textContent).toContain("local engine");
  });

  it("shows a clear message when a combination cannot be run", async () => {
    const source = vi.fn(async () => {
      throw new Error("engine offline");
    });
    const root = renderLab(grid, source, true);
    root.querySelector<HTMLButtonElement>('[aria-label="Trading costs"] [data-value="0"]')?.click();
    await flush();
    expect(root.querySelector(".lab-main h2")?.textContent).toBe("This combination could not be run");
    expect(root.querySelector(".lab-summary")?.textContent).toBe("engine offline");
  });
});
