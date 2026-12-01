import {
  DEFAULT_PARAMS,
  costLabel,
  drawdown,
  equityRange,
  linePath,
  percent,
  pickResult,
  rebalanceLabel,
  type ChartBox,
  type LabGrid,
  type LabParams,
  type LabResult,
  type LabScenario
} from "./lab-core.js";

const SVG_NS = "http://www.w3.org/2000/svg";
const SERIES = ["#6ee7b7", "#60a5fa", "#fbbf24", "#c4b5fd", "#fb7185"];
const BOX: ChartBox = { width: 720, height: 300, pad: 18 };
const SCENARIO_NAMES: Record<LabScenario, string> = {
  trending: "Trending",
  choppy: "Choppy",
  crash: "Crash"
};

export type LabSource = (params: LabParams) => Promise<LabResult>;

function el<K extends keyof HTMLElementTagNameMap>(tag: K, className?: string, text?: string) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function segmented<T extends string | number>(
  label: string,
  options: readonly T[],
  current: T,
  name: (value: T) => string,
  onPick: (value: T) => void
): HTMLElement {
  const group = el("div", "lab-control");
  group.setAttribute("role", "radiogroup");
  group.setAttribute("aria-label", label);
  group.append(el("span", "lab-control-label", label));
  const row = el("div", "lab-segments");
  for (const option of options) {
    const button = el("button", "lab-segment", name(option));
    button.type = "button";
    button.setAttribute("role", "radio");
    button.setAttribute("aria-checked", String(option === current));
    button.dataset.value = String(option);
    button.addEventListener("click", () => onPick(option));
    row.append(button);
  }
  group.append(row);
  return group;
}

function chart(result: LabResult): SVGSVGElement {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${BOX.width} ${BOX.height}`);
  svg.setAttribute("class", "lab-chart");
  svg.setAttribute("role", "img");
  svg.setAttribute(
    "aria-label",
    `Growth of 1 under each allocator; best is ${result.best} at ${percent(result.runs[0]?.total_return ?? 0)}`
  );
  const range = equityRange(result.runs);
  const baseline = document.createElementNS(SVG_NS, "line");
  const innerH = BOX.height - BOX.pad * 2;
  const y1 = BOX.pad + innerH * (1 - (1 - range[0]) / (range[1] - range[0]));
  baseline.setAttribute("x1", String(BOX.pad));
  baseline.setAttribute("x2", String(BOX.width - BOX.pad));
  baseline.setAttribute("y1", y1.toFixed(1));
  baseline.setAttribute("y2", y1.toFixed(1));
  baseline.setAttribute("class", "lab-baseline");
  svg.append(baseline);
  // Draw the best run last so it sits on top.
  [...result.runs].reverse().forEach((run, reversedIndex) => {
    const index = result.runs.length - 1 - reversedIndex;
    const path = document.createElementNS(SVG_NS, "path");
    path.setAttribute("d", linePath(run.equity, range, BOX));
    path.setAttribute("class", index === 0 ? "lab-line lab-line-best" : "lab-line");
    path.setAttribute("stroke", SERIES[index % SERIES.length] ?? "#6ee7b7");
    path.dataset.allocator = run.allocator;
    svg.append(path);
  });
  return svg;
}

function ranking(result: LabResult): HTMLElement {
  const table = el("table", "lab-table");
  const caption = el("caption", undefined, "Out-of-sample results, ranked by Sharpe ratio");
  table.append(caption);
  const head = el("tr");
  ["Allocator", "Return", "Sharpe", "Worst drawdown", "Turnover"].forEach((label) =>
    head.append(el("th", undefined, label))
  );
  table.append(head);
  result.runs.forEach((run, index) => {
    const row = el("tr", index === 0 ? "lab-best" : undefined);
    const name = el("td");
    const swatch = el("span", "lab-swatch");
    swatch.style.background = SERIES[index % SERIES.length] ?? "#6ee7b7";
    name.append(swatch, document.createTextNode(run.allocator));
    row.append(
      name,
      el("td", run.total_return >= 0 ? "num up" : "num down", percent(run.total_return)),
      el("td", "num", run.sharpe.toFixed(2)),
      el("td", "num", drawdown(run.max_drawdown)),
      el("td", "num", run.turnover.toFixed(1))
    );
    table.append(row);
  });
  return table;
}

function weights(result: LabResult): HTMLElement {
  const best = result.runs[0];
  const box = el("div", "lab-weights");
  if (!best) return box;
  box.append(el("h3", undefined, `${best.allocator} ends holding`));
  const cash = Math.max(0, 1 - best.final_weights.reduce((a, b) => a + b, 0));
  const parts: [string, number][] = [
    ...result.strategies.map((name, i): [string, number] => [name, best.final_weights[i] ?? 0]),
    ["Cash", cash]
  ];
  for (const [name, weight] of parts) {
    const row = el("div", "lab-weight-row");
    const bar = el("span", "lab-weight-bar");
    bar.style.setProperty("--w", `${Math.round(weight * 100)}%`);
    row.append(el("span", "lab-weight-name", name), bar, el("span", "num", `${(weight * 100).toFixed(0)}%`));
    box.append(row);
  }
  return box;
}

function risk(result: LabResult): HTMLElement {
  const box = el("div", "lab-risk");
  const q = result.drawdown_risk;
  box.append(el("h3", undefined, "How bad could it get?"));
  box.append(
    el(
      "p",
      undefined,
      `Reshuffling ${result.best}'s returns 300 times, the worst drawdown was usually ` +
        `${drawdown(q["q0.5"] ?? 0)}, and 1 run in 20 went past ${drawdown(q["q0.95"] ?? 0)}.`
    )
  );
  const track = el("div", "lab-band");
  const lo = Math.min(1, q["q0.05"] ?? 0);
  const hi = Math.min(1, q["q0.95"] ?? 0);
  track.style.setProperty("--lo", `${(lo * 100).toFixed(1)}%`);
  track.style.setProperty("--hi", `${(hi * 100).toFixed(1)}%`);
  track.setAttribute("aria-hidden", "true");
  box.append(track);
  const drift = result.drift_points.length;
  box.append(
    el(
      "p",
      "lab-note",
      drift === 0
        ? "No change in behaviour was detected in the winner's returns."
        : `Its behaviour changed ${drift} time${drift === 1 ? "" : "s"} during the test; re-check before trusting it.`
    )
  );
  return box;
}

export function renderLab(grid: LabGrid, source: LabSource, live: boolean): HTMLElement {
  const root = el("div", "lab");
  const controls = el("section", "panel lab-controls");
  const main = el("section", "panel lab-main");
  const side = el("div", "lab-side");
  root.append(controls, main, side);

  let params: LabParams = DEFAULT_PARAMS;
  let request = 0;

  const draw = (result: LabResult): void => {
    main.replaceChildren(
      el("h2", undefined, `${SCENARIO_NAMES[result.params.scenario]} market, ${costLabel(result.params.cost_bps).toLowerCase()}, ${rebalanceLabel(result.params.rebalance_every).toLowerCase()} rebalancing`),
      el("p", "lab-summary", `${result.best} did best: ${percent(result.runs[0]?.total_return ?? 0)} over ${Math.round(result.periods / 252)} years after costs.`),
      chart(result),
      ranking(result)
    );
    side.replaceChildren(weights(result), risk(result));
  };

  const update = (next: Partial<LabParams>): void => {
    params = { ...params, ...next };
    renderControls();
    const ticket = ++request;
    main.setAttribute("aria-busy", "true");
    void source(params)
      .then((result) => {
        if (ticket === request) draw(result);
      })
      .catch((error: unknown) => {
        if (ticket !== request) return;
        main.replaceChildren(
          el("h2", undefined, "This combination could not be run"),
          el("p", "lab-summary", error instanceof Error ? error.message : String(error))
        );
      })
      .finally(() => {
        if (ticket === request) main.removeAttribute("aria-busy");
      });
  };

  const renderControls = (): void => {
    const scenarios = Object.keys(grid.scenarios) as LabScenario[];
    controls.replaceChildren(
      el("h2", undefined, "Test an allocation"),
      el("p", "lab-intro", "Four toy strategies, five ways to split money between them. Pick a market and see which split holds up."),
      segmented("Market", scenarios, params.scenario, (s) => SCENARIO_NAMES[s], (s) => update({ scenario: s })),
      el("p", "lab-hint", grid.scenarios[params.scenario]),
      segmented("Trading costs", grid.costs_bps, params.cost_bps, costLabel, (c) => update({ cost_bps: c })),
      segmented("Rebalance", grid.rebalance_days, params.rebalance_every, rebalanceLabel, (d) => update({ rebalance_every: d })),
      el(
        "p",
        "lab-source",
        live
          ? "Running on your local engine."
          : "Showing precomputed results. Run the engine locally to change the random seed."
      )
    );
  };

  renderControls();
  draw(pickResult(grid, params));
  return root;
}
