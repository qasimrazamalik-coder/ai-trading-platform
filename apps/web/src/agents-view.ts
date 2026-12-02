// Agents view: the chain of command (3D, or SVG without WebGL), a step-by-step timeline of one
// cycle, the strategy decision and the champion's equity curve. Loaded lazily by the dashboard.
import gsap from "gsap";
import {
  EASE_OUT,
  KIND_LABEL,
  layoutConstellation,
  links,
  sparkPath,
  teamColor,
  type AgentCycle,
  type AgentsData
} from "./agents-core.js";
import { createConstellation, webglAvailable, type ConstellationHandle } from "./agents-scene.js";

const SVG_NS = "http://www.w3.org/2000/svg";

function el<K extends keyof HTMLElementTagNameMap>(tag: K, className?: string, text?: string) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function prefersReducedMotion(): boolean {
  return typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/** 2-D fallback when WebGL is unavailable: same layout, flattened. */
export function svgConstellation(data: AgentsData): SVGSVGElement {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "-7 -5 14 10");
  svg.setAttribute("class", "agents-svg");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Agent hierarchy");
  const pos = layoutConstellation(data.roster);
  for (const [from, to] of links(data.roster)) {
    const a = pos.get(from);
    const b = pos.get(to);
    if (!a || !b) continue;
    const line = document.createElementNS(SVG_NS, "line");
    line.setAttribute("x1", String(a.x));
    line.setAttribute("y1", String(-a.y));
    line.setAttribute("x2", String(b.x));
    line.setAttribute("y2", String(-b.y));
    line.setAttribute("class", "agents-svg-link");
    svg.append(line);
  }
  for (const agent of data.roster) {
    const p = pos.get(agent.id);
    if (!p) continue;
    const dot = document.createElementNS(SVG_NS, "circle");
    dot.setAttribute("cx", String(p.x));
    dot.setAttribute("cy", String(-p.y));
    dot.setAttribute("r", agent.parent === null ? "0.42" : agent.role === "orchestrator" ? "0.3" : "0.2");
    dot.setAttribute("fill", teamColor(agent.team));
    dot.dataset.agent = agent.id;
    const title = document.createElementNS(SVG_NS, "title");
    title.textContent = agent.name;
    dot.append(title);
    svg.append(dot);
  }
  return svg;
}

function equityChart(cycle: AgentCycle, animate: boolean): HTMLElement {
  const box = el("div", "agents-equity");
  box.append(el("h3", undefined, `${cycle.champion_after}: growth of 1 in this cycle`));
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 320 90");
  svg.setAttribute("role", "img");
  const first = cycle.equity[0] ?? 1;
  const last = cycle.equity.at(-1) ?? 1;
  const change = ((last / first - 1) * 100).toFixed(1);
  svg.setAttribute("aria-label", `Equity ${Number(change) >= 0 ? "up" : "down"} ${change}%`);
  const path = document.createElementNS(SVG_NS, "path");
  path.setAttribute("d", sparkPath(cycle.equity, 320, 90));
  path.setAttribute("class", "agents-equity-line");
  svg.append(path);
  box.append(svg);
  box.append(el("p", "agents-equity-note", `${Number(change) >= 0 ? "+" : ""}${change}% over the test window, after costs.`));
  if (animate && typeof path.getTotalLength === "function") {
    const length = path.getTotalLength();
    path.style.strokeDasharray = `${length}`;
    gsap.fromTo(path, { strokeDashoffset: length }, { strokeDashoffset: 0, duration: 0.6, ease: EASE_OUT });
  }
  return box;
}

function decisionCard(cycle: AgentCycle): HTMLElement {
  const card = el("div", `agents-decision is-${cycle.decision}`);
  const switched = cycle.champion_before !== cycle.champion_after;
  card.append(
    el("h3", undefined, switched ? "Strategy switched" : cycle.mode === "live" ? "Live run refused" : "Strategy kept"),
    el(
      "p",
      undefined,
      switched
        ? `${cycle.champion_before} handed over to ${cycle.champion_after} after beating it out of sample and passing the risk check.`
        : `${cycle.champion_after} stays in charge. ${cycle.mode === "live" ? "Live trading needs the interlock keys and a live executor, which is not built yet." : "No challenger cleared the bar."}`
    )
  );
  return card;
}

export function renderAgents(data: AgentsData): { root: HTMLElement; dispose: () => void } {
  const reduce = prefersReducedMotion();
  const root = el("div", "agents");
  const stage = el("section", "panel agents-stage");
  const side = el("section", "panel agents-side");
  root.append(stage, side);

  const intro = el("div", "agents-intro");
  intro.append(
    el("h2", undefined, "Who did what this cycle"),
    el("p", undefined, "The chief orchestrator runs a research team and a trading team. Every step is logged; no agent can place an order.")
  );
  const picker = el("div", "lab-segments agents-cycles");
  picker.setAttribute("role", "radiogroup");
  picker.setAttribute("aria-label", "Cycle");
  const replay = el("button", "ghost-button agents-replay", "Replay");
  replay.type = "button";
  const controls = el("div", "agents-controls");
  controls.append(picker, replay);
  const canvasHost = el("div", "agents-canvas");
  stage.append(intro, controls, canvasHost);

  const timeline = el("ol", "agents-timeline");
  timeline.setAttribute("aria-label", "Cycle timeline");
  const details = el("div", "agents-details");
  side.append(el("h2", undefined, "Timeline"), timeline, details);

  let scene: ConstellationHandle | null = null;
  const use3d = webglAvailable();
  const mountScene = () => {
    if (scene) return;
    if (use3d) {
      try {
        scene = createConstellation(canvasHost, data.roster, reduce);
        return;
      } catch {
        canvasHost.replaceChildren();
      }
    }
    canvasHost.append(svgConstellation(data));
  };

  let current = 0;
  const show = (index: number) => {
    const cycle = data.cycles[index];
    if (!cycle) return;
    current = index;
    picker.querySelectorAll("button").forEach((b, i) => b.setAttribute("aria-checked", String(i === index)));
    timeline.replaceChildren(
      ...cycle.events.map((event) => {
        const item = el("li", `agents-step kind-${event.kind}`);
        item.dataset.agent = event.agent;
        const agent = data.roster.find((a) => a.id === event.agent);
        item.append(
          el("span", "agents-step-kind", KIND_LABEL[event.kind]),
          el("span", "agents-step-agent", agent?.name ?? event.agent),
          el("span", "agents-step-text", event.summary)
        );
        return item;
      })
    );
    details.replaceChildren(decisionCard(cycle), equityChart(cycle, !reduce));
    const steps = Array.from(timeline.querySelectorAll<HTMLElement>(".agents-step"));
    const onStep = (i: number) => {
      steps.forEach((s, j) => s.classList.toggle("is-current", j === i));
      steps.forEach((s, j) => s.classList.toggle("is-done", j < i));
    };
    if (scene) scene.play(cycle.events, onStep);
    else onStep(cycle.events.length - 1);
  };

  data.cycles.forEach((cycle, i) => {
    const b = el("button", "lab-segment", cycle.mode === "live" ? "Live?" : `${i + 1}. ${cycle.scenario}`);
    b.type = "button";
    b.setAttribute("role", "radio");
    b.addEventListener("click", () => show(i));
    picker.append(b);
  });
  replay.addEventListener("click", () => show(current));

  // Mount after the browser lays the view out, so the canvas gets real dimensions.
  requestAnimationFrame(() => {
    mountScene();
    show(0);
  });
  return {
    root,
    dispose: () => {
      scene?.dispose();
      scene = null;
    }
  };
}
