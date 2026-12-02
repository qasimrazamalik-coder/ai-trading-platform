// three.js constellation of the agent hierarchy, with GSAP pulses replaying a cycle's events.
// Renders on demand (only while animating or being dragged) to stay light on laptops.
import gsap from "gsap";
import {
  AmbientLight,
  BufferGeometry,
  Color,
  Line,
  LineBasicMaterial,
  Mesh,
  MeshStandardMaterial,
  PerspectiveCamera,
  PointLight,
  Scene,
  SphereGeometry,
  Vector3,
  WebGLRenderer
} from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import {
  EASE_IN_OUT,
  EASE_OUT,
  chainToRoot,
  layoutConstellation,
  links,
  teamColor,
  type AgentEvent,
  type AgentInfo
} from "./agents-core.js";

export interface ConstellationHandle {
  play(events: readonly AgentEvent[], onStep: (index: number) => void): void;
  highlight(agentId: string | null): void;
  dispose(): void;
}

const KIND_PULSE: Record<string, string> = {
  veto: "#fb7185",
  refuse: "#fb7185",
  budget: "#fbbf24",
  switch: "#6ee7b7",
  approve: "#6ee7b7"
};

export function webglAvailable(): boolean {
  try {
    const canvas = document.createElement("canvas");
    return Boolean(canvas.getContext("webgl2") ?? canvas.getContext("webgl"));
  } catch {
    return false;
  }
}

export function createConstellation(
  host: HTMLElement,
  roster: readonly AgentInfo[],
  reduceMotion: boolean
): ConstellationHandle {
  const width = Math.max(host.clientWidth, 280);
  const height = Math.max(host.clientHeight, 260);
  const renderer = new WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(width, height);
  renderer.domElement.setAttribute("aria-hidden", "true");
  host.append(renderer.domElement);

  const scene = new Scene();
  const camera = new PerspectiveCamera(42, width / height, 0.1, 100);
  // Closer on wide canvases so the constellation fills the frame; farther on phones so it fits.
  camera.position.set(0, 0.4, width / height > 1.4 ? 8.4 : 11.5);
  scene.add(new AmbientLight(0xffffff, 0.55));
  const light = new PointLight(0xffffff, 40, 40);
  light.position.set(3, 5, 8);
  scene.add(light);

  const positions = layoutConstellation(roster);
  const nodes = new Map<string, Mesh<SphereGeometry, MeshStandardMaterial>>();
  const geometry = new SphereGeometry(1, 32, 16);
  for (const agent of roster) {
    const p = positions.get(agent.id);
    if (!p) continue;
    const color = new Color(teamColor(agent.team));
    const material = new MeshStandardMaterial({
      color,
      emissive: color,
      emissiveIntensity: 0.25,
      roughness: 0.35,
      metalness: 0.1
    });
    const mesh = new Mesh(geometry, material);
    const size = agent.parent === null ? 0.42 : agent.role === "orchestrator" ? 0.3 : 0.2;
    mesh.scale.setScalar(size);
    mesh.position.set(p.x, p.y, p.z);
    mesh.userData = { id: agent.id, base: size };
    scene.add(mesh);
    nodes.set(agent.id, mesh);
  }
  const lineMaterial = new LineBasicMaterial({ color: 0x2a3a4d, transparent: true, opacity: 0.9 });
  for (const [from, to] of links(roster)) {
    const a = positions.get(from);
    const b = positions.get(to);
    if (!a || !b) continue;
    const geom = new BufferGeometry().setFromPoints([new Vector3(a.x, a.y, a.z), new Vector3(b.x, b.y, b.z)]);
    scene.add(new Line(geom, lineMaterial));
  }

  // HTML labels track their node (crisper than text sprites, and readable by screen readers).
  const labelLayer = document.createElement("div");
  labelLayer.className = "agents-labels";
  host.append(labelLayer);
  const labels = new Map<string, HTMLElement>();
  for (const agent of roster) {
    const label = document.createElement("span");
    label.className = "agents-label";
    label.textContent = agent.name;
    label.dataset.agent = agent.id;
    labelLayer.append(label);
    labels.set(agent.id, label);
  }

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enablePan = false;
  controls.enableZoom = false;
  controls.rotateSpeed = 0.5;

  let frame = 0;
  const render = () => {
    frame = 0;
    renderer.render(scene, camera);
    const v = new Vector3();
    for (const [id, mesh] of nodes) {
      const label = labels.get(id);
      if (!label) continue;
      v.copy(mesh.position).project(camera);
      const x = (v.x * 0.5 + 0.5) * width;
      const y = (-v.y * 0.5 + 0.5) * height;
      label.style.transform = `translate(${x.toFixed(1)}px, ${(y + 16).toFixed(1)}px) translateX(-50%)`;
    }
  };
  const requestRender = () => {
    if (!frame) frame = requestAnimationFrame(render);
  };
  controls.addEventListener("change", requestRender);
  requestRender();

  const pulseGeometry = new SphereGeometry(0.09, 16, 8);
  const timeline = gsap.timeline({ paused: true, onUpdate: requestRender });
  let active: string | null = null;
  const pulses: Mesh[] = [];

  const highlight = (agentId: string | null) => {
    if (active === agentId) return;
    active = agentId;
    for (const [id, mesh] of nodes) {
      const on = id === agentId;
      mesh.material.emissiveIntensity = on ? 0.9 : 0.25;
      const base = Number(mesh.userData.base);
      const target = on ? base * 1.25 : base;
      if (reduceMotion) mesh.scale.setScalar(target);
      else gsap.to(mesh.scale, { x: target, y: target, z: target, duration: 0.2, ease: EASE_OUT, onUpdate: requestRender });
      labels.get(id)?.classList.toggle("is-active", on);
    }
    requestRender();
  };

  return {
    play(events, onStep) {
      timeline.clear();
      for (const old of pulses.splice(0)) {
        scene.remove(old);
        (old.material as MeshStandardMaterial).dispose();
      }
      const stepSeconds = reduceMotion ? 0 : 0.9;
      events.forEach((event, index) => {
        const at = index * (reduceMotion ? 0.05 : stepSeconds);
        timeline.call(() => {
          highlight(event.agent);
          onStep(index);
        }, [], at);
        if (reduceMotion) return;
        const chain = chainToRoot(roster, event.agent);
        if (chain.length < 2) return;
        const pulse = new Mesh(
          pulseGeometry,
          new MeshStandardMaterial({ color: KIND_PULSE[event.kind] ?? "#c4b5fd", emissive: KIND_PULSE[event.kind] ?? "#c4b5fd", emissiveIntensity: 1 })
        );
        pulse.visible = false;
        scene.add(pulse);
        pulses.push(pulse);
        const hops = chain.slice(0, 3); // agent -> lead -> chief at most
        hops.slice(1).forEach((id, hop) => {
          const from = positions.get(hops[hop] ?? id);
          const to = positions.get(id);
          if (!from || !to) return;
          timeline.set(pulse, { visible: true }, at);
          timeline.fromTo(
            pulse.position,
            { x: from.x, y: from.y, z: from.z },
            { x: to.x, y: to.y, z: to.z, duration: 0.42, ease: EASE_IN_OUT },
            at + hop * 0.42
          );
        });
        timeline.set(pulse, { visible: false }, at + (hops.length - 1) * 0.42);
      });
      timeline.restart();
    },
    highlight,
    dispose() {
      timeline.kill();
      controls.dispose();
      renderer.dispose();
      geometry.dispose();
      pulseGeometry.dispose();
      if (frame) cancelAnimationFrame(frame);
      host.replaceChildren();
    }
  };
}
