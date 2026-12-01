/* LevelForge browser client.
 * The Python server owns the rules; this file only draws and animates what each step reports.
 * Board: 3/4 top-down view. Walls and crates are lifted blocks (top face + front face), drawn in
 * row order so nearer things overlap farther ones. Static art is pre-rendered per cell size.
 */
"use strict";

const DELTA = [[0, -1], [0, 1], [-1, 0], [1, 0]];
const KEY_DIR = {
  ArrowUp: 0, w: 0, W: 0, ArrowDown: 1, s: 1, S: 1,
  ArrowLeft: 2, a: 2, A: 2, ArrowRight: 3, d: 3, D: 3,
};
const KIND = { NORMAL: 0, HEAVY: 1, FRAGILE: 2 };
const SPEEDS = { slow: 460, normal: 260, fast: 120 };
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

const $ = (id) => document.getElementById(id);
const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const easeOut = (t) => 1 - Math.pow(1 - t, 3);
const easeInOut = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const now = () => performance.now();

function mulberry(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function canvas(w, h, dpr) {
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.ceil(w * dpr));
  c.height = Math.max(1, Math.ceil(h * dpr));
  const g = c.getContext("2d");
  g.scale(dpr, dpr);
  return [c, g];
}
function roundRect(g, x, y, w, h, r) {
  g.beginPath();
  g.roundRect(x, y, w, h, r);
}

/* ------------------------------------------------------------------ */
/* Game state                                                          */
/* ------------------------------------------------------------------ */
const G = {
  st: null,
  dpr: 1, W: 0, H: 0,
  cell: 48, ox: 0, oy: 0, wallLift: 14, boxLift: 8,
  art: null,
  player: null,
  boxes: [],
  particles: [],
  motes: [],
  timers: [],
  shake: { amp: 0, t0: 0 },
  enterT0: 0,
  plateFlash: new Map(),
  inflight: false,
  pending: null,
  agentTimer: null,
  speed: "normal",
  paused: false,
  lastActor: "player",
  outcomeShown: false,
  muted: localStorage.getItem("lf-muted") === "1",
  polling: false,
  toastTimer: 0,
  lastNotice: "",
  puzzleSeen: 0,
};

/* ------------------------------------------------------------------ */
/* Server                                                              */
/* ------------------------------------------------------------------ */
async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${path}: ${res.status}`);
  return res.json();
}

/* ------------------------------------------------------------------ */
/* Sound: tiny synthesized effects, no files                           */
/* ------------------------------------------------------------------ */
const Sound = (() => {
  let ac = null, master = null, noiseBuf = null;
  function ctx() {
    if (G.muted) return null;
    if (!ac) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return null;
      ac = new AC();
      master = ac.createGain();
      master.gain.value = 0.55;
      master.connect(ac.destination);
      noiseBuf = ac.createBuffer(1, ac.sampleRate, ac.sampleRate);
      const d = noiseBuf.getChannelData(0);
      for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
    }
    if (ac.state === "suspended") ac.resume();
    return ac;
  }
  function env(g, t, a, peak, dur) {
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(peak, t + a);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  }
  function noise(type, freq, q, peak, dur, delay = 0) {
    const a = ctx(); if (!a) return;
    const t = a.currentTime + delay;
    const src = a.createBufferSource(); src.buffer = noiseBuf;
    src.playbackRate.value = 0.8 + Math.random() * 0.4;
    const f = a.createBiquadFilter(); f.type = type; f.frequency.value = freq; f.Q.value = q;
    const g = a.createGain(); env(g, t, 0.008, peak, dur);
    src.connect(f).connect(g).connect(master);
    src.start(t, Math.random() * 0.5); src.stop(t + dur + 0.05);
  }
  function tone(type, f0, f1, peak, dur, delay = 0) {
    const a = ctx(); if (!a) return;
    const t = a.currentTime + delay;
    const o = a.createOscillator(); o.type = type;
    o.frequency.setValueAtTime(f0, t);
    if (f1 !== f0) o.frequency.exponentialRampToValueAtTime(f1, t + dur);
    const g = a.createGain(); env(g, t, 0.006, peak, dur);
    o.connect(g).connect(master);
    o.start(t); o.stop(t + dur + 0.05);
  }
  return {
    step() { noise("lowpass", 520, 0.7, 0.09, 0.06); },
    push(kind) {
      if (kind === KIND.HEAVY) { noise("bandpass", 260, 1.2, 0.34, 0.26); tone("sine", 70, 48, 0.22, 0.22); }
      else if (kind === KIND.FRAGILE) { noise("bandpass", 1500, 2.5, 0.12, 0.14); tone("triangle", 1900, 1700, 0.025, 0.12); }
      else noise("bandpass", 620, 1.4, 0.22, 0.16);
    },
    bump() { tone("sine", 110, 70, 0.16, 0.09); noise("lowpass", 300, 1, 0.08, 0.05); },
    place() { tone("triangle", 660, 660, 0.12, 0.5); tone("triangle", 990, 990, 0.07, 0.6, 0.06); noise("highpass", 4000, 0.7, 0.04, 0.08); },
    unplace() { tone("triangle", 520, 390, 0.06, 0.22); },
    shatter() {
      noise("highpass", 2600, 0.8, 0.4, 0.38);
      for (let i = 0; i < 5; i++) tone("sine", 2200 + Math.random() * 2400, 1800, 0.035, 0.14, 0.02 + i * 0.035);
    },
    solve() { [523, 659, 784, 1047].forEach((f, i) => tone("triangle", f, f, 0.11, 0.55, i * 0.085)); },
    fail() { tone("sawtooth", 196, 98, 0.05, 0.5); tone("sine", 130, 65, 0.12, 0.55); },
    click() { tone("sine", 900, 700, 0.03, 0.05); },
    unlock() { ctx(); },
  };
})();

/* ------------------------------------------------------------------ */
/* Art: pre-rendered per cell size                                     */
/* ------------------------------------------------------------------ */
function buildArt() {
  const st = G.st, c = G.cell, dpr = G.dpr, L = G.wallLift;
  const walls = st.walls, w = st.width, h = st.height;
  const isWall = (x, y) => x < 0 || y < 0 || x >= w || y >= h || walls[y][x] === 1;
  const goals = new Set(st.goals.map(([x, y]) => `${x},${y}`));
  const rough = new Set(st.rough.map(([x, y]) => `${x},${y}`));
  const seed = st.puzzle * 7919 + w * 31 + h;

  /* --- floor layer: flagstones, gravel, plates, contact shadows --- */
  const [floor, f] = canvas(w * c, h * c, dpr);
  const rnd = mulberry(seed);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (isWall(x, y)) continue;
      const x0 = x * c, y0 = y * c;
      if (rough.has(`${x},${y}`)) drawGravel(f, x0, y0, c, rnd);
      else drawFlagstone(f, x0, y0, c, rnd);
      if (goals.has(`${x},${y}`)) drawPlate(f, x0 + c / 2, y0 + c / 2, c);
    }
  }
  // contact shadows from walls onto the floor
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (isWall(x, y)) continue;
      const x0 = x * c, y0 = y * c;
      if (isWall(x, y - 1)) {
        const gr = f.createLinearGradient(0, y0, 0, y0 + c * 0.42);
        gr.addColorStop(0, "rgba(6,4,2,0.62)"); gr.addColorStop(1, "rgba(6,4,2,0)");
        f.fillStyle = gr; f.fillRect(x0, y0, c, c * 0.42);
      }
      if (isWall(x - 1, y)) {
        const gr = f.createLinearGradient(x0, 0, x0 + c * 0.24, 0);
        gr.addColorStop(0, "rgba(6,4,2,0.45)"); gr.addColorStop(1, "rgba(6,4,2,0)");
        f.fillStyle = gr; f.fillRect(x0, y0, c * 0.24, c);
      }
      if (isWall(x + 1, y)) {
        const gr = f.createLinearGradient(x0 + c, 0, x0 + c * 0.82, 0);
        gr.addColorStop(0, "rgba(6,4,2,0.3)"); gr.addColorStop(1, "rgba(6,4,2,0)");
        f.fillStyle = gr; f.fillRect(x0 + c * 0.82, y0, c * 0.18, c);
      }
    }
  }

  /* --- wall blocks, one sprite per wall cell (edges depend on neighbours) --- */
  const wallSprites = [];
  const wr = mulberry(seed ^ 0x9e3779b9);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (!isWall(x, y)) continue;
      const front = y === h - 1 || !isWall(x, y + 1);
      const [s, g] = canvas(c, front ? c + L : c, dpr);
      drawWallTop(g, c, wr, { n: !isWall(x, y - 1), w: !isWall(x - 1, y), e: !isWall(x + 1, y) });
      if (front) drawWallFront(g, c, L, wr);
      wallSprites.push({ x, y, s, front });
    }
  }

  G.art = { floor, wallSprites, crates: {} };
  for (const k of [KIND.NORMAL, KIND.HEAVY, KIND.FRAGILE]) G.art.crates[k] = drawCrateSprite(k, c, G.boxLift, dpr);
}

function drawFlagstone(f, x0, y0, c, rnd) {
  const l = 15 + rnd() * 4.5, hue = 28 + rnd() * 8;
  f.fillStyle = "#0f0d0b";
  f.fillRect(x0, y0, c, c);
  const inset = Math.max(1, c * 0.025);
  const gr = f.createLinearGradient(x0, y0, x0 + c, y0 + c);
  gr.addColorStop(0, `hsl(${hue} 11% ${l + 3}%)`);
  gr.addColorStop(1, `hsl(${hue} 10% ${l - 2}%)`);
  f.fillStyle = gr;
  roundRect(f, x0 + inset, y0 + inset, c - 2 * inset, c - 2 * inset, c * 0.06);
  f.fill();
  // grit
  const n = Math.round(c * 0.9);
  for (let i = 0; i < n; i++) {
    const a = rnd();
    f.fillStyle = a < 0.5 ? `rgba(0,0,0,${0.08 + rnd() * 0.12})` : `rgba(255,232,196,${0.025 + rnd() * 0.05})`;
    const s = 0.6 + rnd() * 1.4;
    f.fillRect(x0 + inset + rnd() * (c - 2 * inset - s), y0 + inset + rnd() * (c - 2 * inset - s), s, s);
  }
  // worn top-left highlight
  f.strokeStyle = "rgba(255,232,196,0.06)";
  f.lineWidth = 1;
  f.beginPath();
  f.moveTo(x0 + inset + 1, y0 + c - inset - 2); f.lineTo(x0 + inset + 1, y0 + inset + 1); f.lineTo(x0 + c - inset - 2, y0 + inset + 1);
  f.stroke();
  // occasional hairline crack
  if (rnd() < 0.22) {
    f.strokeStyle = "rgba(0,0,0,0.35)";
    f.lineWidth = 0.8;
    f.beginPath();
    let px = x0 + c * (0.2 + rnd() * 0.6), py = y0 + c * (0.2 + rnd() * 0.2);
    f.moveTo(px, py);
    for (let i = 0; i < 4; i++) { px += (rnd() - 0.5) * c * 0.22; py += c * (0.08 + rnd() * 0.1); f.lineTo(px, py); }
    f.stroke();
  }
}

function drawGravel(f, x0, y0, c, rnd) {
  f.fillStyle = "#0f0d0b";
  f.fillRect(x0, y0, c, c);
  const gr = f.createRadialGradient(x0 + c / 2, y0 + c / 2, c * 0.1, x0 + c / 2, y0 + c / 2, c * 0.75);
  gr.addColorStop(0, "#3d3123"); gr.addColorStop(1, "#2a2219");
  f.fillStyle = gr;
  roundRect(f, x0 + 1, y0 + 1, c - 2, c - 2, c * 0.05);
  f.fill();
  const n = Math.round(c * 0.75);
  for (let i = 0; i < n; i++) {
    const r = c * (0.025 + rnd() * 0.05);
    const px = x0 + r + rnd() * (c - 2 * r), py = y0 + r + rnd() * (c - 2 * r);
    const l = 30 + rnd() * 26;
    f.fillStyle = "rgba(0,0,0,0.45)";
    f.beginPath(); f.ellipse(px + r * 0.25, py + r * 0.35, r, r * 0.8, 0, 0, Math.PI * 2); f.fill();
    f.fillStyle = `hsl(${26 + rnd() * 14} ${14 + rnd() * 12}% ${l}%)`;
    f.beginPath(); f.ellipse(px, py, r, r * 0.8, rnd() * Math.PI, 0, Math.PI * 2); f.fill();
    f.fillStyle = "rgba(255,240,215,0.22)";
    f.beginPath(); f.ellipse(px - r * 0.3, py - r * 0.3, r * 0.35, r * 0.25, 0, 0, Math.PI * 2); f.fill();
  }
}

function drawPlate(f, cx, cy, c) {
  const r = c * 0.33;
  // recess
  f.fillStyle = "rgba(0,0,0,0.55)";
  f.beginPath(); f.arc(cx, cy + 1, r + c * 0.03, 0, Math.PI * 2); f.fill();
  // brass ring
  const ring = f.createLinearGradient(cx - r, cy - r, cx + r, cy + r);
  ring.addColorStop(0, "#e6b766"); ring.addColorStop(0.45, "#a8752f"); ring.addColorStop(1, "#5e3f17");
  f.fillStyle = ring;
  f.beginPath(); f.arc(cx, cy, r, 0, Math.PI * 2); f.fill();
  // inner plate
  const inner = f.createRadialGradient(cx - r * 0.3, cy - r * 0.3, r * 0.1, cx, cy, r * 0.8);
  inner.addColorStop(0, "#4b3a22"); inner.addColorStop(1, "#21180d");
  f.fillStyle = inner;
  f.beginPath(); f.arc(cx, cy, r * 0.76, 0, Math.PI * 2); f.fill();
  // engraved diamond
  f.strokeStyle = "rgba(240,180,90,0.55)";
  f.lineWidth = Math.max(1, c * 0.025);
  const d = r * 0.36;
  f.beginPath(); f.moveTo(cx, cy - d); f.lineTo(cx + d, cy); f.lineTo(cx, cy + d); f.lineTo(cx - d, cy); f.closePath(); f.stroke();
  // bolts
  f.fillStyle = "#d9a85a";
  for (let i = 0; i < 4; i++) {
    const a = Math.PI / 4 + (i * Math.PI) / 2;
    f.beginPath(); f.arc(cx + Math.cos(a) * r * 0.88, cy + Math.sin(a) * r * 0.88, c * 0.018, 0, Math.PI * 2); f.fill();
  }
}

function drawWallTop(g, c, rnd, open) {
  const base = 17 + rnd() * 3;
  g.fillStyle = "#0b0907";
  g.fillRect(0, 0, c, c);
  // rough-cut stone blocks: 2 courses, staggered
  const rows = 2, bh = c / rows, mortar = Math.max(1.2, c * 0.035);
  for (let r = 0; r < rows; r++) {
    // blocks tile the course edge to edge: split points jitter, but never leave a gap
    const cuts = r % 2 ? [0, c * (0.3 + rnd() * 0.15), c * (0.72 + rnd() * 0.12), c] : [0, c * (0.45 + rnd() * 0.15), c];
    for (let i = 0; i < cuts.length - 1; i++) {
      const x = cuts[i] + mortar / 2, xe = cuts[i + 1] - mortar / 2;
      const y = r * bh + mortar / 2, hgt = bh - mortar;
      const l = base + (rnd() - 0.5) * 6;
      const hue = 24 + rnd() * 10;
      const gr = g.createLinearGradient(x, y, x + (xe - x) * 0.4, y + hgt);
      gr.addColorStop(0, `hsl(${hue} 10% ${l + 6}%)`);
      gr.addColorStop(1, `hsl(${hue} 12% ${l - 1}%)`);
      g.fillStyle = gr;
      roundRect(g, x, y, xe - x, hgt, c * 0.03); g.fill();
      // bevel: lit top edge, shaded bottom edge
      g.fillStyle = "rgba(255,232,196,0.10)"; g.fillRect(x + 1, y, xe - x - 2, Math.max(1, c * 0.025));
      g.fillStyle = "rgba(0,0,0,0.28)"; g.fillRect(x + 1, y + hgt - Math.max(1, c * 0.03), xe - x - 2, Math.max(1, c * 0.03));
      // pitting
      for (let i = 0; i < (xe - x) * hgt * 0.02; i++) {
        g.fillStyle = rnd() < 0.6 ? "rgba(0,0,0,0.22)" : "rgba(255,236,205,0.06)";
        const ps = 0.8 + rnd() * 1.6;
        g.fillRect(x + rnd() * (xe - x - ps), y + rnd() * (hgt - ps), ps, ps);
      }
    }
  }
  // stone cap: bright lip along edges that face the room
  const rim = Math.max(2, c * 0.055);
  if (open.n) {
    const gr = g.createLinearGradient(0, 0, 0, rim * 1.6);
    gr.addColorStop(0, "rgba(255,226,180,0.32)"); gr.addColorStop(1, "rgba(255,226,180,0)");
    g.fillStyle = gr; g.fillRect(0, 0, c, rim * 1.6);
  }
  if (open.w) { g.fillStyle = "rgba(255,226,180,0.12)"; g.fillRect(0, 0, rim * 0.6, c); }
  if (open.e) { g.fillStyle = "rgba(0,0,0,0.4)"; g.fillRect(c - rim * 0.6, 0, rim * 0.6, c); }
}

function drawWallFront(g, c, L, rnd) {
  const gr = g.createLinearGradient(0, c, 0, c + L);
  gr.addColorStop(0, "#2b241d"); gr.addColorStop(1, "#15110d");
  g.fillStyle = gr;
  g.fillRect(0, c, c, L);
  g.strokeStyle = "rgba(0,0,0,0.45)";
  g.lineWidth = Math.max(1, c * 0.02);
  g.beginPath(); g.moveTo(0, c + L * 0.5); g.lineTo(c, c + L * 0.5); g.stroke();
  for (let i = 0; i < 3; i++) {
    const x = (c / 3) * i + c * (0.1 + rnd() * 0.12);
    const half = rnd() < 0.5 ? 0 : 1;
    g.beginPath(); g.moveTo(x, c + half * L * 0.5); g.lineTo(x, c + (half + 1) * L * 0.5); g.stroke();
  }
  // top edge of the face catches the light
  g.fillStyle = "rgba(255,226,180,0.12)";
  g.fillRect(0, c, c, Math.max(1, c * 0.02));
}

/* Crate sprites: (c) x (c + lift); top face then front face. */
function crateGeom(c, lift) {
  const pad = c * 0.1;
  const s = c - 2 * pad;
  const bottom = c + lift - pad * 0.55;
  return { pad, s, topY: bottom - lift - s, frontY: bottom - lift, bottom, lift };
}

function drawCrateSprite(kind, c, lift, dpr) {
  const [cv, g] = canvas(c, c + lift, dpr);
  const { pad, s, topY, frontY } = crateGeom(c, lift);
  const x = pad, r = c * 0.05;

  if (kind === KIND.HEAVY) {
    // front: hazard band
    g.save(); roundRect(g, x, frontY - r, s, lift + r, r); g.clip();
    g.fillStyle = "#2a2d30"; g.fillRect(x, frontY - r, s, lift + r);
    g.fillStyle = "#d39a24";
    const step = c * 0.14;
    for (let i = -2; i < s / step + 2; i++) {
      g.beginPath();
      g.moveTo(x + i * step, frontY + lift); g.lineTo(x + i * step + step * 0.5, frontY + lift);
      g.lineTo(x + i * step + step * 0.5 + lift, frontY); g.lineTo(x + i * step + lift, frontY);
      g.closePath(); g.fill();
    }
    g.fillStyle = "rgba(0,0,0,0.35)"; g.fillRect(x, frontY + lift * 0.6, s, lift * 0.4);
    g.restore();
    // top: brushed steel
    const gr = g.createLinearGradient(x, topY, x + s, topY + s);
    gr.addColorStop(0, "#8d959c"); gr.addColorStop(0.5, "#626a71"); gr.addColorStop(1, "#43494f");
    g.fillStyle = gr; roundRect(g, x, topY, s, s, r); g.fill();
    for (let i = 0; i < s; i += 2) { g.fillStyle = `rgba(255,255,255,${0.015 + ((i * 7) % 5) * 0.006})`; g.fillRect(x + 2, topY + i, s - 4, 1); }
    // raised bands
    const band = s * 0.16;
    g.fillStyle = "rgba(20,22,24,0.5)";
    g.fillRect(x, topY + s * 0.5 - band / 2, s, band);
    g.fillRect(x + s * 0.5 - band / 2, topY, band, s);
    g.fillStyle = "rgba(255,255,255,0.12)";
    g.fillRect(x, topY + s * 0.5 - band / 2, s, 1);
    g.fillRect(x + s * 0.5 - band / 2, topY, 1, s);
    // rivets
    const rv = c * 0.03;
    for (const [px, py] of [[0.14, 0.14], [0.86, 0.14], [0.14, 0.86], [0.86, 0.86], [0.5, 0.14], [0.5, 0.86], [0.14, 0.5], [0.86, 0.5]]) {
      const cx = x + s * px, cy = topY + s * py;
      g.fillStyle = "rgba(0,0,0,0.5)"; g.beginPath(); g.arc(cx + 0.6, cy + 0.8, rv, 0, Math.PI * 2); g.fill();
      g.fillStyle = "#b9c0c6"; g.beginPath(); g.arc(cx, cy, rv, 0, Math.PI * 2); g.fill();
    }
    g.strokeStyle = "rgba(255,255,255,0.22)"; g.lineWidth = 1;
    roundRect(g, x + 0.5, topY + 0.5, s - 1, s - 1, r); g.stroke();
  } else if (kind === KIND.FRAGILE) {
    // front: dark glass
    roundRect(g, x, frontY - r, s, lift + r, r);
    g.fillStyle = "#123a3e"; g.fill();
    g.fillStyle = "rgba(120,220,215,0.22)"; g.fillRect(x + s * 0.08, frontY + 1, s * 0.84, lift * 0.35);
    // top: glass over amber contents
    roundRect(g, x, topY, s, s, r);
    g.fillStyle = "#c08a4e"; g.fill();      // light wooden frame
    const fr = s * 0.12;
    const pane = g.createLinearGradient(x, topY, x + s, topY + s);
    pane.addColorStop(0, "rgba(160,235,230,0.95)"); pane.addColorStop(0.55, "rgba(70,170,175,0.9)"); pane.addColorStop(1, "rgba(30,105,115,0.95)");
    g.fillStyle = pane; roundRect(g, x + fr, topY + fr, s - 2 * fr, s - 2 * fr, r * 0.6); g.fill();
    // goblet glyph: "handle with care"
    const cx = x + s / 2, cy = topY + s / 2, u = s * 0.12;
    g.fillStyle = "#c2362a";
    g.beginPath();
    g.moveTo(cx - u * 1.3, cy - u * 1.6); g.lineTo(cx + u * 1.3, cy - u * 1.6);
    g.quadraticCurveTo(cx + u * 1.3, cy + u * 0.2, cx + u * 0.18, cy + u * 0.45);
    g.lineTo(cx + u * 0.18, cy + u * 1.25); g.lineTo(cx + u * 0.9, cy + u * 1.45); g.lineTo(cx + u * 0.9, cy + u * 1.7);
    g.lineTo(cx - u * 0.9, cy + u * 1.7); g.lineTo(cx - u * 0.9, cy + u * 1.45); g.lineTo(cx - u * 0.18, cy + u * 1.25);
    g.lineTo(cx - u * 0.18, cy + u * 0.45);
    g.quadraticCurveTo(cx - u * 1.3, cy + u * 0.2, cx - u * 1.3, cy - u * 1.6);
    g.fill();
    // glare
    g.save(); roundRect(g, x + fr, topY + fr, s - 2 * fr, s - 2 * fr, r * 0.6); g.clip();
    g.fillStyle = "rgba(255,255,255,0.35)";
    g.beginPath(); g.moveTo(x + fr, topY + s * 0.45); g.lineTo(x + s * 0.45, topY + fr); g.lineTo(x + s * 0.6, topY + fr); g.lineTo(x + fr, topY + s * 0.6); g.fill();
    g.fillStyle = "rgba(255,255,255,0.18)";
    g.beginPath(); g.moveTo(x + fr, topY + s * 0.75); g.lineTo(x + s * 0.75, topY + fr); g.lineTo(x + s * 0.8, topY + fr); g.lineTo(x + fr, topY + s * 0.8); g.fill();
    g.restore();
    // brass corners
    g.fillStyle = "#d6a756";
    const k = s * 0.2;
    for (const [px, py, sx, sy] of [[x, topY, 1, 1], [x + s, topY, -1, 1], [x, topY + s, 1, -1], [x + s, topY + s, -1, -1]]) {
      g.beginPath(); g.moveTo(px, py); g.lineTo(px + sx * k, py); g.lineTo(px, py + sy * k); g.closePath(); g.fill();
    }
  } else {
    // wooden crate front: vertical boards
    roundRect(g, x, frontY - r, s, lift + r, r);
    g.fillStyle = "#6f4523"; g.fill();
    g.strokeStyle = "rgba(0,0,0,0.35)"; g.lineWidth = 1;
    for (let i = 1; i < 4; i++) { g.beginPath(); g.moveTo(x + (s / 4) * i, frontY); g.lineTo(x + (s / 4) * i, frontY + lift); g.stroke(); }
    g.fillStyle = "rgba(0,0,0,0.3)"; g.fillRect(x, frontY + lift * 0.65, s, lift * 0.35);
    // top: planks inside a frame
    const gr = g.createLinearGradient(x, topY, x + s, topY + s);
    gr.addColorStop(0, "#d39a5b"); gr.addColorStop(1, "#9a6232");
    g.fillStyle = gr; roundRect(g, x, topY, s, s, r); g.fill();
    const fr = s * 0.13;
    g.fillStyle = "rgba(60,32,12,0.45)";
    g.fillRect(x + fr, topY + fr, s - 2 * fr, s - 2 * fr);
    const planks = 3, ph = (s - 2 * fr) / planks;
    for (let i = 0; i < planks; i++) {
      const py = topY + fr + i * ph;
      const pg = g.createLinearGradient(x, py, x, py + ph);
      pg.addColorStop(0, i % 2 ? "#b77d43" : "#c38a4f"); pg.addColorStop(1, i % 2 ? "#a26b36" : "#ad733e");
      g.fillStyle = pg; g.fillRect(x + fr, py + 0.8, s - 2 * fr, ph - 1.6);
      // grain
      g.strokeStyle = "rgba(80,45,18,0.25)"; g.lineWidth = 0.7;
      g.beginPath(); g.moveTo(x + fr + 2, py + ph * 0.45); g.bezierCurveTo(x + s * 0.35, py + ph * 0.3, x + s * 0.6, py + ph * 0.7, x + s - fr - 2, py + ph * 0.5); g.stroke();
    }
    // diagonal brace
    g.save();
    g.beginPath(); g.rect(x + fr, topY + fr, s - 2 * fr, s - 2 * fr); g.clip();
    g.translate(x + s / 2, topY + s / 2); g.rotate(-Math.PI / 4);
    const bw = s * 0.17, bl = s * 1.2;
    g.fillStyle = "rgba(40,20,6,0.45)"; g.fillRect(-bl / 2, -bw / 2 + 1.5, bl, bw);
    const bg = g.createLinearGradient(0, -bw / 2, 0, bw / 2);
    bg.addColorStop(0, "#dca468"); bg.addColorStop(1, "#b07a42");
    g.fillStyle = bg; g.fillRect(-bl / 2, -bw / 2, bl, bw);
    g.restore();
    // frame highlight + nails
    g.strokeStyle = "rgba(255,225,180,0.35)"; g.lineWidth = 1;
    roundRect(g, x + 0.5, topY + 0.5, s - 1, s - 1, r); g.stroke();
    g.fillStyle = "#3b2614";
    const nr = c * 0.016;
    for (const [px, py] of [[0.065, 0.065], [0.935, 0.065], [0.065, 0.935], [0.935, 0.935], [0.5, 0.065], [0.5, 0.935]]) {
      g.beginPath(); g.arc(x + s * px, topY + s * py, nr, 0, Math.PI * 2); g.fill();
    }
  }
  return cv;
}

/* Small icons for the legend, reusing the board art. */
function legendIcon(draw) {
  const size = 48;
  const [cv, g] = canvas(size, size, 1);
  draw(g, size);
  return cv.toDataURL();
}

/* ------------------------------------------------------------------ */
/* Layout                                                              */
/* ------------------------------------------------------------------ */
const board = $("board");
const ctx = board.getContext("2d");

function layout() {
  const st = G.st; if (!st) return;
  const rect = board.getBoundingClientRect();
  G.dpr = Math.min(2, window.devicePixelRatio || 1);
  G.W = rect.width; G.H = rect.height;
  board.width = Math.round(G.W * G.dpr);
  board.height = Math.round(G.H * G.dpr);
  const liftK = 0.3;
  const cell = Math.floor(Math.min((G.W - 24) / st.width, (G.H - 24) / (st.height + liftK), 104));
  const changed = cell !== G.cell || !G.art || G.art.puzzle !== st.puzzle || G.art.dpr !== G.dpr;
  G.cell = Math.max(16, cell);
  G.wallLift = Math.round(G.cell * liftK);
  G.boxLift = Math.round(G.cell * 0.17);
  G.ox = Math.round((G.W - G.cell * st.width) / 2);
  G.oy = Math.round((G.H - G.cell * st.height + G.wallLift) / 2);
  if (changed) {
    buildArt();
    G.art.puzzle = st.puzzle;
    G.art.dpr = G.dpr;
    seedMotes();
  }
}

/* ------------------------------------------------------------------ */
/* Entities                                                            */
/* ------------------------------------------------------------------ */
function makeTween(x, y) { return { x, y, fx: x, fy: y, t0: 0, dur: 1 }; }
function tweenTo(o, x, y, dur, t = now()) {
  const p = posOf(o, t);
  o.fx = p.x; o.fy = p.y; o.x = x; o.y = y; o.t0 = t; o.dur = Math.max(1, dur);
}
function posOf(o, t = now()) {
  const p = clamp((t - o.t0) / o.dur);
  const e = easeOut(p);
  return { x: o.fx + (o.x - o.fx) * e, y: o.fy + (o.y - o.fy) * e, p };
}

function syncFromState(st, { animate = false, dur = 140 } = {}) {
  const t = now();
  const [ax, ay] = st.agent;
  if (!G.player || !animate) {
    G.player = { ...makeTween(ax, ay), facing: G.player ? G.player.facing : 1, bump: null, pushT: -1e9, stepT: -1e9 };
  } else {
    tweenTo(G.player, ax, ay, dur, t);
  }
  if (!animate) {
    G.boxes = st.boxes.map(([x, y, k]) => ({ ...makeTween(x, y), kind: k, jamT: -1e9, failT: -1e9, placedT: -1e9 }));
    return;
  }
  // pair unchanged boxes, then tween the moved ones to the free targets of the same kind
  const want = st.boxes.map(([x, y, k]) => ({ x, y, k, used: false }));
  const keep = [];
  const loose = [];
  for (const b of G.boxes) {
    const m = want.find((w) => !w.used && w.x === b.x && w.y === b.y && w.k === b.kind);
    if (m) { m.used = true; keep.push(b); } else loose.push(b);
  }
  for (const b of loose) {
    const m = want.find((w) => !w.used && w.k === b.kind);
    if (m) { m.used = true; tweenTo(b, m.x, m.y, dur, t); keep.push(b); }
  }
  // a crate that comes back (undo after a shatter) fades in where it was
  for (const w of want) if (!w.used) keep.push({ ...makeTween(w.x, w.y), kind: w.k, jamT: -1e9, failT: -1e9, placedT: -1e9, bornT: t });
  G.boxes = keep;
}

function boxAt(x, y) { return G.boxes.find((b) => b.x === x && b.y === y); }
function goalAt(x, y) { return G.st.goals.some(([gx, gy]) => gx === x && gy === y); }

/* ------------------------------------------------------------------ */
/* Particles                                                           */
/* ------------------------------------------------------------------ */
function spawn(p) { G.particles.push({ t0: now(), rot: 0, vr: 0, g: 0, drag: 0.9, ...p }); }

function dustBurst(cx, cy, dir, n, tint = "200,185,160") {
  const [dx, dy] = DELTA[dir];
  const calm = reducedMotion.matches;
  for (let i = 0; i < n; i++) {
    const a = Math.atan2(-dy, -dx) + (Math.random() - 0.5) * 1.8;
    const sp = calm ? 0 : 0.6 + Math.random() * 1.4;
    spawn({ kind: "dust", x: cx, y: cy, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp - 0.2, life: 420 + Math.random() * 300,
            size: 0.06 + Math.random() * 0.07, color: tint, drag: 0.86 });
  }
}
function sparkBurst(cx, cy, n, color = "255,196,110") {
  const calm = reducedMotion.matches;
  for (let i = 0; i < n; i++) {
    const a = Math.random() * Math.PI * 2, sp = calm ? 0 : 1.2 + Math.random() * 2.6;
    spawn({ kind: "spark", x: cx, y: cy, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp - 0.8, life: 500 + Math.random() * 450,
            size: 0.025 + Math.random() * 0.03, color, g: calm ? 0 : 0.06, drag: 0.92 });
  }
  spawn({ kind: "ring", x: cx, y: cy, life: 620, size: 0.9, color });
}
function shardBurst(cx, cy) {
  const calm = reducedMotion.matches;
  for (let i = 0; i < 22; i++) {
    const a = Math.random() * Math.PI * 2, sp = calm ? 0 : 1.5 + Math.random() * 3.4;
    spawn({ kind: "shard", x: cx, y: cy, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp - 1.4, life: 700 + Math.random() * 500,
            size: 0.05 + Math.random() * 0.09, color: Math.random() < 0.3 ? "255,255,255" : "120,215,215",
            rot: Math.random() * 6, vr: (Math.random() - 0.5) * 0.5, g: calm ? 0 : 0.14, drag: 0.94 });
  }
  spawn({ kind: "ring", x: cx, y: cy, life: 520, size: 1.3, color: "180,240,240" });
}

function seedMotes() {
  G.motes = [];
  if (reducedMotion.matches) return;
  const st = G.st;
  for (let i = 0; i < 34; i++) {
    G.motes.push({ x: Math.random() * st.width, y: Math.random() * st.height, z: Math.random(),
                   vx: (Math.random() - 0.5) * 0.0012, vy: -0.0004 - Math.random() * 0.0008, ph: Math.random() * 6.28 });
  }
}

/* ------------------------------------------------------------------ */
/* Events from the server                                              */
/* ------------------------------------------------------------------ */
function moveDuration() {
  if (reducedMotion.matches) return 60;
  return G.lastActor === "player" ? 130 : Math.min(190, SPEEDS[G.speed] * 0.75);
}
function later(ms, fn) { G.timers.push({ at: now() + ms, fn }); }
function clearTimers() { G.timers = []; }
function shake(amp) { if (!reducedMotion.matches) { G.shake.amp = Math.max(G.shake.amp, amp); G.shake.t0 = now(); } }

function applyEvent(ev, st) {
  const t = now();
  const dur = moveDuration();
  const c = G.cell;
  const p = G.player;
  // finish any running motion first so rapid inputs never drift
  p.fx = p.x; p.fy = p.y; p.t0 = 0;
  for (const b of G.boxes) { b.fx = b.x; b.fy = b.y; b.t0 = 0; }
  p.facing = ev.action;

  if (ev.moved) {
    tweenTo(p, ev.to[0], ev.to[1], dur, t);
    p.stepT = t;
    if (!ev.push) Sound.step();
  }
  if (ev.push) {
    const b = boxAt(ev.push.from[0], ev.push.from[1]);
    p.pushT = t;
    if (b) {
      tweenTo(b, ev.push.to[0], ev.push.to[1], dur, t);
      Sound.push(b.kind);
      const [dx, dy] = DELTA[ev.action];
      const tail = { x: ev.push.from[0] + 0.5 - dx * 0.45, y: ev.push.from[1] + 0.5 - dy * 0.45 };
      later(dur * 0.35, () => dustBurst(tail.x + dx * 0.6, tail.y + dy * 0.6, ev.action, b.kind === KIND.HEAVY ? 9 : 5));
      if (b.kind === KIND.HEAVY) later(dur, () => shake(c * 0.05));
      if (ev.push.placed) later(dur, () => {
        b.placedT = now();
        G.plateFlash.set(`${b.x},${b.y}`, now());
        sparkBurst(b.x + 0.5, b.y + 0.5, 14);
        Sound.place();
        popPip();
      });
      if (ev.push.removed) later(dur * 0.6, () => Sound.unplace());
      if (ev.push.broken) later(dur, () => {
        G.boxes = G.boxes.filter((x) => x !== b);
        shardBurst(b.x + 0.5, b.y + 0.5);
        Sound.shatter();
        shake(c * 0.12);
      });
    }
  }
  if (ev.blocked) {
    p.bump = { t0: t, dir: ev.action, hard: ev.invalid_push };
    Sound.bump();
    if (ev.invalid_push) {
      const [dx, dy] = DELTA[ev.action];
      const b = boxAt(ev.from[0] + dx, ev.from[1] + dy);
      if (b) b.jamT = t;
      shake(c * 0.04);
      if (ev.heavy_blocked) toast("Heavy crates take 3 energy to push. You don't have enough left.");
    }
  }
  if (ev.energy_cost > 0) {
    const m = $("energy"); m.classList.remove("hit"); void m.offsetWidth; m.classList.add("hit");
  }
  if (ev.done) later(dur + 40, () => outcome(st));
}

function outcome(st) {
  if (G.outcomeShown) return;
  G.outcomeShown = true;
  const t = now();
  if (st.solved) {
    Sound.solve();
    for (const b of G.boxes) {
      b.placedT = t;
      later(Math.random() * 180, () => sparkBurst(b.x + 0.5, b.y + 0.5, 18, "255,214,140"));
    }
    later(reducedMotion.matches ? 200 : 900, () => showResult(st));
  } else {
    Sound.fail();
    if (st.failure === "deadlock") {
      for (const b of G.boxes) if (!goalAt(b.x, b.y)) b.failT = t;
      shake(G.cell * 0.06);
    }
    later(reducedMotion.matches ? 200 : 750, () => showResult(st));
  }
}

/* ------------------------------------------------------------------ */
/* Drawing                                                             */
/* ------------------------------------------------------------------ */
function frame() {
  requestAnimationFrame(frame);   // first, so one bad frame can never stop the game loop
  const t = now();
  for (const tm of G.timers.splice(0)) {
    if (tm.at <= t) tm.fn(); else G.timers.push(tm);
  }
  if (G.st && G.art) draw(t);
  // let a held key keep walking: fire the buffered move once the current step is mostly done
  if (G.pending !== null && !G.inflight && G.player && posOf(G.player, t).p >= 0.72) {
    const a = G.pending; G.pending = null; sendMove(a);
  }
}

function draw(t) {
  const st = G.st, c = G.cell, dpr = G.dpr, L = G.wallLift;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, G.W, G.H);

  // camera shake (decays over 260 ms)
  let sx = 0, sy = 0;
  const sk = clamp(1 - (t - G.shake.t0) / 260);
  if (sk > 0 && G.shake.amp > 0) {
    sx = (Math.random() - 0.5) * 2 * G.shake.amp * sk;
    sy = (Math.random() - 0.5) * 2 * G.shake.amp * sk;
  }

  // board entrance: floor settles, blocks drop in rippling out from the player
  const enterAge = t - G.enterT0;
  const calm = reducedMotion.matches;
  const floorIn = calm ? clamp(enterAge / 200) : easeOut(clamp(enterAge / 420));
  const [pax, pay] = G.st.agent;
  const dropIn = (x, y) => {
    if (calm) return { a: clamp(enterAge / 200), dy: 0 };
    const d = Math.hypot(x - pax, y - pay);
    const e = easeOut(clamp((enterAge - 60 - d * 38) / 380));
    return { a: clamp(e * 1.6), dy: (1 - e) * -c * 0.55 };
  };

  ctx.save();
  ctx.translate(G.ox + sx, G.oy + sy);

  // board drop shadow
  ctx.save();
  ctx.globalAlpha = floorIn;
  ctx.shadowColor = "rgba(0,0,0,0.6)";
  ctx.shadowBlur = c * 0.8;
  ctx.shadowOffsetY = c * 0.25;
  ctx.fillStyle = "#0f0d0b";
  ctx.fillRect(c * 0.2, c * 0.2, st.width * c - c * 0.4, st.height * c - c * 0.4);
  ctx.restore();

  ctx.globalAlpha = floorIn;
  ctx.drawImage(G.art.floor, 0, 0, st.width * c, st.height * c);
  ctx.globalAlpha = 1;

  drawPlateGlow(t, c);

  // gather blocks in depth order (row, then walls before entities)
  const items = [];
  for (const w of G.art.wallSprites) items.push({ y: w.y, z: 0, w });
  for (const b of G.boxes) { const p = posOf(b, t); items.push({ y: p.y, z: 1, b, p }); }
  const pp = posOf(G.player, t);
  items.push({ y: pp.y, z: 2, player: true, p: pp });
  items.sort((a, b) => a.y - b.y || a.z - b.z);

  for (const it of items) {
    if (it.w) {
      const d = dropIn(it.w.x, it.w.y);
      ctx.globalAlpha = d.a;
      ctx.drawImage(it.w.s, it.w.x * c, it.w.y * c - L + d.dy, c, it.w.front ? c + L : c);
      ctx.globalAlpha = 1;
    } else if (it.b) {
      const d = dropIn(Math.round(it.p.x), Math.round(it.p.y));
      drawCrate(it.b, it.p, t, d);
    } else {
      const d = dropIn(pax, pay);
      drawPlayer(G.player, it.p, t, d);
    }
  }

  drawParticles(t, c);
  drawLighting(t, c, pp);
  drawMotes(t, c, pp);
  ctx.restore();
}

function drawPlateGlow(t, c) {
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  for (const [gx, gy] of G.st.goals) {
    const covered = G.boxes.some((b) => b.x === gx && b.y === gy && posOf(b, t).p >= 1);
    const cx = (gx + 0.5) * c, cy = (gy + 0.5) * c;
    const flash = G.plateFlash.get(`${gx},${gy}`);
    const fk = flash ? clamp(1 - (t - flash) / 700) : 0;
    let a, r;
    if (covered) { a = 0.32 + fk * 0.5; r = c * (0.78 + fk * 0.5); }
    else {
      const pulse = reducedMotion.matches ? 0.5 : 0.5 + 0.5 * Math.sin(t / 420 + gx * 1.7 + gy);
      a = 0.12 + pulse * 0.13; r = c * 0.5;
    }
    const gr = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
    gr.addColorStop(0, `rgba(255,170,70,${a})`);
    gr.addColorStop(0.55, `rgba(240,130,40,${a * 0.45})`);
    gr.addColorStop(1, "rgba(240,120,30,0)");
    ctx.fillStyle = gr;
    ctx.fillRect(cx - r, cy - r, r * 2, r * 2);
  }
  ctx.restore();
}

function drawCrate(b, p, t, d) {
  const c = G.cell, lift = G.boxLift;
  const geo = crateGeom(c, lift);
  let ox = p.x * c, oy = p.y * c - lift + d.dy;
  // jam wiggle when a push is blocked
  const jam = clamp(1 - (t - b.jamT) / 260);
  if (jam > 0 && !reducedMotion.matches) {
    const [dx, dy] = DELTA[G.player.facing];
    const k = Math.sin((1 - jam) * Math.PI * 3) * jam * c * 0.035;
    ox += dx * k; oy += dy * k;
  }
  // a push shows as a small squash along the push direction
  const moving = p.p < 1;
  ctx.globalAlpha = d.a * (b.bornT ? clamp((t - b.bornT) / 220) : 1);
  // soft contact shadow
  ctx.fillStyle = "rgba(0,0,0,0.42)";
  ctx.beginPath();
  ctx.ellipse(p.x * c + c / 2 + c * 0.04, p.y * c + c * 0.88 + d.dy * 0.3, c * 0.42, c * 0.12, 0, 0, Math.PI * 2);
  ctx.fill();
  const settled = !moving && goalAt(b.x, b.y);
  if (settled) {
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    const gk = 0.5 + 0.5 * clamp((t - b.placedT) / 300);
    const gr = ctx.createRadialGradient(p.x * c + c / 2, p.y * c + c * 0.85, 0, p.x * c + c / 2, p.y * c + c * 0.85, c * 0.6);
    gr.addColorStop(0, `rgba(255,170,70,${0.45 * gk})`); gr.addColorStop(1, "rgba(255,150,50,0)");
    ctx.fillStyle = gr;
    ctx.fillRect(p.x * c - c * 0.2, p.y * c + c * 0.3, c * 1.4, c);
    ctx.restore();
  }
  ctx.drawImage(G.art.crates[b.kind], ox, oy, c, c + lift);
  // state overlays on the top face
  const tx = ox + geo.pad, ty = oy + geo.topY, s = geo.s;
  if (settled) {
    const pulse = clamp(1 - (t - b.placedT) / 600);
    ctx.strokeStyle = `rgba(255,190,100,${0.55 + pulse * 0.45})`;
    ctx.lineWidth = Math.max(1.5, c * 0.035);
    roundRect(ctx, tx + 1, ty + 1, s - 2, s - 2, c * 0.05);
    ctx.stroke();
  }
  const fail = b.failT > 0 ? clamp((t - b.failT) / 260) : 0;
  if (fail > 0) {
    const throb = reducedMotion.matches ? 0.6 : 0.45 + 0.25 * Math.sin((t - b.failT) / 140);
    ctx.fillStyle = `rgba(226,70,50,${throb * fail * 0.55})`;
    roundRect(ctx, tx, ty, s, s + geo.lift, c * 0.05);
    ctx.fill();
    ctx.strokeStyle = `rgba(255,110,90,${fail})`;
    ctx.lineWidth = Math.max(1.5, c * 0.035);
    roundRect(ctx, tx + 1, ty + 1, s - 2, s - 2, c * 0.05);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

function drawPlayer(pl, p, t, d) {
  const c = G.cell;
  const calm = reducedMotion.matches;
  let cx = (p.x + 0.5) * c, cy = (p.y + 0.5) * c + d.dy;
  const [fx, fy] = DELTA[pl.facing];
  // bump into a wall / jammed crate: nudge forward and back
  if (pl.bump) {
    const k = clamp((t - pl.bump.t0) / 170);
    if (k >= 1) pl.bump = null;
    else if (!calm) {
      const n = Math.sin(k * Math.PI) * c * (pl.bump.hard ? 0.12 : 0.08);
      cx += fx * n; cy += fy * n;
    }
  }
  const walking = p.p < 1;
  const phase = walking ? p.p : 0;
  const bob = calm ? 0 : -Math.sin(phase * Math.PI) * c * 0.05;
  const breathe = calm ? 1 : 1 + Math.sin(t / 520) * 0.012;
  const pushing = t - pl.pushT < 260;
  const lean = pushing && !calm ? c * 0.05 : 0;

  ctx.globalAlpha = d.a;
  // shadow
  ctx.fillStyle = "rgba(0,0,0,0.45)";
  ctx.beginPath();
  ctx.ellipse(cx + c * 0.03, cy + c * 0.3, c * 0.26 * (1 + bob / c), c * 0.09, 0, 0, Math.PI * 2);
  ctx.fill();

  ctx.save();
  ctx.translate(cx + fx * lean, cy + fy * lean + bob - c * 0.08);
  ctx.scale(breathe, 1 / breathe);

  const u = c / 100;
  // hands (gloves): forward when pushing, swinging when walking
  const swing = walking && !calm ? Math.sin(phase * Math.PI * 2) * 7 * u : 0;
  const hands = [];
  if (pushing) {
    const side = fx !== 0 ? [0, 1] : [1, 0];
    for (const sgn of [-1, 1]) hands.push([fx * 26 * u + side[0] * sgn * 15 * u, fy * 22 * u + side[1] * sgn * 15 * u + 8 * u]);
  } else {
    hands.push([-24 * u, 10 * u + swing], [24 * u, 10 * u - swing]);
  }
  const drawHands = () => {
    for (const [hx, hy] of hands) {
      ctx.fillStyle = "#2a1d12";
      ctx.beginPath(); ctx.arc(hx, hy, 8 * u, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#5a3a20";
      ctx.beginPath(); ctx.arc(hx - 1.5 * u, hy - 1.5 * u, 5 * u, 0, Math.PI * 2); ctx.fill();
    }
  };
  if (fy < 0) drawHands(); // facing away: hands are hidden behind the body

  // body: work jacket
  const body = ctx.createLinearGradient(-22 * u, -6 * u, 22 * u, 30 * u);
  body.addColorStop(0, "#3f7d85"); body.addColorStop(1, "#1f4a52");
  ctx.fillStyle = body;
  roundRect(ctx, -22 * u, -4 * u, 44 * u, 34 * u, 14 * u); ctx.fill();
  // straps / collar
  ctx.fillStyle = "rgba(0,0,0,0.25)";
  ctx.fillRect(-22 * u, 18 * u, 44 * u, 5 * u);
  if (fy < 0) {
    // backpack seen from behind
    ctx.fillStyle = "#6b4a2b";
    roundRect(ctx, -14 * u, 0, 28 * u, 24 * u, 6 * u); ctx.fill();
    ctx.fillStyle = "rgba(255,220,170,0.15)";
    ctx.fillRect(-14 * u, 0, 28 * u, 3 * u);
  } else {
    ctx.fillStyle = "#e7c15a";
    ctx.fillRect(-22 * u, 6 * u, 44 * u, 3 * u); // reflective stripe
  }
  // head
  const hx = fx * 5 * u, hy = -20 * u + fy * 2 * u;
  ctx.fillStyle = "#d9a37a";
  ctx.beginPath(); ctx.arc(hx, hy + 4 * u, 15 * u, 0, Math.PI * 2); ctx.fill();
  if (fy >= 0 || fx !== 0) {
    // eyes look where we're heading
    ctx.fillStyle = "#1a120c";
    const ex = hx + fx * 6 * u, ey = hy + 7 * u + (fy > 0 ? 2 * u : 0);
    if (fx === 0) {
      ctx.beginPath(); ctx.arc(ex - 5 * u, ey, 2.2 * u, 0, Math.PI * 2); ctx.arc(ex + 5 * u, ey, 2.2 * u, 0, Math.PI * 2); ctx.fill();
    } else {
      ctx.beginPath(); ctx.arc(ex + fx * 3 * u, ey, 2.2 * u, 0, Math.PI * 2); ctx.fill();
    }
  }
  // hard hat
  const hat = ctx.createLinearGradient(hx - 18 * u, hy - 18 * u, hx + 18 * u, hy + 6 * u);
  hat.addColorStop(0, "#f4efe4"); hat.addColorStop(1, "#b9b1a2");
  ctx.fillStyle = hat;
  ctx.beginPath(); ctx.ellipse(hx, hy - 2 * u, 17 * u, 14 * u, 0, Math.PI, 0); ctx.fill();
  ctx.beginPath(); ctx.ellipse(hx + fx * 4 * u, hy - 1 * u + Math.max(0, fy) * 2 * u, 19 * u, 5 * u, 0, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = "rgba(0,0,0,0.12)";
  ctx.fillRect(hx - 1.5 * u, hy - 15 * u, 3 * u, 12 * u);
  // head lamp
  if (fy >= 0) {
    ctx.fillStyle = "#ffe2a0";
    ctx.beginPath(); ctx.arc(hx + fx * 10 * u, hy - 7 * u, 3.4 * u, 0, Math.PI * 2); ctx.fill();
  }
  if (fy >= 0) drawHands();
  ctx.restore();
  ctx.globalAlpha = 1;
}

function drawParticles(t, c) {
  const next = [];
  for (const q of G.particles) {
    const age = Math.max(0, t - q.t0);   // spawned later this frame: age 0, not negative
    if (age > q.life) continue;
    next.push(q);
    const k = age / q.life;
    if (q.kind === "ring") {
      const r = easeOut(k) * q.size * c;
      ctx.strokeStyle = `rgba(${q.color},${(1 - k) * 0.7})`;
      ctx.lineWidth = Math.max(1, c * 0.04 * (1 - k));
      ctx.beginPath(); ctx.arc(q.x * c, q.y * c, r, 0, Math.PI * 2); ctx.stroke();
      continue;
    }
    // integrate in cell units, frame-rate independent enough for short effects
    q.vx *= q.drag; q.vy = q.vy * q.drag + q.g;
    q.x += q.vx * 0.016; q.y += q.vy * 0.016; q.rot += q.vr;
    const a = 1 - k;
    if (q.kind === "dust") {
      const r = q.size * c * (1 + k * 1.6);
      ctx.fillStyle = `rgba(${q.color},${a * 0.32})`;
      ctx.beginPath(); ctx.arc(q.x * c, q.y * c, r, 0, Math.PI * 2); ctx.fill();
    } else if (q.kind === "spark") {
      ctx.save(); ctx.globalCompositeOperation = "lighter";
      ctx.fillStyle = `rgba(${q.color},${a})`;
      ctx.beginPath(); ctx.arc(q.x * c, q.y * c, q.size * c * (1 - k * 0.5), 0, Math.PI * 2); ctx.fill();
      ctx.restore();
    } else if (q.kind === "shard") {
      ctx.save();
      ctx.translate(q.x * c, q.y * c); ctx.rotate(q.rot);
      ctx.fillStyle = `rgba(${q.color},${a * 0.9})`;
      const s = q.size * c;
      ctx.beginPath(); ctx.moveTo(-s, -s * 0.4); ctx.lineTo(s, 0); ctx.lineTo(-s * 0.3, s * 0.6); ctx.closePath(); ctx.fill();
      ctx.restore();
    }
  }
  G.particles = next;
}

function drawLighting(t, c, pp) {
  const st = G.st;
  const px = (pp.x + 0.5) * c, py = (pp.y + 0.5) * c;
  const flicker = reducedMotion.matches ? 1 : 1 + Math.sin(t / 190) * 0.012 + Math.sin(t / 77) * 0.008;
  const far = Math.max(st.width, st.height) * c * 0.85;
  const dark = ctx.createRadialGradient(px, py, c * 1.1 * flicker, px, py, far);
  const lost = G.st.done && !G.st.solved;
  dark.addColorStop(0, "rgba(10,7,4,0)");
  dark.addColorStop(0.4, `rgba(10,7,4,${lost ? 0.4 : 0.24})`);
  dark.addColorStop(1, `rgba(8,5,3,${lost ? 0.78 : 0.66})`);
  ctx.fillStyle = dark;
  ctx.fillRect(0, -G.wallLift, st.width * c, st.height * c + G.wallLift);
  // warm lamp pool around the player
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  const lamp = ctx.createRadialGradient(px, py, 0, px, py, c * 2.6 * flicker);
  lamp.addColorStop(0, "rgba(255,190,110,0.13)"); lamp.addColorStop(1, "rgba(255,170,80,0)");
  ctx.fillStyle = lamp;
  ctx.fillRect(px - c * 3, py - c * 3, c * 6, c * 6);
  ctx.restore();
}

function drawMotes(t, c, pp) {
  if (!G.motes.length) return;
  const st = G.st;
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  for (const m of G.motes) {
    m.x += m.vx + Math.sin(t / 1300 + m.ph) * 0.0006; m.y += m.vy;
    if (m.y < -0.5) { m.y = st.height + 0.2; m.x = Math.random() * st.width; }
    if (m.x < 0) m.x += st.width; if (m.x > st.width) m.x -= st.width;
    const dist = Math.hypot(m.x - pp.x - 0.5, m.y - pp.y - 0.5);
    const lit = clamp(1 - dist / 3.2);
    if (lit <= 0) continue;
    ctx.fillStyle = `rgba(255,220,170,${lit * (0.18 + m.z * 0.25)})`;
    ctx.beginPath(); ctx.arc(m.x * c, m.y * c, (0.6 + m.z * 1.2), 0, Math.PI * 2); ctx.fill();
  }
  ctx.restore();
}

/* ------------------------------------------------------------------ */
/* HUD                                                                 */
/* ------------------------------------------------------------------ */
function renderHud(st) {
  $("puzzle-label").textContent = `Puzzle ${String(st.puzzle).padStart(2, "0")}`;
  $("energy-value").textContent = st.energy;
  $("energy-max").textContent = `/${st.energy_start}`;
  $("energy-fill").style.transform = `scaleX(${clamp(st.energy / Math.max(1, st.energy_start))})`;
  $("energy").dataset.level = st.energy <= 3 ? "low" : "ok";
  $("crates-value").textContent = st.on_goal;
  $("crates-max").textContent = `/${st.box_total}`;
  const pips = $("pips");
  if (pips.children.length !== st.box_total) {
    pips.innerHTML = "";
    for (let i = 0; i < st.box_total; i++) pips.appendChild(document.createElement("span")).className = "pip";
  }
  [...pips.children].forEach((el, i) => el.classList.toggle("on", i < st.on_goal));
  $("moves-value").textContent = st.moves;
  $("pushes-value").textContent = `${st.pushes} ${st.pushes === 1 ? "push" : "pushes"}`;

  for (const b of document.querySelectorAll(".seg-btn")) b.setAttribute("aria-checked", String(b.dataset.mode === st.mode));
  placeThumb();
  $("speed").hidden = st.mode === "player";
  $("undo").disabled = st.moves === 0;
  $("new").innerHTML = (st.random ? "New puzzle" : "Restart puzzle") + "<kbd>N</kbd>";

  const tag = $("actor-tag");
  tag.classList.toggle("learning", st.learning);
  if (st.learning) { tag.hidden = false; $("actor-text").textContent = "RL agent is learning from your solve"; }
  else if (st.mode !== "player") {
    tag.hidden = false;
    const rl = st.rl_aids ? "RL agent playing · PPO policy + critic lookahead" : "RL agent playing · raw policy";
    $("actor-text").textContent = (st.mode === "rl" ? rl : "A* solver playing") + (G.paused ? " · paused" : "");
  } else tag.hidden = true;

  board.setAttribute("aria-label",
    `Puzzle ${st.puzzle}: ${st.on_goal} of ${st.box_total} crates on plates, ${st.energy} energy left, ${st.moves} moves.`);
  if (st.notice && st.notice !== G.lastNotice) toast(st.notice);
  G.lastNotice = st.notice;
  if (st.learning && !G.polling) { G.polling = true; setTimeout(pollLearning, 900); }
}

function renderLegend(st) {
  const kinds = new Set(st.boxes.map((b) => b[2]));
  const items = [];
  const crateIcon = (k) => legendIcon((g, s) => {
    const spr = drawCrateSprite(k, s, s * 0.17, 1);
    g.drawImage(spr, 0, -s * 0.05, s, s * 1.17 * 0.9);
  });
  if (kinds.has(KIND.NORMAL)) items.push([crateIcon(KIND.NORMAL), "<b>Crate</b> 1 energy"]);
  if (kinds.has(KIND.HEAVY)) items.push([crateIcon(KIND.HEAVY), "<b>Steel crate</b> 3 energy"]);
  if (kinds.has(KIND.FRAGILE)) items.push([crateIcon(KIND.FRAGILE), "<b>Glass crate</b> breaks on gravel"]);
  if (st.rough.length) items.push([legendIcon((g, s) => drawGravel(g, 0, 0, s, mulberry(4))), "<b>Gravel</b>"]);
  items.push([legendIcon((g, s) => { g.fillStyle = "#1d1915"; g.fillRect(0, 0, s, s); drawPlate(g, s / 2, s / 2, s); }), "<b>Plate</b> goal"]);
  $("legend").innerHTML = items.map(([src, label]) => `<li><img src="${src}" alt="">${label}</li>`).join("");
}

function placeThumb() {
  const on = document.querySelector('.seg-btn[aria-checked="true"]');
  const thumb = $("seg-thumb");
  if (!on) return;
  thumb.style.width = `${on.offsetWidth}px`;
  thumb.style.transform = `translateX(${on.offsetLeft}px)`;
}

function popPip() {
  const on = [...document.querySelectorAll(".pip.on")];
  const el = on[on.length - 1];
  if (!el) return;
  el.classList.remove("pop"); void el.offsetWidth; el.classList.add("pop");
}

function toast(text) {
  const el = $("toast");
  el.textContent = text;
  el.classList.add("show");
  clearTimeout(G.toastTimer);
  G.toastTimer = setTimeout(() => el.classList.remove("show"), 2800);
}

const FAIL_COPY = {
  deadlock: ["Crate stuck", "That crate can no longer reach a plate. Undo the last push and try another way."],
  fragile_break: ["Glass crate shattered", "Glass breaks on gravel, or when shoved somewhere it could never leave."],
  energy_exhaustion: ["Out of energy", "Every push costs energy, and steel crates cost 3. Plan shorter routes."],
  timeout: ["Out of moves", "This attempt ran into the 500-move limit."],
};

function showResult(st) {
  const res = $("result");
  const by = G.lastActor === "rl" ? "The RL agent" : G.lastActor === "astar" ? "The A* solver" : null;
  $("result-kicker").textContent = `Puzzle ${String(st.puzzle).padStart(2, "0")}`;
  let title, sub;
  if (st.solved) {
    title = by ? `${by} solved it` : "Puzzle solved";
    sub = by || st.assisted ? "Solved with an agent's help, so it isn't saved for learning."
        : st.has_model || st.learning ? "Saved. The RL agent studies your solution before its next game."
        : "Every crate is on a plate.";
  } else {
    [title, sub] = FAIL_COPY[st.failure] || ["Attempt over", ""];
    if (by) title = `${by}: ${title.toLowerCase()}`;
  }
  res.dataset.tone = st.solved ? "win" : "lose";
  $("result-title").textContent = title;
  $("result-sub").textContent = sub;
  $("r-moves").textContent = st.moves;
  $("r-pushes").textContent = st.pushes;
  $("r-energy").textContent = st.energy;
  const acts = $("result-actions");
  acts.innerHTML = "";
  const add = (label, key, fn, primary) => {
    const b = document.createElement("button");
    b.className = "btn" + (primary ? " btn-primary" : "");
    b.innerHTML = `${label}<kbd>${key}</kbd>`;
    b.addEventListener("click", fn);
    acts.appendChild(b);
    return b;
  };
  let first;
  if (st.solved) {
    first = add(st.random ? "Next puzzle" : "Play again", "Enter", () => (st.random ? newPuzzle() : restart()), true);
    add("Replay", "R", restart);
  } else {
    first = st.moves ? add("Undo move", "Z", undo, true) : null;
    const r = add("Restart", "R", restart, !first);
    first = first || r;
  }
  res.hidden = false;
  setTimeout(() => first && first.focus({ preventScroll: true }), 60);
}
function hideResult() { $("result").hidden = true; G.outcomeShown = false; }
const resultOpen = () => !$("result").hidden;

/* ------------------------------------------------------------------ */
/* Actions                                                             */
/* ------------------------------------------------------------------ */
function setState(st, { fresh = false, animate = false, dur } = {}) {
  const newPuzzle = !G.st || st.puzzle !== G.st.puzzle;
  G.st = st;
  if (newPuzzle || fresh) {
    clearTimers();
    G.particles = [];
    G.plateFlash.clear();
    G.player = null;
    G.enterT0 = now();
    syncFromState(st);
    layout();
    renderLegend(st);
  } else {
    syncFromState(st, { animate, dur });
  }
  renderHud(st);
}

async function sendMove(action) {
  if (!G.st || G.st.done || resultOpen()) return;
  if (G.inflight) { G.pending = action; return; }
  if (G.st.mode !== "player") stopAgentLoop();
  G.inflight = true;
  G.lastActor = "player";
  try {
    const r = await api("/api/move", { action });
    G.st = r.state;
    if (r.event) applyEvent(r.event, r.state);
    renderHud(r.state);
  } catch (e) { toast("Lost contact with the game server. Is `levelforge play` still running?"); }
  finally { G.inflight = false; }
}

async function undo() {
  if (!G.st || G.inflight) return;
  stopAgentLoop();
  hideResult();
  G.inflight = true;
  try {
    const r = await api("/api/undo", {});
    G.pending = null;
    clearTimers();
    for (const b of G.boxes) { b.failT = -1e9; }
    setState(r.state, { animate: true, dur: reducedMotion.matches ? 60 : 150 });
    if (r.undone !== null) Sound.click();
  } finally { G.inflight = false; }
}

async function restart() {
  if (!G.st) return;
  stopAgentLoop();
  hideResult();
  const r = await api("/api/restart", {});
  G.pending = null;
  setState(r.state, { fresh: true });
}

async function newPuzzle() {
  stopAgentLoop();
  hideResult();
  const r = await api("/api/new", {});
  G.pending = null;
  setState(r.state, { fresh: true });
}

async function setMode(mode) {
  if (!G.st) return;
  stopAgentLoop();
  if (mode !== "player" && G.st.done) hideResult();
  Sound.unlock();
  const r = await api("/api/mode", { mode });
  G.paused = false;
  $("pause").setAttribute("aria-pressed", "false");
  G.st = r.state;
  renderHud(r.state);
  if (r.state.mode !== "player") scheduleAgent(180);
}

function stopAgentLoop() { clearTimeout(G.agentTimer); G.agentTimer = null; }
function scheduleAgent(ms) { stopAgentLoop(); G.agentTimer = setTimeout(agentTick, ms); }

async function agentTick() {
  G.agentTimer = null;
  if (!G.st || G.st.mode === "player" || G.st.done) return;
  if (G.paused) { scheduleAgent(200); return; }
  G.lastActor = G.st.mode;
  const r = await api("/api/agent_step", {});
  G.st = r.state;
  if (r.event) applyEvent(r.event, r.state);
  renderHud(r.state);
  if (r.state.mode !== "player" && !r.state.done) scheduleAgent(SPEEDS[G.speed]);
}

// behaviour cloning on the player's solves runs on the server: poll until it finishes
async function pollLearning() {
  G.polling = false;
  if (!G.st || !G.st.learning) return;
  const r = await api("/api/state");
  Object.assign(G.st, { learning: r.state.learning, notice: r.state.notice, has_model: r.state.has_model });
  renderHud(G.st);
}

/* ------------------------------------------------------------------ */
/* Input                                                               */
/* ------------------------------------------------------------------ */
window.addEventListener("keydown", (e) => {
  if (e.altKey || e.metaKey) return;
  const k = e.key;
  Sound.unlock();
  if ((e.ctrlKey && (k === "z" || k === "Z")) || (!e.ctrlKey && (k === "z" || k === "Z" || k === "Backspace"))) {
    e.preventDefault(); undo(); return;
  }
  if (e.ctrlKey) return;
  if (k in KEY_DIR) {
    e.preventDefault();
    if (resultOpen()) return;
    const a = KEY_DIR[k];
    if (G.inflight || (G.player && posOf(G.player).p < 0.72 && e.repeat)) G.pending = a;
    else sendMove(a);
    return;
  }
  if (k === "r" || k === "R") { restart(); return; }
  if (k === "n" || k === "N") { (G.st && G.st.random) ? newPuzzle() : restart(); return; }
  if (k === "Enter" && resultOpen() && document.activeElement?.tagName !== "BUTTON") {
    G.st.solved && G.st.random ? newPuzzle() : restart(); return;
  }
  if (k === "Escape" && resultOpen()) { $("result").hidden = true; return; }
  if (k === "1") return setMode("player");
  if (k === "2") return setMode("rl");
  if (k === "3") return setMode("astar");
  if (k === "m" || k === "M") return toggleSound();
  if (k === " " && G.st && G.st.mode !== "player") { e.preventDefault(); togglePause(); }
});

// swipe on touch screens
let swipe = null;
board.addEventListener("pointerdown", (e) => { swipe = { x: e.clientX, y: e.clientY }; Sound.unlock(); });
board.addEventListener("pointerup", (e) => {
  if (!swipe) return;
  const dx = e.clientX - swipe.x, dy = e.clientY - swipe.y;
  swipe = null;
  if (Math.max(Math.abs(dx), Math.abs(dy)) < 24) return;
  sendMove(Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? 3 : 2) : (dy > 0 ? 1 : 0));
});

for (const b of document.querySelectorAll(".seg-btn")) b.addEventListener("click", () => setMode(b.dataset.mode));
for (const b of document.querySelectorAll("[data-speed]")) {
  b.addEventListener("click", () => {
    G.speed = b.dataset.speed;
    for (const o of document.querySelectorAll("[data-speed]")) o.setAttribute("aria-pressed", String(o === b));
  });
}
$("pause").addEventListener("click", togglePause);
$("undo").addEventListener("click", undo);
$("restart").addEventListener("click", restart);
$("new").addEventListener("click", () => (G.st && G.st.random ? newPuzzle() : restart()));
$("sound").addEventListener("click", toggleSound);

function togglePause() {
  G.paused = !G.paused;
  $("pause").setAttribute("aria-pressed", String(G.paused));
  renderHud(G.st);
}
function toggleSound() {
  G.muted = !G.muted;
  localStorage.setItem("lf-muted", G.muted ? "1" : "0");
  syncSoundButton();
}
function syncSoundButton() {
  const b = $("sound");
  b.setAttribute("aria-pressed", String(!G.muted));
  b.setAttribute("aria-label", G.muted ? "Sound off (M)" : "Sound on (M)");
}

new ResizeObserver(() => { layout(); placeThumb(); }).observe($("stage"));

/* ------------------------------------------------------------------ */
(async function boot() {
  syncSoundButton();
  const r = await api("/api/state");
  setState(r.state, { fresh: true });
  requestAnimationFrame(frame);
})();
