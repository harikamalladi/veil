// Drawing fabric. Everything here only draws; nothing decides when or why.

/** n+1 values of f(0) ... f(1): a smooth line as a list of points. */
export const points = (f, n = 20) => Array.from({ length: n + 1 }, (_, i) => f(i / n));

const TURN = 2 * Math.PI;
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);        // t=0 gives colour a, t=1 gives b
const rgb = c => `rgb(${c.map(Math.round)})`;

/** The folds are waves across the cloth; the extra sine makes them uneven, like real fabric. */
export const foldWave = (u, folds) => Math.cos(u * folds * TURN + 1.3 * Math.sin(u * 7 + 0.6));

/** Give a canvas the right number of pixels (sharp on high-density screens) and clear it. */
export function prepare(canvas, width, height, density = Math.min(2, devicePixelRatio || 1)) {
  const w = Math.round(width * density), h = Math.round(height * density);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const g = canvas.getContext('2d');
  g.setTransform(density, 0, 0, density, 0, 0);
  g.clearRect(0, 0, width, height);
  return g;
}

function strip(g, a, b) {                          // fill the thin area between two lines
  g.beginPath();
  a.forEach((p, i) => (i ? g.lineTo(...p) : g.moveTo(...p)));
  for (let i = b.length - 1; i >= 0; i--) g.lineTo(...b[i]);
  g.closePath();
  g.fill();
  g.stroke();
}

/** A hanging curtain: many thin vertical strips, light on the front of a fold and dark in its valley.
 *  xAt(u, t) says where the point u across (0-1) and t down (0-1) is. */
export function drawCurtain(g, xAt, height, strips, folds, dark, light) {
  const line = u => points(t => [xAt(u, t), t * height], 16);
  let previous = line(0);
  g.lineWidth = 0.9;
  for (let i = 1; i <= strips; i++) {
    const u = i / strips, next = line(u);
    g.fillStyle = g.strokeStyle = rgb(mix(dark, light, (0.5 + 0.5 * foldWave(u, folds)) ** 1.5));
    strip(g, previous, next);
    previous = next;
  }
}

function bezier(p, t) {
  const m = 1 - t;
  return [0, 1].map(k => m ** 3 * p[0][k] + 3 * m * m * t * p[1][k] + 3 * m * t * t * p[2][k] + t ** 3 * p[3][k]);
}

const DEEP = [58, 6, 26], WINE = [128, 34, 68], PINK = [236, 172, 188];

/** Silk stretched between two curves, with a thin chartreuse edge. */
function drape(g, from, to, strips, folds, seed, sway) {
  const N = 46;
  const line = s => points(t => {
    const a = bezier(from, t), b = bezier(to, t);
    const ripple = Math.sin(s * folds * TURN + seed + t * 2.2) * (5 + 13 * t);
    return [a[0] + (b[0] - a[0]) * s + ripple * 0.6 - sway * t * t * 0.35, a[1] + (b[1] - a[1]) * s + ripple * 0.5];
  }, N);
  const first = line(0);
  let previous = first;
  g.lineWidth = 0.8;
  for (let i = 1; i <= strips; i++) {
    const s = i / strips, next = line(s);
    const light = (0.5 + 0.5 * Math.sin(s * folds * TURN + seed + 1.1)) ** 1.7;
    const shade = g.createLinearGradient(...previous[0], ...previous[N]);
    [[0, 0.35], [0.35, 1], [0.7, 0.6], [1, 0.25]].forEach(([at, strength]) => {
      const v = light * strength;
      shade.addColorStop(at, rgb(v < 0.5 ? mix(DEEP, WINE, v * 2) : mix(WINE, PINK, (v - 0.5) * 1.5)));
    });
    g.fillStyle = g.strokeStyle = shade;
    strip(g, previous, next);
    previous = next;
  }
  g.strokeStyle = '#d4f13c';
  g.lineWidth = 1.6;
  g.beginPath();
  first.forEach((p, i) => (i ? g.lineTo(...p) : g.moveTo(...p)));
  g.stroke();
}

/** The silk in the two right-hand corners of the first screen. */
export function drawCorners(canvas, sway = 0) {
  const W = canvas.clientWidth, H = canvas.clientHeight, g = prepare(canvas, W, H);
  const k = Math.min(1, Math.max(0.33, W / 1280));                       // smaller on phones
  const top = (x, y) => [W - x * k, y * k], bottom = (x, y) => [W - x * k, H - y * k];
  drape(g, [top(450, -30), top(330, 170), top(130, 190), top(-90, 640)],
           [top(-20, -60), top(-40, 60), top(-90, 200), top(-190, 420)], 150, 5, 0.4, sway);
  drape(g, [bottom(470, -30), bottom(300, 20), bottom(190, 120), bottom(-40, 135)],
           [bottom(240, -70), bottom(180, -60), bottom(90, -30), bottom(-40, -20)], 80, 3, 2, sway * 0.5);
}
