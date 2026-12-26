// The curtain over the example message. It is pinned along the rail and free at the hem.

import { $, reducedMotion } from './dom.js';
import { drawCorners, drawCurtain, foldWave, points, prepare } from './cloth.js';

const stage = $('.stage'), veil = $('.veil'), grip = $('.grip'), folds = $('#folds'), corners = $('#cloth');

export const OPEN = 0.955, HALF = 0.5, CLOSED = 0;       // where the curtain's edge is: share of the width from the left
const FOLDS = 8;

let edge = OPEN;            // the top of the edge, on the rail (0-1)
let hem = null, hemSpeed = 0;   // the bottom of the edge, in pixels: it swings after the top like a pendulum
let glide = null;           // a movement in progress: {from, to, ms, done, t}
let frame = 0, last = 0;

function draw() {
  const W = stage.clientWidth, H = veil.offsetHeight, sway = hem - edge * W;
  const left = t => edge * W + sway * t ** 1.7 + Math.sin(t * 4.2) * 4 * (1 - edge);
  const xAt = (u, t) => left(t) + (W - left(t)) * u;
  const hemY = u => H - 9 + 7 * foldWave(u, FOLDS);
  // Cut the "what Gemini sees" layer to the curtain's shape: down the free edge, along the wavy hem, back up.
  const outline = [...points(t => [Math.max(-60, xAt(0, t)), t * hemY(0)]), ...points(u => [xAt(u, 1), hemY(u)], 90), [W, 0]];
  veil.style.clipPath = `polygon(${outline.map(([x, y]) => `${x.toFixed(1)}px ${y.toFixed(1)}px`).join()})`;
  const strips = Math.max(70, Math.min(200, Math.round((1 - edge) * W / 3)));
  drawCurtain(prepare(folds, W, H), xAt, H, strips, FOLDS, [84, 14, 42], [150, 56, 88]);
  grip.style.transform = `translate(${Math.max(0, xAt(0, 0.5))}px, ${H / 2 - 14}px)`;
  grip.setAttribute('aria-valuenow', Math.round(edge * 100));
  drawCorners(corners, sway);
}

function settle() {                       // draw it hanging still
  hem = edge * stage.clientWidth;
  hemSpeed = 0;
  draw();
}

const ease = t => (t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2);

function step(now) {
  const dt = Math.min(0.05, (now - last) / 1000 || 0.016);
  last = now;
  if (glide) {
    glide.t = Math.min(1, glide.t + dt * 1000 / glide.ms);
    edge = glide.from + (glide.to - glide.from) * ease(glide.t);
    if (glide.t === 1) { const { done } = glide; glide = null; done?.(); }
  }
  const W = stage.clientWidth;
  for (let i = 0; i < 10; i++) {          // the pendulum: pulled towards the top, slowed by the air
    hemSpeed += (70 * (edge * W - hem) - 7 * hemSpeed) * dt / 10;
    hem += hemSpeed * dt / 10;
  }
  const furthest = W * 0.16;
  hem = Math.max(edge * W - furthest, Math.min(edge * W + furthest, hem));
  draw();
  if (glide || Math.abs(hemSpeed) > 0.6 || Math.abs(hem - edge * W) > 0.3) frame = requestAnimationFrame(step);
  else { settle(); frame = 0; }
}

function wake() {
  if (!frame) { last = performance.now(); frame = requestAnimationFrame(step); }
}

/** Slide the curtain to a position. The promise ends when it gets there (or when something else moves it). */
let release = null;
export function moveTo(to, ms) {
  release?.();
  return new Promise(resolve => {
    release = resolve;
    if (reducedMotion) { glide = null; edge = to; settle(); resolve(); return; }
    glide = { from: edge, to, ms, done: resolve, t: 0 };
    wake();
  });
}

function drag(event) {
  const box = stage.getBoundingClientRect();
  release?.();
  glide = null;
  edge = Math.max(0, Math.min(OPEN, (event.clientX - box.left) / box.width));
  reducedMotion ? settle() : wake();
}

export function startCurtain() {
  stage.addEventListener('pointerdown', event => {
    if (stage.classList.contains('composing')) return;     // typing, not dragging
    stage.setPointerCapture(event.pointerId);
    drag(event);
  });
  stage.addEventListener('pointermove', event => { if (stage.hasPointerCapture(event.pointerId)) drag(event); });
  grip.addEventListener('keydown', event => {
    const by = { ArrowLeft: -0.05, ArrowRight: 0.05 }[event.key];
    if (!by) return;
    event.preventDefault();
    moveTo(Math.max(0, Math.min(OPEN, edge + by)), 260);
  });
  settle();
  new ResizeObserver(() => { if (!frame) settle(); }).observe(stage);
  document.fonts.ready.then(() => { if (!frame) settle(); });
}
