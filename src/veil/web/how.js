// "How it works": the section stays pinned to the screen while one big curtain goes through four steps.
//   1 up   2 down to just below your message   3 all the way down   4 up again, with the real details back

import { $, el, reducedMotion, renderParts } from './dom.js';
import { drawCurtain, foldWave, points, prepare } from './cloth.js';

const STEPS = [
  { name: 'You write', title: 'You write as usual',
    text: 'Names, numbers, addresses. No need to censor yourself first.' },
  { name: 'Veil hides', title: 'Veil lowers the curtain',
    text: 'It covers your message and swaps each private detail for a stand-in, before anything leaves Veil.' },
  { name: 'Gemini answers', title: 'Gemini answers a stranger',
    text: 'Now the curtain hides everything. Gemini writes its reply using only the stand-ins.' },
  { name: 'Veil puts back', title: 'Your details come back',
    text: 'Veil puts every real value back where its stand-in was. You read an answer that looks like nothing was ever hidden.' },
];
const ME = ['Person_1', 'Meera Nair'], LANDLORD = ['Person_2', 'Rohith Kumar'];
const UPI = ['upi1@okexample', 'rohith.kumar@oksbi'], ACCOUNT = ['58970203557736', '50100482917736'];
const MESSAGE = ['I’m ', ME, '. Tell ', LANDLORD, ' I’ve sent ₹32,000 to ', UPI, ' from account ', ACCOUNT, '.'];
const REPLY = ['Hi ', LANDLORD, ', I’ve sent the ₹32,000 rent to ', UPI, ' from my account ', ACCOUNT, '. Thanks, ', ME];
const LAST = STEPS.length - 1;

const section = $('.how'), pin = $('.pin');

// Two copies of the same screen, exactly on top of each other: "day" with the real details, and "night" with the
// stand-ins, painted on the curtain. Night is cut off at the hem, so moving the hem swaps one for the other.
function buildLayer(kind) {
  const layer = el('div', kind === 'day' ? 'layer day real' : 'layer night fake');
  if (kind === 'night') { layer.append(el('canvas')); layer.setAttribute('aria-hidden', 'true'); }

  const say = el('div', 'say'), chat = el('div', 'chat'), message = el('p'), reply = el('p', 'rep back'), text = el('span', 't');
  STEPS.forEach(step => { const box = el('div'); box.append(el('h2', '', step.title), el('p', '', step.text)); say.append(box); });
  message.append(...renderParts(MESSAGE));
  text.append(...renderParts(REPLY));
  reply.append(text);
  chat.append(message, reply);
  const content = el('div', 'in');
  content.append(say, chat);

  const bar = el('div', 'steps'), row = el('div', 'in'), list = el('ol');
  row.style.display = 'block';
  STEPS.forEach((step, i) => {
    const item = el('li'), button = el('button', '', step.name);
    button.type = 'button';
    if (kind === 'night') button.tabIndex = -1;
    button.onclick = () => goTo(i);
    item.append(button);
    list.append(item);
  });
  row.append(list);
  bar.append(row);
  layer.append(content, bar);
  pin.append(layer);
  return layer;
}
const day = buildLayer('day'), night = buildLayer('night'), nightCloth = night.querySelector('canvas');

// ---------- drawing ----------
let hemY = -60, hemSpeed = 0, belowMessage = 0, clothHeight = 0;
const hemAt = step => [-60, belowMessage, pin.clientHeight + 70, -60][step];
const foldsFor = width => Math.max(5, width / 120);

function paintCloth() {                       // once per screen size; after that the picture only slides
  const W = pin.clientWidth;
  clothHeight = pin.clientHeight + 130;
  nightCloth.style.height = clothHeight + 'px';
  drawCurtain(prepare(nightCloth, W, clothHeight, 1), (u, t) => -24 + (W + 48) * u + Math.sin(t * 3 + u * 9) * 10,
              clothHeight, Math.round(W / 4), foldsFor(W), [66, 9, 32], [104, 28, 56]);
}

function placeReply() {                       // the reply starts below step 2's hem, so step 3 has something to cover
  const top = pin.getBoundingClientRect().top, replies = [day, night].map(l => l.querySelector('.rep'));
  replies.forEach(r => { r.style.marginTop = '0'; });
  const says = night.querySelectorAll('.say > div')[1].getBoundingClientRect().bottom - top;
  const message = night.querySelector('.chat p').getBoundingClientRect().bottom - top;
  belowMessage = Math.max(says, message) + 34;
  replies.forEach(r => { r.style.marginTop = belowMessage + 38 - message + 'px'; });
}

function draw() {
  const W = pin.clientWidth, waves = 8 + Math.min(26, Math.abs(hemSpeed) * 0.012);     // faster means wavier
  const y = u => Math.max(-80, hemY + waves * foldWave(u, foldsFor(W)) + Math.sin(u * 3.1 + hemY * 0.006) * waves * 0.7);
  const line = points(u => `${(u * W).toFixed(1)}px ${y(u).toFixed(1)}px`, 90).join();
  night.style.clipPath = `polygon(0 -80px, ${line}, ${W}px -80px)`;
  nightCloth.style.transform = `translate3d(0, ${Math.min(0, hemY + 45 - clothHeight)}px, 0)`;
}

function showWords(from, to) {
  const back = from === LAST || to === LAST, dayTitle = back ? LAST : 0, nightTitle = Math.max(1, Math.min(2, to));
  [day, night].forEach(layer => {
    const title = layer === day ? dayTitle : nightTitle;
    layer.querySelectorAll('.say > div').forEach((e, i) => e.classList.toggle('on', i === title));
    layer.querySelectorAll('li').forEach((e, i) => e.classList.toggle('on', i === to));
    layer.querySelector('.rep').classList.toggle('show', layer === night || back);
  });
}

// ---------- moving: the curtain runs on its own clock, one step at a time, so no step is skipped ----------
let wanted = 0, shown = 0, move = null, frame = 0, last = 0;

function tick(now) {
  const dt = Math.min(0.04, (now - last) / 1000 || 0.016), before = hemY;
  last = now;
  if (!move && shown !== wanted) {
    const to = shown + Math.sign(wanted - shown);
    move = { to, from: hemY, t: 0, ms: Math.abs(wanted - shown) > 1 ? 520 : 820 };
    showWords(shown, to);
  }
  if (move) {
    move.t = Math.min(1, move.t + dt * 1000 / move.ms);
    const eased = 1 - (1 - move.t) ** 3 * (1 + 1.05 * move.t);
    hemY = move.from + (hemAt(move.to) - move.from) * eased;
    if (move.t === 1) { shown = move.to; move = null; }
  }
  hemSpeed += ((hemY - before) / dt - hemSpeed) * Math.min(1, dt * 9);
  draw();
  if (move || shown !== wanted || Math.abs(hemSpeed) > 12) frame = requestAnimationFrame(tick);
  else { hemSpeed = 0; draw(); frame = 0; }
}

function show(step) {
  if (step === wanted && shown === step && !move) return;
  wanted = step;
  if (reducedMotion) { place(step); return; }
  if (!frame) { last = performance.now(); frame = requestAnimationFrame(tick); }
}

function place(step) {                         // jump straight to a step, no movement
  showWords(shown, step);
  wanted = shown = step;
  move = null;
  hemSpeed = 0;
  hemY = hemAt(step);
  draw();
}

// ---------- one swipe = one step ----------
// While the section is pinned the page can sit at any scroll position without looking different, so we hold it at
// the current step until the next swipe. The difficulty is a trackpad's long fading tail after one swipe: it must
// not count as a second one.
const length = () => section.offsetHeight - innerHeight;
const position = () => scrollY - section.offsetTop;
const inside = () => position() >= -1 && position() <= length() + 1;
const scrollFor = step => section.offsetTop + length() * step / LAST;
const jump = y => scrollTo({ top: y, behavior: 'instant' });
const nearest = () => Math.max(0, Math.min(LAST, Math.round(position() / length() * LAST)));
const hasNext = direction => (direction > 0 ? wanted < LAST : wanted > 0);

function goTo(step) { show(step); jump(scrollFor(step)); }

let lastWheel = 0, average = 0, steppedAt = 0, handAt = -1e9;
let waiting = false;        // true while the tail of the previous swipe fades out
let leaving = false;        // true once a swipe goes past the first or last step
let travelled = 0;

function onWheel(event) {
  if (event.ctrlKey || !event.deltaY) return;            // ctrl + wheel is zooming
  const now = performance.now(), unit = [1, 18, innerHeight][event.deltaMode] ?? 1;
  const delta = event.deltaY * unit, size = Math.abs(delta), direction = Math.sign(delta);
  const paused = now - lastWheel > 130, since = now - steppedAt;
  const newSwipe = paused || (since > 450 && size > average * 1.7 + 6) || (since > 700 && size > 20 && size >= average * 0.99);
  average = paused ? size : average * 0.6 + size * 0.4;
  lastWheel = handAt = now;

  if (!inside()) { leaving = false; waiting = true; travelled = 0; steppedAt = now; return; }
  if (leaving) return;
  if (waiting && !newSwipe) { if (event.cancelable) event.preventDefault(); return; }
  if (waiting) { waiting = false; travelled = 0; }
  if (!hasNext(direction)) { leaving = true; return; }
  if (event.cancelable) event.preventDefault();
  travelled = Math.sign(travelled) === direction ? travelled + delta : delta;
  if (Math.abs(travelled) >= 12) {
    travelled = 0;
    waiting = true;
    steppedAt = now;
    goTo(wanted + direction);
  }
}

let touchY = 0, touch = 'idle';                          // idle -> stepping -> done, or 'free' for normal scrolling
function onTouchStart(event) {
  touchY = event.touches[0].clientY;
  touch = event.touches.length > 1 ? 'free' : 'idle';
}
function onTouchMove(event) {
  handAt = performance.now();
  if (touch === 'free') return;
  const distance = touchY - event.touches[0].clientY, direction = Math.sign(distance);
  if (touch === 'idle') {
    if (!distance || !inside()) return;
    if (!hasNext(direction)) { touch = 'free'; leaving = true; return; }
    touch = 'stepping';
  }
  if (event.cancelable) event.preventDefault();
  if (touch === 'stepping' && Math.abs(distance) > 28) { touch = 'done'; goTo(wanted + direction); }
}

function onScroll() {
  if (!inside()) {
    leaving = false;
    show(position() < 0 ? 0 : LAST);
  } else if (!leaving) {
    const byHand = performance.now() - handAt < 1500;    // otherwise: keyboard, scrollbar or a link
    if (!byHand) show(nearest());
    else if (Math.abs(scrollY - scrollFor(wanted)) > 1) jump(scrollFor(wanted));
  }
}

export function startHow() {
  const setUp = () => {
    paintCloth();
    placeReply();
    place(position() < 0 ? 0 : nearest());
  };
  setUp();
  addEventListener('resize', setUp);
  document.fonts.ready.then(setUp);
  addEventListener('wheel', onWheel, { passive: false });
  addEventListener('scroll', onScroll, { passive: true });
  pin.addEventListener('touchstart', onTouchStart, { passive: true });
  pin.addEventListener('touchmove', onTouchMove, { passive: false });
  document.addEventListener('touchmove', () => { handAt = performance.now(); }, { passive: true });
}
