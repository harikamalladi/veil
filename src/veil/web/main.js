// The first screen: the examples, and the visitor's own message.

import { $, el, reducedMotion, renderParts } from './dom.js';
import { CLOSED, HALF, OPEN, moveTo, startCurtain } from './curtain.js';
import { EXAMPLES } from './examples.js';
import { startHow } from './how.js';
import { labelsOff, startSwitches } from './switches.js';

const stage = $('.stage'), sheet = $('.base'), underVeil = $('.txt'), note = $('.source'), button = $('.go'), tabs = $('.pick');
const LONGEST = 1000;                         // characters; the server checks this too

function paragraph(who, parts) {
  const p = el('p'), text = el('span', 'body');
  text.append(...renderParts(parts));
  p.append(el('span', 'who', who), text);
  return p;
}

/** Put a conversation on both layers: the sheet (real details) and the curtain (stand-ins). */
function showConversation(message, reply) {
  for (const layer of [sheet, underVeil]) {
    layer.replaceChildren(paragraph('You', message));
    if (reply) layer.append(paragraph('Gemini', reply));
  }
}

function say(text, loud = false) {
  note.textContent = text;
  note.classList.toggle('loud', loud);
}

const pressTab = tab => [...tabs.children].forEach(t => t.setAttribute('aria-pressed', t === tab));
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

// Each new action gets a number. If the visitor starts something else meanwhile, the older one stops quietly.
let action = 0;

async function showExample(i, tab) {
  const mine = ++action;
  pressTab(tab);
  await moveTo(CLOSED, 650);
  if (mine !== action) return;
  stage.classList.remove('composing');
  button.disabled = false;
  button.textContent = 'Write your own message';
  showConversation(EXAMPLES[i].message, EXAMPLES[i].reply);
  say('A real answer from Gemini, saved earlier. Everyone in it is made up.');
  moveTo(HALF, 1100);
}

function compose() {
  action++;
  pressTab(null);
  const form = el('div', 'compose'), label = el('label', '', 'Your message'), box = el('textarea'), left = el('span', 'left');
  label.htmlFor = box.id = 'own';
  box.maxLength = LONGEST;
  box.placeholder = 'Hi, I’m Meera Nair. Please remind Rohith that my UPI ID is meera.nair@oksbi…';
  box.oninput = () => { left.textContent = box.value.length > LONGEST * 0.8 ? `${LONGEST - box.value.length} characters left` : ''; };
  form.append(label, box, el('strong', '', 'Don’t paste real personal data here.'), left);
  sheet.replaceChildren(form);
  underVeil.replaceChildren();
  stage.classList.add('composing');
  button.textContent = 'Hide and send';
  const off = labelsOff().length;
  say(off ? `You’ve switched off ${off} of the 16 kinds below, so Gemini will see those. Veil will hide the rest.` : 'Veil will hide all sixteen kinds of private detail. You can switch some off further down.');
  moveTo(OPEN, 800);
  box.focus({ preventScroll: true });
}

/** Read the server's answer line by line: first the hidden message, then (after Gemini) the reply. */
async function* linesOf(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let waiting = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    waiting += value;
    const lines = waiting.split('\n');
    waiting = lines.pop();
    for (const line of lines) if (line) yield JSON.parse(line);
  }
}

async function send() {
  const text = $('#own').value.trim();
  if (!text) { say('Write a message first.', true); $('#own').focus(); return; }
  const mine = ++action;
  button.disabled = true;
  stage.classList.remove('composing');
  sheet.replaceChildren(paragraph('You', [text]));
  underVeil.replaceChildren(el('p', '', 'Looking for private details…'));
  say('Veil is reading your message.', true);
  const closing = moveTo(CLOSED, 900);
  let problem = '', hidden = 0;
  try {
    const response = await fetch('/demo/message', {
      method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ text, off: labelsOff() }),
    });
    if (!response.ok) {
      problem = (await response.json().catch(() => ({}))).problem ?? 'Veil couldn’t handle that message. Try again.';
      underVeil.replaceChildren(el('p', '', 'Nothing was sent.'));
    } else {
      let message = [text];
      for await (const line of linesOf(response)) {
        if (mine !== action) return;
        if (line.message) {
          message = line.message;
          hidden = line.hidden;
          await closing;
          if (mine !== action) return;
          showConversation(message);
          say(hidden ? `${plural(hidden, 'private detail')} hidden. Gemini is answering…` : 'Veil found nothing private here. Gemini is answering…', true);
        } else if (line.reply) {
          showConversation(message, line.reply);
          say(hidden ? `${plural(hidden, 'private detail')} hidden from Gemini, ${line.back} put back in its answer. Drag the curtain to compare.`
                     : 'Veil found nothing private here, so Gemini got your words as they are.', true);
        } else if (line.problem) problem = line.problem;
      }
    }
  } catch {
    problem = 'The connection to Veil broke. Check your internet and try again.';
  }
  if (mine !== action) return;
  if (problem) say(problem, true);
  await closing;
  if (mine !== action) return;
  button.disabled = false;
  button.textContent = 'Write another message';
  moveTo(HALF, 1100);
}

EXAMPLES.forEach((example, i) => {
  const tab = el('button', '', example.name);
  tab.type = 'button';
  tab.onclick = () => showExample(i, tab);
  tabs.append(tab);
});
button.onclick = () => (stage.classList.contains('composing') ? send() : compose());

pressTab(tabs.firstElementChild);
showConversation(EXAMPLES[0].message, EXAMPLES[0].reply);
say('A real answer from Gemini, saved earlier. Everyone in it is made up.');
startCurtain();
startSwitches();
startHow();

// The opening: the curtain slides in, and "who you are" is briefly replaced by what Gemini sees instead.
const opening = action;
setTimeout(() => { if (action === opening) moveTo(HALF, 1700); }, 700);
if (!reducedMotion) {
  setTimeout(() => $('.swap').classList.add('on'), 1000);
  setTimeout(() => $('.swap').classList.remove('on'), 3300);
}
