// "You decide what counts as private": one switch per label. The same switches apply to a visitor's own message.

import { $, el, reducedMotion } from './dom.js';
import { LABEL_ROWS } from './examples.js';

const NAMES = {
  PERSON: 'Names', ORG: 'Companies', ADDRESS: 'Addresses', PHONE: 'Phone numbers', EMAIL: 'Emails', DOB: 'Dates of birth',
  BANK_ACCOUNT: 'Bank accounts', CARD_NUMBER: 'Card numbers', AADHAAR: 'Aadhaar', PAN: 'PAN', UPI_ID: 'UPI IDs',
  PASSPORT: 'Passports', IP_ADDRESS: 'IP addresses', API_KEY: 'API keys', PASSWORD: 'Passwords', OTHER_ID: 'Other ID numbers',
};
const switches = new Map();                    // label -> its checkbox

/** The labels that are switched off right now, e.g. ["ORG", "DOB"]. */
export const labelsOff = () => [...switches].filter(([, box]) => !box.checked).map(([label]) => label);

function update() {
  const all = switches.size, seen = labelsOff().length;
  $('#count').textContent = seen === 0 ? 'Gemini sees none of these'
    : seen === all ? 'Gemini sees all of these' : `Gemini sees ${seen} of these ${all}`;
  $('#all').textContent = seen === all ? 'Turn everything on' : 'Turn everything off';
}

export function startSwitches() {
  for (const [label, real, standIn] of LABEL_ROWS) {
    const row = el('label'), box = el('input'), value = el('span', 'val');
    box.type = 'checkbox';
    box.checked = true;
    box.setAttribute('role', 'switch');
    value.append(el('span', 'r', real), el('span', 'f', standIn));
    row.append(box, el('b', '', NAMES[label]), value);
    $('.rows').append(row);
    switches.set(label, box);
  }
  $('.rows').addEventListener('change', update);
  $('#all').onclick = () => {
    const on = labelsOff().length === switches.size;
    [...switches.values()].forEach((box, i) => setTimeout(() => { box.checked = on; update(); }, reducedMotion ? 0 : i * 35));
  };
  update();
}
