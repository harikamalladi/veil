// Small helpers used by every part of the page.

export const $ = selector => document.querySelector(selector);
export const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

/** Make an element. Text always goes in as textContent, so a visitor's message can never run as code. */
export function el(tag, className, text) {
  const e = document.createElement(tag);
  if (className) e.className = className;
  if (text != null) e.textContent = text;
  return e;
}

/**
 * Turn a list of parts into page elements. A part is plain text, or [stand-in, real value].
 * Each swapped value gets one box holding BOTH versions, as wide as the wider one. The page shows one or the
 * other, so the words around it never move when the curtain passes.
 */
export function renderParts(parts) {
  const nodes = [];
  let glued = 0;                                   // how much punctuation the previous box took from this text
  parts.forEach((part, i) => {
    if (typeof part === 'string') {
      nodes.push(document.createTextNode(part.slice(glued)));
      glued = 0;
      return;
    }
    const [standIn, real] = part;
    const next = parts[i + 1];
    const mark = typeof next === 'string' && /^[.,;]/.test(next) ? next[0] : '';   // keep "." next to its value
    glued = mark.length;

    // A long value made of words (an address) may wrap: only its first words share the box with the stand-in.
    let first = real + mark, rest = '';
    if (first.length > 30 && first.includes(' ')) {
      const words = first.split(' ');
      first = words.shift();
      while (words.length && first.length < standIn.length) first += ' ' + words.shift();
      rest = words.join(' ');
    }
    const box = el('span', first.length > 24 ? 's long' : 's');
    box.append(el('i', 'r', first), el('i', 'f', standIn + mark));
    nodes.push(box);
    if (rest) nodes.push(el('span', 'w', ' ' + rest));
  });
  return nodes;
}
