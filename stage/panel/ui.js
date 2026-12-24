// Small DOM helpers. Nothing here builds markup from strings: nodes are created and text is set with textContent.

export function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined || v === false) continue;
      if (k === 'class') el.className = v;
      else if (k === 'text') el.textContent = v;
      else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
      else if (k === 'value' || k === 'checked' || k === 'disabled' || k === 'selected') el[k] = v;
      else el.setAttribute(k, v === true ? '' : String(v));
    }
  }
  add(el, kids);
  return el;
}

function add(el, kids) {
  for (const k of kids) {
    if (k === null || k === undefined || k === false) continue;
    if (Array.isArray(k)) add(el, k);
    else if (k instanceof Node) el.appendChild(k);
    else el.appendChild(document.createTextNode(String(k)));
  }
}

// Like Element.append, but arrays are flattened and null is skipped.
export function append(el, ...kids) { add(el, kids); return el; }

export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
export const clone = (o) => JSON.parse(JSON.stringify(o));

export function debounce(fn, ms) {
  let t = null;
  return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };
}

// Two quick taps in the same spot (within 14 px and 350 ms), neither of them a drag. Two quick adjustments at
// different places are not a double-tap.
export function onDoubleTap(el, fn) {
  let last = null, start = null;
  el.addEventListener('pointerdown', (e) => { start = { x: e.clientX, y: e.clientY }; });
  el.addEventListener('pointerup', (e) => {
    const now = performance.now();
    const moved = !start || Math.hypot(e.clientX - start.x, e.clientY - start.y) > 4;
    start = null;
    if (moved) { last = null; return; }
    if (last && now - last.t < 350 && Math.hypot(e.clientX - last.x, e.clientY - last.y) <= 14) { last = null; fn(); }
    else last = { t: now, x: e.clientX, y: e.clientY };
  });
}

// Tracks whether a pointer is held on an element (a slider). The press is captured so the release always arrives,
// and the drag ends on pointerup, pointercancel, lostpointercapture, a window blur, or after 5 s without any
// pointer event (a release that was lost). state.down, state.releasedAt; onStart() runs at the press.
const activeDrags = new Set();
let blurHooked = false;
export function dragState(el, onStart) {
  const st = { down: false, releasedAt: -1e9, timer: null };
  const end = () => {
    if (!st.down) return;
    st.down = false; st.releasedAt = performance.now();
    clearTimeout(st.timer); st.timer = null;
    activeDrags.delete(st);
  };
  st.end = end;
  const arm = () => { clearTimeout(st.timer); st.timer = setTimeout(end, 5000); };
  el.addEventListener('pointerdown', (e) => {
    st.down = true; activeDrags.add(st); arm();
    try { el.setPointerCapture(e.pointerId); } catch { /* a pointer that is already gone */ }
    if (onStart) onStart(e);
  });
  el.addEventListener('pointermove', () => { if (st.down) arm(); });
  el.addEventListener('input', () => { if (st.down) arm(); });
  for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture']) el.addEventListener(ev, end);
  if (!blurHooked) {
    blurHooked = true;
    window.addEventListener('blur', () => { for (const s of [...activeDrags]) s.end(); });
  }
  return st;
}

// The element is marked data-hold: it has a long press of its own, so the MIDI learn long press leaves it alone (midi_view.js).
export function onLongPress(el, fn, ms = 550) {
  let t = null, fired = false;
  el.dataset.hold = '1';
  // the release of a press that fired counts as "just long-pressed" too, however long the finger stayed: its click is not a tap
  const stop = () => { clearTimeout(t); t = null; if (fired) { fired = false; el.dataset.longpress = String(performance.now()); } };
  el.addEventListener('pointerdown', () => { stop(); t = setTimeout(() => { t = null; fired = true; el.dataset.longpress = String(performance.now()); fn(); }, ms); });
  for (const ev of ['pointerup', 'pointercancel', 'pointerleave', 'pointermove']) el.addEventListener(ev, ev === 'pointermove' ? () => {} : stop);
}
export function justLongPressed(el) {
  const t = Number(el.dataset.longpress || 0);
  return t && performance.now() - t < 600;
}

// A select built from [[value, label], ...]. Returns {el, set(value)}.
export function makeSelect(options, value, onChange, cls = '') {
  const el = h('select', { class: 'sel ' + cls }, options.map(([v, l]) => h('option', { value: String(v), text: l })));
  el.value = String(value);
  el.addEventListener('change', () => onChange(el.value));
  return { el, set(v) { if (document.activeElement !== el) el.value = String(v); } };
}

// For a button that removes something by its position in a list: a second tap on the same button within `ms` does nothing.
// The list is rebuilt (with new buttons) when the change arrives, so a double tap never removes the item that moved up.
export function tapOnce(fn, ms = 1200) {
  let at = -1e9;
  return (e) => { const now = performance.now(); if (now - at < ms) return; at = now; fn(e); };
}

export function btn(label, onClick, cls = '', attrs = {}) {
  return h('button', Object.assign({ type: 'button', class: 'btn ' + cls, text: label, onclick: onClick }, attrs));
}

// Binders: small functions that refresh a widget in place whenever the structure changes.
const binders = new Set();
export function bind(el, fn) { const b = { el, fn }; binders.add(b); fn(); return b; }
export function runBinders(comp) {
  for (const b of binders) {
    if (!b.el.isConnected) { binders.delete(b); continue; }
    b.fn(comp);
  }
}

// What a person is typing is never thrown away by a rebuild: an input that has been typed in (and not yet committed
// with Enter or by leaving it) is marked dirty, and livePanel() puts its text, focus and caret into the new copy.
document.addEventListener('input', (e) => {
  const t = e.target;
  if (t && t.dataset && (t.tagName === 'TEXTAREA' || (t.tagName === 'INPUT' && !['range', 'checkbox', 'radio', 'button', 'file'].includes(t.type)))) t.dataset.dirty = '1';
}, true);
document.addEventListener('change', (e) => { const t = e.target; if (t && t.dataset && t.dataset.dirty) delete t.dataset.dirty; }, true);
// A dropdown that was used with a finger or the mouse does not keep the focus (it would take Space and the letter keys of the
// show); nor does a text field after Enter. A dropdown driven from the keyboard keeps it, so the arrow keys go on working.
let fieldKey = { el: null, at: -1e9, key: '' };
document.addEventListener('keydown', (e) => { fieldKey = { el: e.target, at: performance.now(), key: e.key }; }, true);
document.addEventListener('change', (e) => {
  const t = e.target;
  if (!t || !t.tagName || t !== document.activeElement) return;
  const keyed = fieldKey.el === t && performance.now() - fieldKey.at < 80;
  if (t.tagName === 'SELECT' ? !keyed : (t.tagName === 'INPUT' && keyed && fieldKey.key === 'Enter' && !t.closest('[role="dialog"], [aria-modal]'))) t.blur();
});
export const isDirty = (el) => !!(el && el.dataset && el.dataset.dirty === '1');

// Typed text belongs to what the panel showed when it was typed (root.dataset.owner: a clip, a layer). When a rebuild shows
// another owner, the text is dropped: it must never land in the other clip's or layer's field.
const typingKey = (el) => (el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.name || '') + '|' + (el.type || '');
function typedFields(root) {
  const out = [];
  for (const el of root.querySelectorAll('input[data-dirty="1"], textarea[data-dirty="1"]')) {
    out.push({ owner: root.dataset.owner || '', key: typingKey(el), value: el.value, focus: el === document.activeElement, a: el.selectionStart, b: el.selectionEnd });
  }
  return out;
}
function restoreFields(root, saved) {
  const used = new Set();
  for (const f of saved) {
    if (f.owner !== (root.dataset.owner || '')) continue;
    const el = [...root.querySelectorAll('input, textarea')].find((x) => !used.has(x) && typingKey(x) === f.key);
    if (!el) continue;
    used.add(el);
    el.value = f.value;
    el.dataset.dirty = '1';
    if (f.focus) { el.focus(); try { el.setSelectionRange(f.a, f.b); } catch { /* a type with no caret */ } }
  }
}

// True while a panel is being rebuilt: the browser reports the old focused field as left, which is not the person leaving it.
let rebuilding = 0;
export const isRebuilding = () => rebuilding > 0;

// A panel that rebuilds only when its signature changes. The scroll position and any half-typed text carry over.
export function livePanel(root, sig, build) {
  let last = null;
  return (comp) => {
    const s = sig(comp);
    if (s === last) return;
    last = s;
    const typed = typedFields(root);
    const sc = root.querySelector('.gridscroll');
    const keep = { rt: root.scrollTop, rl: root.scrollLeft, st: sc ? sc.scrollTop : 0, sl: sc ? sc.scrollLeft : 0 };
    rebuilding += 1;
    try {
      root.replaceChildren();
      build(root, comp);
    } finally { rebuilding -= 1; }
    root.scrollTop = keep.rt; root.scrollLeft = keep.rl;
    const sc2 = root.querySelector('.gridscroll');
    if (sc2) { sc2.scrollTop = keep.st; sc2.scrollLeft = keep.sl; }
    restoreFields(root, typed);
  };
}

// A floating popover next to an anchor. Closes on outside tap or Escape (main.js). The outside-tap listener is
// removed whenever the popover closes, however it closes.
let openPop = null, popAway = null;
export function popoverOpen() { return !!openPop; }
export function closePopover() {
  if (popAway) { document.removeEventListener('pointerdown', popAway, true); popAway = null; }
  if (openPop) { openPop.remove(); openPop = null; }
}
export function popover(anchor, content) {
  closePopover();
  const pop = h('div', { class: 'popover' }, content);
  document.body.appendChild(pop);
  const r = anchor.getBoundingClientRect();
  const w = pop.offsetWidth, ht = pop.offsetHeight;
  pop.style.left = clamp(r.left, 8, Math.max(8, window.innerWidth - w - 8)) + 'px';
  const top = 8 + (parseFloat(document.documentElement.style.getPropertyValue('--safe-top')) || 0);       // never over the bar with BLACKOUT (safe_top.js)
  pop.style.top = clamp(r.bottom + 4, top, Math.max(top, window.innerHeight - ht - 8)) + 'px';
  openPop = pop;
  const away = (e) => { if (!pop.contains(e.target)) closePopover(); };
  setTimeout(() => { if (openPop === pop) { popAway = away; document.addEventListener('pointerdown', away, true); } }, 0);
  return pop;
}

export function isTyping(e) {
  const t = e.target;
  return !!t && (t.tagName === 'INPUT' && !['range', 'checkbox', 'button'].includes(t.type) || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable);
}

export function plural(n, word) { return n + ' ' + word + (n === 1 ? '' : 's'); }
