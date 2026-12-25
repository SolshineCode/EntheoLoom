// The eight macro dials (comp/macro0 .. comp/macro7) as a slim strip above the bottom panels. A dial does nothing by itself:
// a control follows it when it has a Sound source of kind Dial. Each dial has a name you can type (kept in this browser's
// localStorage for now), and its tooltip lists the controls that follow it right now. The Dials button in the middle bar
// opens and closes the strip (closed at first, the choice is remembered); on the Sound & MIDI tab the dials always show.
import { h, btn } from './ui.js';
import { S, on, paramInfo } from './state.js';
import { makeControl } from './control.js';
import { pretty } from './fxlist.js';
import { onTab } from './tabs.js';

const NAMES_KEY = 'stage.macro.names', OPEN_KEY = 'stage.macros.open', COUNT = 8;

function store(key, value) {
  try { if (value === undefined) return localStorage.getItem(key); localStorage.setItem(key, value); } catch { /* storage blocked: nothing is remembered */ }
  return null;
}
function loadNames() {
  try { const v = JSON.parse(store(NAMES_KEY) || '[]'); return Array.isArray(v) ? v.map((x) => (typeof x === 'string' ? x : '')) : []; } catch { return []; }
}

// Every control that has a driver of kind "macro" on dial `i`, as short plain phrases: [[i, [phrase, ...]], ...] for all dials.
export function macroUsers() {
  const out = Array.from({ length: COUNT }, () => []);
  const comp = S.comp;
  if (!comp) return out;
  const scan = (bank, where, what) => {
    if (!bank) return;
    for (const [name, b] of Object.entries(bank)) {
      for (const d of (b && b.drivers) || []) {
        if (d && d.kind === 'macro' && d.enabled !== false && Number.isInteger(d.index) && d.index >= 0 && d.index < COUNT) out[d.index].push(where + ' ' + (what ? what + ' ' : '') + pretty(name).toLowerCase());
      }
    }
  };
  const owner = (o, where) => {
    scan(o.params, where);
    for (const e of o.effects || []) { scan(e.params, where, pretty(e.type)); if (e.selection) scan(e.selection.params, where, pretty(e.type) + ' selection'); }
    if (o.selection) scan(o.selection.params, where, 'selection');
    if (o.motion) scan(o.motion.params, where, 'motion');
  };
  scan(comp.params, 'the show');
  comp.layers.forEach((l, i) => owner(l, 'Layer ' + (i + 1)));
  comp.decks.forEach((d, di) => { for (const s of Object.values(d.slots)) owner(s, (comp.decks.length > 1 ? 'Deck ' + (di + 1) + ' ' : '') + 'clip "' + s.name + '"'); });
  return out;
}

export function initMacros(midbar) {
  const app = document.getElementById('app'), bottom = document.getElementById('bottom');
  const names = loadNames();
  const saved = store(OPEN_KEY);
  let open = saved === '1';

  const bar = h('section', { id: 'macros', class: 'panel macrobar', 'aria-label': 'Macro dials', 'data-ui': 'macros' });
  const dials = [];
  for (let i = 0; i < COUNT; i++) {
    const name = h('input', { type: 'text', class: 'mname', maxlength: 14, value: names[i] || 'Dial ' + (i + 1), 'aria-label': 'Name of dial ' + (i + 1), spellcheck: 'false' });
    const ctl = makeControl({ path: 'comp/macro' + i, label: 'Dial ' + (i + 1), p: paramInfo('comp', 'macro' + i), bare: true });
    ctl.el.removeAttribute('title');
    const slider = ctl.el.querySelector('input');
    const wrap = h('div', { class: 'mdial', 'data-i': i }, name, ctl.el);
    name.addEventListener('input', () => { names[i] = name.value; tips(); });
    name.addEventListener('change', () => { names[i] = name.value.trim(); if (!names[i]) name.value = 'Dial ' + (i + 1); store(NAMES_KEY, JSON.stringify(names)); tips(); });
    dials.push({ i, name, slider, wrap });
    bar.appendChild(wrap);
  }
  // the tooltip of each dial: its name and what follows it
  function tips() {
    const users = macroUsers();
    for (const d of dials) {
      const nm = (names[d.i] || '').trim() || 'Dial ' + (d.i + 1), u = users[d.i];
      const list = u.length ? 'Moves ' + u.slice(0, 8).join(', ') + (u.length > 8 ? ' and ' + (u.length - 8) + ' more' : '') + '.' : 'Nothing follows it yet: give a control a Sound source of kind Dial ' + (d.i + 1) + '.';
      const t = nm + ' (dial ' + (d.i + 1) + '). ' + list;
      d.wrap.title = t; d.name.title = t + ' Type here to rename it.'; d.slider.title = t + ' Double-tap to put it back to 0.';
      d.slider.setAttribute('aria-label', nm);
      d.wrap.classList.toggle('used', u.length > 0);
    }
    paintToggle(users);
  }

  const toggle = btn('Dials', () => setOpen(!open), '', { 'aria-pressed': 'false', 'data-ui': 'midbar.dials' });
  const badge = h('span', { class: 'dialsn', hidden: true });
  toggle.appendChild(badge);
  function paintToggle(users) {
    const n = (users || macroUsers()).filter((u) => u.length).length;
    badge.hidden = n === 0;
    if (badge.textContent !== String(n)) badge.textContent = String(n);
    toggle.title = 'Dials: show or hide the eight macro dials. ' + (n ? n + (n === 1 ? ' dial is' : ' dials are') + ' in use.' : 'No dial is in use yet.');
  }
  function setOpen(v, remember = true) {
    open = v;
    bar.hidden = !open;
    app.classList.toggle('dials-open', open);
    toggle.classList.toggle('on', open);
    toggle.setAttribute('aria-pressed', String(open));
    if (remember) store(OPEN_KEY, open ? '1' : '0');
  }
  const anchor = midbar.querySelector('.brk');
  midbar.insertBefore(toggle, anchor);
  bottom.before(bar);
  setOpen(open, false);
  onTab('sound', (v) => { bar.hidden = !v && !open; });         // on the Sound & MIDI tab the dials always show
  tips();
  on('structure', tips);
}
