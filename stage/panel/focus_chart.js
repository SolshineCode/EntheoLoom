// The focus chart (stage/focuschart.py): one switch to turn a projector's lens by. The same small row stands in Setup, beside the calibration
// aids of the Mapping tab, and on the phone (held while standing at the lens). While it is on, a note on every tab says so and switches it off.
import { h, btn, makeSelect } from './ui.js';
import { cmd } from './api.js';
import { S, on } from './state.js';
import { addSetupCard } from './setup.js';

const KINDS = [['bright', 'White on black'], ['dim', 'Dim, for a dark room'], ['inverted', 'Black on white'], ['grid', 'Grid and circles (keystone)']];
const TIP = 'Focus chart: letters, rings and fine lines on the projector, over the show, to turn the lens by. It is never recorded, never saved, and one press takes it off. BLACKOUT covers it.';
const state = () => (S.live && S.live.focus_chart) || {};

let wantAt = -1e9, want = false;
const isOn = () => (performance.now() - wantAt < 1200 ? want : !!state().on);
function send(v, more) { want = v; wantAt = performance.now(); cmd(Object.assign({ cmd: 'focus_chart', on: v }, more)); }

// where: 'panel' or 'phone' (its own larger buttons)
export function focusRow(where = 'panel') {
  const cls = where === 'phone' ? 'phone-btn' : 'toggle';
  let output = '';
  const kind = makeSelect(KINDS, 'bright', (v) => { if (isOn()) send(true, pick({ kind: v })); });
  kind.el.setAttribute('aria-label', 'Kind of focus chart');
  const outs = h('select', { class: 'sel', 'aria-label': 'Focus chart on which output', hidden: true });
  outs.addEventListener('change', () => { output = outs.value; if (isOn()) { send(false); send(true, pick({ kind: kind.el.value })); } });
  const pick = (o) => (output === '' ? o : Object.assign(o, { output: Number(output) }));
  const b = btn('Focus chart', () => (isOn() ? send(false) : send(true, pick({ kind: kind.el.value }))), cls, { 'aria-pressed': 'false', 'data-ui': 'focus.toggle', title: TIP });
  const err = h('p', { class: 'dim', role: 'alert', hidden: true });
  const row = h('div', { class: 'focusrow' }, h('div', { class: 'row-inline' }, b, kind.el, outs), err);
  let sig = '';
  const paint = () => {
    const v = isOn(), st = state();
    b.classList.toggle('on', v);
    b.setAttribute('aria-pressed', String(v));
    if (where === 'phone') { const t = v ? 'Focus chart OFF' : 'Focus chart'; if (b.textContent !== t) b.textContent = t; }
    if (v && st.on && performance.now() - wantAt > 1200) kind.set(st.kind);
    const cfg = (S.live && S.live.outputs && S.live.outputs.config) || [];
    const s = cfg.map((o) => o.name).join('|');
    if (s !== sig) {
      sig = s;
      outs.replaceChildren(h('option', { value: '', text: 'On every output' }), ...cfg.map((o, i) => h('option', { value: String(i), text: (i + 1) + ' ' + (o.name || 'output') })));
      if (output !== '' && Number(output) >= cfg.length) output = '';
      outs.value = output;
      outs.hidden = cfg.length < 2;
    }
    if (err.textContent !== (st.error || '')) err.textContent = st.error || '';
    err.hidden = !st.error;
  };
  on('live', () => { if (row.isConnected) paint(); });
  paint();
  return row;
}

let card = null;
addSetupCard({
  order: 2,
  build() {
    card = h('section', { class: 'setup-card', 'aria-label': 'Focus chart' }, h('h3', { text: 'Focus chart' }), focusRow(),
      h('p', { class: 'dim', text: 'To turn the projector’s lens by. It covers the show until you press again. The phone has the same switch.' }));
    return card;
  },
  paint() {},
  closed() { card = null; },
});

// the note on every tab while a chart is up
export function initFocusNote(host) {
  const note = h('div', { class: 'focusnote', role: 'status', hidden: true, 'data-ui': 'focus.note' }, h('b', { text: 'FOCUS CHART' }), h('span', { text: 'is on the projector and covers the show.' }),
    btn('Switch it off', () => send(false), 'primary', { title: 'Take the focus chart off the projector.' }));
  host.appendChild(note);
  on('live', () => { const v = isOn(); if (note.hidden === v) note.hidden = !v; });
}
