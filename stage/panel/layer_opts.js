// Layer launch options (Ignore column, Fader start, the layer's autopilot), the luma key sliders shown only for the key
// blends, the global AUTOPILOT switch in the middle bar, and a column's own launch step in its header menu.
// DESIGN.md "Clip and layer launch options" sections 2, 7 and 8, and "Renderer additions" (blends).
import { h, btn, makeSelect, bind, closePopover } from './ui.js';
import { cmd } from './api.js';
import { S, layerView, paramInfo, paramList, baseOf, on } from './state.js';
import { M } from './mapping_state.js';
import { makeControl } from './control.js';
import { nfold, unitPairs, UNIT_LABEL, AUTO_LABEL } from './clip_opts.js';

const AUTO_DEFAULT = { action: 'off', after: 4, unit: 'loops' };

function switchBtn(label, tip, get, onFlip) {
  const b = h('button', { type: 'button', class: 'btn toggle', 'aria-label': label, 'aria-pressed': 'false', title: tip });
  const paint = () => { const v = !!get(); b.classList.toggle('on', v); b.setAttribute('aria-pressed', String(v)); b.textContent = v ? 'On' : 'Off'; };
  b.addEventListener('click', () => onFlip(!get()));
  bind(b, paint);
  return h('div', { class: 'fld inline sw' }, b, h('span', { class: 'clabel', text: label }));
}

// The fold under the layer's transition and selection: LAUNCH OPTIONS.
export function layerOptions(i) {
  const L = () => layerView(i);
  const set = (extra) => cmd(Object.assign({ cmd: 'layer_set', layer: i }, extra));
  const ap = () => Object.assign({}, AUTO_DEFAULT, (L() && L().autopilot) || {});
  const action = makeSelect(Object.entries(AUTO_LABEL).map(([k, v]) => [k, k === 'off' ? 'Off (stays on its clip)' : 'Then: ' + v.toLowerCase()]), ap().action,
    (v) => set({ autopilot: { action: v } }));
  action.el.setAttribute('aria-label', 'Autopilot, this layer');
  action.el.title = 'Autopilot for this layer: while AUTOPILOT is on in the middle bar, it launches the next, previous, a random or the first clip of this row when the playing one has run its time.';
  const after = h('input', { type: 'number', class: 'num', min: 1, max: 256, step: 1, 'aria-label': 'Autopilot after, this layer', title: 'After how many loops or bars the autopilot moves on (1 to 256).' });
  after.addEventListener('change', () => { const v = Math.round(Number(after.value)); if (after.value.trim() !== '' && v >= 1 && v <= 256) set({ autopilot: { after: v } }); });
  const unit = makeSelect([['loops', 'loops of the clip'], ['bars', 'bars of music']], ap().unit, (v) => set({ autopilot: { unit: v } }));
  unit.el.setAttribute('aria-label', 'Autopilot counts, this layer');
  unit.el.title = 'Count loops of the playing clip, or bars of the music.';
  const more = h('div', { class: 'row-inline auto-more' }, h('span', { class: 'clabel', text: 'after' }), after, unit.el);
  bind(action.el, () => {
    const a = ap();
    action.set(a.action);
    unit.set(a.unit);
    if (document.activeElement !== after) after.value = a.after;
    more.hidden = a.action === 'off';
  });
  return nfold('layeropts', 'LAUNCH OPTIONS', 'layerpanel.launch_options', () => {
    const x = L();
    if (!x) return '';
    const parts = [];
    if (x.ignore_column) parts.push('ignores columns');
    if (x.fader_start) parts.push('fader start');
    if (x.stable) parts.push('stable layer');
    const a = ap();
    if (a.action !== 'off') parts.push('autopilot: ' + AUTO_LABEL[a.action].toLowerCase());
    return parts.join(' · ') || 'normal';
  }, [
    switchBtn('Ignore column launches', 'Ignore column launches: tapping a column number (or a timeline column cue) leaves this layer alone. Its own cells still launch.',
      () => L() && L().ignore_column, (v) => set({ ignore_column: v })),
    switchBtn('Fader start', 'Fader start: raising this layer\'s opacity fader from zero starts its clip again from the beginning.',
      () => L() && L().fader_start, (v) => set({ fader_start: v })),
    switchBtn('Stable layer', 'Stable layer: the steady base under the changing layers. The Full show, the co-pilot, the autopilot and AI helpers change its clip only when that clip ends. Long clips go here. You can always change it by hand.',
      () => L() && L().stable, (v) => set({ stable: v })),
    h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Autopilot, this layer' }), action.el), more,
  ]);
}

// The two key sliders of the luma key blends (paths layer/<i>/key_threshold and key_soft), shown only for those blends.
export function keyBox(i) {
  const keys = () => (S.meta && Array.isArray(S.meta.key_blends) ? S.meta.key_blends : ['luma_key', 'luma_key_inv']);
  const thr = makeControl({ path: 'layer/' + i + '/key_threshold', label: 'Key level', p: paramInfo('layer', 'key_threshold'), compact: true });
  const soft = makeControl({ path: 'layer/' + i + '/key_soft', label: 'Key softness', p: paramInfo('layer', 'key_soft'), compact: true });
  thr.el.title = 'Key level: how bright a part must be to stay (Luma key) or to go (Luma key, bright parts).';
  soft.el.title = 'Key softness: how gently the kept parts fade into the see-through parts.';
  const box = h('div', { class: 'keybox', 'data-ui': 'layerpanel.key' }, thr.el, soft.el);
  bind(box, () => { const x = layerView(i); box.hidden = !x || !keys().includes(x.blend); });
  return box;
}

// ---------------------------------------------------------------- the AUTOPILOT switch
let apBtn = null, apSentAt = -1e9, apWant = null;
export function autopilotButton() {
  apBtn = h('button', { type: 'button', class: 'btn autopilot', 'aria-pressed': 'false', 'aria-label': 'Autopilot', 'data-ui': 'midbar.autopilot',
    title: 'AUTOPILOT: when on, each layer with an autopilot setting launches its next clip by itself when the playing one has run its time. Off at every start.' },
  h('span', { text: 'AUTO' }), h('span', { text: 'PILOT' }));
  apBtn.addEventListener('click', () => {
    // flip what the button SHOWS (it lights at once, before the live packet confirms), so a quick second tap turns it off
    const on_ = apBtn.getAttribute('aria-pressed') !== 'true';
    apWant = on_; apSentAt = performance.now();
    paintAutopilot();
    cmd({ cmd: 'autopilot', on: on_ });
  });
  return apBtn;
}
function paintAutopilot() {
  if (!apBtn) return;
  const live = !!(S.live && S.live.autopilot && S.live.autopilot.on);
  const on_ = performance.now() - apSentAt < 1500 && apWant !== null ? apWant : live;
  apBtn.classList.toggle('on', on_);
  apBtn.setAttribute('aria-pressed', String(on_));
}

// ---------------------------------------------------------------- a column's own launch step
const colUnit = (deck, c) => { const d = S.comp && S.comp.decks[deck]; const o = d && d.column_opts && d.column_opts[String(c)]; return (o && o.launch_unit) || null; };
export function columnUnitGroup(deck, c) {
  const cur = colUnit(deck, c);
  return h('div', { class: 'menu-group colunit' }, h('span', { class: 'clabel', text: 'Launch on, this column' }),
    h('div', { class: 'row-inline' },
      btn('Follow the middle bar', () => { closePopover(); cmd({ cmd: 'column_set', deck, column: c, launch_unit: null }); }, cur ? '' : 'on',
        { title: 'This column launches on what Launch on in the middle bar says.' }),
      unitPairs().map(([u, lab]) => btn(lab, () => { closePopover(); cmd({ cmd: 'column_set', deck, column: c, launch_unit: u }); }, cur === u ? 'on' : '',
        { title: 'Clips of this column launch ' + (u === 'now' ? 'at once' : 'on the ' + lab.toLowerCase().replace(/^next /, 'next ')) + ', unless a clip has its own setting.' }))));
}
// ---------------------------------------------------------------- the Room look a column brings along
const PLACE = new Set(['room_seen', 'room_vx', 'room_vy', 'room_vz']);
export function lookNow() {
  const out = {};
  for (const p of paramList('comp')) if (p.name.startsWith('room_') && !PLACE.has(p.name)) out[p.name] = baseOf('comp/' + p.name) ?? p.default;
  const m = M.data && M.data.wall_model;
  return m ? Object.assign(out, { model: m }) : out;
}
export function columnRoomGroup(deck, c) {
  const d = S.comp && S.comp.decks[deck], o = d && d.column_opts && d.column_opts[String(c)], cur = (o && o.room) || null;
  const send = (room) => () => { closePopover(); cmd({ cmd: 'column_set', deck, column: c, room }); };
  const off = cur && Object.keys(cur).length === 1 && cur.room_on === 0;
  return h('div', { class: 'menu-group colroom' }, h('span', { class: 'clabel', text: 'Room look, this column' }),
    h('div', { class: 'row-inline' },
      btn('Leave it as it is', send(null), cur ? '' : 'on', { title: 'Launching this column does not change the Room look.' }),
      btn('Bring the look of now', send(lookNow()), cur && !off ? 'on' : '', { title: 'Launching this column puts the Room look on as it is set at this moment. With the Brick wall it changes behind the wall.' }),
      btn('Take it off', send({ room_on: 0 }), off ? 'on' : '', { title: 'Launching this column switches the Room look off: the film alone.' })));
}
function markColumns() {
  if (!S.comp) return;
  for (const el of document.querySelectorAll('#grid .colhead[data-c]')) {
    const g = el.closest('.grid');
    const deck = g ? Number(g.dataset.deck) : S.comp.deck;
    const u = colUnit(deck, Number(el.dataset.c));
    el.classList.toggle('has-unit', !!u);
    if (!el.dataset.title0) el.dataset.title0 = el.title;
    const t = el.dataset.title0 + (u ? ' Launches on: ' + (UNIT_LABEL[u] || u) + '.' : '');
    if (el.title !== t) el.title = t;
  }
}

export function initLayerOpts() {
  on('live', () => { paintAutopilot(); markColumns(); });
  on('structure', () => requestAnimationFrame(markColumns));
}
