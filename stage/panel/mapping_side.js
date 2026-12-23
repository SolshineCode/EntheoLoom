// The Mapping view's side cards: the list of surfaces, the selected surface, the calibration aids and the edge blend.
// Everything here is built once and brought up to date in place, so a slider that is being dragged or a number that is being
// typed is never replaced by the engine's older answer.
import { h, btn, dragState, clamp } from './ui.js';
import { sender, newGesture } from './api.js';
import { M, out, surfaces, selected, selId, select, surf, limits, rgb, round } from './mapping_state.js';
import { objectCard, paintObject } from './mapping_object.js';
import { curved, warpCard, paintWarp } from './mapping_warp.js';
import { layersCard, paintLayers } from './mapping_layers.js';
import { autoCard, autoLive } from './mapping_auto.js';
import { roomCard, paintRoom } from './mapping_room.js';
import { fairiesCard, paintFairies, FAIRY_TIP, FAIRY_WORDS } from './mapping_fairies.js';
import { LOOK_WORDS } from './room_words.js';
import { darkNote } from './dark_note.js';
import { focusRow } from './focus_chart.js';

const CONTENT_WORDS = { main: 'Picture', glow: 'Edge glow', solid: 'Colour', black: 'Black' };
const SOURCE_WORDS = { full: 'Whole frame', rect: 'Own part', span: 'Spanned', place: 'From the projector', seen: 'From the viewers\' place' };
const ROLE_WORDS = { auto: 'By itself', wall: 'Wall', ceiling: 'Ceiling', cloth: 'Cloth', object: 'Object' };
const AROUND_WORDS = { none: 'Nothing', border: 'Border of light', isolated: 'Dark margin (isolated)' };
const AROUND_WIDTH = { none: 0, border: 24, isolated: 5 };          // as SURROUND_WIDTH in stage/mapping/surfaces.py
const SHAPE_WORDS = { quad: 'Four corners', poly: 'Polygon' };
const EDGE_WORDS = { left: 'Left', right: 'Right', top: 'Top', bottom: 'Bottom' };

const el = {};            // the parts that are updated in place
const sliders = {};       // field -> {set(v)}
const blendIn = {};       // 'left:width' -> input
let listSig = '', armedBtn = null, armedTimer = null;

const card = (title, ...kids) => h('section', { class: 'mcard', 'aria-label': title }, h('h3', { class: 'mcard-h', text: title }), ...kids);

// A slider that sends one `surf set`-like command per move, all with one gesture id per drag (one undo step).
function slider(field, label, min, max, step, fmt, send, title) {
  const val = h('span', { class: 'cval', text: '' });
  const inp = h('input', { type: 'range', min, max, step, 'aria-label': label, title });
  const st = dragState(inp, () => { inp._g = newGesture(); });
  inp.addEventListener('input', () => {
    val.textContent = fmt(Number(inp.value));
    if (!inp._g) inp._g = newGesture();
    send(Number(inp.value), inp._g);
  });
  inp.addEventListener('change', () => { inp._g = null; });
  const row = h('label', { class: 'mfield' }, h('span', { class: 'clabel', text: label }), inp, val);
  sliders[field] = { row, inp, set(v) {
    if (st.down || document.activeElement === inp || performance.now() - st.releasedAt < 1500 || !Number.isFinite(v)) return;
    inp.value = String(v);
    val.textContent = fmt(v);
  } };
  return row;
}

const sendSet = (field) => (v, g) => {
  const id = selId();
  if (id !== null) sender.sendCoalesced('surf:set:' + id + ':' + field, { cmd: 'surf', op: 'set', id, [field]: round(v, 3), g });
};

// A destructive button asks twice: the first tap says so and the second, within 2.5 s, does it.
function armed(button, label, again, fn) {
  button.addEventListener('click', () => {
    if (armedBtn === button) { clearTimeout(armedTimer); armedBtn = null; button.textContent = label; button.classList.remove('armed'); fn(); return; }
    disarm();
    armedBtn = button; button.textContent = again; button.classList.add('armed');
    armedTimer = setTimeout(() => { if (armedBtn === button) { armedBtn = null; button.textContent = label; button.classList.remove('armed'); } }, 2500);
  });
  button._disarm = () => { button.textContent = label; button.classList.remove('armed'); };
  return button;
}
export function disarm() {
  clearTimeout(armedTimer);
  if (armedBtn) { if (armedBtn._disarm) armedBtn._disarm(); armedBtn = null; }
}

function numberField(label, aria, min, max, step, onCommit, title) {
  const inp = h('input', { type: 'number', class: 'num', min, max, step, 'aria-label': aria, title });
  inp.addEventListener('change', () => { const v = Number(inp.value); if (inp.value !== '' && Number.isFinite(v)) onCommit(clamp(v, Number(min), Number(max))); });
  return { inp, wrap: h('label', { class: 'fld mnum' }, h('span', { class: 'clabel', text: label }), inp) };
}
const setNumber = (inp, v) => { if (document.activeElement !== inp && inp.dataset.dirty !== '1' && Number.isFinite(v)) inp.value = String(round(v, 3)); };

// ---------------------------------------------------------------- the list
function listCard() {
  el.list = h('div', { class: 'msl', role: 'list' });
  el.empty = h('p', { class: 'dim hint', text: 'No surfaces yet. The picture goes to the projector unmapped, as it is. Add a quad, then pull its corners onto the real surface.' });
  el.order = h('div', { class: 'row-inline' },
    btn('Draw earlier', () => reorder(-1), '', { title: 'Move the selected surface one place earlier in the list. Later in the list is drawn on top.' }),
    btn('Draw later', () => reorder(1), '', { title: 'Move the selected surface one place later in the list, so it is drawn over the ones before it.' }));
  el.list.addEventListener('click', (e) => {
    const eye = e.target.closest('.msurf-eye');
    if (eye) { const s = surfaces().find((x) => x.id === Number(eye.dataset.id)); if (s) surf('set', { id: s.id, enabled: !s.enabled }); return; }
    const pick = e.target.closest('.msurf-pick');
    if (pick) select(Number(pick.dataset.id));
  });
  return card('Surfaces', el.empty, el.list, el.order,
    h('p', { class: 'dim hint', text: 'Each surface has its own colour and number. Later in the list = drawn on top. Everything outside the surfaces is black. No surfaces: the picture goes to the projector unmapped.' }));
}
function reorder(by) {
  const list = surfaces(), id = selId();
  const i = list.findIndex((s) => s.id === id);
  if (i < 0) return;
  const to = clamp(i + by, 0, list.length - 1);
  if (to !== i) surf('move', { id, to });
}
function tagsOf(s) {
  const t = [];
  if (!s.enabled) t.push('off');
  if (s.content === 'glow') t.push('glow'); else if (s.content === 'solid') t.push('colour'); else if (s.content === 'black') t.push('black');
  if (s.source && s.source.mode === 'rect') t.push('part'); else if (s.source && s.source.mode === 'span') t.push('span'); else if (s.source && s.source.mode === 'place') t.push('from the projector'); else if (s.source && s.source.mode === 'seen') t.push('from the viewers');
  if (s.shape === 'poly') t.push('mask');
  if (curved(s)) t.push('curved');
  if (s.cut && !s.cut.off) t.push('cut out');
  if (s.role) t.push(s.role);
  if (s.surround) t.push(s.surround === 'border' ? 'border' : 'isolated');
  if (s.look) t.push({ film: 'film', lines: 'lines', eyes: 'eyes', both: 'film + lines', run: 'light', each: 'looks' }[s.look] || s.look);
  return t;
}
function paintList() {
  const list = surfaces(), sel = selId();
  el.empty.hidden = list.length > 0;
  el.order.hidden = list.length < 2;
  const sig = JSON.stringify([sel, list.map((s) => [s.id, s.name, s.enabled, s.shape, s.content, s.source && s.source.mode, s.color, curved(s), s.look, s.role, s.surround, !!(s.cut && !s.cut.off)])]);
  if (sig === listSig) return;
  listSig = sig;
  el.list.replaceChildren(...list.map((s, i) => h('div', { class: 'msurf' + (s.id === sel ? ' on' : '') + (s.enabled ? '' : ' off'), role: 'listitem', 'data-id': s.id },
    h('button', { type: 'button', class: 'msurf-pick', 'data-id': s.id, 'aria-pressed': String(s.id === sel), title: 'Select "' + s.name + '". Its corners show on the picture and the arrow keys move the chosen corner.' },
      h('i', { class: 'swatch', style: 'background:' + rgb(s.color) }),
      h('b', { class: 'msurf-name', text: (i + 1) + ' ' + s.name }),
      h('small', { class: 'msurf-tags', text: tagsOf(s).join(' · ') })),
    h('button', { type: 'button', class: 'btn msurf-eye' + (s.enabled ? ' on' : ''), 'data-id': s.id, 'aria-pressed': String(s.enabled),
      'aria-label': (s.enabled ? 'Hide ' : 'Show ') + s.name, text: s.enabled ? 'ON' : 'OFF', title: s.enabled ? 'This surface is showing. Tap to hide it.' : 'This surface is hidden. Tap to show it.' }))));
}

// ---------------------------------------------------------------- the selected surface
function selectedCard() {
  el.none = h('p', { class: 'dim hint', text: 'Select a surface in the list or on the picture to change it.' });
  el.name = h('input', { type: 'text', class: 'txt', maxlength: 40, 'aria-label': 'Surface name', title: 'The name of this surface. Press Enter to keep it.' });
  el.name.addEventListener('change', () => { const id = selId(), v = el.name.value.trim(); if (id !== null && v) surf('rename', { id, name: v }); });
  el.content = pick('Shows', 'Surface shows', 'main', limits_contents(), (v) => surf('set', { id: selId(), content: v }), 'What the surface shows: the picture, a steady edge glow, a plain colour or black.');
  el.look = pick('Room look', 'Look of this surface', 'auto', Object.entries(LOOK_WORDS), (v) => surf('set', { id: selId(), look: v }),
    'What this surface shows while the room look is on. By itself: walls show the flowing lines, things that lie on them keep the film.');
  el.role = pick('In the room', 'Role in the room', 'auto', Object.entries(ROLE_WORDS), (v) => surf('set', { id: selId(), role: v }),
    'What this surface is in the room. Looks made for walls respect it. By itself: a surface that lies on another counts as an object.');
  el.fairy = pick('For fairies', 'This surface for the fairies', 'auto', Object.entries(FAIRY_WORDS), (v) => surf('set', { id: selId(), fairy: v }), FAIRY_TIP);
  el.around = pick('Around it', 'Around this surface', 'none', Object.entries(AROUND_WORDS), (v) => surf('set', { id: selId(), surround: v }),
    'What lies just outside this surface. Border of light: a soft rim on the wall behind it, in the surface\'s colour. Dark margin: no light beside it, so that only the thing itself is lit.');
  el.src = pick('Picture', 'Picture part', 'full', Object.entries(SOURCE_WORDS), (v) => surf('set', { id: selId(), src: v }),
    'Whole frame: the whole picture is squeezed into the surface. Own part: only a part of the picture. From the viewers\' place: a film made for where people sit (Room look, Seen from), carried onto each wall. From the projector: a film made for this projector\'s place, as from Blender with the exported room, lands exactly where it was made for. Spanned: all spanned surfaces are windows onto one picture, so it runs on from face to face.');
  const rect = ['x', 'y', 'w', 'h'].map((k, j) => numberField(k.toUpperCase() + ' %', 'Part of the picture, ' + { x: 'left', y: 'top', w: 'width', h: 'height' }[k] + ' in percent', 0, 100, 1, () => sendRect(),
    'The part of the picture this surface shows, in percent of the picture. y counts from the top.'));
  el.rect = rect;
  el.rectRow = h('div', { class: 'mrect' }, rect.map((r) => r.wrap));
  el.shape = pick('Shape', 'Surface shape', 'quad', Object.entries(SHAPE_WORDS), (v) => surf('set', { id: selId(), shape: v }),
    'Four corners: a plain four-sided surface. Polygon: the surface is cut to a shape with 3 to 8 points that you can drag.');
  el.pointRow = h('div', { class: 'row-inline' },
    btn('+ Point', () => surf('mask_add', { id: selId() }), '', { title: 'Add a point to the polygon by splitting its longest edge.' }),
    btn('- Point', () => { if (M.corner.m) surf('mask_del', { id: selId(), i: M.corner.i }); }, '', { title: 'Remove the chosen polygon point. A polygon keeps at least 3 points.' }));
  const bright = slider('brightness', 'Brightness', 0, 1, 0.01, (v) => v.toFixed(2), sendSet('brightness'), 'How bright this surface is, 0 to 1. Brightness never goes above 1.');
  el.matHint = h('p', { class: 'dim hint', text: 'Balance surfaces by material: set the darkest material to 1.0 and white drywall to about 0.35. Judge it with the camera exposure locked, never under auto exposure.' });
  el.square = btn('Square it up', () => surf('square', { id: selId() }), '', { title: 'Make this surface the nearest rectangle: same centre, size and tilt.' });
  el.level = btn('Level it', () => surf('square', { id: selId(), level: true }), '', { title: 'Make this surface the nearest rectangle and take its tilt out.' });
  el.full = armed(btn('Full frame', null, '', { title: 'Put this surface back to the whole projector frame. Tap twice.' }), 'Full frame', 'Tap again: full frame', () => surf('reset', { id: selId() }));
  el.read = h('p', { class: 'dim mread', text: '' });
  el.body = h('div', { class: 'mbody' },
    h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Name' }), el.name),
    el.role.wrap, el.content.wrap, el.look.wrap, el.src.wrap, el.rectRow, el.shape.wrap, el.pointRow,
    slider('opacity', 'Opacity', 0, 1, 0.01, (v) => Math.round(v * 100) + '%', sendSet('opacity'), 'How see-through this surface is: 0 is invisible, 1 is solid.'),
    bright, el.matHint,
    slider('boost', 'Extra light', 1, 4, 0.05, (v) => 'x ' + v.toFixed(2), sendSet('boost'), 'For a dark cloth or a dark object: lifts the darker parts of the picture without burning out the bright ones. Not used while the flash limiter is on.'),
    slider('feather', 'Soft edge', 0, 200, 1, (v) => Math.round(v) + ' px', sendSet('feather'), 'Fade the picture out over this many pixels at the edge, so two surfaces blend.'),
    slider('inset', 'Inset', 0, 60, 0.5, (v) => v.toFixed(1) + ' px', sendSet('inset'), 'Draw this surface smaller by this many pixels all round, so that no light passes its edge.'),
    el.around.wrap, el.fairy.wrap,
    el.aroundRow = h('div', null,
      slider('surround_width', 'Width around it', 1, 200, 1, (v) => Math.round(v) + ' px', sendSet('surround_width'), 'How wide the border or the dark margin is.'),
      el.aroundLevel = slider('surround_level', 'Border brightness', 0, 1, 0.01, (v) => Math.round(v * 100) + '%', sendSet('surround_level'), 'How bright the border of light is.')),
    slider('rotate', 'Rotate', -180, 180, 0.5, (v) => v.toFixed(1) + '°',
      (v, g) => { const id = selId(); if (id !== null) sender.sendCoalesced('surf:rot:' + id, { cmd: 'surf', op: 'rotate', id, deg: round(v, 2), g }); },
      'Turn this surface to an exact tilt, in degrees, clockwise is positive.'),
    h('div', { class: 'row-inline' }, el.square, el.level, el.full), el.read);
  return card('Selected surface', el.none, el.body);
}
function pick(label, aria, value, pairs, onChange, title) {
  const sel = h('select', { class: 'sel', 'aria-label': aria, title }, pairs.map(([v, l]) => h('option', { value: v, text: l })));
  sel.value = value;
  sel.addEventListener('change', () => { if (selId() !== null) onChange(sel.value); });
  return { sel, wrap: h('label', { class: 'fld' }, h('span', { class: 'clabel', text: label }), sel) };
}
const limits_contents = () => ['main', 'glow', 'solid', 'black'].map((k) => [k, CONTENT_WORDS[k]]);
function sendRect() {
  const v = el.rect.map((r) => Number(r.inp.value) / 100);
  if (v.some((x) => !Number.isFinite(x))) return;
  const x = clamp(v[0], 0, 0.98), y = clamp(v[1], 0, 0.98), w = clamp(v[2], 0.02, 1), hh = clamp(v[3], 0.02, 1);
  surf('set', { id: selId(), rect: [x, y, Math.min(w, 1 - x), Math.min(hh, 1 - y)].map((n) => round(n, 4)) });
}
function paintSelected() {
  const s = selected();
  el.none.hidden = !!s;
  el.body.hidden = !s;
  if (!s) return;
  const o = out();
  if (document.activeElement !== el.name && el.name.dataset.dirty !== '1') el.name.value = s.name;
  const syncSel = (p, v) => { if (document.activeElement !== p.sel) p.sel.value = v; };
  syncSel(el.content, s.content); syncSel(el.look, s.look || 'auto'); syncSel(el.role, s.role || 'auto'); syncSel(el.around, s.surround || 'none'); syncSel(el.fairy, s.fairy || 'auto'); syncSel(el.src, s.source.mode); syncSel(el.shape, s.shape);
  el.rectRow.hidden = s.source.mode !== 'rect';
  s.source.rect.forEach((v, j) => setNumber(el.rect[j].inp, v * 100));
  el.pointRow.hidden = s.shape !== 'poly';
  const around = s.surround || 'none';
  el.aroundRow.hidden = around === 'none';
  el.aroundLevel.hidden = around !== 'border';
  sliders.inset.set(s.inset || 0);
  sliders.boost.set(s.boost || 1);
  sliders.surround_width.set(s.surround_width === undefined ? AROUND_WIDTH[around] : s.surround_width);
  sliders.surround_level.set(s.surround_level === undefined ? 0.8 : s.surround_level);
  sliders.opacity.set(s.opacity); sliders.brightness.set(s.brightness); sliders.feather.set(s.feather);
  const g = o && o.geometry && o.geometry[String(s.id)];
  sliders.rotate.set(g ? clamp(g.rotation, -180, 180) : 0);
  if (g && o) {
    const share = o.size[0] * o.size[1] > 0 ? (g.area / (o.size[0] * o.size[1])) * 100 : 0;
    el.read.textContent = 'Tilt ' + g.rotation.toFixed(1) + '°, ' + Math.round(g.width) + ' x ' + Math.round(g.height) + ' px, ' + Math.round(share) + '% of the frame. Corner angles '
      + g.angles.map((a) => a.toFixed(1) + '°').join(', ') + '.';
  }
}

// ---------------------------------------------------------------- calibration aids
function aidsCard() {
  const tog = (label, key, title, send) => { const b = btn(label, send, 'toggle', { 'aria-pressed': 'false', 'data-aid': key, title }); el['aid_' + key] = b; return b; };
  tog('Grid', 'grid', 'Draw a test grid over the whole projector picture: a border, a cross, a circle and lines, to line the projector up.', () => surf('grid', { on: !aid('grid') }));
  tog('Outlines', 'outline', 'Draw every surface\'s outline, number and name on the projector, so you can see which is which on the wall.', () => surf('outline', { on: !aid('outline') }));
  tog('Surface grid', 'surface_grid', 'Draw an 8 by 8 grid inside each surface. Needs Outlines.', () => surf('outline', { on: true, surface_grid: !aid('surface_grid') }));
  el.pattern = [['none', 'Off', 'No test picture.'], ['black', 'Black level', 'Dark bars to set the projector\'s black level, and the lift of the edge blend.'],
    ['white', 'Find edges', 'A plain white frame, to find where the projector\'s picture really ends.']].map(([k, l, t]) =>
    btn(l, () => surf('pattern', { kind: k }), 'toggle', { 'aria-pressed': 'false', 'data-pattern': k, title: t }));
  return card('Calibration aids', darkNote(), h('div', { class: 'row-inline' }, el.aid_grid, el.aid_outline, el.aid_surface_grid),
    h('div', { class: 'clabel', text: 'Test picture' }), h('div', { class: 'row-inline' }, el.pattern), focusRow(),
    h('p', { class: 'dim hint', text: 'Aids show on the projector only, never in the preview or a recording, and are not saved.' }));
}
export function aid(k) {
  const l = M.live, d = M.data && M.data.aids;
  if (l && k in l) return l[k];
  return d ? d[k] : k === 'pattern' ? 'none' : false;
}
function paintAids() {
  for (const k of ['grid', 'outline', 'surface_grid']) { const b = el['aid_' + k], on = !!aid(k); b.classList.toggle('on', on); b.setAttribute('aria-pressed', String(on)); }
  el.aid_surface_grid.disabled = !aid('outline');
  const p = aid('pattern');
  for (const b of el.pattern) { const on = b.dataset.pattern === p; b.classList.toggle('on', on); b.setAttribute('aria-pressed', String(on)); }
}

// ---------------------------------------------------------------- edge blend
function blendCard() {
  const rows = ['left', 'right', 'top', 'bottom'].map((edge) => {
    const fields = [['width', 'Width px', 'px', 0, 4096, 1, 'How wide the soft band is along this edge, in pixels. Set the same width on the facing edges of both projectors.'],
      ['gamma', 'Gamma', '', 0.5, 4, 0.1, 'The curve of the band. 2.2 suits most projectors.'],
      ['lift', 'Black lift', '', 0, 0.25, 0.01, 'Raise the black outside the band to match the doubled black where two projectors overlap. Use the Black level test picture to set it.']].map(([k, l, , lo, hi, st, t]) => {
      const f = numberField(l, EDGE_WORDS[edge] + ' edge ' + l.toLowerCase(), lo, hi, st, (v) => surf('blend', { edge, [k]: v }), t);
      blendIn[edge + ':' + k] = f.inp;
      return f.wrap;
    });
    return h('div', { class: 'mblend' }, h('b', { class: 'mblend-edge', text: EDGE_WORDS[edge] }), ...fields);
  });
  return card('Edge blend', ...rows,
    h('p', { class: 'dim hint', text: 'Two projectors: set the overlap width on the facing edges of both. To test on one projector, set one edge and look at the ramp. Use the Black level test picture to match the lift.' }));
}
function paintBlend() {
  const o = out();
  if (!o || !o.blend) return;
  for (const edge of ['left', 'right', 'top', 'bottom']) for (const k of ['width', 'gamma', 'lift']) setNumber(blendIn[edge + ':' + k], o.blend[edge][k]);
}

// ---------------------------------------------------------------- the whole column
export function buildSide(root) {
  root.append(listCard(), selectedCard(), roomCard(), fairiesCard(), warpCard(), layersCard(), aidsCard(), objectCard(), autoCard(), blendCard());       // a number being typed is marked by ui.js, which is why refreshSide leaves it alone
}
export function refreshSide() {
  paintList(); paintSelected(); paintRoom(); paintFairies(); paintWarp(); paintLayers(); paintAids(); paintObject(); paintBlend(); autoLive();
}
