// The Curve tools of the Mapping view: handles, fine points, pins, a free outline and the picture side of a curved surface, lines
// anywhere, warps kept by name, copy and paste, and A against B. The engine works all of it out (stage/mapping/warp_layers.py) and
// sends where things lie on the projector (`geometry` of GET /api/mapping); here they are drawn, dragged and sent back.
import { h, btn, clamp } from './ui.js';
import { cmd, sender, newGesture } from './api.js';
import { M, out, selected, selId, surf, gestureFor, limits, round } from './mapping_state.js';
import { curved, chosenPoint } from './mapping_warp.js';
import { darkNote } from './dark_note.js';

const TOOLS = { points: 'Grid points', handles: 'Handles', fine: 'Fine points', pins: 'Pins', cut: 'Outline', input: 'Picture part' };
const HINTS = {
  points: 'Drag the grid points. The Curve card above has their settings.',
  handles: 'Choose one grid point, then drag its round handles: they bend the lines that leave it. The handle opposite turns along, unless Split is on.',
  fine: 'A second, finer grid on top of the big one, for small corrections. It stays when you change the big shape.',
  pins: 'Tap the picture to put a pin, then drag pins. The picture between them bends softly, and the four corners hold still. Delete removes the chosen pin.',
  cut: 'Cut the picture to a free outline. Press Draw, tap the points one after another, then press Finish. Afterwards drag the points. The outline bends with the picture.',
  input: 'Choose and bend which part of the picture this surface shows: drag the points in the small picture below.',
};
const HIT = 22;
const el = {};
export const L = {
  tool: 'points', soft: 0, split: false, arm: null, draw: null, pin: null, fine: new Set(), inSel: null, id: null,
  moved: new Map(), timer: null,                // "column,row" (or "pin:n", "cut:n") -> where a drag has just put it, until the engine's answer is here
  hold(list) { clearTimeout(L.timer); L.moved = new Map(list); },
  release() { clearTimeout(L.timer); L.timer = setTimeout(() => { L.moved.clear(); M.paint(); }, 450); },
};
const key = (i, j) => i + ',' + j;
const ij = (k) => k.split(',').map(Number);
const geoOf = (s) => { const o = out(); return (s && o && o.geometry && o.geometry[String(s.id)]) || {}; };
const near = (p, list, scale) => { let best = -1, d = HIT / scale; list.forEach((q, n) => { const e = q ? Math.hypot(q[0] - p[0], q[1] - p[1]) : 1e9; if (e <= d) { d = e; best = n; } }); return best; };
const nothing = (id) => ({ kind: 'warp', id, moved: false, move() {}, end() {} });

// What follows a pull softly: every other point within `reach` px goes along, less the further off (as warp.py's _softened).
export function softened(goals, here, cols, rows, reach) {
  const corner = (i, j) => (i === 0 || i === cols) && (j === 0 || j === rows);
  if (!(reach > 0)) return goals;
  const named = new Set(goals.map(([i, j]) => key(i, j))), res = goals.slice();
  const lead = goals.filter(([i, j]) => !corner(i, j)).map(([i, j, x, y]) => { const q = here[j * (cols + 1) + i]; return [q, x - q[0], y - q[1]]; });
  if (!lead.length) return res;
  here.forEach((p, k) => {
    const i = k % (cols + 1), j = Math.floor(k / (cols + 1));
    if (named.has(key(i, j)) || corner(i, j)) return;
    let best = [1e9, 0, 0];
    for (const [q, dx, dy] of lead) { const d = Math.hypot(p[0] - q[0], p[1] - q[1]); if (d < best[0]) best = [d, dx, dy]; }
    if (best[0] < reach) { const f = Math.cos(Math.PI / 2 * best[0] / reach) ** 2; res.push([i, j, p[0] + f * best[1], p[1] + f * best[2]]); }
  });
  return res;
}

// ---------------------------------------------------------------- drawn over the surface (called by mapping_warp.js)
export function toolOverlay(g, sv, s, k) {
  const geo = geoOf(s), pts = (l) => l.map((p) => p.join(',')).join(' ');
  const dot = (p, cls, r, at) => g.append(sv('circle', { cx: p[0], cy: p[1], r: r * k, class: cls, 'data-at': at, 'vector-effect': 'non-scaling-stroke' }));
  const cut = L.draw || (geo.cut && geo.cut_points);
  if (cut && cut.length) {
    g.append(sv(L.draw ? 'polyline' : 'polygon', { points: pts(L.draw || geo.cut), class: 'mwarp-cut', 'vector-effect': 'non-scaling-stroke' }));
    if (L.tool === 'cut') cut.forEach((p, n) => dot(L.moved.get('cut:' + n) || p, 'mwarp-pt cutpt', 7, 'cut:' + n));
  }
  if (L.tool === 'fine' && geo.fine) {
    for (const l of [...geo.fine.rows, ...geo.fine.cols]) g.append(sv('polyline', { points: pts(l), class: 'mwarp-fine', 'vector-effect': 'non-scaling-stroke' }));
    const n = s.warp.fine ? s.warp.fine.cols + 1 : 1;
    geo.fine.points.forEach((p, q) => { const at = key(q % n, Math.floor(q / n)); dot(L.moved.get(at) || p, 'mwarp-pt finept' + (L.fine.has(at) ? ' on' : ''), 5, 'fine:' + at); });
  }
  if (L.tool === 'pins') (geo.pins || []).forEach((p, n) => dot(L.moved.get('pin:' + n) || p, 'mwarp-pt pin' + (L.pin === n ? ' on' : ''), 9, 'pin:' + n));
  const c = chosenPoint();
  if (L.tool === 'handles' && c && geo.handles && geo.handles[key(...c)]) {
    const o = geo.points && geo.points[c[1] * (s.warp.cols + 1) + c[0]], hs = geo.handles[key(...c)];
    for (const a of ['h', 'v']) hs[a].forEach((p0, n) => {
      const at = 'handle:' + a + (n ? 'out' : 'in'), p = L.moved.get(at) || p0;
      if (!p) return;
      if (o) g.append(sv('line', { x1: o[0], y1: o[1], x2: p[0], y2: p[1], class: 'mwarp-arm', 'vector-effect': 'non-scaling-stroke' }));
      dot(p, 'mwarp-pt handle ' + a, 8, at);
    });
  }
}

// The stretch map on the picture of the output: green 1 to 1, yellow 2, red 4 times and more, blue under 1.
export const heatColour = (v) => {
  const e = Math.log2(Math.max(v, 1e-3)), mix = (a, b, t) => a.map((x, n) => x + (b[n] - x) * clamp(t, 0, 1));
  const g = [26, 204, 64], y = [255, 217, 26], r = [255, 38, 26], b = [38, 89, 255];
  return e < 0 ? mix(g, b, -e) : mix(mix(g, y, e), r, e - 1);
};
const heatOn = () => !!(M.live && 'heat' in M.live ? M.live.heat : M.data && M.data.aids && M.data.aids.heat);
export function heatOverlay(kids, sv) {
  const o = out();
  if (!o || !M.data.aids.heat) return;
  for (const s of o.surfaces) {
    const m = geoOf(s).stretch;
    if (!m) continue;
    const g = sv('g', { class: 'mheat', 'pointer-events': 'none' }), at = geoOf(s).stretch_at;
    m.forEach((row, j) => row.forEach((v, i) => g.append(sv('polygon', { fill: 'rgba(' + heatColour(v).map(Math.round).join(',') + ',0.45)',
      points: [at[j][i], at[j][i + 1], at[j + 1][i + 1], at[j + 1][i]].map((p) => p.join(',')).join(' ') }))));
    kids.push(g);
  }
}

// ---------------------------------------------------------------- dragging: undefined means "not ours", null "nothing here"
export function toolDown(e, p, scale, s, onCorner) {
  const geo = geoOf(s);
  if (L.arm && !onCorner) { surf('warp_line', { id: s.id, do: 'add', axis: L.arm, x: round(p[0], 1), y: round(p[1], 1) }); L.arm = null; paintLayers(); return nothing(s.id); }
  if (L.tool === 'points' || onCorner) return undefined;
  const g = newGesture(), at = p.map((v) => round(v, 1));
  if (L.tool === 'handles') {
    const c = chosenPoint(), hs = c && geo.handles && geo.handles[key(...c)];
    if (!hs) return undefined;
    const n = near(p, [...hs.h, ...hs.v], scale);
    if (n < 0) return undefined;                                // another grid point, or the surface
    const axis = n < 2 ? 'h' : 'v', side = n % 2 ? 'out' : 'in';
    return { kind: 'warp', id: s.id, moved: false, move(q) {
      this.moved = true;
      L.hold([['handle:' + axis + side, q]]);
      sender.sendCoalesced('surf:handle:' + g, { cmd: 'surf', op: 'warp_handle', id: s.id, i: c[0], j: c[1], axis, side, x: round(q[0], 1), y: round(q[1], 1), free: L.split || e.altKey, g });
    }, end() { L.release(); } };
  }
  if (L.tool === 'fine') {
    if (!geo.fine || !s.warp.fine) return null;
    const { cols, rows } = s.warp.fine, n = near(p, geo.fine.points, scale), many = e.shiftKey || e.ctrlKey;
    if (n < 0) return null;
    const k = key(n % (cols + 1), Math.floor(n / (cols + 1)));
    if (!L.fine.has(k)) { if (!many) L.fine.clear(); L.fine.add(k); } else if (many) { L.fine.delete(k); return nothing(s.id); }
    const names = [...L.fine].map(ij), here = geo.fine.points.map((q) => q.slice());
    return { kind: 'warp', id: s.id, moved: false, move(q, z) {
      const d = [q[0] - p[0], q[1] - p[1]];
      if (!this.moved && Math.hypot(...d) * z < 3) return;
      this.moved = true;
      const goals = softened(names.map(([i, j]) => { const o = here[j * (cols + 1) + i]; return [i, j, o[0] + d[0], o[1] + d[1]]; }), here, cols, rows, L.soft).map(([i, j, x, y]) => [i, j, round(x, 1), round(y, 1)]);
      L.hold(goals.map(([i, j, x, y]) => [key(i, j), [x, y]]));
      sender.sendCoalesced('surf:fine:' + g, { cmd: 'surf', op: 'warp_points', layer: 'fine', id: s.id, pts: goals, g });
    }, end() { L.release(); } };
  }
  if (L.tool === 'pins') {
    const n = near(p, geo.pins || [], scale);
    if (n < 0) { L.pin = (geo.pins || []).length; surf('warp_pin', { id: s.id, do: 'add', x: at[0], y: at[1] }); paintLayers(); return nothing(s.id); }
    L.pin = n;
    paintLayers();
    return { kind: 'warp', id: s.id, moved: false, move(q, z) {
      if (!this.moved && Math.hypot(q[0] - p[0], q[1] - p[1]) * z < 3) return;
      this.moved = true;
      L.hold([['pin:' + n, q]]);
      sender.sendCoalesced('surf:pin:' + g, { cmd: 'surf', op: 'warp_pin', id: s.id, do: 'move', i: n, x: round(q[0], 1), y: round(q[1], 1), g });
    }, end() { L.release(); } };
  }
  if (L.tool === 'cut') {
    if (L.draw) { L.draw.push(at); paintLayers(); return nothing(s.id); }
    const list = (geo.cut_points || []).map((q) => q.slice()), n = near(p, list, scale);
    if (n < 0) return null;
    return { kind: 'warp', id: s.id, moved: false, move(q) {
      this.moved = true;
      list[n] = q.map((v) => round(v, 1));
      L.hold([['cut:' + n, q]]);
      sender.sendCoalesced('surf:cut:' + g, { cmd: 'surf', op: 'warp_cut', id: s.id, pts: list, g });
    }, end() { L.release(); } };
  }
  return undefined;
}

export function toolKey(e, dir, s) {
  const step = e.shiftKey ? 10 : 1;
  if (e.key === 'Escape' && (L.arm || L.draw)) { L.arm = null; L.draw = null; paintLayers(); M.paint(); return true; }
  if (L.tool === 'pins' && L.pin !== null && s.warp.pins && L.pin < s.warp.pins.length) {
    if (e.key === 'Escape') { L.pin = null; paintLayers(); M.paint(); return true; }
    if (e.key === 'Delete') { surf('warp_pin', { id: s.id, do: 'remove', i: L.pin }); L.pin = null; return true; }
    if (dir) { cmd({ cmd: 'surf', op: 'warp_pin', id: s.id, do: 'nudge', i: L.pin, dx: dir[0] * step, dy: dir[1] * step, g: gestureFor('pin:' + s.id + ':' + L.pin) }); return true; }
  }
  if (L.tool === 'fine' && L.fine.size && s.warp.fine) {
    if (e.key === 'Escape') { L.fine.clear(); M.paint(); return true; }
    if (dir) { cmd({ cmd: 'surf', op: 'warp_nudge', layer: 'fine', id: s.id, sel: [...L.fine].map(ij), dx: dir[0] * step, dy: dir[1] * step, soft: L.soft || undefined, g: gestureFor('fine:' + s.id + ':' + [...L.fine].join(';')) }); return true; }
  }
  if (e.key === 'Delete') return false;
  return undefined;
}

// ---------------------------------------------------------------- the card
const row = (...kids) => h('div', { class: 'row-inline' }, ...kids);
const field = (label, input) => h('label', { class: 'fld' }, h('span', { class: 'clabel', text: label }), input);
const send = (op, more) => () => { const id = selId(); if (id !== null) surf(op, Object.assign({ id }, more)); };
const num = (aria, value, min, max, title) => h('input', { type: 'number', class: 'num', min, max, step: 1, value, 'aria-label': aria, title });
const cellsOf = (a, b) => { const v = [a, b].map((x) => clamp(Math.round(Number(x.value)) || 1, 1, (limits().warp || {}).max_cells || 16)); return { cols: v[0], rows: v[1] }; };

export function layersCard() {
  const pick = h('select', { class: 'sel', 'aria-label': 'What you drag', title: 'What dragging on the picture changes.' }, Object.entries(TOOLS).map(([v, l]) => h('option', { value: v, text: l })));
  pick.addEventListener('change', () => { L.tool = pick.value; L.draw = null; L.arm = null; paintLayers(); M.paint(); });
  el.tool = pick;
  el.hint = h('p', { class: 'dim hint', role: 'status', text: '' });
  // points: soft pulls and lines
  el.soft = h('input', { type: 'range', min: 0, max: 600, step: 5, value: 0, 'aria-label': 'Soft pull', title: 'How far a pulled point takes its neighbours along, in projector pixels. 0: only the point itself.' });
  el.softVal = h('span', { class: 'cval', text: 'Off' });
  el.soft.addEventListener('input', () => { L.soft = Number(el.soft.value); el.softVal.textContent = L.soft ? L.soft + ' px' : 'Off'; });
  el.softRow = h('label', { class: 'mfield' }, h('span', { class: 'clabel', text: 'Soft pull' }), el.soft, el.softVal);
  const arm = (axis, label, title) => btn(label, () => { L.arm = L.arm === axis ? null : axis; paintLayers(); }, 'toggle', { 'aria-pressed': 'false', title });
  el.addCol = arm('col', '+ Column here', 'Then tap the picture: a column of points is put there. The shape stays as it is.');
  el.addRow = arm('row', '+ Row here', 'Then tap the picture: a row of points is put there. The shape stays as it is.');
  const drop = (axis) => () => { const c = chosenPoint(); if (c) send('warp_line', { do: 'remove', axis, i: c[axis === 'col' ? 0 : 1] })(); };
  el.delCol = btn('- Column', drop('col'), '', { title: 'Remove the column of the chosen point. The other points stay where they are.' });
  el.delRow = btn('- Row', drop('row'), '', { title: 'Remove the row of the chosen point. The other points stay where they are.' });
  el.even = btn('Even spacing', send('warp_even'), '', { title: 'Slide the points along their lines so that equal parts of the picture get equal lengths. The curves stay, the handles go.' });
  el.lines = h('div', { class: 'mbody' }, row(el.addCol, el.addRow), row(el.delCol, el.delRow), row(el.even));
  // handles
  el.split = btn('Split', () => { L.split = !L.split; paintLayers(); }, 'toggle', { 'aria-pressed': 'false', title: 'Move one handle without the opposite one, for a sharp bend. Alt does the same while dragging.' });
  el.smooth = btn('Remove handles', () => { const c = chosenPoint(); if (c) send('warp_handle', { i: c[0], j: c[1], clear: true })(); }, '', { title: 'The chosen point bends its lines by itself again.' });
  el.handles = h('div', { class: 'mbody' }, row(el.split, el.smooth));
  // fine
  el.fCols = num('Fine grid across', 12, 1, 16, 'How many cells the fine grid has across.');
  el.fRows = num('Fine grid down', 12, 1, 16, 'How many cells the fine grid has down.');
  el.fSet = btn('Add fine grid', () => send('warp_fine', cellsOf(el.fCols, el.fRows))(), '', { title: 'Put a finer grid on top, or give it this many cells. Its corrections are kept.' });
  el.fMerge = btn('Work into grid', send('warp_fine', { merge: true }), '', { title: 'Put the fine corrections into the big grid and remove the fine one.' });
  el.fClear = btn('Remove', send('warp_fine', { clear: true }), '', { title: 'Remove the fine grid and its corrections. Undo brings them back.' });
  el.fine = h('div', { class: 'mbody' }, h('div', { class: 'mrect' }, field('Across', el.fCols), field('Down', el.fRows)), row(el.fSet), row(el.fMerge, el.fClear));
  // pins
  el.pDel = btn('Remove pin', () => { if (L.pin !== null) { send('warp_pin', { do: 'remove', i: L.pin })(); L.pin = null; } }, '', { title: 'Remove the chosen pin. Delete does the same.' });
  el.pNext = btn('Next pin', () => { const s = selected(), n = s && s.warp && s.warp.pins ? s.warp.pins.length : 0; if (n) { L.pin = L.pin === null ? 0 : (L.pin + 1) % n; paintLayers(); M.paint(); } }, '', { title: 'Choose the next pin without a mouse. Then use the arrow keys.' });
  el.pClear = btn('Remove all pins', send('warp_pin', { do: 'clear' }), '', { title: 'Undo brings them back.' });
  el.pins = h('div', { class: 'mbody' }, row(el.pNext, el.pDel), row(el.pClear));
  // outline
  el.cDraw = btn('Draw', () => {
    if (!L.draw) { L.draw = []; } else { const id = selId(), p = L.draw; L.draw = null; if (p.length >= 3 && id !== null) surf('warp_cut', { id, pts: p }); }
    paintLayers(); M.paint();
  }, '', { title: 'Tap the points of the outline one after another, 3 to 24, then press Finish. Esc gives up.' });
  el.cClear = btn('Remove outline', send('warp_cut', { clear: true }), '', { title: 'Show the whole picture again.' });
  el.cut = h('div', { class: 'mbody' }, row(el.cDraw, el.cClear));
  // the picture side
  el.iCols = num('Picture grid across', 2, 1, 16, 'How many cells the picture side has across.');
  el.iRows = num('Picture grid down', 2, 1, 16, 'How many cells the picture side has down.');
  el.iSet = btn('Bend picture part', () => send('warp_input', cellsOf(el.iCols, el.iRows))(), '', { title: 'Start from the part this surface shows now and give it points you can drag.' });
  el.iReset = btn('Reset points', send('warp_reset', { layer: 'input' }), '', { title: 'Put the points back on the plain part.' });
  el.iClear = btn('Remove', send('warp_input', { clear: true }), '', { title: 'Show the plain part again.' });
  el.map = h('div', { class: 'mwarp-input', tabindex: '0', role: 'group', 'aria-label': 'Points on the small picture' });
  el.back = h('img', { class: 'mwarp-input-back', alt: '', draggable: 'false', hidden: true });         // the picture itself, as the preview shows it
  M.back = (url) => { el.back.hidden = !url; if (url) el.back.src = url; else el.back.removeAttribute('src'); };
  el.map.addEventListener('pointerdown', inputDown);
  el.map.addEventListener('keydown', inputKey);
  el.input = h('div', { class: 'mbody' }, h('div', { class: 'mrect' }, field('Across', el.iCols), field('Down', el.iRows)), row(el.iSet), el.map, row(el.iReset, el.iClear));
  // kept warps
  el.name = h('input', { type: 'text', class: 'txt', maxlength: 40, 'aria-label': 'Name for this warp', title: 'A name to keep this curve under, for this room.' });
  el.save = btn('Keep', () => { const v = el.name.value.trim(); if (v) { send('warp_save', { name: v })(); el.name.value = ''; } }, '', { title: 'Keep this curve under the name. A curve with the same name is replaced.' });
  el.kept = h('select', { class: 'sel', 'aria-label': 'Kept warps', title: 'The curves kept by name in this room.' });
  el.load = btn('Use', () => { if (el.kept.value) send('warp_load', { name: el.kept.value })(); }, '', { title: 'Give the selected surface the chosen curve. Its corners stay.' });
  el.forget = btn('Forget', () => { if (el.kept.value) surf('warp_forget', { name: el.kept.value }); }, '', { title: 'Remove the chosen curve from the list. Surfaces that use it keep theirs. Undo does not bring it back.' });
  el.copy = btn('Copy', send('warp_copy'), '', { title: 'Copy this curve, to paste it on another surface.' });
  el.paste = btn('Paste', send('warp_paste'), '', { title: 'Give the selected surface the copied curve. Its corners stay.' });
  el.keepB = btn('Keep as B', send('warp_ab', { do: 'keep' }), '', { title: 'Remember this curve as B, then go on changing this one as A.' });
  el.swap = btn('Swap A and B', send('warp_ab', { do: 'swap' }), '', { title: 'Show the other one. Press again to go back.' });
  el.dropB = btn('Drop B', send('warp_ab', { do: 'drop' }), '', { title: 'Forget B and keep what is shown.' });
  el.heat = btn('Stretch map', () => surf('heat', { on: !heatOn() }), 'toggle', { 'aria-pressed': 'false',
    title: 'Colour each surface by how much it enlarges its picture: green 1 to 1, yellow twice, red four times as wide and high, blue where detail is lost. On the projector it shows on curved surfaces.' });
  el.parts = { points: el.lines, handles: el.handles, fine: el.fine, pins: el.pins, cut: el.cut, input: el.input };
  el.curvedOnly = h('div', { class: 'mbody' }, field('Drag', el.tool), el.hint, el.softRow, ...Object.values(el.parts), h('div', { class: 'clabel', text: 'Compare' }), row(el.keepB, el.swap, el.dropB),
    field('Name', el.name), row(el.save, el.copy));
  el.card = h('section', { class: 'mcard mtools-card', 'aria-label': 'Curve tools', hidden: true }, h('h3', { class: 'mcard-h', text: 'Curve tools' }), el.curvedOnly, field('Kept', el.kept), row(el.load, el.forget, el.paste), row(el.heat), darkNote());
  return el.card;
}

export function paintLayers() {
  if (!el.card) return;
  const s = selected(), on = curved(s), data = M.data || {}, kept = data.warps || [];
  if (L.id !== (s ? s.id : null)) { L.id = s ? s.id : null; L.pin = null; L.fine.clear(); L.draw = null; L.arm = null; L.moved.clear(); }
  el.card.hidden = !s || (!on && !kept.length && !data.copied && !heatOn());       // while the map is on it can always be switched off
  el.heat.classList.toggle('on', heatOn()); el.heat.setAttribute('aria-pressed', String(heatOn()));
  el.curvedOnly.hidden = !on;
  const names = kept.join('\n');
  if (el.names !== names) { const was = el.kept.value; el.names = names; el.kept.replaceChildren(...kept.map((n) => h('option', { value: n, text: n }))); if (kept.includes(was)) el.kept.value = was; }
  el.load.disabled = el.forget.disabled = !kept.length;
  el.paste.disabled = !data.copied;
  if (!on) return;
  const w = s.warp, c = chosenPoint(), press = (b, v) => { b.classList.toggle('on', v); b.setAttribute('aria-pressed', String(v)); };
  el.tool.value = L.tool;
  for (const [k, part] of Object.entries(el.parts)) part.hidden = k !== L.tool;
  el.softRow.hidden = L.tool !== 'points' && L.tool !== 'fine';
  el.hint.textContent = L.arm ? 'Now tap the picture where the new ' + (L.arm === 'col' ? 'column' : 'row') + ' should go. Esc gives up.'
    : L.draw ? L.draw.length + ' of at least 3 points. Tap the next one, or press Finish.'
      : L.tool === 'handles' && w.curve === 'straight' ? 'Handles bend smooth lines. Set Lines to Smooth in the Curve card first.' : HINTS[L.tool];
  press(el.addCol, L.arm === 'col'); press(el.addRow, L.arm === 'row'); press(el.split, L.split);
  el.delCol.disabled = !c || c[0] === 0 || c[0] === w.cols; el.delRow.disabled = !c || c[1] === 0 || c[1] === w.rows;
  el.smooth.disabled = !c || !(w.handles || []).some((x) => x[0] === c[0] && x[1] === c[1]);
  el.fSet.textContent = w.fine ? 'Change cells' : 'Add fine grid';
  el.fMerge.disabled = el.fClear.disabled = !w.fine;
  const pins = (w.pins || []).length;
  if (L.pin !== null && L.pin > pins) L.pin = null;
  el.pNext.disabled = el.pClear.disabled = !pins; el.pDel.disabled = L.pin === null || !pins;
  el.cDraw.textContent = L.draw ? 'Finish' : 'Draw'; el.cClear.disabled = !w.cut;
  el.iSet.textContent = w.input ? 'Change cells' : 'Bend picture part';
  el.iReset.disabled = el.iClear.disabled = !w.input; el.map.hidden = !w.input;
  el.swap.disabled = el.dropB.disabled = !s.warp_b;
  if (L.tool === 'input' && w.input && !L.inDrag) paintInput(w.input.pts, w.input.cols, w.input.rows);
}

// ---------------------------------------------------------------- the small picture of the input side
const SVGNS = 'http://www.w3.org/2000/svg';
function paintInput(pts, cols, rows) {
  const sig = JSON.stringify([pts, cols, rows, L.inSel, M.data && M.data.program]);
  if (sig === el.inSig) return;                                 // the live packets come many times a second: never replace a point under the finger
  el.inSig = sig;
  const make = (tag, a) => { const n = document.createElementNS(SVGNS, tag); for (const [k, v] of Object.entries(a)) n.setAttribute(k, String(v)); return n; };
  const [w, hh] = (M.data && M.data.program) || [16, 9], H = 1000 * hh / w, at = (p) => [p[0] * 1000, p[1] * H];
  const svg = make('svg', { viewBox: '-20 -20 1040 ' + (H + 40), class: 'mwarp-input-svg' });
  svg.append(make('rect', { x: 0, y: 0, width: 1000, height: H, class: 'mwarp-input-frame' }));
  const line = (l) => svg.append(make('polyline', { points: l.map((p) => at(p).join(',')).join(' '), class: 'mwarp-line', 'vector-effect': 'non-scaling-stroke' }));
  for (let j = 0; j <= rows; j++) line(pts.slice(j * (cols + 1), (j + 1) * (cols + 1)));
  for (let i = 0; i <= cols; i++) line(pts.filter((_, k) => k % (cols + 1) === i));
  pts.forEach((p, k) => { const [x, y] = at(p); svg.append(make('circle', { cx: x, cy: y, r: 20, class: 'mwarp-pt' + (L.inSel === k ? ' on' : ''), 'data-in': k, 'vector-effect': 'non-scaling-stroke' })); });
  Object.assign(el.back.style, { left: 100 * 20 / 1040 + '%', width: 100 * 1000 / 1040 + '%', top: 100 * 20 / (H + 40) + '%', height: 100 * H / (H + 40) + '%' });
  el.map.replaceChildren(el.back, svg);
}
function inputDown(e) {
  const s = selected(), g = s && s.warp && s.warp.input, svg = el.map.querySelector('svg');
  if (!g || !svg) return;
  const box = svg.querySelector('.mwarp-input-frame').getBoundingClientRect(), pts = g.pts.map((p) => p.slice()), gest = newGesture();
  const at = (ev) => [clamp((ev.clientX - box.left) / box.width, 0, 1), clamp((ev.clientY - box.top) / box.height, 0, 1)];
  const p = at(e);
  let n = -1, d = 24;
  pts.forEach((q, k) => { const r = Math.hypot((q[0] - p[0]) * box.width, (q[1] - p[1]) * box.height); if (r <= d) { d = r; n = k; } });
  if (n < 0) return;
  L.inSel = n; L.inDrag = true;
  e.preventDefault(); el.map.focus();
  const move = (ev) => {
    pts[n] = at(ev).map((v) => round(v, 4));
    paintInput(pts, g.cols, g.rows);
    sender.sendCoalesced('surf:in:' + gest, { cmd: 'surf', op: 'warp_points', layer: 'input', id: s.id, pts: [[n % (g.cols + 1), Math.floor(n / (g.cols + 1)), ...pts[n]]], g: gest });
  };
  const end = () => { window.removeEventListener('pointermove', move); window.removeEventListener('pointerup', end); window.removeEventListener('pointercancel', end); setTimeout(() => { L.inDrag = false; paintLayers(); }, 450); };
  window.addEventListener('pointermove', move); window.addEventListener('pointerup', end); window.addEventListener('pointercancel', end);
  paintInput(pts, g.cols, g.rows);
}
function inputKey(e) {
  const s = selected(), g = s && s.warp && s.warp.input, dir = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
  if (!g || !dir) return;
  e.preventDefault(); e.stopPropagation();
  if (L.inSel === null || L.inSel >= g.pts.length) L.inSel = 0;
  const step = e.shiftKey ? 0.02 : 0.002;
  cmd({ cmd: 'surf', op: 'warp_nudge', layer: 'input', id: s.id, sel: [[L.inSel % (g.cols + 1), Math.floor(L.inSel / (g.cols + 1))]], dx: dir[0] * step, dy: dir[1] * step, g: gestureFor('in:' + s.id + ':' + L.inSel) });
  paintInput(g.pts, g.cols, g.rows);
}
