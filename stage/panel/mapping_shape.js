// The Object card's other half: ready-made shapes with real measurements, what each face of a model shows, finding the object in a
// wall scan, and laying the model's edges along the real ones by dragging them (stage.shapes, stage.faces, stage.mapping.objects).
import { h, btn, clamp } from './ui.js';
import { sender, newGesture } from './api.js';
import { M, out, gestureFor, round } from './mapping_state.js';
import { session, send, pointsOf, chosenModel, reloadModels } from './mapping_object.js';

const KINDS = {
  box: ['Box', [['width', 'Width', 300], ['height', 'Height', 200], ['depth', 'Depth', 150]]],
  cylinder: ['Column', [['width', 'Across', 300], ['height', 'Height', 500]]],
  sphere: ['Ball', [['width', 'Across', 400]]],
  dome: ['Dome', [['width', 'Across', 600], ['height', 'Height', 300]]],
  corner: ['Two walls', [['left', 'Left wall', 1000], ['right', 'Right wall', 1000], ['height', 'Height', 1000], ['angle', 'Angle °', 90]]],
  stairs: ['Stairs', [['width', 'Width', 800], ['height', 'Height', 600], ['depth', 'Depth', 900], ['steps', 'Steps', 3]]],
};
const PARTS = { whole: ['Whole picture', [0, 0, 1, 1]], left: ['Left half', [0, 0, 0.5, 1]], right: ['Right half', [0.5, 0, 0.5, 1]], top: ['Top half', [0, 0, 1, 0.5]],
  bottom: ['Bottom half', [0, 0.5, 1, 0.5]], tl: ['Top left', [0, 0, 0.5, 0.5]], tr: ['Top right', [0.5, 0, 0.5, 0.5]], bl: ['Bottom left', [0, 0.5, 0.5, 0.5]], br: ['Bottom right', [0.5, 0.5, 0.5, 0.5]] };
const PLAIN = { show: 'picture', fit: 'fill', rect: [0, 0, 1, 1], turn: 0, flip: false, bright: 1, color: [1, 1, 1] };
const HIT = 14;                      // screen pixels round a line that take the finger
const E = { on: false, sel: null, at: null, timer: null, made: 0, pickedAt: -1e9, face: 'all', faceSig: '' };
const el = {};

const pick = (aria, pairs, title, fn) => {
  const s = h('select', { class: 'sel', 'aria-label': aria, title }, pairs.map(([v, l]) => h('option', { value: v, text: l })));
  s.addEventListener('change', () => fn(s.value));
  return s;
};
const field = (label, input) => h('label', { class: 'fld' }, h('span', { class: 'clabel', text: label }), input);
const row = (...k) => h('div', { class: 'row-inline' }, ...k);
const hexOf = (c) => '#' + c.map((v) => Math.round(clamp(v, 0, 1) * 255).toString(16).padStart(2, '0')).join('');
const rgbOf = (t) => [1, 3, 5].map((k) => round(parseInt(t.slice(k, k + 2), 16) / 255, 4));

// ---------------------------------------------------------------- a shape of measured sides
export function shapeBlock() {
  el.kind = pick('Ready-made shape', Object.entries(KINDS).map(([k, v]) => [k, v[0]]), 'A model with real measurements, for the thing you measured with a tape.', () => dims());
  el.dims = h('div', { class: 'mrect obj-dims' });
  el.make = btn('Make this shape', () => {
    const d = {};
    for (const i of el.dims.querySelectorAll('input')) { const v = Number(i.value); if (i.value === '' || !Number.isFinite(v)) return; d[i.dataset.k] = i.dataset.k === 'steps' ? Math.round(v) : v; }
    send('make', { kind: el.kind.value, dims: d });
  }, '', { title: 'Puts the shape into the library\'s 3D models and chooses it under Model.' });
  el.made = h('p', { class: 'dim hint', role: 'status', text: '' });
  dims();
  return h('details', { class: 'obj-shape' }, h('summary', { text: 'Make a shape from measurements' }), h('div', { class: 'mbody' }, field('Shape', el.kind), el.dims, row(el.make), el.made,
    h('p', { class: 'dim hint', text: 'Millimetres, as the tape measure says. Any .glb of your own in the models folder works too, if its proportions are right.' })));
}
function dims() {
  const [, list] = KINDS[el.kind.value];
  el.dims.replaceChildren(...list.map(([k, label, v]) => field(label, h('input', { type: 'number', class: 'num', min: k === 'steps' ? 1 : k === 'angle' ? 30 : 1, max: k === 'steps' ? 20 : k === 'angle' ? 170 : 100000, step: 1, value: v,
    'data-k': k, 'aria-label': 'Shape ' + label.replace(' °', '').toLowerCase(), title: k === 'angle' || k === 'steps' ? label : label + ' in millimetres' }))));
}

// ---------------------------------------------------------------- what each face shows
export function faceBlock() {
  el.face = pick('Face', [['all', 'All faces']], 'Which face the settings below are for. Names are as seen from the front.', (v) => { E.face = v; paintShape(); });
  el.show = pick('What the face shows', [['picture', 'Picture'], ['colour', 'Colour'], ['off', 'Nothing']], 'The clip wrapped onto the model, a plain colour, or no light at all.', (v) => face({ show: v }));
  el.fit = pick('How it fits the face', [['fill', 'Fill, cut to fit'], ['fit', 'All of it'], ['stretch', 'Stretch']], 'Fill and All of it keep the picture\'s proportions.', (v) => face({ fit: v }));
  el.part = pick('Which part of the clip', [...Object.entries(PARTS).map(([k, v]) => [k, v[0]]), ['own', 'Own part']], 'Which part of the clip this face shows.', (v) => { if (PARTS[v]) face({ rect: PARTS[v][1] }); });
  el.turn = btn('Turn', () => face({ turn: (now().turn + 1) % 4 }), '', { title: 'Turn the picture a quarter turn on this face.' });
  el.flip = btn('Mirror', () => face({ flip: !now().flip }), 'toggle', { 'aria-pressed': 'false', title: 'Mirror the picture on this face.' });
  el.color = h('input', { type: 'color', 'aria-label': 'Face colour', title: 'The colour when the face shows a colour.' });
  el.color.addEventListener('input', () => face({ color: rgbOf(el.color.value) }, 'color'));
  el.bright = h('input', { type: 'range', min: 0, max: 1, step: 0.01, value: 1, 'aria-label': 'Face brightness', title: 'How bright this face is.' });
  el.bright.addEventListener('input', () => face({ bright: Number(el.bright.value) }, 'bright'));
  el.reset = btn('Reset', () => { const m = chosenModel(); if (m) send('face', Object.assign({ model: m, reset: true }, E.face === 'all' ? {} : { faces: [Number(E.face)] })); }, '', { title: 'This face (or every face) shows the whole picture again.' });
  el.colorRow = field('Colour', el.color);
  el.fitRow = h('div', { class: 'mbody' }, field('Picture', el.fit), field('Part', el.part), row(el.turn, el.flip));
  el.faces = h('details', { class: 'obj-faces' }, h('summary', { text: 'What each face shows' }), h('div', { class: 'mbody' }, field('Face', el.face), field('Shows', el.show), el.fitRow, el.colorRow,
    h('label', { class: 'mfield' }, h('span', { class: 'clabel', text: 'Brightness' }), el.bright, h('span')), row(el.reset),
    h('p', { class: 'dim hint', text: 'Used by a clip of this model whose "mapping" control is 4 (faces). Its picture is the clip\'s skin.' })));
  return el.faces;
}
const wrapOf = (m) => { const o = out(); return (o && o.wraps && o.wraps[m]) || {}; };
function now() { return Object.assign({}, PLAIN, wrapOf(chosenModel())[E.face === 'all' ? '0' : E.face]); }
function face(what, slide) {
  const m = chosenModel();
  if (!m) return;
  const c = Object.assign({ cmd: 'objcal', op: 'face', model: m }, E.face === 'all' ? {} : { faces: [Number(E.face)] }, what);
  if (slide) { c.g = gestureFor('face:' + m + ':' + E.face + ':' + slide); sender.sendCoalesced('obj:face:' + slide, c); } else send('face', c);
}

// ---------------------------------------------------------------- finding it, and its edges
export function matchBlock() {
  el.auto = btn('Find it in the scan', () => send('auto'), '', { title: 'Look for this model in the last wall scan (Automatic... above the picture). It places the points for you; look at the real object, correct them, then Accept.' });
  el.edges = btn('Drag edges', () => { E.on = !E.on; E.sel = null; paintShape(); M.paint(); }, 'toggle', { 'aria-pressed': 'false',
    title: 'Drag the model\'s lines on the big picture onto the real edges: near its middle to move a line, near an end to turn it. How far along the edge it lies does not matter.' });
  el.delEdge = btn('Remove edge', () => dropEdge(), '', { title: 'Take the chosen edge out. Delete does the same.' });
  el.look = h('p', { class: 'dim hint', role: 'status', text: '' });
  return h('div', { class: 'mbody obj-match' }, row(el.auto, el.edges, el.delEdge), el.look);
}
function dropEdge() { if (E.sel !== null) { send('edge_del', { i: E.sel }); E.sel = null; paintShape(); M.paint(); } }

export function paintShape() {
  if (!el.kind) return;
  const made = M.live && M.live.objects && M.live.objects.made;
  if (made) {
    el.made.textContent = made.model ? 'Made ' + made.model.slice(6) + '. Press Start to line it up.' : made.note;
    if (made.model && E.made !== made.n) { E.made = made.n; reloadModels(made.model); }
  }
  const s = session(), m = chosenModel(), pts = pointsOf(m), faces = (pts && pts.faces) || [];
  el.faces.hidden = !faces.length;
  const sig = m + JSON.stringify(faces.map((f) => f.name));
  if (sig !== E.faceSig) {
    E.faceSig = sig; E.face = 'all';
    el.face.replaceChildren(h('option', { value: 'all', text: 'All faces' }), ...faces.slice(0, 64).map((f, k) => h('option', { value: String(k), text: f.name })));
  }
  el.face.value = E.face;
  const f = now(), set = (i, v) => { if (document.activeElement !== i) i.value = v; };
  set(el.show, f.show); set(el.fit, f.fit); set(el.color, hexOf(f.color)); set(el.bright, String(f.bright));
  const part = Object.entries(PARTS).find(([, v]) => v[1].every((x, k) => Math.abs(x - f.rect[k]) < 0.001));
  set(el.part, part ? part[0] : 'own');
  el.turn.textContent = 'Turn' + (f.turn ? ' (' + f.turn * 90 + '°)' : '');
  el.flip.classList.toggle('on', f.flip); el.flip.setAttribute('aria-pressed', String(f.flip));
  el.fitRow.hidden = f.show !== 'picture'; el.colorRow.hidden = f.show !== 'colour';
  if (!s) { E.on = false; E.sel = null; return; }
  const laid = s.edges || [], full = (M.data && M.data.objcal) || {}, lines = full.lines || [];
  if (E.sel !== null && E.sel >= laid.length && performance.now() - E.pickedAt > 2000) E.sel = null;      // a new one takes a moment to come back
  el.auto.disabled = !!s.looking;
  el.edges.disabled = !lines.length; el.edges.classList.toggle('on', E.on); el.edges.setAttribute('aria-pressed', String(E.on));
  el.delEdge.hidden = !E.on; el.delEdge.disabled = E.sel === null;
  const off = E.sel !== null && Array.isArray(full.edge_off) ? full.edge_off[E.sel] : null;
  el.look.textContent = E.on ? (laid.length ? laid.length + (laid.length === 1 ? ' edge laid. ' : ' edges laid. ') + (typeof off === 'number' ? 'The others put this one ' + off.toFixed(1) + ' px from here. ' : '') : '')
    + 'Look at the real object, and drag each line onto its edge. Arrow keys move the chosen one.' : (s.look || (lines.length ? '' : 'Edges can be dragged once the model\'s place is roughly known.'));
}

// ---------------------------------------------------------------- on the big picture
export function edgeOverlay(kids, sv) {
  const s = session();
  if (!s || !M.data || !M.data.objcal) return;
  const g = sv('g', { class: 'obj-lines', 'pointer-events': 'none' });
  const line = (p, cls) => g.append(sv('line', { x1: p[0], y1: p[1], x2: p[2], y2: p[3], class: cls, 'vector-effect': 'non-scaling-stroke' }));
  for (const [, x1, y1, x2, y2, seen] of M.data.objcal.lines || []) line([x1, y1, x2, y2], 'obj-line' + (seen ? '' : ' far'));
  (s.edges || []).forEach((p, i) => line(E.at && E.at.i === i ? E.at.p : p, 'obj-edge' + (E.on && E.sel === i ? ' on' : '')));
  if (E.at && E.at.i >= (s.edges || []).length) line(E.at.p, 'obj-edge on');
  kids.push(g);
}
const toLine = (p, [x1, y1, x2, y2]) => {
  const dx = x2 - x1, dy = y2 - y1, t = ((p[0] - x1) * dx + (p[1] - y1) * dy) / Math.max(dx * dx + dy * dy, 1e-6), u = clamp(t, 0, 1);
  return [Math.hypot(p[0] - x1 - u * dx, p[1] - y1 - u * dy), u];
};
// A drag object for mapping_view.js, null when nothing is near, undefined when edges are not being dragged.
export function edgeDown(p, scale) {
  const s = session();
  if (!E.on || !s) return undefined;
  const full = M.data.objcal || {}, laid = s.edges || [], model = (pointsOf(s.model) || {}).edges || [];
  let best = null;
  const near = (q, what) => { const [d, t] = toLine(p, q); if (d * scale <= HIT && (!best || d < best.d - (what.i === undefined ? 0 : 1e-6))) best = Object.assign({ d, t, q: q.slice() }, what); };
  laid.forEach((q, i) => near(q, { i }));
  if (!best) {
    const used = (full.edge_ends || []).map((e) => e.map((v) => v.toFixed(3)).join());
    for (const [k, ...r] of full.lines || []) if (r[4] && model[k] && !used.includes([...model[k][0], ...model[k][1]].map((v) => v.toFixed(3)).join())) near(r.slice(0, 4), { k });
  }
  if (!best) { E.sel = null; paintShape(); return { kind: 'warp', id: null, moved: false, move() {}, end() {} }; }
  const i = best.i === undefined ? laid.length : best.i, g = newGesture(), from = best.q;
  if (best.i === undefined) {
    if (i >= 24) return null;
    send('edge_add', { a: model[best.k][0], b: model[best.k][1], x1: from[0], y1: from[1], x2: from[2], y2: from[3] });
  }
  E.sel = i; E.pickedAt = performance.now();
  paintShape();
  return { kind: 'warp', id: null, moved: false, move(q, z) {
    let d = [q[0] - p[0], q[1] - p[1]];
    if (!this.moved && Math.hypot(...d) * z < 3) return;
    this.moved = true;
    const a = best.t > 0.75 ? 0 : 1, b = best.t < 0.25 ? 0 : 1;                      // near an end only that end moves
    const at = [from[0] + a * d[0], from[1] + a * d[1], from[2] + b * d[0], from[3] + b * d[1]].map((v) => round(v, 2));
    if (Math.hypot(at[0] - at[2], at[1] - at[3]) < 3) return;
    clearTimeout(E.timer);
    E.at = { i, p: at };
    sender.sendCoalesced('obj:edge:' + g, { cmd: 'objcal', op: 'edge_move', i, x1: at[0], y1: at[1], x2: at[2], y2: at[3] });
  }, end() { clearTimeout(E.timer); E.timer = setTimeout(() => { E.at = null; M.paint(); }, 500); } };
}
// Arrow keys and Delete for the chosen edge; undefined when there is none.
export function edgeKey(e, dir) {
  if (!E.on || E.sel === null || !session()) return undefined;
  if (e.key === 'Delete') { dropEdge(); return true; }
  if (e.key === 'Escape') { E.sel = null; paintShape(); M.paint(); return true; }
  if (!dir) return undefined;
  const step = e.ctrlKey ? 0.1 : e.shiftKey ? 10 : 1;
  send('edge_nudge', { i: E.sel, dx: dir[0] * step, dy: dir[1] * step, g: gestureFor('edge:' + E.sel) });
  return true;
}
