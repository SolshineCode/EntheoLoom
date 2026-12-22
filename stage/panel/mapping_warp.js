// Curved surfaces in the Mapping view: the grid drawn over a surface, dragging and nudging its points, and the Curve card.
// The engine owns the grid (stage/mapping/warp.py says what its numbers mean). While points are dragged the panel draws its own
// copy, worked out here with the same rules: points live in the surface's own square, the corners' perspective places them.
import { h, btn, dragState, clamp } from './ui.js';
import { cmd, sender, newGesture } from './api.js';
import { M, out, selected, selId, shown, surf, gestureFor, limits, round } from './mapping_state.js';
import { L, toolOverlay, toolDown, toolKey, softened } from './mapping_layers.js';

const SHAPE_WORDS = { flat: 'Flat', column: 'Column', dome: 'Dome', arch: 'Arch', wave: 'Wave' };
const SYM_WORDS = { none: 'Off', lr: 'Left and right', tb: 'Top and bottom', both: 'Both' };
const HIT = 20;                            // screen pixels round a point that take the finger
const FINE = 8;                            // drawn pieces per cell
const el = {};
const W = { id: null, dims: '', sel: new Set(), many: false, sym: 'none', box: null };

export const curved = (s) => !!(s && s.warp && s.warp.on);
const key = (i, j) => i + ',' + j;
const ij = (k) => k.split(',').map(Number);
const at = (w, i, j) => w.pts[j * (w.cols + 1) + i];
const isCorner = (w, i, j) => (i === 0 || i === w.cols) && (j === 0 || j === w.rows);
const cornerNo = (i, j) => (j === 0 ? (i === 0 ? 0 : 1) : (i === 0 ? 3 : 2));

// ---------------------------------------------------------------- the same maths as the engine's
// The unit square onto four corners (TL, TR, BR, BL), as nine numbers by rows.
export function quadMatrix(c) {
  const [[x0, y0], [x1, y1], [x2, y2], [x3, y3]] = c;
  const sx = x0 - x1 + x2 - x3, sy = y0 - y1 + y2 - y3;
  const dx1 = x1 - x2, dx2 = x3 - x2, dy1 = y1 - y2, dy2 = y3 - y2;
  const det = dx1 * dy2 - dx2 * dy1;
  const g = (sx * dy2 - dx2 * sy) / det, k = (dx1 * sy - sx * dy1) / det;
  return [x1 - x0 + g * x1, x3 - x0 + k * x3, x0, y1 - y0 + g * y1, y3 - y0 + k * y3, y0, g, k, 1];
}
export function invert(m) {
  const [a, b, c, d, e, f, g, i, j] = m;
  const A = e * j - f * i, B = f * g - d * j, C = d * i - e * g, det = a * A + b * B + c * C;
  return [A, c * i - b * j, b * f - c * e, B, a * j - c * g, c * d - a * f, C, b * g - a * i, a * e - b * d].map((v) => v / det);
}
export function apply(m, p) {
  const w = m[6] * p[0] + m[7] * p[1] + m[8];
  return [(m[0] * p[0] + m[1] * p[1] + m[2]) / w, (m[3] * p[0] + m[4] * p[1] + m[5]) / w];
}
// The curve through a line of points at t (0..n): Catmull-Rom with quadratic ends, or straight.
export function curveAt(p, t, smooth) {
  const n = p.length - 1, k = Math.min(Math.floor(t), n - 1), f = t - k;
  const mix = (q, c) => [0, 1].map((a) => q.reduce((v, x, i) => v + x[a] * c[i], 0));
  if (!smooth || n === 1) return mix([p[k], p[k + 1]], [1 - f, f]);
  const end = (a, b, c) => [0, 1].map((x) => 3 * a[x] - 3 * b[x] + c[x]);
  const before = k ? p[k - 1] : end(p[0], p[1], p[2]), after = k + 2 <= n ? p[k + 2] : end(p[n], p[n - 1], p[n - 2]);
  return mix([before, p[k], p[k + 1], after],
    [0.5 * (2 * f * f - f ** 3 - f), 0.5 * (3 * f ** 3 - 5 * f * f + 2), 0.5 * (-3 * f ** 3 + 4 * f * f + f), 0.5 * (f ** 3 - f * f)]);
}
// Grid line on the projector: row j, or column i.
function line(s, m, along, n) {
  const w = s.warp, count = along === 'row' ? w.cols : w.rows;
  const p = Array.from({ length: count + 1 }, (_, k) => (along === 'row' ? at(w, k, n) : at(w, n, k)));
  return Array.from({ length: count * FINE + 1 }, (_, k) => apply(m, curveAt(p, k / FINE, w.curve !== 'straight')));
}
export function outline(s) {
  const e = layered(s);
  if (e) return [...e.lines.rows[0], ...e.lines.cols[s.warp.cols], ...e.lines.rows[s.warp.rows].slice().reverse(), ...e.lines.cols[0].slice().reverse()];
  const w = s.warp, m = quadMatrix(s.corners);
  return [...line(s, m, 'row', 0), ...line(s, m, 'col', w.cols), ...line(s, m, 'row', w.rows).reverse(), ...line(s, m, 'col', 0).reverse()];
}
const pointPx = (s, m, i, j) => L.moved.get(key(i, j)) || (layered(s) ? layered(s).points[j * (s.warp.cols + 1) + i] : apply(m, at(s.warp, i, j)));
// Lines anywhere, handles, fine offsets and pins are worked out by the engine alone: it sends where the lines and points lie.
export function layered(s) {
  const o = out(), g = o && o.geometry && o.geometry[String(s.id)];
  return g && g.lines && g.lines.rows.length === s.warp.rows + 1 && g.lines.cols.length === s.warp.cols + 1 ? g : null;
}

// What moving grid points to projector positions gives: corners first, then the rest, each with its mirror image.
export function place(s, goals, sym) {
  const w = s.warp, corners = s.corners.map((c) => c.slice());
  for (const [i, j, x, y] of goals) if (isCorner(w, i, j)) corners[cornerNo(i, j)] = [x, y];
  const inv = invert(quadMatrix(corners)), pts = w.pts.map((p) => p.slice()), done = new Set();
  const lr = sym === 'lr' || sym === 'both', tb = sym === 'tb' || sym === 'both';
  for (const [i, j, x, y] of goals) {
    if (isCorner(w, i, j) || done.has(key(i, j))) continue;
    let [u, v] = apply(inv, [x, y]);
    if (lr && 2 * i === w.cols) u = 0.5;
    if (tb && 2 * j === w.rows) v = 0.5;
    for (const mi of lr ? [false, true] : [false]) for (const mj of tb ? [false, true] : [false]) {
      const a = mi ? w.cols - i : i, b = mj ? w.rows - j : j;
      if (done.has(key(a, b))) continue;
      done.add(key(a, b));
      pts[b * (w.cols + 1) + a] = [mi ? 1 - u : u, mj ? 1 - v : v];
    }
  }
  return { corners, warp: Object.assign({}, w, { pts }) };
}

// ---------------------------------------------------------------- the selection
function sync() {
  const s = selected(), dims = curved(s) ? s.warp.cols + 'x' + s.warp.rows : '';
  if (W.id !== (s ? s.id : null) || W.dims !== dims) { W.id = s ? s.id : null; W.dims = dims; W.sel.clear(); }
  return dims ? s : null;
}
function changed() { M.paint(); paintWarp(); }
function pickPoints(list, add) {
  if (!add) W.sel.clear();
  for (const [i, j] of list) W.sel.add(key(i, j));
  M.corner = { i: 0, m: false };
  changed();
}
const all = (w, test) => { const r = []; for (let j = 0; j <= w.rows; j++) for (let i = 0; i <= w.cols; i++) if (!test || test(i, j)) r.push([i, j]); return r; };

// ---------------------------------------------------------------- drawing (called by mapping_view.js for each surface)
export function warpBody(sv, s, attrs) { return sv('polygon', Object.assign({ points: outline(s).map((p) => p.join(',')).join(' ') }, attrs)); }

export function warpOverlay(kids, sv, k) {
  const s0 = sync();
  if (!s0) return;
  const s = shown(s0), w = s.warp, m = quadMatrix(s.corners), pts = (l) => l.map((p) => p[0] + ',' + p[1]).join(' ');
  const g = sv('g', { class: 'mwarp', 'pointer-events': 'none' });
  const o = out(), geo = o && o.geometry && o.geometry[String(s.id)];
  const own = layered(s), rows = own ? own.lines.rows : Array.from({ length: w.rows + 1 }, (_, j) => line(s, m, 'row', j));
  const cols = own ? own.lines.cols : Array.from({ length: w.cols + 1 }, (_, i) => line(s, m, 'col', i));
  for (const [i, j] of (geo && geo.folded) || []) {
    if (i >= w.cols || j >= w.rows) continue;
    const part = (l, n) => l.slice(n * FINE, (n + 1) * FINE + 1);
    g.append(sv('polygon', { class: 'mwarp-fold', points: pts([...part(rows[j], i), ...part(cols[i + 1], j), ...part(rows[j + 1], i).reverse(), ...part(cols[i], j).reverse()]) }));
  }
  for (const l of [...rows, ...cols]) g.append(sv('polyline', { points: pts(l), class: 'mwarp-line', 'vector-effect': 'non-scaling-stroke' }));
  const tool = L.tool === 'points' || L.tool === 'handles';
  if (tool) for (const [i, j] of all(w)) {
    const p = pointPx(s, m, i, j), on = W.sel.has(key(i, j));
    if (isCorner(w, i, j) && !on) continue;
    g.append(sv('circle', { cx: p[0], cy: p[1], r: (isCorner(w, i, j) ? 19 : on ? 8 : 6) * k, class: 'mwarp-pt' + (on ? ' on' : '') + (isCorner(w, i, j) ? ' corner' : ''),
      'data-at': key(i, j), 'vector-effect': 'non-scaling-stroke' }));
  }
  if (W.box) {
    const [a, b] = W.box;
    g.append(sv('rect', { x: Math.min(a[0], b[0]), y: Math.min(a[1], b[1]), width: Math.abs(a[0] - b[0]), height: Math.abs(a[1] - b[1]), class: 'mwarp-box', 'vector-effect': 'non-scaling-stroke' }));
  }
  toolOverlay(g, sv, s, k);
  kids.push(g);
}

// ---------------------------------------------------------------- dragging: a drag object for mapping_view.js, or null when it is not ours
export function warpDown(e, p, scale, onCorner) {
  const s0 = sync();
  if (!s0) return null;
  const s = shown(s0), w = s.warp, m = quadMatrix(s.corners), many = W.many || e.shiftKey || e.ctrlKey;
  const t = toolDown(e, p, scale, s, onCorner);         // handles, fine points, pins, the outline, or a line put where one taps
  if (t !== undefined) return t;
  let best = null, dist = HIT / scale;
  for (const [i, j] of all(w)) {
    if (isCorner(w, i, j) !== !!onCorner) continue;            // corners have handles of their own
    const q = pointPx(s, m, i, j), d = Math.hypot(q[0] - p[0], q[1] - p[1]);
    if (d <= dist) { dist = d; best = [i, j]; }
  }
  if (onCorner && !(best && (many || (W.sel.has(key(...best)) && W.sel.size > 1)))) { if (W.sel.size) { W.sel.clear(); paintWarp(); } return null; }
  if (!best) return many ? boxDrag(s, m, p) : null;
  const k = key(...best), had = W.sel.has(k);
  if (many && had) { W.sel.delete(k); changed(); return { kind: 'warp', id: s.id, moved: false, move() {}, end() {} }; }
  if (!had) pickPoints([best], many);
  return pointDrag(s, m, p);
}

function pointDrag(s, m, from) {
  const names = [...W.sel].map(ij), start = names.map(([i, j]) => pointPx(s, m, i, j)), g = newGesture(), size = out().size;
  const here = all(s.warp).map(([i, j]) => pointPx(s, m, i, j)), own = !!layered(s);
  return { kind: 'warp', id: s.id, moved: false, move(p, scale) {
    const d = [p[0] - from[0], p[1] - from[1]];
    if (!this.moved && Math.hypot(...d) * scale < 3) return;   // a tap that wobbles is a selection
    this.moved = true;
    const inside = (q) => [0, 1].map((a) => round(clamp(q[a], -size[a] / 2 + 1, size[a] * 1.5 - 1), 1));
    const goals = softened(names.map(([i, j], n) => [i, j, ...inside([start[n][0] + d[0], start[n][1] + d[1]])]), here, s.warp.cols, s.warp.rows, L.soft)
      .map(([i, j, x, y]) => [i, j, ...inside([x, y])]);
    if (own) L.hold(goals.map(([i, j, x, y]) => [key(i, j), [x, y]]));      // the lines follow when the engine has worked them out
    else {
      const now = place(s, goals, W.sym);
      M.local.set(s.id, { corners: now.corners, mask: (s.mask || []).map((c) => c.slice()), warp: now.warp });
    }
    sender.sendCoalesced('surf:warp:' + s.id + ':' + g, { cmd: 'surf', op: 'warp_points', id: s.id, pts: goals, sym: W.sym, g });
  }, end() { L.release(); } };
}

function boxDrag(s, m, from) {
  const before = [...W.sel];
  return { kind: 'warp', id: s.id, moved: false, move(p) {
    W.box = [from, p];
    const [x0, x1] = [from[0], p[0]].sort((a, b) => a - b), [y0, y1] = [from[1], p[1]].sort((a, b) => a - b);
    W.sel = new Set(before);
    for (const [i, j] of all(s.warp)) { const q = pointPx(s, m, i, j); if (q[0] >= x0 && q[0] <= x1 && q[1] >= y0 && q[1] <= y1) W.sel.add(key(i, j)); }
    paintWarp();
  }, end() { W.box = null; changed(); } };
}

// Arrow keys move the chosen points; Escape lets go of them.
export function warpKey(e, dir) {
  const s = sync();
  if (s) { const t = toolKey(e, dir, s); if (t !== undefined) return t; }
  if (!s || !W.sel.size) return false;
  if (e.key === 'Escape') { W.sel.clear(); changed(); return true; }
  if (!dir) return false;
  const step = e.shiftKey ? 10 : 1;
  cmd({ cmd: 'surf', op: 'warp_nudge', id: s.id, sel: [...W.sel].map(ij), dx: dir[0] * step, dy: dir[1] * step, sym: W.sym, soft: L.soft || undefined,
    g: gestureFor('warp:' + s.id + ':' + [...W.sel].join(';') + ':' + e.key + e.shiftKey) });
  return true;
}

// ---------------------------------------------------------------- the card
const select = (aria, words, title, fn) => {
  const s = h('select', { class: 'sel', 'aria-label': aria, title }, Object.entries(words).map(([v, l]) => h('option', { value: v, text: l })));
  s.addEventListener('change', () => fn(s.value));
  return s;
};
const field = (label, input) => h('label', { class: 'fld' }, h('span', { class: 'clabel', text: label }), input);
const send = (op, more) => { const id = selId(); if (id !== null) surf(op, Object.assign({ id }, more)); };
function cells(aria, name) {
  const inp = h('input', { type: 'number', class: 'num', min: 1, max: 16, step: 1, 'aria-label': aria, title: 'How many cells the grid has. More cells give finer control. The shape is kept.' });
  inp.addEventListener('change', () => { const v = Math.round(Number(inp.value)); if (inp.value !== '' && Number.isFinite(v)) send('warp', { [name]: clamp(v, 1, (limits().warp || {}).max_cells || 16) }); });
  return inp;
}

export function warpCard() {
  el.mode = select('Surface is', { corners: 'Flat: four corners', grid: 'Curved: a grid' }, 'Flat surfaces are pinned by their corners. A curved one has a grid of points you can pull, for columns, domes and bent walls.',
    (v) => send('warp', { mode: v }));
  el.cols = cells('Cells across', 'cols');
  el.rows = cells('Cells down', 'rows');
  el.curve = select('Lines between points', { smooth: 'Smooth', straight: 'Straight' }, 'Smooth bends the picture evenly through the points. Straight keeps straight edges between them, for folded things.', (v) => send('warp', { curve: v }));
  el.shape = select('Starting shape', Object.assign({ '': 'Own shape' }, SHAPE_WORDS), 'Bend the whole surface into a shape, then pull single points to fit. This replaces the points you moved. Undo brings them back.',
    (v) => { if (v) send('warp_shape', { shape: v, amount: v === 'flat' ? 0 : Number(el.amount.value) || 0.5 }); });
  el.amount = h('input', { type: 'range', min: -1, max: 1, step: 0.01, value: 0.5, 'aria-label': 'Shape amount', title: 'How strong the shape is. Below zero bends the other way.' });
  el.amountVal = h('span', { class: 'cval', text: '0.50' });
  const st = dragState(el.amount, () => { el.amount._g = newGesture(); });
  el.amountHeld = () => st.down || document.activeElement === el.amount || performance.now() - st.releasedAt < 1500;
  el.amount.addEventListener('input', () => {
    const v = Number(el.amount.value), id = selId(), kind = el.shape.value;
    el.amountVal.textContent = v.toFixed(2);
    if (id === null || !kind || kind === 'flat') return;
    if (!el.amount._g) el.amount._g = newGesture();
    sender.sendCoalesced('surf:shape:' + id, { cmd: 'surf', op: 'warp_shape', id, shape: kind, amount: round(v, 3), g: el.amount._g });
  });
  el.amount.addEventListener('change', () => { el.amount._g = null; });
  el.amountRow = h('label', { class: 'mfield' }, h('span', { class: 'clabel', text: 'Amount' }), el.amount, el.amountVal);
  el.sym = select('Symmetry', SYM_WORDS, 'Moving a point also moves its mirror image. The four corners are never mirrored.', (v) => { W.sym = v; });
  el.many = btn('Select several', () => { W.many = !W.many; paintWarp(); }, 'toggle', { 'aria-pressed': 'false', title: 'Tap points to add or remove them, or drag a box round them. Shift does the same with a keyboard.' });
  const on = (fn) => () => { const s = sync(); if (s) fn(s); };
  el.next = btn('Next point', on((s) => {
    const list = all(s.warp, (i, j) => !isCorner(s.warp, i, j)), n = list.findIndex((p) => W.sel.has(key(...p)));
    if (list.length) pickPoints([list[(n + 1) % list.length]]);
  }), '', { title: 'Choose the next grid point, without a mouse. Then use the arrow keys.' });
  const grow = (axis) => on((s) => { const has = new Set([...W.sel].map((k) => ij(k)[axis])); pickPoints(all(s.warp, (i, j) => has.has([i, j][axis])), true); });
  el.row = btn('Whole row', grow(1), '', { title: 'Choose every point in the rows of the chosen points.' });
  el.col = btn('Whole column', grow(0), '', { title: 'Choose every point in the columns of the chosen points.' });
  el.reset = btn('Reset chosen', on((s) => surf('warp_reset', { id: s.id, sel: [...W.sel].map(ij) })), '', { title: 'Put the chosen points back on the flat grid. For a row, press Whole row first.' });
  el.resetAll = btn('Reset all', on((s) => surf('warp_reset', { id: s.id })), '', { title: 'Put every point back on the flat grid. The corners stay. Undo brings the shape back.' });
  el.count = h('p', { class: 'dim hint', role: 'status', text: '' });
  el.fold = h('p', { class: 'mwarp-warn', role: 'status', hidden: true, text: 'The grid folds over itself in the red cells. The picture is still drawn, but it is squeezed or hidden there.' });
  el.grid = h('div', { class: 'mbody' }, h('div', { class: 'mrect' }, field('Across', el.cols), field('Down', el.rows)), field('Lines', el.curve), field('Shape', el.shape), el.amountRow,
    field('Symmetry', el.sym), h('div', { class: 'row-inline' }, el.many, el.next), h('div', { class: 'row-inline' }, el.row, el.col), h('div', { class: 'row-inline' }, el.reset, el.resetAll), el.fold, el.count);
  el.body = h('div', { class: 'mbody' }, field('Surface', el.mode), el.grid);
  el.card = h('section', { class: 'mcard mwarp-card', 'aria-label': 'Curve', hidden: true }, h('h3', { class: 'mcard-h', text: 'Curve' }), el.body);
  return el.card;
}

// The one chosen point, for the tools that work on a point or its lines.
export const chosenPoint = () => (W.sel.size ? ij([...W.sel][W.sel.size - 1]) : null);

export function paintWarp() {
  if (!el.body) return;
  sync();
  const s = selected(), on = curved(s);
  el.card.hidden = !s; el.grid.hidden = !on;              // no surface: nothing to curve, and the cards below keep their place
  if (!s) return;
  const set = (inp, v) => { if (document.activeElement !== inp && inp.dataset.dirty !== '1') inp.value = String(v); };
  el.mode.value = on ? 'grid' : 'corners';
  if (!on) return;
  const w = s.warp, n = W.sel.size, shape = w.shape;
  set(el.cols, w.cols); set(el.rows, w.rows);
  el.curve.value = w.curve; el.shape.value = shape ? shape.kind : '';
  el.amount.disabled = !shape || shape.kind === 'flat';
  if (shape && !el.amountHeld()) { el.amount.value = String(shape.amount); el.amountVal.textContent = shape.amount.toFixed(2); }
  el.many.classList.toggle('on', W.many); el.many.setAttribute('aria-pressed', String(W.many));
  for (const b of [el.row, el.col, el.reset]) b.disabled = !n;
  const o = out(), geo = o && o.geometry && o.geometry[String(s.id)];
  el.fold.hidden = !(geo && ((geo.folded && geo.folded.length) || geo.crossing));
  el.count.textContent = n ? n + (n === 1 ? ' point' : ' points') + ' chosen. Drag, or use the arrow keys (Shift: ten pixels). Esc lets go.' : 'Drag a grid point. The corners carry the whole curve with them.';
}
