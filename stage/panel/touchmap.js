// Mapping by touch: a page over the whole screen, for a tablet beside the projector or a phone. One finger does everything.
// It sends the same `surf` commands as the Mapping view (stage/mapping) and keeps no state of its own that matters: the engine
// saves the mapping. Opened from the phone page ("MAP THE WALL") or with ?map=1 in the address.
import { h, btn } from './ui.js';
import { cmd, sender, getJson, newGesture, lastWords, BULK_TIMEOUT_MS } from './api.js';
import { S, on, pushNotice } from './state.js';
import { scanCard, paintScan, scanClosed } from './touchscan.js';

const SVGNS = 'http://www.w3.org/2000/svg';
const HIT = 64, DOT = 30;                 // px on the screen: how close a finger must come to a corner, and how large it is drawn
const STEPS = [[1, 'Fine'], [5, 'Medium'], [20, 'Coarse']];
const CORNER = ['top left', 'top right', 'bottom right', 'bottom left'];
const CONTENT = [['main', 'Film'], ['glow', 'Lines'], ['black', 'Black']];
const CURVES = [['flat', 'Flat'], ['column', 'Column'], ['arch', 'Arch']];
const LEAN_SIZES = [['auto', 'Automatic'], ['960x540', '960 x 540'], ['854x480', '854 x 480'], ['640x360', '640 x 360'], ['full', 'As large as the projector']];

let root = null, open = false;
const el = {};
let data = null, rev = -1, fetching = false, again = false;
let point = null;                         // {i, m}: the corner the arrows move; null: the whole surface
let step = 5, slow = false, drawing = null, drag = null, local = null, localUntil = 0;
let localSel = null, localSelAt = 0;
const curveOf = new Map();

const svg = (tag, attrs, ...kids) => {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, String(v));
  for (const k of kids) if (k) e.append(k);
  return e;
};
const surf = (op, more) => cmd(Object.assign({ cmd: 'surf', op }, more || {}));
const out = () => (data && data.outputs && data.outputs.length ? data.outputs[data.active] || data.outputs[0] : null);
const list = () => { const o = out(); return o ? o.surfaces : []; };
const place = () => (S.live && S.live.outputs && S.live.outputs.place) || null;
const isPoly = (s) => s.shape === 'poly' && s.mask.length >= 3;
const points = (s) => (isPoly(s) ? s.mask : s.corners);
const colour = (s) => 'rgb(' + s.color.map((v) => Math.round(255 * Math.max(0, Math.min(1, v)))).join(',') + ')';
const maxPoints = () => (data && data.limits && data.limits.max_mask) || 8;
const round = (v) => Math.round(v * 100) / 100;

function shown(s) {                        // the page's own copy of the points while a finger moves them
  return local && local.id === s.id ? Object.assign({}, s, { corners: local.corners, mask: local.mask }) : s;
}
function selected() {
  const o = out(), all = list();
  if (!o || !all.length) return null;
  if (localSel !== null && performance.now() - localSelAt < 1500) { const s = all.find((x) => x.id === localSel); if (s) return s; }
  return all.find((x) => x.id === o.sel) || all[all.length - 1];
}
function pick(id) { localSel = id; localSelAt = performance.now(); point = null; surf('select', { id }); paint(); }

// ---------------------------------------------------------------- opening and closing
export const touchMapOpen = () => open;

export function openTouchMap() {
  if (open) return;
  open = true;
  if (!root) build();
  document.body.append(root);
  document.body.classList.add('tm-open');
  surf('outline', { on: true });           // the wall shows each outline with its number while it is being fitted
  fetchNow(true);
  onLive();
  root.focus();
}

export function closeTouchMap() {
  if (!open) return;
  open = false;
  drawing = null; drag = null;
  surf('outline', { on: false });
  if (S.live && S.live.mapping && S.live.mapping.grid) surf('grid', { on: false });
  scanClosed();
  root.remove();
  document.body.classList.remove('tm-open');
}

async function fetchNow(force = false) {
  if (!open) return;
  if (fetching) { again = true; return; }
  fetching = true;
  try {
    const r = await getJson('/api/mapping' + (force || rev < 0 ? '' : '?rev=' + rev), BULK_TIMEOUT_MS);
    if (!r.unchanged) { data = r; rev = r.revision; }
    if (local && !drag && performance.now() > localUntil) local = null;
  } catch { /* the connection banner of the page says so */ } finally {
    fetching = false;
    if (again) { again = false; setTimeout(fetchNow, 60); }
  }
  paint();
}

function onLive() {
  if (!open) return;
  const m = S.live && S.live.mapping;
  if (m && m.revision !== rev && !drag) fetchNow();
  else if (local && !drag && performance.now() > localUntil) { local = null; paint(); }
  paintWords();
  paintScan();
}

// ---------------------------------------------------------------- the page
function build() {
  const big = (label, fn, cls = '', attrs = {}) => btn(label, fn, 'tm-btn ' + cls, attrs);
  el.undo = big('Undo', () => { local = null; surf('undo'); }, '', { 'data-ui': 'tm.undo' });
  el.redo = big('Redo', () => { local = null; surf('redo'); });
  el.dark = big('BLACKOUT', () => cmd({ cmd: 'blackout', op: S.live && S.live.safety && S.live.safety.blackout ? 'off' : 'on' }), 'dark', { 'aria-pressed': 'false' });
  el.words = h('div', { class: 'tm-words', role: 'status' });
  const top = h('header', { class: 'tm-top' }, big('Done', closeTouchMap, 'primary', { 'data-ui': 'tm.done' }), el.undo, el.redo, el.words, el.dark);

  el.scene = svg('g', { id: 'tm-scene' });
  el.handles = svg('g');
  el.svg = svg('svg', { class: 'tm-svg', role: 'application', 'aria-label': 'The projector picture with its surfaces. Drag a corner, or drag inside a surface to move it.' }, el.scene, el.handles);
  el.lens = svg('svg', { class: 'tm-lens', 'aria-hidden': 'true' }, svg('use', { href: '#tm-scene' }), svg('path', { class: 'tm-cross', d: '' }));
  el.lens.style.display = 'none';
  el.empty = h('div', { class: 'tm-empty' }, h('p', { text: 'The whole picture is shown as it is.' }),
    h('p', { text: 'Add a surface, then drag its four corners onto the corners of a wall, a door or a box.' }));
  el.stage = h('div', { class: 'tm-stage' }, el.svg, el.empty, el.lens);
  wire(el.svg);

  el.screens = h('section', { class: 'tm-card tm-screens', hidden: true });
  el.surfaces = h('div', { class: 'tm-chips', role: 'group', 'aria-label': 'Surfaces' });
  el.add = big('+ Four corners', () => { drawing = null; point = null; localSel = null; surf('add'); }, 'primary', { 'data-ui': 'tm.add' });
  el.draw = big('+ Draw an outline', () => { drawing = []; point = null; paint(); }, '', { 'data-ui': 'tm.draw' });
  el.close = big('Close the outline', finishDrawing, 'primary', { hidden: true, 'data-ui': 'tm.close' });
  el.stop = big('Cancel', () => { drawing = null; paint(); }, '', { hidden: true });
  el.which = h('p', { class: 'tm-dim' });

  const arrow = (label, x, y, at_) => {
    const b = big(label, () => {}, 'tm-arrow', { style: 'grid-area:' + at_, 'aria-label': 'Move ' + at_ });
    let t = null, g = null;
    const end = () => { clearTimeout(t); t = null; };
    b.addEventListener('pointerdown', (e) => {
      e.preventDefault(); end(); g = newGesture(); nudge(x, y, g);
      const more = () => { nudge(x, y, g); t = setTimeout(more, 90); };
      t = setTimeout(more, 420);
    });
    for (const ev of ['pointerup', 'pointercancel', 'pointerleave']) b.addEventListener(ev, end);
    b.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); nudge(x, y, newGesture()); } });
    return b;
  };
  el.steps = STEPS.map(([n, w]) => big(w, () => { step = n; paint(); }, '', { title: n + ' projector pixels a tap' }));
  el.whole = big('Whole surface', () => { point = null; paint(); });
  el.slow = big('Slow finger', () => { slow = !slow; paint(); }, '', { title: 'A corner moves a fifth as far as your finger.' });
  el.move = h('section', { class: 'tm-card' }, h('h3', { text: 'Move exactly' }), el.which,
    h('div', { class: 'tm-pad' }, arrow('▲', 0, -1, 'up'), arrow('◀', -1, 0, 'left'), arrow('▶', 1, 0, 'right'), arrow('▼', 0, 1, 'down')),
    h('div', { class: 'tm-row' }, ...el.steps), h('div', { class: 'tm-row' }, el.whole, el.slow));

  el.content = CONTENT.map(([k, w]) => big(w, () => edit('set', k === 'glow' ? { content: k, glow: 1 } : { content: k }), '', { 'data-content': k }));
  el.curves = CURVES.map(([k, w]) => big(w, () => curve(k), '', { 'data-curve': k }));
  el.amount = h('input', { type: 'range', min: -1, max: 1, step: 0.05, value: 0.4, 'aria-label': 'How strongly it is curved' });
  el.amount.addEventListener('input', () => { const s = selected(), c = s && curveOf.get(s.id); if (c && c.shape !== 'flat') { c.amount = Number(el.amount.value); bend(s, c); } });
  el.amountRow = h('label', { class: 'tm-amount' }, h('span', { text: 'How strongly' }), el.amount);
  el.morePts = big('+ Point', () => { local = null; edit('mask_add'); });
  el.lessPts = big('- Point', () => { const s = selected(); if (s && isPoly(s)) { local = null; surf('mask_del', { id: s.id, i: point && point.m ? point.i : s.mask.length - 1 }); point = null; } });
  el.remove = big('Remove it', () => { const s = selected(); if (s) { local = null; point = null; surf('remove', { id: s.id }); pushNotice('Removed. Undo brings it back.', true); } }, 'danger', { 'data-ui': 'tm.remove' });
  el.props = h('section', { class: 'tm-card' }, h('h3', { text: 'This surface shows' }), h('div', { class: 'tm-row' }, ...el.content),
    h('h3', { text: 'Its shape' }), h('div', { class: 'tm-row' }, ...el.curves), el.amountRow, h('div', { class: 'tm-row' }, el.morePts, el.lessPts, el.remove));

  el.outline = big('Outlines on the wall', () => surf('outline', { on: !(S.live && S.live.mapping && S.live.mapping.outline) }));
  el.grid = big('Test grid on the wall', () => surf('grid', { on: !(S.live && S.live.mapping && S.live.mapping.grid) }));

  el.leanWords = h('p', { class: 'tm-dim', role: 'status' });
  el.size = h('select', { class: 'sel tm-select', 'aria-label': 'Size the mapped picture is drawn at' }, ...LEAN_SIZES.map(([v, w]) => h('option', { value: v, text: w })));
  el.size.addEventListener('change', () => cmd({ cmd: 'settings', lean_map: { size: el.size.value } }));
  el.ladder = big('Turn things down by itself', () => { const m = leanMap(); if (m) cmd({ cmd: 'settings', lean_map: { ladder: !m.ladder } }); });
  el.lean = h('section', { class: 'tm-card', hidden: true }, h('h3', { text: 'Does this computer keep up?' }), el.leanWords,
    h('label', { class: 'tm-amount' }, h('span', { text: 'Draw the mapped picture at' }), el.size), h('div', { class: 'tm-row' }, el.ladder));

  const side = h('div', { class: 'tm-side' }, el.screens,
    h('section', { class: 'tm-card' }, h('h3', { text: 'Surfaces' }), el.surfaces, h('div', { class: 'tm-row' }, el.add, el.draw, el.close, el.stop)),
    el.move, el.props, h('section', { class: 'tm-card' }, h('h3', { text: 'To see where things are' }), h('div', { class: 'tm-row' }, el.outline, el.grid)), el.lean, scanCard());
  root = h('div', { class: 'tm', role: 'dialog', 'aria-label': 'Map the wall', tabindex: '-1', 'data-ui': 'tm' }, top, h('div', { class: 'tm-body' }, el.stage, side));
  root.addEventListener('keydown', (e) => {
    e.stopPropagation();                   // the panel's own keys (GO on Space) do not work through this page
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (d) { e.preventDefault(); nudge(d[0], d[1], newGesture()); }
    if (e.key === 'Escape') { if (drawing) { drawing = null; paint(); } else closeTouchMap(); }
  });
  if (window.ResizeObserver) new ResizeObserver(() => open && paint()).observe(el.stage);
}

const leanMap = () => (S.live && S.live.lean && S.live.lean.active && S.live.lean.mapping) || null;
function edit(op, fields) { const s = selected(); if (s) surf(op, Object.assign({ id: s.id }, fields)); }
function bend(s, c) { sender.sendCoalesced('tm:bend' + s.id, { cmd: 'surf', op: 'warp_shape', id: s.id, shape: c.shape, amount: c.amount }); }
function curve(shape) {
  const s = selected();
  if (!s) return;
  const c = { shape, amount: Number(el.amount.value) || 0.4 };
  curveOf.set(s.id, c);
  bend(s, c);
  paint();
}

function nudge(x, y, g) {
  const s = selected();
  if (!s) return;
  local = null;
  const dx = x * step, dy = y * step;
  if (point) surf('nudge', { id: s.id, i: point.i, m: point.m, dx, dy, g });
  else surf('shift', { id: s.id, dx, dy, g });
}

// A free outline: its corners are tapped one after the other.
function finishDrawing() {
  if (!drawing || drawing.length < 3) return;
  const pts = drawing.map((p) => p.map(round));
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const [a, b, c, d] = [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
  if (c - a < 8 || d - b < 8) { pushNotice('That outline is too small. Tap its corners further apart.'); return; }
  const all = list(), id = 1 + Math.max(0, ...all.map((s) => s.id));
  const fresh = { id, name: 'Outline ' + id, enabled: true, shape: 'poly', corners: [[a, b], [c, b], [c, d], [a, d]], mask: pts, content: 'main', source: { mode: 'full', rect: [0, 0, 1, 1] } };
  drawing = null;
  surf('replace', { surfaces: [...all, fresh] });       // one step for Undo
  pick(id);
}

// ---------------------------------------------------------------- fingers
let view = { x: 0, y: 0, w: 1, h: 1 };
function at(e) {                           // the place under the finger in projector pixels, and projector pixels per screen pixel
  const r = el.svg.getBoundingClientRect(), k = Math.max(view.w / r.width, view.h / r.height);
  return [(e.clientX - r.left - r.width / 2) * k + view.x + view.w / 2, (e.clientY - r.top - r.height / 2) * k + view.y + view.h / 2, k];
}
function inside(p, pts) {
  let yes = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const [ax, ay] = pts[i], [bx, by] = pts[j];
    if ((ay > p[1]) !== (by > p[1]) && p[0] < (bx - ax) * (p[1] - ay) / (by - ay) + ax) yes = !yes;
  }
  return yes;
}

function wire(s) {
  s.addEventListener('pointerdown', (e) => {
    if (drag || !out()) return;
    e.preventDefault();
    const [x, y, k] = at(e);
    if (drawing) {
      if (drawing.length > 2 && Math.hypot(drawing[0][0] - x, drawing[0][1] - y) < HIT / 2 * k) { finishDrawing(); return; }
      if (drawing.length < maxPoints()) drawing.push([x, y]);
      if (drawing.length === maxPoints()) pushNotice('That is the most corners an outline can have. Now close it.', true);
      paint();
      return;
    }
    const cur = selected();
    let best = null, target = cur;
    if (cur) shownPoints(cur).forEach((p) => { const d = Math.hypot(p.x - x, p.y - y); if (d < HIT * k && (!best || d < best.d)) best = { i: p.i, m: p.m, d }; });
    if (!best) {
      const hit = [...list()].reverse().find((q) => inside([x, y], points(shown(q))));
      if (!hit) return;
      if (hit.id !== cur.id) { pick(hit.id); target = hit; }
    }
    point = best ? { i: best.i, m: best.m } : null;
    try { s.setPointerCapture(e.pointerId); } catch { /* a test's made-up finger */ }
    const q = shown(target);
    drag = { id: target.id, pointer: e.pointerId, x, y, at: [x, y], g: newGesture(), point, moved: false, sent: [0, 0], sentAt: 0, corners: q.corners.map((p) => [...p]), mask: q.mask.map((p) => [...p]) };
    paint();
  });
  s.addEventListener('pointermove', (e) => {
    if (!drag || e.pointerId !== drag.pointer) return;
    const [x, y, k] = at(e);
    if (!drag.moved && Math.hypot(x - drag.x, y - drag.y) < 6 * k) return;        // a tap that trembles moves nothing
    if (!drag.moved) { drag.moved = true; drag.x = x; drag.y = y; }
    const f = slow ? 0.2 : 1, dx = (x - drag.x) * f, dy = (y - drag.y) * f;
    drag.at = [x, y];
    const mv = (p) => [p[0] + dx, p[1] + dy];
    if (drag.point) {
      const { i, m } = drag.point, from = (m ? drag.mask : drag.corners)[i];
      if (!from) return;
      const to = mv(from);
      local = { id: drag.id, corners: drag.corners.map((p, n) => (!m && n === i ? to : p)), mask: drag.mask.map((p, n) => (m && n === i ? to : p)) };
      sender.sendCoalesced('tm:' + drag.g, { cmd: 'surf', op: 'move_corner', id: drag.id, i, m, x: round(to[0]), y: round(to[1]), g: drag.g });
    } else {
      local = { id: drag.id, corners: drag.corners.map(mv), mask: drag.mask.map(mv) };
      if (performance.now() - drag.sentAt > 45) sendShift(dx, dy);
    }
    paint();
  });
  const end = (e) => {
    if (!drag || e.pointerId !== drag.pointer) return;
    if (drag.moved && !drag.point && local) sendShift(local.corners[0][0] - drag.corners[0][0], local.corners[0][1] - drag.corners[0][1]);
    localUntil = performance.now() + 500;
    drag = null;
    setTimeout(() => fetchNow(), 550);
    paint();
  };
  for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture']) s.addEventListener(ev, end);
}
function sendShift(dx, dy) {               // a shift is relative: only the part that was not sent yet
  const x = round(dx - drag.sent[0]), y = round(dy - drag.sent[1]);
  if (!x && !y) return;
  drag.sent = [drag.sent[0] + x, drag.sent[1] + y];
  drag.sentAt = performance.now();
  surf('shift', { id: drag.id, dx: x, dy: y, g: drag.g });
}

// ---------------------------------------------------------------- painting
function shownPoints(s) {
  const q = shown(s);
  return points(q).map(([x, y], i) => ({ x, y, i, m: isPoly(q) }));
}

function paint() {
  if (!open || !root) return;
  const o = out(), r = el.stage.getBoundingClientRect();
  if (!o || r.width < 10) { paintWords(); return; }
  const [W, H] = o.size;
  const pad = 26 * Math.max(W / r.width, H / r.height);                // room for a corner at the picture's edge
  view = { x: -pad, y: -pad, w: W + 2 * pad, h: H + 2 * pad };
  const k = Math.max(view.w / r.width, view.h / r.height);            // projector pixels in one pixel of this screen
  el.svg.setAttribute('viewBox', [view.x, view.y, view.w, view.h].join(' '));
  const cur = drawing ? null : selected();
  const scene = [svg('rect', { x: 0, y: 0, width: W, height: H, class: 'tm-frame', 'stroke-width': 2 * k })];
  for (const q of list()) {
    const s = shown(q), pts = points(s), on_ = cur && cur.id === s.id, c = colour(s);
    scene.push(svg('path', { d: 'M' + pts.map((p) => p.join(' ')).join('L') + 'Z', class: 'tm-surf' + (s.content === 'black' ? ' black' : ''), fill: c,
      'fill-opacity': s.content === 'black' ? 0.06 : s.content === 'glow' ? 0.1 : on_ ? 0.42 : 0.24, stroke: c, 'stroke-width': (on_ ? 4 : 2) * k, 'data-id': s.id }));
    const mid = [0, 1].map((n) => pts.reduce((a, p) => a + p[n], 0) / pts.length);
    scene.push(svg('text', { x: mid[0], y: mid[1], 'font-size': 26 * k, class: 'tm-num' }, document.createTextNode(String(s.id))));
  }
  if (drawing && drawing.length) scene.push(svg('path', { d: 'M' + drawing.map((p) => p.join(' ')).join('L') + (drawing.length > 2 ? 'Z' : ''), class: 'tm-new', 'stroke-width': 3 * k }));
  el.scene.replaceChildren(...scene);
  const dots = [];
  if (cur) {
    for (const p of shownPoints(cur)) {
      const on_ = point && point.i === p.i && point.m === p.m;
      dots.push(svg('circle', { cx: p.x, cy: p.y, r: (DOT / 2 + (on_ ? 5 : 0)) * k, class: 'tm-dot' + (on_ ? ' on' : ''), 'stroke-width': 3 * k, 'data-i': p.i }),
        svg('circle', { cx: p.x, cy: p.y, r: 2.5 * k, class: 'tm-pin' }));
    }
  }
  if (drawing) drawing.forEach((p, i) => dots.push(svg('circle', { cx: p[0], cy: p[1], r: (i ? 8 : 14) * k, class: 'tm-dot' + (i ? '' : ' on'), 'stroke-width': 3 * k })));
  el.handles.replaceChildren(...dots);
  paintLens(k, W, H);

  el.empty.hidden = list().length > 0 || !!drawing;
  el.surfaces.replaceChildren(...list().map((s) => btn(s.id + '  ' + s.name, () => pick(s.id), 'tm-btn tm-chip' + (cur && cur.id === s.id ? ' on' : ''), { 'aria-pressed': String(!!cur && cur.id === s.id), style: 'border-color:' + colour(s) })));
  el.add.hidden = el.draw.hidden = !!drawing;
  el.close.hidden = el.stop.hidden = !drawing;
  el.close.disabled = !drawing || drawing.length < 3;
  el.move.hidden = el.props.hidden = !cur;
  if (cur) paintProps(cur);
  paintWords();
}

function press(b, on_) { b.classList.toggle('on', !!on_); b.setAttribute('aria-pressed', String(!!on_)); }

function paintProps(cur) {
  const poly = isPoly(shown(cur));
  el.which.textContent = cur.name + ': ' + (!point ? 'the whole surface' : point.m ? 'corner ' + (point.i + 1) : 'the ' + CORNER[point.i] + ' corner');
  el.steps.forEach((b, i) => press(b, STEPS[i][0] === step));
  press(el.whole, !point);
  press(el.slow, slow);
  el.content.forEach((b) => press(b, b.dataset.content === cur.content));
  const c = curveOf.get(cur.id), bent = !!(cur.warp && cur.warp.mode === 'grid');
  const now = !bent ? 'flat' : c ? c.shape : null;
  el.curves.forEach((b) => { press(b, b.dataset.curve === now); b.disabled = poly; });
  el.amountRow.hidden = !c || c.shape === 'flat' || poly;
  el.lessPts.disabled = !poly || cur.mask.length <= 3;
  el.morePts.disabled = poly && cur.mask.length >= maxPoints();
}

// A round magnifier in the corner that is furthest from the finger, so the hand never covers what is being placed.
function paintLens(k, W, H) {
  const p = drag && drag.moved && drag.point && local ? (drag.point.m ? local.mask : local.corners)[drag.point.i] : null;
  el.lens.style.display = p ? '' : 'none';
  if (!p) return;
  const n = 60 * k, [x, y] = [p[0] - n / 2, p[1] - n / 2];
  el.lens.setAttribute('viewBox', [x, y, n, n].join(' '));
  el.lens.classList.toggle('right', drag.at[0] < W / 2);
  el.lens.classList.toggle('low', drag.at[1] < H / 2);
  el.lens.lastChild.setAttribute('d', `M${x} ${p[1]}h${n}M${p[0]} ${y}v${n}`);
  el.lens.lastChild.setAttribute('stroke-width', String(0.6 * k));
}

function paintWords() {
  const live = S.live, m = live && live.mapping;
  if (m) { el.undo.disabled = !m.undo; el.redo.disabled = !m.redo; press(el.outline, m.outline); press(el.grid, m.grid); }
  const dark = !!(live && live.safety && live.safety.blackout);
  press(el.dark, dark);
  el.words.textContent = drawing ? (drawing.length < 3 ? 'Tap the corners of the shape, one after the other.' : 'Tap more corners, or close the outline.')
    : dark ? 'BLACKOUT is on: the wall stays dark.' : m && m.saved === 'failed' ? 'The mapping could not be saved.' : m && m.saved === 'saved' ? 'Saved' : '';
  const lm = leanMap();
  el.lean.hidden = !lm;
  if (lm) {
    el.leanWords.textContent = lm.words;
    if (document.activeElement !== el.size) el.size.value = lm.size;
    press(el.ladder, lm.ladder);
  }
  paintScreens();
}

// ---------------------------------------------------------------- is there a projector, and is the picture on it
let screensSig = '';
function paintScreens() {
  const p = place(), sig = p ? JSON.stringify([p.displays, p.on, p.trying && p.trying.display]) : '';
  if (sig === screensSig) return;
  screensSig = sig;
  const send = (op, more) => cmd(Object.assign({ cmd: 'output_place', op }, more || {}));
  const kids = [];
  const main = (d) => d.x === 0 && d.y === 0;              // Windows puts the main screen, the tablet's own, at 0, 0
  if (p && p.trying) {
    kids.push(h('p', { text: 'Do you see the picture on the projector now? Without an answer it goes back by itself.' }),
      h('div', { class: 'tm-row' }, btn('Yes, keep it', () => send('keep'), 'tm-btn primary'), btn('No, put it back', () => send('back'), 'tm-btn')));
  } else if (p && p.displays.length < 2) {
    kids.push(h('p', { text: 'Only one screen is connected, so the picture and this page would cover each other.' }),
      h('ol', {}, h('li', { text: 'Plug the projector in and switch it on.' }), h('li', { text: 'Press the Windows key and P together, or open the notifications and tap Project.' }), h('li', { text: 'Choose Extend, not Duplicate.' })),
      h('p', { class: 'tm-dim', text: 'If the projector is the only screen, open this page on a phone instead: "Status, Telemetry & Pairing" on the first page shows how.' }));
  } else if (p) {
    const now = p.displays[p.on];
    if (!now || main(now)) {
      kids.push(h('p', { text: now ? 'The picture is on the main screen, probably the one you are touching.' : 'The picture is in a window, not on the projector.' }),
        h('div', { class: 'tm-row' }, ...p.displays.filter((d) => !main(d)).map((d) => btn('Show it on screen ' + (d.index + 1) + ' (' + d.w + ' x ' + d.h + ')', () => send('try', { display: d.index }), 'tm-btn primary'))));
    }
  }
  el.screens.hidden = !kids.length;
  el.screens.replaceChildren(...(kids.length ? [h('h3', { text: 'The projector' }), ...kids] : []));
}

export function initTouchMap() {
  on('live', onLive);
  // The tab is closed or reloaded with the page open: the outlines must not stay on the wall, nor the camera allowed.
  window.addEventListener('pagehide', () => {
    if (!open) return;
    const a = S.live && S.live.mapping && S.live.mapping.auto, list_ = [{ cmd: 'surf', op: 'outline', on: false }];
    if (a && a.permit) list_.push({ cmd: 'automap', op: 'allow', on: false });
    lastWords(list_);
  });
  if (new URLSearchParams(window.location.search).get('map') === '1') openTouchMap();
}
