// The Mapping view: the third view of the grid region (GRID | TIMELINE | MAPPING). A large picture of the projector's output
// with every surface drawn as a draggable quad or polygon, and the side cards of mapping_side.js. Mapping belongs to the room,
// not to the show (the engine saves it in its own file), so nothing here touches the show.
//
// The engine owns the surfaces. The panel sends `surf` commands and draws what GET /api/mapping says; the live packet's
// `mapping.revision` says when to ask again (the answer may trail it by a moment, so the panel asks until they match). While a
// corner or a whole surface is being dragged the panel draws its own copy of those points, and takes the engine's again after.
import { pictureCard } from './picture_check.js';
import { h, btn, clamp } from './ui.js';
import { cmd, sender, getJson, getBlob, newGesture, HttpError, BULK_TIMEOUT_MS } from './api.js';
import { on } from './state.js';
import { confirmDialog } from './dialog.js';
import { M, out, surfaces, selected, selId, select, shown, surf, gestureFor, rgb, round, CORNER_WORDS } from './mapping_state.js';
import { buildSide, refreshSide, disarm } from './mapping_side.js';
import { objectOverlay, objectTap, objectKey } from './mapping_object.js';
import { edgeDown } from './mapping_shape.js';
import { paintDrop, paintDepth } from './mapping_room.js';
import { autoPage, autoOpen, autoIsOpen } from './mapping_auto.js';
import { curved, warpBody, warpOverlay, warpDown, warpKey } from './mapping_warp.js';
import { heatOverlay } from './mapping_layers.js';

const SVGNS = 'http://www.w3.org/2000/svg';
const HANDLE = 30;                         // corner handles are 30 px across, touch first
const FETCH_GAP_MS = 100;
const HOLD_MIN_MS = 350;                   // a finished drag keeps its own copy at least this long (commands still on their way)
const HOLD_MAX_MS = 4000;                  // and at most this long, whatever the engine does or does not answer
const SAVED_WORDS = { saved: 'Saved', pending: 'Saving...', failed: 'Could not save. Trying again.', off: 'Not saved: the mapping file could not be read when Stage started.' };
const sv = (tag, attrs) => {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, String(v));
  return e;
};

const el = {};
const G = { w: 1280, h: 800, m: 128, scale: 1 };       // the output's size, the margin around it (projector pixels), screen pixels per projector pixel
let lastLiveSig = '';
let drag = null, hold = null, fetchTimer = null, fetching = false, fetchAt = -1e9, backTimer = null, backUrl = null, paintQueued = false;

// ---------------------------------------------------------------- mounting
export function mountMapping(root) {
  el.root = root;
  el.banner = h('p', { class: 'map-banner', role: 'note', text: 'Mapping belongs to this room, not to the show: it is saved separately.' });
  el.saved = h('span', { class: 'map-saved', role: 'status', text: '' });
  el.warn = h('p', { class: 'map-warn', role: 'alert', hidden: true, text: 'The mapped picture failed, so the projector shows the unmapped picture. Stage tries again every 2 seconds.' });
  el.undo = btn('Undo mapping', () => surf('undo'), '', { title: 'Undo the last mapping edit. This is not the Undo of the show. Ctrl+Z does the same while this view is open.' });
  el.redo = btn('Redo mapping', () => surf('redo'), '', { title: 'Redo the mapping edit you undid. Ctrl+Y does the same.' });
  el.top = h('div', { class: 'map-top' }, el.banner, el.saved, el.undo, el.redo);
  el.add = btn('+ Quad', () => surf('add'), '', { title: 'Add a four-corner surface. Then pull its corners onto the real surface.' });
  el.addPoly = btn('+ Polygon', addPolygon, '', { title: 'Add a surface cut to a polygon with points you can drag, for shapes that are not four-sided.' });
  el.dup = btn('Duplicate', () => { const id = selId(); if (id !== null) surf('dup', { id }); }, '', { title: 'Copy the selected surface, a little down and to the right.' });
  el.remove = btn('Remove', removeArmed, '', { title: 'Remove the selected surface. Tap twice. Undo brings it back.' });
  el.clear = btn('Clear all', clearAll, 'danger', { title: 'Remove every surface of this room. Asks first. Undo brings them back.' });
  el.auto = btn('Automatic...', () => autoOpen(true), '', { title: 'Optional: let a webcam look at the wall and suggest surfaces. Opens a page that explains it; nothing starts by itself.' });
  el.tools = h('div', { class: 'map-tools', role: 'toolbar', 'aria-label': 'Surfaces' }, el.add, el.addPoly, el.dup, el.remove, el.clear, el.auto);
  el.back = h('img', { class: 'map-back', alt: '', draggable: 'false', hidden: true });
  el.svg = sv('svg', { class: 'map-svg', role: 'img', 'aria-label': 'The projector\'s picture with its surfaces' });
  el.handles = h('div', { class: 'map-handles' });
  el.corner = [0, 1, 2, 3].map((i) => h('button', { type: 'button', class: 'mhandle', 'data-i': i, 'data-m': 0, hidden: true, text: String(i + 1),
    title: 'Corner ' + (i + 1) + ' (' + CORNER_WORDS[i] + '). Drag it, or choose it and use the arrow keys: one pixel at a time, ten with Shift.' }));
  el.mask = Array.from({ length: 8 }, (_, j) => h('button', { type: 'button', class: 'mhandle mask', 'data-i': j, 'data-m': 1, hidden: true, text: String.fromCharCode(97 + j),
    title: 'Polygon point ' + String.fromCharCode(65 + j) + '. Drag it, or choose it and use the arrow keys.' }));
  el.handles.append(...el.corner, ...el.mask);
  el.stage = h('div', { class: 'map-stage' }, el.back, el.svg, el.handles);
  el.wrap = h('div', { class: 'map-wrap' }, el.stage);
  el.empty = h('p', { class: 'map-none', hidden: true, text: '' });
  el.hint = h('p', { class: 'dim hint map-hint', text: 'Drag a corner to line a surface up with the real thing. Drag inside a surface to move it. Arrow keys move the chosen corner by one pixel, ten with Shift. Ctrl+Z undoes.' });
  el.main = h('div', { class: 'map-main' }, el.tools, el.wrap, el.empty, el.hint);
  el.side = h('div', { class: 'map-side' });
  buildSide(el.side);
  root.append(el.top, el.warn, pictureCard(), autoPage(), h('div', { class: 'map-body' }, el.main, el.side));
  M.paint = schedulePaint;
  M.side = () => { if (M.shown) refreshAll(); };
  wireStage();
  on('live', onLive);
  if (window.ResizeObserver) new ResizeObserver(() => { if (M.shown) schedulePaint(); }).observe(el.wrap);
  document.addEventListener('visibilitychange', () => { if (M.shown && !document.hidden) { fetchSoon(0, true); startBackdrop(); } });
}

export function mappingShown(show) {
  if (M.shown === show) return;
  M.shown = show;
  if (show) {
    fetchSoon(0, true);
    startBackdrop();
    schedulePaint();
  } else {
    stopBackdrop();
    endDrag(true);
    if (autoIsOpen()) autoOpen(false);
    disarm();
  }
}
export const mappingOpen = () => M.shown;

// ---------------------------------------------------------------- keeping in step with the engine
function onLive(live) {
  M.live = live && live.mapping ? live.mapping : null;
  paintDrop(live);
  paintDepth(live);
  if (!M.shown) return;
  paintLive();
  if (M.live && M.live.revision !== M.rev) fetchSoon(FETCH_GAP_MS);
}

function fetchSoon(delay, force) {
  if (fetchTimer !== null) return;
  const wait = Math.max(delay || 0, FETCH_GAP_MS - (performance.now() - fetchAt));
  fetchTimer = setTimeout(() => { fetchTimer = null; fetchMapping(force); }, Math.max(0, wait));
}

async function fetchMapping(force) {
  if (fetching) return;
  fetching = true;
  fetchAt = performance.now();
  try {
    const r = await getJson('/api/mapping' + (force || M.rev < 0 ? '' : '?rev=' + M.rev), BULK_TIMEOUT_MS);
    M.missing = false;
    if (!r.unchanged) adopt(r);
  } catch (err) {
    if (err instanceof HttpError && err.status === 404) { M.missing = true; refreshAll(); }
    else if (M.shown) fetchSoon(1000);
  } finally { fetching = false; }
}

function adopt(r) {
  M.data = r;
  M.rev = r.revision;
  settleHold();
  const o = out();
  if (M.localSel !== null && o && o.sel === M.localSel) M.localSel = null;
  const pp = M.pendingPoly;
  if (pp) {                                                    // a new surface that is to be a polygon: it exists now
    const fresh = o && o.surfaces.find((s) => !pp.known.has(s.id));
    if (fresh) { M.pendingPoly = null; surf('set', { id: fresh.id, shape: 'poly' }); }
    else if (performance.now() > pp.until) M.pendingPoly = null;
  }
  refreshAll();
  // the answer can trail the live key by a moment: the next packet asks again until they match
}

function refreshAll() {
  paintLive();
  refreshSide();
  paintTools();
  schedulePaint();
}

function paintLive() {
  const l = M.live;
  el.saved.textContent = l ? (SAVED_WORDS[l.saved] || '') : '';
  el.saved.classList.toggle('bad', !!l && (l.saved === 'failed' || l.saved === 'off'));
  el.undo.textContent = 'Undo mapping' + (l && l.undo ? ' (' + l.undo + ')' : '');
  el.redo.textContent = 'Redo mapping' + (l && l.redo ? ' (' + l.redo + ')' : '');
  el.undo.disabled = !l || !l.undo;
  el.redo.disabled = !l || !l.redo;
  el.warn.hidden = !l || l.path !== 'fallback';
  refreshSide();
  const sig = l ? [l.grid, l.pattern, JSON.stringify(l.objects && l.objects.session)].join() : '';          // the picture is redrawn only when something it shows has changed
  if (sig !== lastLiveSig) { lastLiveSig = sig; schedulePaint(); }
}

function paintTools() {
  const has = surfaces().length > 0, ok = !!out() && !M.missing;
  el.add.disabled = !ok; el.addPoly.disabled = !ok;
  el.dup.disabled = !has; el.remove.disabled = !has; el.clear.disabled = !has;
  paintEmpty();
}

function paintEmpty() {
  const o = out();
  const text = M.missing ? 'Mapping is not available in this Stage.'
    : o && !o.surfaces.length ? 'No surfaces. The picture goes to the projector as it is. Add a quad, then pull its corners onto the real surface.' : '';
  el.empty.textContent = text;
  el.empty.hidden = !text;
}

// ---------------------------------------------------------------- the buttons under the picture
function addPolygon() {
  M.pendingPoly = { known: new Set(surfaces().map((s) => s.id)), until: performance.now() + 4000 };
  surf('add');
}
let removeAt = -1e9;
function removeArmed() {
  const id = selId();
  if (id === null) return;
  const now = performance.now();
  if (now - removeAt < 2500) { removeAt = -1e9; el.remove.textContent = 'Remove'; el.remove.classList.remove('armed'); surf('remove', { id }); return; }
  removeAt = now;
  el.remove.textContent = 'Tap again to remove';
  el.remove.classList.add('armed');
  setTimeout(() => { if (performance.now() - removeAt >= 2400) { removeAt = -1e9; el.remove.textContent = 'Remove'; el.remove.classList.remove('armed'); } }, 2500);
}
function clearAll() {
  confirmDialog({ title: 'Clear all surfaces?', lines: ['This removes every surface of this room, so the projector shows the unmapped picture again.', 'Undo brings them back.'], ok: 'Clear all',
    onOk: () => surf('clear') });
}

// ---------------------------------------------------------------- drawing
function schedulePaint() {
  if (paintQueued || !M.shown) return;
  paintQueued = true;
  requestAnimationFrame(() => { paintQueued = false; paintStage(); });
}

const toPx = (x, y) => [(x + G.m) * G.scale, (y + G.m) * G.scale];
const toMap = (e) => { const r = el.stage.getBoundingClientRect(); return [(e.clientX - r.left) / G.scale - G.m, (e.clientY - r.top) / G.scale - G.m]; };
const pts = (list) => list.map((p) => p[0] + ',' + p[1]).join(' ');

function layout() {
  const o = out();
  const size = o ? o.size : [1280, 800];
  G.w = size[0]; G.h = size[1];
  G.m = Math.round(Math.max(G.w, G.h) * 0.1);
  const W = el.wrap.clientWidth, H = el.wrap.clientHeight;
  if (W < 20 || H < 20) return false;
  const vw = G.w + 2 * G.m, vh = G.h + 2 * G.m;
  G.scale = Math.max(0.02, Math.min(W / vw, H / vh));
  const sw = vw * G.scale, sh = vh * G.scale;
  Object.assign(el.stage.style, { width: sw + 'px', height: sh + 'px', left: Math.round((W - sw) / 2) + 'px', top: Math.round((H - sh) / 2) + 'px' });
  el.svg.setAttribute('viewBox', (-G.m) + ' ' + (-G.m) + ' ' + vw + ' ' + vh);
  el.svg.setAttribute('width', String(sw)); el.svg.setAttribute('height', String(sh));
  Object.assign(el.back.style, { left: G.m * G.scale + 'px', top: G.m * G.scale + 'px', width: G.w * G.scale + 'px', height: G.h * G.scale + 'px' });
  el.stage.dataset.scale = String(G.scale);
  return true;
}

function paintStage() {
  if (!M.shown || !layout()) return;
  const o = out(), sel = selId(), kids = [];
  const k = 1 / G.scale;                                    // one screen pixel in projector pixels
  const line = (a) => Object.assign({ fill: 'none', 'vector-effect': 'non-scaling-stroke' }, a);
  const aids = { grid: !!(M.live ? M.live.grid : M.data && M.data.aids.grid), pattern: M.live ? M.live.pattern : 'none' };
  kids.push(sv('rect', { x: 0, y: 0, width: G.w, height: G.h, fill: el.back.hidden ? '#0a0c10' : 'rgba(0,0,0,0.25)', stroke: '#6b7384', 'stroke-width': 2, 'vector-effect': 'non-scaling-stroke' }));
  if (aids.pattern === 'white') kids.push(sv('rect', { x: 0, y: 0, width: G.w, height: G.h, fill: 'rgba(255,255,255,0.55)' }));
  if (aids.pattern === 'black') for (let i = 0; i < 16; i++) kids.push(sv('rect', { x: i * G.w / 16, y: G.h / 2, width: G.w / 16, height: G.h / 2, fill: 'rgb(' + i * 17 + ',' + i * 17 + ',' + i * 17 + ')', opacity: 0.8 }));
  if (aids.grid) {
    for (let i = 1; i < 10; i++) {
      const y = G.h * i / 10;
      kids.push(sv('line', line({ x1: 0, y1: y, x2: G.w, y2: y, stroke: 'rgba(255,255,255,0.35)', 'stroke-width': 1 })));
    }
    for (let x = G.h / 10; x < G.w; x += G.h / 10) kids.push(sv('line', line({ x1: x, y1: 0, x2: x, y2: G.h, stroke: 'rgba(255,255,255,0.35)', 'stroke-width': 1 })));
    kids.push(sv('line', line({ x1: G.w / 2, y1: 0, x2: G.w / 2, y2: G.h, stroke: '#fff', 'stroke-width': 1.5 })));
    kids.push(sv('line', line({ x1: 0, y1: G.h / 2, x2: G.w, y2: G.h / 2, stroke: '#fff', 'stroke-width': 1.5 })));
    kids.push(sv('circle', line({ cx: G.w / 2, cy: G.h / 2, r: G.h / 2, stroke: '#fff', 'stroke-width': 1.5 })));
  }
  const list = o ? o.surfaces : [];
  if (o && o.span_box && list.some((s) => s.source.mode === 'span')) {
    const b = o.span_box;
    kids.push(sv('rect', line({ x: b[0], y: b[1], width: b[2], height: b[3], stroke: '#8cc4ff', 'stroke-width': 1, 'stroke-dasharray': '6 4' })));
  }
  list.forEach((s0, i) => {
    const s = shown(s0), on_ = s.id === sel;
    const poly = s.shape === 'poly' && s.mask && s.mask.length >= 3;
    const g = sv('g', { class: 'msurf-g' + (on_ ? ' on' : '') + (s.enabled ? '' : ' off'), 'data-sid': s.id });
    const body = poly ? s.mask : s.corners;
    const look = { fill: rgb(s.color, on_ ? 0.34 : 0.2), stroke: rgb(s.color, s.enabled ? 1 : 0.45), 'stroke-width': on_ ? 3 : 1.5,
      'stroke-dasharray': s.enabled ? '' : '5 4', 'vector-effect': 'non-scaling-stroke', class: 'msurf-poly', 'data-sid': s.id };
    const bent = curved(s), dashed = line({ stroke: rgb(s.color, 0.6), 'stroke-width': 1, 'stroke-dasharray': '4 4', 'pointer-events': 'none' });
    g.append(bent && !poly ? warpBody(sv, s, look) : sv('polygon', Object.assign({ points: pts(body) }, look)));
    if (poly) g.append(bent ? warpBody(sv, s, dashed) : sv('polygon', Object.assign({ points: pts(s.corners) }, dashed)));
    const cx = body.reduce((a, p) => a + p[0], 0) / body.length, cy = body.reduce((a, p) => a + p[1], 0) / body.length;
    const t = sv('text', { x: cx, y: cy, 'text-anchor': 'middle', 'dominant-baseline': 'middle', 'font-size': 15 * k, fill: '#fff', 'pointer-events': 'none', class: 'msurf-label' });
    t.textContent = (i + 1) + ' ' + s.name;
    g.append(t);
    kids.push(g);
  });
  heatOverlay(kids, sv, k);
  warpOverlay(kids, sv, k);                                 // the selected surface's grid and its points
  objectOverlay(kids, k);                                   // the crosshairs of an object being calibrated
  el.svg.replaceChildren(...kids);
  paintHandles();
}

function paintHandles() {
  const s0 = selected();
  const s = s0 ? shown(s0) : null;
  el.corner.forEach((b, i) => {
    b.hidden = !s;
    if (!s) return;
    const [px, py] = toPx(s.corners[i][0], s.corners[i][1]);
    b.style.left = Math.round(px - HANDLE / 2) + 'px'; b.style.top = Math.round(py - HANDLE / 2) + 'px';
    b.classList.toggle('on', !M.corner.m && M.corner.i === i);
    b.setAttribute('aria-label', 'Corner ' + (i + 1) + ', ' + CORNER_WORDS[i] + ', of ' + s0.name);
    b.style.borderColor = rgb(s.color);
  });
  const poly = !!s && s.shape === 'poly' && s.mask.length >= 3;
  el.mask.forEach((b, j) => {
    b.hidden = !poly || j >= s.mask.length;
    if (b.hidden) return;
    const [px, py] = toPx(s.mask[j][0], s.mask[j][1]);
    b.style.left = Math.round(px - HANDLE / 2) + 'px'; b.style.top = Math.round(py - HANDLE / 2) + 'px';
    b.classList.toggle('on', M.corner.m && M.corner.i === j);
    b.setAttribute('aria-label', 'Polygon point ' + String.fromCharCode(65 + j) + ' of ' + s0.name);
  });
}

// ---------------------------------------------------------------- the backdrop: what the output monitor shows
function startBackdrop() {
  stopBackdrop(true);
  const loop = async () => {
    backTimer = null;
    if (!M.shown || document.hidden) return;
    let delay = 450;
    try {
      const b = await getBlob('/monitor/output.jpg');
      if (b) setBackdrop(URL.createObjectURL(b)); else { setBackdrop(null); delay = 1500; }
    } catch { setBackdrop(null); delay = 2000; }
    if (M.shown) backTimer = setTimeout(loop, delay);
  };
  loop();
}
function stopBackdrop(keep) {
  clearTimeout(backTimer); backTimer = null;
  if (!keep) setBackdrop(null);
}
function setBackdrop(url) {
  const old = backUrl;
  backUrl = url;
  if (url) el.back.src = url; else el.back.removeAttribute('src');
  if (M.back) M.back(url);                                 // the Curve tools show the same picture small
  if (el.back.hidden !== !url) { el.back.hidden = !url; schedulePaint(); }
  if (old) URL.revokeObjectURL(old);
}

// ---------------------------------------------------------------- dragging
function wireStage() {
  const stage = el.stage;
  stage.addEventListener('pointerdown', (e) => {
    if (e.button > 0 || drag) return;
    const ed = edgeDown(toMap(e), G.scale);                          // a line of the model, dragged onto the real edge
    if (ed) { drag = Object.assign(ed, { pid: e.pointerId }); capture(e); e.preventDefault(); schedulePaint(); return; }
    if (objectTap(...toMap(e))) { e.preventDefault(); return; }      // calibrating an object: the tap places its crosshair
    const hd = e.target.closest ? e.target.closest('.mhandle') : null;
    if (!hd || hd.dataset.m === '0') {                              // a grid point of a curved surface, or a box round several
      const d = warpDown(e, toMap(e), G.scale, !!hd);
      if (d) { drag = Object.assign(d, { pid: e.pointerId }); capture(e); e.preventDefault(); schedulePaint(); return; }
    }
    if (hd) { startPoint(e, hd); return; }
    const g = e.target.closest ? e.target.closest('[data-sid]') : null;
    if (g) startSurface(e, Number(g.getAttribute('data-sid')));
  });
  stage.addEventListener('pointermove', (e) => { if (drag && e.pointerId === drag.pid) moveDrag(e); });
  for (const ev of ['pointerup', 'pointercancel']) stage.addEventListener(ev, (e) => { if (drag && e.pointerId === drag.pid) endDrag(false); });
  stage.addEventListener('lostpointercapture', () => { if (drag) endDrag(false); });
  window.addEventListener('blur', () => { if (drag) endDrag(false); });
}

function capture(e) { try { el.stage.setPointerCapture(e.pointerId); } catch { /* a pointer that is already gone */ } }

function startPoint(e, hd) {
  const s0 = selected();
  if (!s0) return;
  const s = shown(s0), i = Number(hd.dataset.i), m = hd.dataset.m === '1';
  const p = (m ? s.mask : s.corners)[i];
  if (!p) return;
  const [x, y] = toMap(e);
  M.corner = { i, m };
  drag = { kind: 'point', pid: e.pointerId, id: s.id, i, m, g: newGesture(), off: [x - p[0], y - p[1]], corners: s.corners.map((c) => c.slice()), mask: (s.mask || []).map((c) => c.slice()) };
  capture(e);
  e.preventDefault();
  schedulePaint();
}

function startSurface(e, id) {
  const s0 = surfaces().find((x) => x.id === id);
  if (!s0) return;
  if (selId() !== id) select(id);
  const s = shown(s0);
  drag = { kind: 'surface', pid: e.pointerId, id, g: newGesture(), start: toMap(e), moved: false, total: [0, 0], sent: [0, 0],
    corners: s.corners.map((c) => c.slice()), mask: (s.mask || []).map((c) => c.slice()), timer: null };
  capture(e);
  e.preventDefault();
}

function moveDrag(e) {
  const d = drag, [x, y] = toMap(e);
  if (d.kind === 'warp') { d.move([x, y], G.scale); schedulePaint(); return; }
  if (d.kind === 'point') {
    const lim = (v, size) => clamp(v, -size / 2 + 1, size * 1.5 - 1);
    const nx = round(lim(x - d.off[0], G.w), 1), ny = round(lim(y - d.off[1], G.h), 1);
    const corners = d.corners.map((c) => c.slice()), mask = d.mask.map((c) => c.slice());
    (d.m ? mask : corners)[d.i] = [nx, ny];
    d.corners = corners; d.mask = mask;
    M.local.set(d.id, { corners, mask });
    const cmdBody = { cmd: 'surf', op: 'move_corner', id: d.id, i: d.i, x: nx, y: ny, g: d.g };
    if (d.m) cmdBody.m = true;
    sender.sendCoalesced('surf:pt:' + d.id + ':' + (d.m ? 'm' : 'c') + d.i, cmdBody);
    schedulePaint();
    return;
  }
  let dx = x - d.start[0], dy = y - d.start[1];
  if (!d.moved) {
    if (Math.hypot(dx, dy) * G.scale < 4) return;                // a tap that wobbles a little is a selection, not a move
    d.moved = true;
    d.timer = setInterval(() => flushShift(d), 33);
  }
  const all = d.corners.concat(d.mask);
  const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
  dx = clamp(dx, -G.w / 2 + 1 - Math.min(...xs), G.w * 1.5 - 1 - Math.max(...xs));
  dy = clamp(dy, -G.h / 2 + 1 - Math.min(...ys), G.h * 1.5 - 1 - Math.max(...ys));
  d.total = [round(dx, 2), round(dy, 2)];
  const mv = (list) => list.map((p) => [round(p[0] + d.total[0], 2), round(p[1] + d.total[1], 2)]);
  M.local.set(d.id, { corners: mv(d.corners), mask: mv(d.mask) });
  schedulePaint();
}

// The engine's `shift` is relative, so the panel sends what moved since the last one, never skipping any.
function flushShift(d) {
  const dx = round(d.total[0] - d.sent[0], 2), dy = round(d.total[1] - d.sent[1], 2);
  if (!dx && !dy) return;
  d.sent = [round(d.sent[0] + dx, 2), round(d.sent[1] + dy, 2)];
  cmd({ cmd: 'surf', op: 'shift', id: d.id, dx, dy, g: d.g });
}

function endDrag(abort) {
  const d = drag;
  if (!d) return;
  drag = null;
  if (d.timer) clearInterval(d.timer);
  if (d.kind === 'warp') d.end();
  if (d.kind === 'surface' && d.moved && !abort) flushShift(d);
  try { el.stage.releasePointerCapture(d.pid); } catch { /* already released */ }
  if (d.kind === 'point' || d.moved) {
    hold = { at: performance.now() };
    settleHold();
  } else M.local.clear();
  schedulePaint();
}

// The panel's own copy of a dragged point goes when the engine's copy is as new as the live key says it is (and has had a moment
// to take the last commands), or after HOLD_MAX_MS. A slow answer must not make the corner jump back to where it was.
function settleHold() {
  clearTimeout(hold && hold.timer);
  if (!hold || drag) return;
  const age = performance.now() - hold.at;
  const current = !!M.live && M.rev === M.live.revision;
  if ((age >= HOLD_MIN_MS && current) || age >= HOLD_MAX_MS) { hold = null; M.local.clear(); schedulePaint(); return; }
  hold.timer = setTimeout(settleHold, 120);
}

// ---------------------------------------------------------------- keys (called first by main.js)
const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
export function mappingKey(e, modal) {
  if (!M.shown || modal) return false;
  if (autoIsOpen()) return e.key === 'Delete' || (e.key in ARROWS && !(e.target && /^(INPUT|SELECT)$/.test(e.target.tagName)));      // the surfaces are out of sight
  const k = e.key;
  const t = e.target;
  if (e.ctrlKey && !e.altKey && (k === 'z' || k === 'Z' || k === 'y' || k === 'Y')) {
    if (t && t.tagName === 'INPUT' && t.type !== 'range' && t.type !== 'checkbox') return false;          // typed text has its own undo
    if (e.repeat) return true;
    surf((k === 'y' || k === 'Y' || e.shiftKey) ? 'redo' : 'undo');
    return true;
  }
  if (objectKey(e)) return true;                         // calibrating an object: arrows and Tab are the crosshair's
  if (e.ctrlKey || e.metaKey) return false;
  if (k === 'Delete' && !(t && t.tagName === 'INPUT') && warpKey(e, null)) return true;       // a chosen pin
  if (k === 'Delete') return true;                       // never clears a grid cell that is out of sight
  const a = ARROWS[k];
  if (k === 'Escape' && warpKey(e, null)) return true;
  if (!a) return false;
  if (t && (t.tagName === 'INPUT' && t.type === 'range')) return false;      // a slider keeps its own arrow keys
  if (warpKey(e, a)) return true;                        // chosen grid points of a curved surface
  const s = selected();
  if (!s) return true;
  const step = e.shiftKey ? 10 : 1;
  const m = M.corner.m && s.shape === 'poly';
  const i = clamp(M.corner.i, 0, (m ? s.mask.length : 4) - 1);
  const g = gestureFor('nudge:' + s.id + ':' + (m ? 'm' : 'c') + i + ':' + k + (e.shiftKey ? 's' : ''));
  const c = { cmd: 'surf', op: 'nudge', id: s.id, i, dx: a[0] * step, dy: a[1] * step, g };
  if (m) c.m = true;
  cmd(c);
  return true;
}
