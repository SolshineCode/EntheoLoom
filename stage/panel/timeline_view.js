// The timeline (arrangement) view: a GRID | TIMELINE switch in the grid region and, inside the same region, a ruler, a cue
// track, one track per layer with clip blocks, automation lanes, a playhead and a transport row.
//
// Drawing: DOM elements, not canvases. Every moving part is an absolutely positioned element inside one "content" layer
// per track that is scrolled with a single transform, so scrolling touches about a dozen elements however many blocks
// there are. Only the items near the view (one screen either side) are in the DOM, and blocks get their thumbnail only
// when they are wide enough to show it. The ruler's numbers are the only canvas (one, redrawn on scroll). Automation
// curves are one SVG path per lane. The data comes from GET /api/timeline and is refetched when the live packet's
// timeline revision moves.
import { h, btn, bind, makeSelect, popover, closePopover, clamp } from './ui.js';
import { cmd, getJson, newGesture, BULK_TIMEOUT_MS } from './api.js';
import { S, on, emit, pushNotice, slotKey, selectLayer, paramInfo, paramList } from './state.js';
import { makeControl } from './control.js';
import { thumbInto, tint } from './thumbs.js';
import { pretty } from './fxlist.js';
import * as D from './timeline_draw.js';
import { mountMapping, mappingShown } from './mapping_view.js';

const SVGNS = 'http://www.w3.org/2000/svg';
const HEAD_W = 200;
const FETCH_GAP_MS = 120;               // refetches of the arrangement are at least this far apart
const VERIFY_MS = 450;                  // after an edit the whole arrangement is fetched again, so a refused edit cannot stay drawn
const FOLLOW_PAUSE_MS = 1500;           // FOLLOW leaves the view alone this long after the person scrolled it
const THUMB_MIN_PX = 34;
const ALANE_H = 46;
const SNAPS = [['off', 'Off'], ['quarter', '1/4 beat'], ['beat', 'Beat'], ['bar', 'Bar']];
const COLORS = { line: 'rgba(255,255,255,.30)', text: '#e8eaed', dim: '#a3a9b3', faint: 'rgba(255,255,255,.20)' };
const round6 = (v) => Math.round(v * 1e6) / 1e6;

const T = {
  shown: false, mode: 'grid', built: false,
  section: null, pane: null, root: null, el: {},
  arr: { blocks: [], cues: [], lanes: {}, markers: [], sections: [] }, rev: -1,
  byId: new Map(), ends: {}, byLayerUid: new Map(), lanePts: new Map(),
  fetching: false, fetchAgain: false, fetchAt: -1e9, verifyTimer: null,
  view: { start: 0, ppb: 40 }, viewInit: false, W: 0, bpb: 4, lastBar: null,
  rng: { lo: 0, hi: 0 }, base: 0,
  snapKey: 'beat', follow: true, userScrollAt: -1e9,
  sel: new Set(), range: null,
  open: new Set(),                     // layer uids (and 'comp') whose automation lanes are showing
  shownLanes: new Map(),               // layer uid or 'comp' -> Set of control paths added with "+ lane"
  live: null, ph: { beat: 0, t: 0, bpm: 120, playing: false },
  tracks: new Map(),                   // layer index -> {lane, content}
  laneEls: new Map(),                  // control path -> lane record
  itemEls: new Map(),                  // item id -> element
  rowsSig: '', slotRev: -2, slotIdx: new Map(),
  drag: null, need: { view: false, data: false, rows: false },
  placing: new Set(), raf: 0, lastNow: new Set(), lastPos: '', lastUp: '',
  inline: null,
};

// ---------------------------------------------------------------- small helpers
const snapBeats = () => ({ off: 0, quarter: 0.25, beat: 1, bar: T.bpb }[T.snapKey] || 0);
const sn = (b) => Math.max(0, D.quantise(b, snapBeats()));
const aligned = (v, s) => !s || Math.abs(v / s - Math.round(v / s)) < 1e-6;
const layers = () => (S.comp ? S.comp.layers : []);
const layerIndexOf = (uid) => layers().findIndex((l) => l.uid === uid);
const xOfBeat = (b) => (b - T.view.start) * T.view.ppb;
const spanBeats = () => (T.W > 0 ? T.W / T.view.ppb : 32);

function slotIndex() {
  if (T.slotRev === S.rev && T.slotIdx.size) return T.slotIdx;
  T.slotRev = S.rev;
  T.slotIdx = new Map();
  if (S.comp) S.comp.decks.forEach((d, di) => { for (const [k, s] of Object.entries(d.slots)) { const [l, c] = k.split(':').map(Number); T.slotIdx.set(s.uid, { deck: di, l, c, slot: s }); } });
  return T.slotIdx;
}

// What a block shows: the clip's name, id and length, from its slot or from the clip of its own.
function blockInfo(b) {
  if (b.slot !== null && b.slot !== undefined) {
    const hit = slotIndex().get(b.slot);
    return hit ? { name: hit.slot.name, clipId: hit.slot.clip.id, beats: hit.slot.clip.beats, missing: false } : { name: 'Missing clip', clipId: null, beats: 0, missing: true };
  }
  const c = b.clip || {};
  return { name: c.name || 'Clip', clipId: c.id || null, beats: c.beats || 0, missing: false };
}

// ---------------------------------------------------------------- the data
function emptyArr() { return { blocks: [], cues: [], lanes: {}, markers: [], sections: [] }; }

function adopt(a) {
  T.arr = Object.assign(emptyArr(), a || {});
  indexData();
  const alive = new Set(T.byId.keys());
  for (const id of [...T.sel]) if (!alive.has(id)) T.sel.delete(id);
  T.need.data = true;
  T.need.rows = true;
}

function indexData() {
  T.byId = new Map();
  T.byLayerUid = new Map();
  T.lanePts = new Map();
  for (const b of T.arr.blocks) {
    T.byId.set(b.id, b);
    const l = T.byLayerUid.get(b.layer);
    if (l) l.push(b); else T.byLayerUid.set(b.layer, [b]);
  }
  for (const l of T.byLayerUid.values()) l.sort((a, b) => a.start - b.start || D.idNum(a.id) - D.idNum(b.id));
  for (const k of ['cues', 'markers', 'sections']) for (const it of T.arr[k]) T.byId.set(it.id, it);
  for (const [path, pts] of Object.entries(T.arr.lanes || {})) {
    for (const p of pts) T.byId.set(p.id, Object.assign(p, { path }));
    T.lanePts.set(path, D.sortPoints(pts));
  }
  T.ends = D.resolveBlocks(T.arr.blocks);
}

async function fetchArr(force) {
  if (T.fetching) { T.fetchAgain = T.fetchAgain || !!force; return; }
  T.fetching = true;
  T.fetchAt = performance.now();
  try {
    const r = await getJson('/api/timeline' + (force || T.rev < 0 ? '' : '?rev=' + T.rev), BULK_TIMEOUT_MS);
    if (!r.unchanged) { T.rev = r.revision; adopt(r.arrangement); }
  } catch { /* the next live packet asks again */ }
  finally {
    T.fetching = false;
    if (T.fetchAgain) { T.fetchAgain = false; fetchArr(true); }
  }
}

function verifySoon() {
  clearTimeout(T.verifyTimer);
  T.verifyTimer = setTimeout(() => fetchArr(true), VERIFY_MS);
}

function sendEdit(c) { cmd(c); verifySoon(); }

// ---------------------------------------------------------------- mounting
// Called once from main.js with the grid region. Returns the element the clip grid must draw into.
export function mountTimeline(section) {
  T.section = section;
  T.pane = h('div', { class: 'gridpane', id: 'gridpane' });
  T.root = h('div', { class: 'tl', id: 'tlpane', hidden: true, 'aria-label': 'Timeline',
    title: 'Timeline: layers as tracks against bars and beats. Scroll sideways with the wheel, zoom with Ctrl and the wheel or the + and - buttons.' });
  const sw = h('div', { class: 'viewsw', role: 'group', 'aria-label': 'Grid or timeline' },
    h('button', { type: 'button', class: 'btn vbtn on', 'data-view': 'grid', 'aria-pressed': 'true', text: 'GRID', 'aria-label': 'Show the clip grid' }),
    h('button', { type: 'button', class: 'btn vbtn', 'data-view': 'timeline', 'aria-pressed': 'false', text: 'TIMELINE', 'aria-label': 'Show the timeline' }),
    h('button', { type: 'button', class: 'btn vbtn', 'data-view': 'mapping', 'aria-pressed': 'false', text: 'MAPPING', 'aria-label': 'Show projection mapping', title: 'Projection mapping: pin the picture onto the real surfaces of the room (key M).' }));
  sw.addEventListener('click', (e) => { const b = e.target.closest('[data-view]'); if (b) setView(b.dataset.view); });
  T.sw = sw;
  T.mapRoot = h('div', { class: 'mapview', id: 'mappane', hidden: true, 'aria-label': 'Projection mapping' });
  section.append(sw, T.pane, T.root, T.mapRoot);
  mountMapping(T.mapRoot);
  on('live', ingest);
  on('structure', () => { if (T.shown) { T.need.rows = true; T.need.data = true; } });
  on('ui', () => { if (T.shown) updateArmed(); });
  on('selection', () => { if (T.built) for (const el of T.el.scroll.querySelectorAll('.tl-strip')) el.classList.toggle('selected', S.sel.layer === Number(el.dataset.l)); });
  document.addEventListener('visibilitychange', () => { if (T.shown && !document.hidden) startLoop(); });
  return T.pane;
}

export const timelineShowing = () => T.shown;

export const currentView = () => T.mode;

// grid | timeline | mapping. Mapping takes the room of the bottom row as well (a class on the body says so): its picture wants to be large.
export function setView(name) {
  if (name !== 'timeline' && name !== 'mapping') name = 'grid';
  if (name === T.mode) return;
  const wasTimeline = T.shown;
  T.mode = name;
  const show = name === 'timeline';
  T.shown = show;
  for (const b of T.sw.querySelectorAll('[data-view]')) { const on_ = b.dataset.view === name; b.classList.toggle('on', on_); b.setAttribute('aria-pressed', String(on_)); }
  T.pane.hidden = name !== 'grid';
  T.root.hidden = !show;
  T.mapRoot.hidden = name !== 'mapping';
  document.body.classList.toggle('view-mapping', name === 'mapping');
  closePopover();
  if (show) {
    if (!T.built) build();
    layout();
    T.need.rows = T.need.data = T.need.view = true;
    fetchArr(true);
    startLoop();
  } else if (wasTimeline) cancelDrag();
  mappingShown(name === 'mapping');
  emit('view', name);
}

// ---------------------------------------------------------------- building the fixed parts
function build() {
  T.built = true;
  const tb = (act, label, aria) => h('button', { type: 'button', class: 'btn tl-b', 'data-act': act, text: label, 'aria-label': aria || label });
  const el = T.el;
  el.play = tb('play', 'PLAY', 'Play the arrangement');
  el.stop = tb('stop', 'STOP', 'Stop the arrangement');
  el.rec = tb('rec', 'REC MOVES', 'Arm recording of your moves');
  el.pos = h('span', { class: 'tl-pos', text: '1 . 1', 'aria-label': 'Position, bar and beat', role: 'status' });
  el.secname = h('span', { class: 'tl-secname', text: '' });
  el.release = tb('release', 'RELEASE', 'Release the hold');
  el.holding = h('span', { class: 'tl-holding', hidden: true }, h('i', { class: 'tl-pause' }), h('b', { text: 'HOLDING' }), el.release);
  el.loop = tb('loop', 'LOOP', 'Loop the picked range');
  el.snap = makeSelect(SNAPS, T.snapKey, (v) => { T.snapKey = v; }, 'tl-snap');
  el.snap.el.setAttribute('aria-label', 'Snap');
  el.follow = tb('follow', 'FOLLOW', 'Follow the playhead');
  el.undo = tb('undo', 'Undo', 'Undo arrangement edit');
  el.redo = tb('redo', 'Redo', 'Redo arrangement edit');
  el.zout = tb('zout', '-', 'Zoom out');
  el.zin = tb('zin', '+', 'Zoom in');
  el.zoomtxt = h('span', { class: 'tl-zoomtxt', text: '' });
  const bar = h('div', { class: 'tl-bar', role: 'toolbar', 'aria-label': 'Timeline transport' },
    el.play, el.stop, el.rec, el.pos, el.secname, el.holding, el.loop,
    h('label', { class: 'fld inline tl-snapfld' }, h('span', { class: 'clabel', text: 'Snap' }), el.snap.el),
    el.follow, el.undo, el.redo, el.zout, el.zin);

  el.rcanvas = h('canvas', { class: 'tl-rcanvas', 'aria-hidden': 'true' });
  el.secContent = h('div', { class: 'tl-content' });
  el.ruler = h('div', { class: 'tl-ruler', title: 'Ruler in bars and beats. Click to move the playhead while stopped, drag the lower half to pick a range, drag the upper half or use Shift to scroll, double-click to add a marker.' },
    h('div', { class: 'tl-secband' }, el.secContent), el.rcanvas);
  el.cueContent = h('div', { class: 'tl-content' });
  el.cuelane = h('div', { class: 'tl-lane cuelane', title: 'Cue track: click to add a cue that launches a column on this beat.' }, el.cueContent);
  const compChev = h('button', { type: 'button', class: 'btn flag', 'data-act': 'expand', 'data-key': 'comp', 'aria-label': 'Automation lanes of the whole show', text: '▸' });
  el.compChev = compChev;
  const mainHead = (cls, ...kids) => h('div', { class: 'tl-head ' + cls }, ...kids);
  el.scroll = h('div', { class: 'tl-scroll' });
  el.phEl = h('div', { class: 'tl-ph' });
  el.loopShade = h('div', { class: 'tl-loopshade', hidden: true });
  el.rangeShade = h('div', { class: 'tl-rangeshade', hidden: true });
  el.ups = [0, 1, 2, 3].map(() => h('div', { class: 'tl-up', hidden: true }));
  el.empty = h('div', { class: 'tl-empty', text: 'Drag clips from the Library onto a track, or arm REC and play the grid to capture a jam.' });
  el.rangebar = h('div', { class: 'tl-rangebar', hidden: true },
    h('button', { type: 'button', class: 'btn tl-b', 'data-act': 'mksection', text: 'Make section', 'aria-label': 'Make section' }),
    h('button', { type: 'button', class: 'btn tl-b', 'data-act': 'loopthis', text: 'Loop this', 'aria-label': 'Loop this' }),
    h('button', { type: 'button', class: 'btn tl-b', 'data-act': 'clearrange', text: 'Clear', 'aria-label': 'Clear the range' }));
  el.armed = h('div', { class: 'tl-armed', hidden: true });
  el.overlay = h('div', { class: 'tl-overlay' }, el.loopShade, el.rangeShade, ...el.ups, el.phEl, el.empty, el.rangebar, el.armed);
  const main = h('div', { class: 'tl-main' },
    h('div', { class: 'tl-row tl-ruler-row' }, mainHead('tl-rhead', el.zoomtxt), el.ruler),
    h('div', { class: 'tl-row tl-cue-row' }, mainHead('tl-chead', h('span', { class: 'tl-htext', text: 'Cues' }), compChev), el.cuelane),
    el.scroll, el.overlay);
  T.root.append(bar, main);
  T.root.dataset.snap = T.snapKey;
  el.main = main;
  el.bar = bar;

  main.addEventListener('pointerdown', onPointerDown);
  main.addEventListener('click', onClick);
  main.addEventListener('dblclick', onDblClick);
  main.addEventListener('contextmenu', onContext);
  main.addEventListener('wheel', onWheel, { passive: false });
  main.addEventListener('dragover', onDragOver);
  main.addEventListener('dragleave', () => hideGhost());
  main.addEventListener('drop', onDrop);
  bar.addEventListener('click', onClick);
  el.snap.el.addEventListener('change', () => { T.root.dataset.snap = T.snapKey; });
  if (window.ResizeObserver) new ResizeObserver(() => { if (T.shown) { layout(); T.need.view = true; T.need.data = true; } }).observe(T.root);
  window.addEventListener('blur', () => { if (T.drag) cancelDrag(); });
}

function layout() {
  const w = T.el.ruler ? T.el.ruler.clientWidth : 0;
  if (w > 0) T.W = w;
  if (T.W > 0 && !T.viewInit) { T.viewInit = true; T.view.ppb = D.ppbForBars(8, T.W, T.bpb); }
  if (T.W > 0) T.view.ppb = D.clampPpb(T.view.ppb, T.W, T.bpb);
  const c = T.el.rcanvas;
  if (c && T.W > 0) {
    const dpr = window.devicePixelRatio || 1;
    const hh = c.clientHeight || 18;
    if (c.width !== Math.round(T.W * dpr) || c.height !== Math.round(hh * dpr)) { c.width = Math.round(T.W * dpr); c.height = Math.round(hh * dpr); }
  }
}

// ---------------------------------------------------------------- rows: one track per layer, automation lanes under it
const pathLayer = (path) => {
  const p = path.split('/');
  if (p[0] === 'layer') return Number(p[1]);
  if (p[0] === 'clip') return Number(p[2]);
  return -1;
};

function lanePathsFor(key, li) {
  const out = new Set();
  const shown = T.shownLanes.get(key);
  if (shown) for (const p of shown) out.add(p);
  const n = layers().length;
  for (const path of Object.keys(T.arr.lanes || {})) {
    const l = pathLayer(path);
    const mine = key === 'comp' ? (l < 0 || l >= n || !Number.isInteger(l)) : l === li;
    if (mine) out.add(path);
  }
  return [...out].sort();
}

function rowsSig() {
  const ls = layers();
  return ls.map((l, i) => l.uid + (T.open.has(l.uid) ? '+' : '-') + ':' + (T.open.has(l.uid) ? lanePathsFor(l.uid, i).join(',') : '')).join('|') + '#' + (T.open.has('comp') ? lanePathsFor('comp', -1).join(',') : '') + '#' + (T.open.has('comp') ? 1 : 0);
}

function buildRows() {
  if (!S.comp || !T.built) return;
  closeInline();
  T.tracks.clear();
  T.laneEls.clear();
  T.itemEls.clear();
  const kids = [];
  if (T.open.has('comp')) kids.push(compTrack());
  const ls = layers();
  for (let l = ls.length - 1; l >= 0; l--) kids.push(track(l));
  T.el.scroll.replaceChildren(...kids);
  T.el.compChev.textContent = T.open.has('comp') ? '▾' : '▸';
  T.el.compChev.setAttribute('aria-expanded', String(T.open.has('comp')));
  T.rowsSig = rowsSig();
  T.need.data = true;
}

function stripEl(l) {
  const L = () => layers()[l];
  const flag = (label, key, aria) => {
    const b = h('button', { type: 'button', class: 'btn flag', text: label, 'aria-label': aria + ' layer ' + (l + 1), 'aria-pressed': 'false', 'data-act': 'flag', 'data-l': l, 'data-key': key });
    bind(b, () => { const o = !!(L() && L()[key]); b.classList.toggle('on', o); b.setAttribute('aria-pressed', String(o)); });
    return b;
  };
  const name = h('button', { type: 'button', class: 'sname', 'data-act': 'tl_sel', 'data-l': l });
  bind(name, () => {
    if (!L()) return;
    name.textContent = (l + 1) + ' ' + L().name;
    name.title = 'Layer ' + (l + 1) + ', "' + L().name + '". Tap to select it.';
  });
  const open = T.open.has(L().uid);
  const chev = h('button', { type: 'button', class: 'btn flag', 'data-act': 'expand', 'data-l': l, 'aria-expanded': String(open), 'aria-label': 'Automation lanes of layer ' + (l + 1), text: open ? '▾' : '▸' });
  const stop = h('button', { type: 'button', class: 'btn flag', text: 'X', 'aria-label': 'Stop layer ' + (l + 1), 'data-act': 'stop', 'data-l': l });
  const el = h('div', { class: 'tl-strip', 'data-l': l }, name,
    h('div', { class: 'tl-strip-row' }, flag('B', 'bypass', 'Bypass'), flag('S', 'solo', 'Solo'), stop,
      makeControl({ path: 'layer/' + l + '/opacity', label: 'Opacity of layer ' + (l + 1), p: paramInfo('layer', 'opacity'), bare: true }).el, chev));
  bind(el, () => el.classList.toggle('selected', S.sel.layer === l));
  return el;
}

function track(l) {
  const L = layers()[l];
  const content = h('div', { class: 'tl-content' });
  const lane = h('div', { class: 'tl-lane tracklane', 'data-l': l, 'data-uid': L.uid, title: 'Track of layer ' + (l + 1) + ': drop a loop here, or tap a loop in the Library and then tap here.' }, content);
  T.tracks.set(l, { lane, content });
  const kids = [h('div', { class: 'tl-row main' }, stripEl(l), lane)];
  if (T.open.has(L.uid)) kids.push(...laneRows(L.uid, l));
  return h('div', { class: 'tl-track', 'data-l': l, 'data-uid': L.uid }, ...kids);
}

function compTrack() {
  return h('div', { class: 'tl-track comp', 'data-l': -1 }, ...laneRows('comp', -1));
}

function laneRows(key, li) {
  const rows = lanePathsFor(key, li).map((p) => laneRow(p, key));
  rows.push(h('div', { class: 'tl-row tl-addrow' }, h('div', { class: 'tl-head' },
    h('button', { type: 'button', class: 'btn tl-lane-add', text: '+ lane', 'aria-label': 'Add an automation lane', 'data-act': 'addlane', 'data-key': key, 'data-l': li })), h('div', { class: 'tl-fill' })));
  return rows;
}

function laneRow(path, key) {
  const info = controlInfo(path);
  const rel = h('button', { type: 'button', class: 'btn tl-b', 'data-act': 'release-lane', 'data-path': path, text: 'RELEASE', 'aria-label': 'Release ' + info.label, hidden: true });
  const del = h('button', { type: 'button', class: 'btn tl-lane-del', 'data-act': 'dellane', 'data-path': path, 'data-key': key, text: 'x', 'aria-label': 'Hide lane ' + info.label });
  const label = h('span', { class: 'tl-alabel', text: info.label, title: path });
  const head = h('div', { class: 'tl-head tl-ahead' }, label, rel, del);
  const svg = document.createElementNS(SVGNS, 'svg');
  svg.setAttribute('class', 'tl-curve');
  const pathEl = document.createElementNS(SVGNS, 'path');
  svg.appendChild(pathEl);
  const content = h('div', { class: 'tl-content' }, svg);
  const lane = h('div', { class: 'tl-lane alane', 'data-path': path, title: 'Automation lane for ' + info.label + ': click to add a point, drag a point to move it, double-click a point for its menu.' }, content);
  const rec = { path, key, lane, content, svg, pathEl, rel, del, head, info, pts: new Map(), cacheKey: '' };
  T.laneEls.set(path, rec);
  return h('div', { class: 'tl-row tl-arow', 'data-path': path }, head, lane);
}

// What a control path is called and how far it goes, from the structure and /api/meta.
function controlInfo(path) {
  const p = path.split('/');
  const comp = S.comp;
  const meta = S.meta || {};
  const out = { label: p.slice(-2).join(' '), lo: 0, hi: 1, kind: 'float', known: false };
  const take = (pi, label) => { if (pi) { out.lo = pi.lo; out.hi = pi.hi; out.kind = pi.kind || 'float'; out.known = true; } out.label = label; };
  const find = (list, name) => (Array.isArray(list) ? list.find((x) => x.name === name) : null);
  try {
    if (p[0] === 'comp' && p.length === 2) {
      const nm = p[1] === 'master' ? 'Master' : p[1] === 'crossfade' ? 'Crossfader' : /^macro\d+$/.test(p[1]) ? 'Macro ' + (Number(p[1].slice(5)) + 1) : pretty(p[1]);
      take(paramInfo('comp', p[1]), nm);
      return out;
    }
    let owner = null, rest = null, prefix = '';
    if (p[0] === 'layer') { owner = comp && comp.layers[+p[1]]; rest = p.slice(2); prefix = 'Layer ' + (+p[1] + 1); }
    else if (p[0] === 'clip') { owner = comp && comp.decks[+p[1]] && comp.decks[+p[1]].slots[+p[2] + ':' + +p[3]]; rest = p.slice(4); prefix = 'Clip ' + (+p[2] + 1) + '.' + (+p[3] + 1); }
    if (!owner || !rest) return out;
    const group = p[0] === 'layer' ? 'layer' : 'clip';
    if (rest[0] === 'fx' && rest.length >= 3) {
      const e = owner.effects[+rest[1]];
      const def = e && meta.effects && meta.effects[e.type];
      const ename = (def && def.label) || (e && e.type) || 'Effect';
      if (rest[2] === 'sel' && rest.length === 4) {
        const sd = e && e.selection && meta.selections && meta.selections[e.selection.kind];
        take(sd && find(sd.params, rest[3]), prefix + ' ' + ename + ' selection ' + pretty(rest[3]));
      } else take(def && find(def.params, rest[2]), prefix + ' ' + ename + ' ' + pretty(rest[2]));
    } else if (rest[0] === 'sel' && rest.length === 2) {
      const sd = owner.selection && meta.selections && meta.selections[owner.selection.kind];
      take(sd && find(sd.params, rest[1]), prefix + ' selection ' + pretty(rest[1]));
    } else if (rest[0] === 'motion' && rest.length === 2) {
      const md = owner.motion && meta.motions && meta.motions[owner.motion.kind];
      take(md && find(md.params, rest[1]), prefix + ' motion ' + pretty(rest[1]));
    } else if (rest.length === 1) take(paramInfo(group, rest[0]), prefix + ' ' + pretty(rest[0]));
  } catch { /* an odd path keeps the plain label */ }
  return out;
}

// The controls "+ lane" can offer for a layer: its own, its effects', and the clip of the block that plays on it.
function controlOptions(key, li) {
  const groups = [];
  const comp = S.comp, meta = S.meta || {};
  if (key === 'comp') {
    groups.push({ group: 'Whole show', items: paramList('comp').map((q) => ({ path: 'comp/' + q.name, label: controlInfo('comp/' + q.name).label })) });
    return groups;
  }
  const L = comp.layers[li];
  const lp = 'layer/' + li;
  const items = paramList('layer').map((q) => ({ path: lp + '/' + q.name, label: pretty(q.name) }));
  const effectItems = (owner, prefix, tag) => {
    owner.effects.forEach((e, j) => {
      const def = (meta.effects && meta.effects[e.type]) || { label: e.type, params: [] };
      for (const q of def.params) items.push({ path: prefix + '/fx/' + j + '/' + q.name, label: tag + def.label + ' ' + pretty(q.name) });
      const sd = e.selection && meta.selections && meta.selections[e.selection.kind];
      if (sd) for (const q of sd.params) items.push({ path: prefix + '/fx/' + j + '/sel/' + q.name, label: tag + def.label + ' selection ' + pretty(q.name) });
    });
  };
  effectItems(L, lp, '');
  const sd = L.selection && meta.selections && meta.selections[L.selection.kind];
  if (sd) for (const q of sd.params) items.push({ path: lp + '/sel/' + q.name, label: 'Selection ' + pretty(q.name) });
  groups.push({ group: 'Layer ' + (li + 1) + ': ' + L.name, items: items.slice() });
  const hit = clipForLayer(L.uid);
  if (hit) {
    const cp = 'clip/' + hit.deck + '/' + hit.l + '/' + hit.c;
    items.length = 0;
    for (const q of paramList('clip')) items.push({ path: cp + '/' + q.name, label: pretty(q.name) });
    const md = hit.slot.motion && meta.motions && meta.motions[hit.slot.motion.kind];
    if (md) for (const q of md.params) items.push({ path: cp + '/motion/' + q.name, label: 'Motion ' + pretty(q.name) });
    effectItems(hit.slot, cp, '');
    groups.push({ group: 'Clip: ' + hit.slot.name, items: items.slice() });
  }
  return groups;
}

// The grid slot of the block that plays on a layer: the one under the playhead, else the nearest before it, else the first.
function clipForLayer(uid) {
  const list = T.byLayerUid.get(uid) || [];
  const pos = curBeat(performance.now());
  let pick = null;
  for (const b of list) { if (b.slot === null || b.slot === undefined) continue; if (b.start <= pos + 1e-9) pick = b; else if (!pick) pick = b; }
  return pick ? slotIndex().get(pick.slot) || null : null;
}

// ---------------------------------------------------------------- drawing the data
function applyRange() {
  const span = spanBeats();
  T.rng = { lo: Math.max(0, T.view.start - span), hi: T.view.start + span * 2 };
  T.base = T.rng.lo;
}

function inRange() {
  const span = spanBeats();
  return T.view.start >= T.rng.lo + (T.rng.lo > 0 ? span * 0.4 : 0) - 1e-9 && T.view.start + span <= T.rng.hi - span * 0.4;
}

function setTransforms() {
  const tx = ((T.base - T.view.start) * T.view.ppb).toFixed(2) + 'px';
  const t = 'translateX(' + tx + ')';
  // the faint bar lines behind the tracks: one gradient tile per labelled ruler step, shifted with the view
  const gw = T.view.ppb * T.bpb * D.rulerSteps(T.view.ppb, T.bpb).barStep;
  const size = gw.toFixed(2) + 'px 100%', pos = (-(((T.view.start * T.view.ppb) % gw) + gw) % gw).toFixed(2) + 'px 0';
  const paint = (lane) => { lane.style.backgroundSize = size; lane.style.backgroundPosition = pos; };
  for (const { lane, content } of T.tracks.values()) { content.style.transform = t; paint(lane); }
  for (const r of T.laneEls.values()) { r.content.style.transform = t; paint(r.lane); }
  paint(T.el.cuelane);
  T.el.secContent.style.transform = t;
  T.el.cueContent.style.transform = t;
}

function renderAll() {
  if (!T.built || !T.shown || !S.comp) return;
  if (T.drag && T.drag.moved) { T.need.data = true; return; }
  layout();
  applyRange();
  renderBlocks();
  renderRulerItems();
  renderCues();
  renderLanes();
  setTransforms();
  paintSel();
  T.root.dataset.blocks = String(T.arr.blocks.length);
  T.el.empty.hidden = T.arr.blocks.length > 0 || T.arr.cues.length > 0 || T.placing.size > 0;
}

function renderBlocks() {
  const { lo, hi } = T.rng, ppb = T.view.ppb, base = T.base;
  const want = new Set();
  const ls = layers();
  for (const [li, tr] of T.tracks) {
    const L = ls[li];
    if (!L) continue;
    const list = T.byLayerUid.get(L.uid) || [];
    list.forEach((b, i) => {
      if (b.start >= hi || b.start + b.length <= lo) return;
      want.add(b.id);
      let el = T.itemEls.get(b.id);
      if (!el) {
        el = h('div', { class: 'tl-blk', 'data-id': b.id }, h('span', { class: 'tl-name' }), h('span', { class: 'tl-len' }), h('i', { class: 'tl-cut' }), h('i', { class: 'tl-h l' }), h('i', { class: 'tl-h r' }));
        [el._name, el._len, el._cutEl] = el.children;
        T.itemEls.set(b.id, el);
      }
      if (el.parentNode !== tr.content) tr.content.appendChild(el);
      updateBlockEl(el, b, i, ppb, base);
    });
  }
  for (const [id, el] of [...T.itemEls]) {
    if (id[0] === 'b' && !want.has(id)) { el.remove(); T.itemEls.delete(id); }
  }
}

function updateBlockEl(el, b, z, ppb, base) {
  const info = blockInfo(b);
  const w = Math.max(2, b.length * ppb);
  el.style.left = ((b.start - base) * ppb).toFixed(2) + 'px';
  el.style.width = w.toFixed(2) + 'px';
  if (el._z !== z) { el._z = z; el.style.zIndex = String(z + 1); }
  const end = T.ends[b.id];
  const effEnd = end === undefined ? b.start : end;
  const cut = effEnd < b.start + b.length - 1e-9;
  const key = info.name + '|' + b.length + '|' + info.missing + '|' + (cut ? effEnd : '');
  if (el._k !== key) {
    el._k = key;
    el._name.textContent = info.name;
    el._len.textContent = round2(b.length) + (b.length === 1 ? ' beat' : ' beats');
    el.title = info.name + ', ' + round2(b.length) + ' beats, from beat ' + round2(b.start + 1) + '. Drag to move it, drag an edge to resize it, Delete removes it, Ctrl+D copies it.';
    el.classList.toggle('missing', info.missing);
  }
  const cutEl = el._cutEl;
  if (cut) { const cx = Math.max(0, (effEnd - b.start) * ppb); cutEl.style.left = cx.toFixed(2) + 'px'; cutEl.hidden = false; } else cutEl.hidden = true;
  el.classList.toggle('dead', end === undefined);
  el.classList.toggle('narrow', w < THUMB_MIN_PX);
  el.classList.toggle('own', b.slot === null || b.slot === undefined);
  el.style.background = tint(info.clipId || b.id);
  if (w < THUMB_MIN_PX && el._img) { el._img.remove(); el._img = null; }
  if (w >= THUMB_MIN_PX && !el._img && info.clipId) {
    el._img = h('img', { class: 'tl-thumb', alt: '', draggable: 'false' });
    el.insertBefore(el._img, el.firstChild);
    thumbInto(el._img, info.clipId);
  }
}

const round2 = (v) => Math.round(v * 100) / 100;

function renderRulerItems() {
  const { lo, hi } = T.rng, ppb = T.view.ppb, base = T.base;
  const want = new Set();
  const put = (it, make) => {
    want.add(it.id);
    let el = T.itemEls.get(it.id);
    if (!el) { el = make(); T.itemEls.set(it.id, el); T.el.secContent.appendChild(el); }
    return el;
  };
  for (const s of T.arr.sections) {
    if (s.start >= hi || s.end <= lo) continue;
    const el = put(s, () => h('div', { class: 'tl-sec', 'data-id': s.id }, h('i', { class: 'tl-pause', hidden: true }), h('span', { class: 'tl-sname' })));
    el.style.left = ((s.start - base) * ppb).toFixed(2) + 'px';
    el.style.width = Math.max(2, (s.end - s.start) * ppb).toFixed(2) + 'px';
    const hue = D.hueOf(s.name);
    el.style.setProperty('--hue', String(hue));
    el.classList.toggle('hold', !!s.hold);
    el.children[0].hidden = !s.hold;
    el.children[1].textContent = s.name;
    el.title = 'Section "' + s.name + '"' + (s.hold ? ' (HOLD: the playhead repeats it until you press RELEASE)' : '') + '. Double-click to rename it or change HOLD.';
  }
  for (const m of T.arr.markers) {
    if (m.beat >= hi || m.beat < lo) continue;
    const el = put(m, () => h('div', { class: 'tl-mk', 'data-id': m.id }, h('i', { class: 'tl-flag' }), h('span', { class: 'tl-mname' })));
    el.style.left = ((m.beat - base) * ppb).toFixed(2) + 'px';
    el.children[1].textContent = m.name;
    el.title = 'Marker "' + m.name + '": click to jump here on the Launch on timing, drag to move it, Delete removes it.';
  }
  for (const [id, el] of [...T.itemEls]) {
    if ((id[0] === 's' || id[0] === 'm') && !want.has(id)) { el.remove(); T.itemEls.delete(id); }
  }
}

function renderCues() {
  const { lo, hi } = T.rng, ppb = T.view.ppb, base = T.base;
  const want = new Set();
  for (const c of T.arr.cues) {
    if (c.beat >= hi || c.beat < lo) continue;
    want.add(c.id);
    let el = T.itemEls.get(c.id);
    if (!el) { el = h('div', { class: 'tl-cue', 'data-id': c.id }); T.itemEls.set(c.id, el); T.el.cueContent.appendChild(el); }
    el.style.left = ((c.beat - base) * ppb).toFixed(2) + 'px';
    const t = 'D' + (c.deck + 1) + ' C' + (c.column + 1);
    if (el.textContent !== t) el.textContent = t;
    el.title = 'Cue: launches column ' + (c.column + 1) + ' of deck ' + (c.deck + 1) + '. Drag to move it, Delete removes it.';
  }
  for (const [id, el] of [...T.itemEls]) {
    if (id[0] === 'c' && !want.has(id)) { el.remove(); T.itemEls.delete(id); }
  }
}

function renderLanes() {
  for (const rec of T.laneEls.values()) renderLane(rec, null);
}

// Draw one automation lane: its curve as one SVG path, its points as small round elements. `over` is a point that is
// being dragged: {id, beat, value} replaces the stored one for this drawing.
function renderLane(rec, over) {
  const pts0 = T.lanePts.get(rec.path) || [];
  const pts = over ? D.sortPoints(pts0.map((p) => (p.id === over.id ? Object.assign({}, p, { beat: over.beat, value: over.value }) : p))) : pts0;
  const info = rec.info = controlInfo(rec.path);
  let lo = info.lo, hi = info.hi;
  if (!info.known && pts.length) {
    lo = Math.min(0, ...pts.map((p) => p.value)); hi = Math.max(1, ...pts.map((p) => p.value));
  }
  if (!(hi > lo)) hi = lo + 1;
  rec.lo = lo; rec.hi = hi;
  const H = rec.lane.clientHeight || ALANE_H, pad = 6;
  const yOf = (v) => pad + (1 - (clamp(v, lo, hi) - lo) / (hi - lo)) * (H - 2 * pad);
  rec.yOf = yOf; rec.H = H;
  const ppb = T.view.ppb, w = (T.rng.hi - T.rng.lo) * ppb;
  rec.svg.setAttribute('width', w.toFixed(1));
  rec.svg.setAttribute('height', String(H));
  rec.svg.style.left = '0px';
  rec.pathEl.setAttribute('d', pts.length ? D.lanePath(pts, T.base, T.rng.hi, ppb, yOf) : '');
  const want = new Set();
  for (const p of pts) {
    if (p.beat < T.rng.lo || p.beat > T.rng.hi) continue;
    want.add(p.id);
    let el = T.itemEls.get(p.id);
    if (!el) {
      el = h('div', { class: 'tl-pt', 'data-id': p.id });
      T.itemEls.set(p.id, el);
    }
    if (el.parentNode !== rec.content) rec.content.appendChild(el);
    el.style.left = (((over && over.id === p.id ? over.beat : p.beat) - T.base) * ppb - 6).toFixed(2) + 'px';
    el.style.top = (yOf(over && over.id === p.id ? over.value : p.value) - 6).toFixed(2) + 'px';
    el.dataset.curve = p.curve;
    el.title = 'Point: ' + (info.kind === 'int' ? Math.round(p.value) : round2(p.value)) + ' at beat ' + round2(p.beat + 1) + ', ' + p.curve + ' to the next. Drag to move it, double-click for its menu.';
  }
  for (const [id, el] of [...T.itemEls]) {
    if (id[0] === 'p' && el.parentNode === rec.content && !want.has(id)) { el.remove(); T.itemEls.delete(id); }
  }
  rec.del.hidden = pts.length > 0;
}

function paintSel() {
  for (const [id, el] of T.itemEls) el.classList.toggle('sel', T.sel.has(id));
}

// ---------------------------------------------------------------- the view
function setStart(s) {
  const v = clamp(s, 0, 99999);
  if (v === T.view.start) return;
  T.view.start = v;
  T.need.view = true;
}

function zoomTo(ppb, anchorX) {
  const np = D.clampPpb(ppb, T.W, T.bpb);
  if (Math.abs(np - T.view.ppb) < 1e-9) return;
  const ax = anchorX === undefined ? T.W / 2 : anchorX;
  const beatAt = T.view.start + ax / T.view.ppb;
  T.view.ppb = np;
  T.view.start = Math.max(0, beatAt - ax / np);
  T.need.view = true;
  T.need.data = true;
}

function applyView() {
  T.need.view = false;
  const r = T.root;
  r.dataset.start = T.view.start.toFixed(4);
  r.dataset.ppb = T.view.ppb.toFixed(5);
  r.dataset.bpb = String(T.bpb);
  const bars = T.W / T.view.ppb / T.bpb;
  const txt = bars >= 10 ? Math.round(bars) + ' bars' : bars.toFixed(1) + ' bars';
  if (T.el.zoomtxt.textContent !== txt) T.el.zoomtxt.textContent = txt;
  if (!inRange() || !T.rng.hi) { T.need.data = true; return; }
  setTransforms();
  drawRuler();
  placeOverlay();
}

function drawRuler() {
  const c = T.el.rcanvas;
  if (!c || !T.W) return;
  const key = T.view.start + '|' + T.view.ppb + '|' + T.W + '|' + T.bpb + '|' + c.width;
  if (key === T.rulerKey) return;
  T.rulerKey = key;
  const ctx = c.getContext('2d');
  if (!ctx) return;
  const dpr = window.devicePixelRatio || 1;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  D.drawRuler(ctx, T.W, c.height / dpr, T.view.start, T.view.ppb, T.bpb, COLORS);
}

function placeOverlay() {
  const el = T.el, tl = T.live || {};
  const ppb = T.view.ppb;
  const shade = (node, a, b) => {
    if (a === null || b === null) { node.hidden = true; return; }
    node.hidden = false;
    node.style.transform = 'translateX(' + xOfBeat(a).toFixed(2) + 'px)';
    node.style.width = Math.max(1, (b - a) * ppb).toFixed(2) + 'px';
  };
  shade(el.loopShade, tl.loop ? tl.loop.start : null, tl.loop ? tl.loop.end : null);
  const r = T.range;
  shade(el.rangeShade, r ? r.a : null, r ? r.b : null);
  el.rangebar.hidden = !r || !!(T.drag && T.drag.kind === 'ruler' && T.drag.moved);
  if (r) {
    const x = clamp(xOfBeat(r.a), 0, Math.max(0, T.W - 200));
    el.rangebar.style.transform = 'translateX(' + x.toFixed(1) + 'px)';
  }
  placePlayhead(curBeat(performance.now()));
  const up = (tl.upcoming || []).slice(0, 4);
  const sig = up.map((u) => u.kind + u.beat).join('|') + '@' + T.view.start + ppb;
  if (sig !== T.lastUp) {
    T.lastUp = sig;
    el.ups.forEach((node, i) => {
      const u = up[i];
      if (!u || u.kind === 'loop_wrap' || u.kind === 'jump') { node.hidden = true; return; }
      node.hidden = false;
      node.style.transform = 'translateX(' + xOfBeat(u.beat).toFixed(2) + 'px)';
      node.dataset.kind = u.kind;
      node.title = 'Coming up: ' + u.kind.replace('_', ' ') + ' at beat ' + round2(u.beat + 1);
    });
    for (const [id, e] of T.itemEls) if (id[0] === 'b') e.classList.toggle('up', up.some((u) => u.id === id && u.kind === 'block_start'));
  }
}

function placePlayhead(beat) {
  const x = xOfBeat(beat);
  const ph = T.el.phEl;
  ph.hidden = x < -2 || x > T.W + 2;
  if (!ph.hidden) ph.style.transform = 'translateX(' + x.toFixed(2) + 'px)';
}

// ---------------------------------------------------------------- live packets
function ingest(live) {
  const tl = live && live.timeline;
  if (!tl) return;
  T.live = tl;
  T.ph = { beat: tl.beat, t: performance.now(), bpm: (live.clock && live.clock.bpm) || 120, playing: !!tl.playing };
  inferBpb(tl);
  if (!T.shown || !T.built) return;
  if (tl.revision !== T.rev && !T.fetching && performance.now() - T.fetchAt > FETCH_GAP_MS) fetchArr(false);
  updateTransport(tl);
  T.lastUp = '';
  T.need.view = true;
}

// Beats per bar from the packet: bar and beat_in_bar are 1 based, so beat = (bar - 1) * bpb + (beat_in_bar - 1).
function inferBpb(tl) {
  if (tl.bar > 1 && typeof tl.beat === 'number') {
    const v = (tl.beat - (tl.beat_in_bar - 1)) / (tl.bar - 1);
    if (Number.isFinite(v) && v >= 1 && v <= 16 && Math.abs(v - Math.round(v)) < 0.01 && Math.round(v) !== T.bpb) { T.bpb = Math.round(v); T.need.view = true; }
  }
}

// The playhead between packets: the last packet's beat plus the time since, at the clock's tempo, never past the place
// where the player will wrap (a loop end, the end of a HOLD section, a pending jump).
function curBeat(now) {
  const p = T.ph;
  if (!p.playing) return p.beat;
  let b = p.beat + Math.min(0.25, Math.max(0, (now - p.t) / 1000)) * p.bpm / 60;
  const tl = T.live || {};
  let limit = Infinity;
  if (tl.loop) limit = Math.min(limit, tl.loop.end);
  if (tl.holding && tl.section_id) { const s = T.byId.get(tl.section_id); if (s && s.end !== undefined) limit = Math.min(limit, s.end); }
  if (tl.jump && typeof tl.jump.at === 'number' && tl.jump.at >= p.beat) limit = Math.min(limit, tl.jump.at);
  if (b > limit && p.beat <= limit) b = limit;
  return b;
}

function updateTransport(tl) {
  const el = T.el;
  const set = (node, on_) => { node.classList.toggle('on', on_); node.setAttribute('aria-pressed', String(on_)); };
  set(el.play, !!tl.playing);
  set(el.rec, !!tl.rec);
  set(el.loop, !!tl.loop);
  set(el.follow, T.follow);
  T.root.classList.toggle('recording', !!tl.rec);
  el.holding.hidden = !tl.holding;
  const name = tl.section || '';
  if (el.secname.textContent !== name) { el.secname.textContent = name; el.secname.title = name ? 'The section the playhead is in: ' + name : ''; }
  const susp = new Set(tl.suspended || []);
  for (const r of T.laneEls.values()) { r.rel.hidden = !susp.has(r.path); r.head.classList.toggle('suspended', susp.has(r.path)); }
}

function updateArmed() {
  if (!T.built) return;
  const a = S.armed;
  T.el.armed.hidden = !a;
  T.el.armed.textContent = a ? 'Tap a track to place "' + a.name + '".' : '';
}

// ---------------------------------------------------------------- the frame loop
function startLoop() {
  if (T.raf || !T.shown) return;
  T.raf = requestAnimationFrame(frame);
}

function frame() {
  T.raf = 0;
  if (!T.shown || document.hidden) return;
  const now = performance.now();
  if (T.need.rows && S.comp) {
    T.need.rows = false;
    if (rowsSig() !== T.rowsSig || !T.el.scroll.firstChild) buildRows();
  }
  if (T.need.data) { T.need.data = false; renderAll(); T.need.view = true; }
  const beat = curBeat(now);
  if (T.follow && T.ph.playing && !T.drag && now - T.userScrollAt > FOLLOW_PAUSE_MS) {
    const span = spanBeats();
    if (beat < T.view.start || beat > T.view.start + span * 0.9) setStart(Math.max(0, beat - span * 0.1));
  }
  if (T.need.view) applyView(); else placePlayhead(beat);
  const pos = D.posParts(beat, T.bpb);
  const text = pos.bar + ' . ' + pos.beat;
  if (text !== T.lastPos) { T.lastPos = text; T.el.pos.textContent = text; T.el.pos.title = 'The playhead is at bar ' + pos.bar + ', beat ' + pos.beat + '.'; }
  paintNow(beat);
  T.raf = requestAnimationFrame(frame);
}

// Blocks under the playhead of a playing arrangement get the orange outline.
function paintNow(beat) {
  const now = new Set();
  if (T.ph.playing) {
    for (const list of T.byLayerUid.values()) {
      let lo = 0, hi = list.length;
      while (lo < hi) { const mid = (lo + hi) >> 1; if (list[mid].start <= beat) lo = mid + 1; else hi = mid; }
      const b = lo > 0 ? list[lo - 1] : null;
      if (b && T.ends[b.id] !== undefined && beat < T.ends[b.id]) now.add(b.id);
    }
  }
  if (now.size === T.lastNow.size && [...now].every((id) => T.lastNow.has(id))) return;
  for (const id of T.lastNow) { const e = T.itemEls.get(id); if (e) e.classList.remove('now'); }
  for (const id of now) { const e = T.itemEls.get(id); if (e) e.classList.add('now'); }
  T.lastNow = now;
}

// ---------------------------------------------------------------- input: geometry
const laneLeft = () => T.el.ruler.getBoundingClientRect().left;
const beatOfClient = (cx) => T.view.start + (cx - laneLeft()) / T.view.ppb;
const trackAt = (e) => { const n = document.elementFromPoint(e.clientX, e.clientY); return n && n.closest ? n.closest('.tracklane') : null; };

function onWheel(e) {
  if (!T.built) return;
  const overRuler = !!e.target.closest('.tl-ruler, .tl-cuelane');
  if (e.ctrlKey) {
    e.preventDefault();
    const f = Math.exp(-e.deltaY * 0.0022);
    zoomTo(T.view.ppb * f, e.clientX - laneLeft());
    T.userScrollAt = performance.now();
    return;
  }
  const sc = T.el.scroll;
  const horizontal = overRuler || e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY) || sc.scrollHeight <= sc.clientHeight + 1 || !e.target.closest('.tl-scroll');
  if (!horizontal) return;
  e.preventDefault();
  const d = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : (e.shiftKey && e.deltaX ? e.deltaX : e.deltaY);
  setStart(T.view.start + d / T.view.ppb);
  T.userScrollAt = performance.now();
}

// ---------------------------------------------------------------- input: pointer
const pointers = new Map();

function onPointerDown(e) {
  if (e.button > 1) return;
  const t = e.target;
  if (!t.closest) return;
  if (t.closest('.tl-strip, .tl-ahead, .tl-addrow, .tl-rangebar, .tl-mkin, .tl-bar, .tl-head')) return;
  if (!T.drag && !pinch) pointers.clear();                      // a pointer that went away without telling us
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pointers.size === 2 && e.pointerType === 'touch') { startPinch(); return; }
  if (pointers.size > 1) return;
  closeInline();
  if (e.button === 1) { e.preventDefault(); startDrag(e, 'pan'); return; }
  const h_ = t.closest('.tl-h');
  const blk = t.closest('.tl-blk');
  const pt = t.closest('.tl-pt');
  const mk = t.closest('.tl-mk');
  const cue = t.closest('.tl-cue');
  const sec = t.closest('.tl-sec');
  if (blk && h_) { select(blk.dataset.id, e.shiftKey); startDrag(e, 'resize', { id: blk.dataset.id, side: h_.classList.contains('l') ? 'l' : 'r' }); return; }
  if (blk) { const id = blk.dataset.id; if (!T.sel.has(id)) select(id, e.shiftKey); startDrag(e, 'move', { id }); return; }
  if (pt) { select(pt.dataset.id, e.shiftKey); startDrag(e, 'point', { id: pt.dataset.id, rec: T.laneEls.get(T.byId.get(pt.dataset.id).path) }); return; }
  if (mk) { startDrag(e, 'item', { id: mk.dataset.id, what: 'marker' }); return; }
  if (cue) { select(cue.dataset.id, e.shiftKey); startDrag(e, 'item', { id: cue.dataset.id, what: 'cue' }); return; }
  if (sec) { select(sec.dataset.id, e.shiftKey); startDrag(e, 'section', { id: sec.dataset.id }); return; }
  const rul = t.closest('.tl-ruler');
  if (rul) {
    const upper = e.clientY - rul.getBoundingClientRect().top < 14;
    startDrag(e, e.shiftKey || upper ? 'pan' : 'ruler', { click: 'seek' });
    return;
  }
  if (t.closest('.cuelane')) { startDrag(e, 'cuelane'); return; }
  if (t.closest('.alane')) { startDrag(e, 'alane', { rec: T.laneEls.get(t.closest('.alane').dataset.path) }); return; }
  if (t.closest('.tracklane')) { startDrag(e, 'tracklane', { lane: t.closest('.tracklane') }); }
}

function startDrag(e, kind, ctx) {
  const d = Object.assign({ kind, x0: e.clientX, y0: e.clientY, moved: false, g: newGesture(), start0: T.view.start, shift: e.shiftKey, pointerId: e.pointerId }, ctx || {});
  if (kind === 'move') {
    const ids = T.sel.has(d.id) ? [...T.sel].filter((i) => T.byId.has(i) && T.byId.get(i).length !== undefined) : [d.id];
    d.ids = ids.length ? ids : [d.id];
    d.orig = new Map(d.ids.map((i) => [i, Object.assign({}, T.byId.get(i))]));
    d.delta = 0;
    d.toLayerUid = T.byId.get(d.id).layer;
  } else if (kind === 'resize') d.orig = Object.assign({}, T.byId.get(d.id));
  else if (kind === 'point') { d.orig = Object.assign({}, T.byId.get(d.id)); }
  else if (kind === 'item') d.orig = Object.assign({}, T.byId.get(d.id));
  else if (kind === 'ruler') d.a = sn(beatOfClient(e.clientX));
  T.drag = d;
  document.addEventListener('pointermove', onMove);
  document.addEventListener('pointerup', onUp);
  document.addEventListener('pointercancel', onCancel);
}

function endListeners() {
  document.removeEventListener('pointermove', onMove);
  document.removeEventListener('pointerup', onUp);
  document.removeEventListener('pointercancel', onCancel);
}

function cancelDrag() {
  const d = T.drag;
  endListeners();
  pointers.clear();
  T.drag = null;
  if (d && d.moved) { T.need.data = true; T.need.view = true; }
  for (const e of T.itemEls.values()) e.classList.remove('drag');
}
const onCancel = () => cancelDrag();

function onMove(e) {
  const d = T.drag;
  if (!d) return;
  if (e.pointerId !== d.pointerId && pointers.size > 1) { pinchMove(e); return; }
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  const dx = e.clientX - d.x0, dy = e.clientY - d.y0;
  if (!d.moved && Math.hypot(dx, dy) < 4) return;
  d.moved = true;
  d.e = e;
  if (d.kind === 'move') dragBlocks(d, e, dx);
  else if (d.kind === 'resize') dragResize(d, dx);
  else if (d.kind === 'point') dragPoint(d, e, dx);
  else if (d.kind === 'item') dragItem(d, dx);
  else if (d.kind === 'pan') { setStart(d.start0 - dx / T.view.ppb); T.userScrollAt = performance.now(); }
  else if (d.kind === 'ruler') {
    const b = sn(beatOfClient(e.clientX));
    T.range = { a: Math.min(d.a, b), b: Math.max(d.a, b) };
    T.need.view = true;
  }
}

function onUp(e) {
  const d = T.drag;
  if (!d) return;
  endListeners();
  pointers.delete(e.pointerId);
  if (pointers.size) pointers.clear();
  T.drag = null;
  for (const el of T.itemEls.values()) el.classList.remove('drag');
  if (!d.moved) click(d, e);
  else commit(d, e);
  if (T.need.data) renderAll();
  T.need.view = true;
}

function select(id, add) {
  if (add) { if (T.sel.has(id)) T.sel.delete(id); else T.sel.add(id); } else { T.sel.clear(); T.sel.add(id); }
  paintSel();
}
function clearSel() { if (T.sel.size) { T.sel.clear(); paintSel(); } }

// ---- drags: blocks
function dragBlocks(d, e, dx) {
  const prim = d.orig.get(d.id);
  const want = prim.start + dx / T.view.ppb;
  let delta = sn(want) - prim.start;
  if (prim.start + delta < 0) delta = -prim.start;
  d.delta = delta;
  const lane = d.ids.length === 1 ? trackAt(e) : null;
  d.toLayerUid = lane ? Number(lane.dataset.uid) : prim.layer;
  for (const id of d.ids) {
    const el = T.itemEls.get(id), o = d.orig.get(id);
    if (!el) continue;
    el.classList.add('drag');
    el.style.left = ((o.start + delta - T.base) * T.view.ppb).toFixed(2) + 'px';
    if (id === d.id && lane) { const tr = T.tracks.get(Number(lane.dataset.l)); if (tr && el.parentNode !== tr.content) tr.content.appendChild(el); }
  }
}

function dragResize(d, dx) {
  const o = d.orig, el = T.itemEls.get(d.id);
  if (!el) return;
  const minLen = snapBeats() || D.MIN_LEN * 4;
  let s = o.start, end = o.start + o.length;
  if (d.side === 'r') end = Math.max(s + minLen, sn(end + dx / T.view.ppb));
  else s = Math.min(end - minLen, sn(s + dx / T.view.ppb));
  d.start = s; d.end = end;
  el.classList.add('drag');
  el.style.left = ((s - T.base) * T.view.ppb).toFixed(2) + 'px';
  el.style.width = Math.max(2, (end - s) * T.view.ppb).toFixed(2) + 'px';
}

function dragPoint(d, e, dx) {
  const rec = d.rec;
  if (!rec) return;
  const beat = sn(d.orig.beat + dx / T.view.ppb);
  const r = rec.lane.getBoundingClientRect();
  const value = valueOfY(rec, e.clientY - r.top);
  d.beat = beat; d.value = value;
  renderLane(rec, { id: d.id, beat, value });
}

function dragItem(d, dx) {
  const beat = sn(d.orig.beat + dx / T.view.ppb);
  d.beat = beat;
  const el = T.itemEls.get(d.id);
  if (el) { el.classList.add('drag'); el.style.left = ((beat - T.base) * T.view.ppb).toFixed(2) + 'px'; }
}

function valueOfY(rec, y) {
  const pad = 6, H = rec.H || ALANE_H;
  const t = 1 - clamp((y - pad) / Math.max(1, H - 2 * pad), 0, 1);
  let v = rec.lo + t * (rec.hi - rec.lo);
  if (rec.info && rec.info.kind === 'int') v = Math.round(v);
  return round6(v);
}

// ---- finishing a drag
function commit(d, e) {
  const s = snapBeats();
  const withSnap = (c) => { if (s) c.snap = s; return c; };
  if (d.kind === 'move') {
    const first = d.orig.get(d.id);
    const toLayer = d.ids.length === 1 && d.toLayerUid !== first.layer ? layerIndexOf(d.toLayerUid) : -1;
    if (toLayer >= 0) { moveToLayer(d, first, toLayer); return; }
    for (const id of d.ids) {
      const o = d.orig.get(id);
      const nb = round6(Math.max(0, o.start + d.delta));
      if (Math.abs(nb - o.start) < 1e-9) { T.need.data = true; continue; }
      patch(id, { start: nb });
      sendEdit(withSnap({ cmd: 'tl_move', id, beat: nb, g: d.g }));
    }
  } else if (d.kind === 'resize') {
    const c = d.side === 'r' ? { cmd: 'tl_resize', id: d.id, end: round6(d.end), g: d.g } : { cmd: 'tl_resize', id: d.id, start: round6(d.start), g: d.g };
    if (d.side === 'r') patch(d.id, { length: round6(d.end - d.orig.start) }); else patch(d.id, { start: round6(d.start), length: round6(d.orig.start + d.orig.length - d.start) });
    sendEdit(withSnap(c));
  } else if (d.kind === 'point') {
    patch(d.id, { beat: d.beat, value: d.value });
    sendEdit(withSnap({ cmd: 'tl_move', id: d.id, beat: d.beat, value: d.value, g: d.g }));
  } else if (d.kind === 'item') {
    patch(d.id, { beat: d.beat });
    sendEdit(withSnap({ cmd: 'tl_move', id: d.id, beat: d.beat, g: d.g }));
  } else if (d.kind === 'ruler') {
    if (T.range && T.range.b - T.range.a < 0.25) T.range = null;
    T.need.view = true;
  }
}

// A local copy of an edit, so the screen follows the hand at once. The arrangement is fetched again soon after.
function patch(id, fields) {
  const it = T.byId.get(id);
  if (!it) return;
  Object.assign(it, fields);
  if (id[0] === 'b') { T.ends = D.resolveBlocks(T.arr.blocks); for (const l of T.byLayerUid.values()) l.sort((a, b) => a.start - b.start || D.idNum(a.id) - D.idNum(b.id)); }
  if (id[0] === 'p') { const path = it.path; T.lanePts.set(path, D.sortPoints(T.arr.lanes[path])); }
  T.need.data = true;
}

async function moveToLayer(d, first, toLayer) {
  const nb = round6(Math.max(0, first.start + d.delta));
  const s = snapBeats();
  const L = layers()[toLayer];
  try {
    const f = { cmd: 'tl_set', id: d.id, layer: L.uid, start: nb, g: d.g };
    if (first.slot !== null && first.slot !== undefined) {
      const info = blockInfo(first);
      if (!info.clipId) throw new Error('the clip is no longer on the grid');
      f.slot = await ensureSlot(L.uid, info.clipId, d.g);
    }
    if (s) f.snap = s;
    sendEdit(f);
  } catch (err) { pushNotice('Could not move the clip to that layer: ' + err.message); T.need.data = true; }
}

function click(d, e) {
  const k = d.kind;
  if (k === 'move' || k === 'resize' || k === 'point' || k === 'section') return;
  if (k === 'item') {
    if (d.what === 'marker') { select(d.id, false); cmd({ cmd: 'tl_jump', marker: d.id, unit: S.ui.unit || 'bar' }); }
    return;
  }
  if (k === 'ruler' || k === 'pan') {
    if (k === 'ruler' || d.click === 'seek') {
      T.range = null;
      clearSel();
      if (!(T.live && T.live.playing)) {
        const b = sn(beatOfClient(e.clientX));
        const c = { cmd: 'tl_seek', beat: b };
        if (snapBeats()) c.snap = snapBeats();
        T.ph = { beat: b, t: performance.now(), bpm: T.ph.bpm, playing: false };
        cmd(c);
      }
    }
    return;
  }
  if (k === 'cuelane') { openCueMenu(e); return; }
  if (k === 'alane') { addPoint(d.rec, e); return; }
  if (k === 'tracklane') {
    if (S.armed) { const li = Number(d.lane.dataset.l); const a = S.armed; S.armed = null; emit('ui'); placeClip(a.id, layers()[li].uid, sn(beatOfClient(e.clientX))); return; }
    clearSel();
    T.range = null;
  }
}

// ---------------------------------------------------------------- pinch (two fingers)
let pinch = null;
function startPinch() {
  if (T.drag) cancelDrag();
  const [a, b] = [...pointers.values()];
  pinch = { dist: Math.hypot(a.x - b.x, a.y - b.y) || 1, ppb: T.view.ppb, mid: (a.x + b.x) / 2, start: T.view.start };
  document.addEventListener('pointermove', pinchMove);
  const end = (ev) => { pointers.delete(ev.pointerId); if (pointers.size < 2) { document.removeEventListener('pointermove', pinchMove); document.removeEventListener('pointerup', end); document.removeEventListener('pointercancel', end); pinch = null; pointers.clear(); } };
  document.addEventListener('pointerup', end);
  document.addEventListener('pointercancel', end);
}
function pinchMove(e) {
  if (!pinch) return;
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pointers.size < 2) return;
  const [a, b] = [...pointers.values()];
  const dist = Math.hypot(a.x - b.x, a.y - b.y) || 1;
  const mid = (a.x + b.x) / 2;
  zoomTo(pinch.ppb * dist / pinch.dist, mid - laneLeft());
  setStart(T.view.start - (mid - pinch.mid) / T.view.ppb);
  pinch.mid = mid;
  T.userScrollAt = performance.now();
}

// ---------------------------------------------------------------- input: clicks on buttons, double-clicks, menus
function onClick(e) {
  const b = e.target.closest('[data-act]');
  if (!b || !T.root.contains(b)) return;
  const act = b.dataset.act, live = T.live || {};
  const l = Number(b.dataset.l);
  if (act === 'play') cmd({ cmd: 'tl_play' });
  else if (act === 'stop') { if (b.classList.contains('tl-b')) cmd({ cmd: 'tl_stop' }); else cmd({ cmd: 'stop_layer', layer: l, unit: S.ui.unit }); }
  else if (act === 'rec') { const c = { cmd: 'tl_rec', on: !live.rec }; if (snapBeats()) c.snap = snapBeats(); cmd(c); }
  else if (act === 'loop') toggleLoop();
  else if (act === 'follow') { T.follow = !T.follow; T.userScrollAt = -1e9; updateTransport(live); }
  else if (act === 'undo') sendEdit({ cmd: 'tl_undo' });
  else if (act === 'redo') sendEdit({ cmd: 'tl_redo' });
  else if (act === 'zin') { zoomTo(T.view.ppb * 2); T.userScrollAt = performance.now(); }
  else if (act === 'zout') { zoomTo(T.view.ppb / 2); T.userScrollAt = performance.now(); }
  else if (act === 'release') cmd({ cmd: 'tl_hold_release' });
  else if (act === 'release-lane') cmd({ cmd: 'tl_release', path: b.dataset.path });
  else if (act === 'mksection') sectionPopover(b, null);
  else if (act === 'loopthis') { if (T.range) loopRange(); }
  else if (act === 'clearrange') { T.range = null; T.need.view = true; }
  else if (act === 'tl_sel') selectLayer(l);
  else if (act === 'flag') cmd({ cmd: 'layer_set', layer: l, [b.dataset.key]: !layers()[l][b.dataset.key] });
  else if (act === 'expand') toggleOpen(b);
  else if (act === 'addlane') openLaneMenu(b);
  else if (act === 'dellane') { const s = T.shownLanes.get(b.dataset.key); if (s) s.delete(b.dataset.path); T.need.rows = true; }
}

function toggleOpen(b) {
  const key = b.dataset.key === 'comp' ? 'comp' : layers()[Number(b.dataset.l)].uid;
  if (T.open.has(key)) T.open.delete(key); else T.open.add(key);
  T.need.rows = true;
}

function toggleLoop() {
  const live = T.live || {};
  if (live.loop) { cmd({ cmd: 'tl_loop', start: null, end: null }); return; }
  if (T.range) { loopRange(); return; }
  pushNotice('Drag across the lower half of the ruler to pick a range, then press LOOP.', true);
}
function loopRange() {
  const c = { cmd: 'tl_loop', start: T.range.a, end: T.range.b };
  if (snapBeats()) c.snap = snapBeats();
  cmd(c);
}

function onDblClick(e) {
  const t = e.target;
  if (t.closest('.tl-pt')) { openPointMenu(t.closest('.tl-pt')); return; }
  if (t.closest('.tl-sec')) { const id = t.closest('.tl-sec').dataset.id; sectionPopover(t.closest('.tl-sec'), T.byId.get(id)); return; }
  if (t.closest('.tl-ruler') && !t.closest('.tl-mk, .tl-mkin')) { openMarkerInput(sn(beatOfClient(e.clientX))); }
}

function onContext(e) {
  const pt = e.target.closest && e.target.closest('.tl-pt');
  if (pt) { e.preventDefault(); openPointMenu(pt); }
}

// ---------------------------------------------------------------- inline marker name
function closeInline() { const i = T.inline; T.inline = null; if (i) i.remove(); }

function openMarkerInput(beat) {
  closeInline();
  const input = h('input', { type: 'text', class: 'txt tl-mkin', maxlength: 48, 'aria-label': 'Marker name', placeholder: 'Marker name' });
  input.style.left = ((beat - T.base) * T.view.ppb).toFixed(2) + 'px';
  input.dataset.beat = String(beat);
  const done = (ok) => {
    const name = input.value.trim();
    closeInline();
    if (ok && name) { const c = { cmd: 'tl_add', kind: 'marker', beat, name, g: newGesture() }; if (snapBeats()) c.snap = snapBeats(); sendEdit(c); }
  };
  input.addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter') { ev.preventDefault(); done(true); }
    else if (ev.key === 'Escape') { ev.preventDefault(); ev.stopPropagation(); done(false); }
  });
  input.addEventListener('blur', () => { if (T.inline === input) done(false); });
  input.addEventListener('pointerdown', (ev) => ev.stopPropagation());
  T.el.secContent.appendChild(input);
  T.inline = input;
  input.focus();
}

// ---------------------------------------------------------------- popovers
const fakeAnchor = (x, y) => ({ getBoundingClientRect: () => ({ left: x, bottom: y, top: y, right: x, width: 0, height: 0 }) });

function sectionPopover(anchor, existing) {
  const r = T.range;
  if (!existing && !r) return;
  let hold = existing ? !!existing.hold : false;
  const name = h('input', { type: 'text', class: 'txt', maxlength: 48, 'aria-label': 'Section name', placeholder: 'Section name', value: existing ? existing.name : 'Section ' + (T.arr.sections.length + 1) });
  const holdBtn = btn('HOLD', () => { hold = !hold; holdBtn.classList.toggle('on', hold); holdBtn.setAttribute('aria-pressed', String(hold)); }, 'toggle' + (hold ? ' on' : ''),
    { 'aria-label': 'Hold section', 'aria-pressed': String(hold), title: 'HOLD: the playhead repeats this section until you press RELEASE.' });
  const save = () => {
    const nm = name.value.trim();
    if (!nm) { name.focus(); return; }
    closePopover();
    const g = newGesture();
    if (existing) sendEdit({ cmd: 'tl_set', id: existing.id, name: nm, hold, g });
    else {
      const c = { cmd: 'tl_add', kind: 'section', start: r.a, end: r.b, name: nm, hold, g };
      if (snapBeats()) c.snap = snapBeats();
      sendEdit(c);
      T.range = null;
      T.need.view = true;
    }
  };
  name.addEventListener('keydown', (ev) => { if (ev.key === 'Enter') { ev.preventDefault(); save(); } });
  const pop = popover(anchor, h('div', { class: 'menu tl-pop' },
    h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Name' }), name),
    holdBtn,
    h('div', { class: 'row-inline' }, btn('Save', save, 'primary', { 'aria-label': 'Save section', title: 'Keep this section.' }),
      existing ? btn('Remove', () => { closePopover(); sendEdit({ cmd: 'tl_remove', id: existing.id, g: newGesture() }); }, 'danger', { title: 'Remove this section. Ctrl+Z on the timeline brings it back.' }) : null,
      btn('Cancel', () => closePopover(), '', { title: 'Close this and change nothing.' }))));
  name.focus(); name.select();
  return pop;
}

function openCueMenu(e) {
  const beat = sn(beatOfClient(e.clientX));
  const comp = S.comp;
  if (!comp) return;
  let deck = comp.deck;
  const box = h('div', { class: 'tl-cols' });
  const fill = () => {
    box.replaceChildren(...Array.from({ length: comp.decks[deck].columns }, (_, c) => btn(String(c + 1), () => {
      closePopover();
      const f = { cmd: 'tl_add', kind: 'cue', beat, deck, column: c, g: newGesture() };
      if (snapBeats()) f.snap = snapBeats();
      sendEdit(f);
    }, 'sq', { 'aria-label': 'Column ' + (c + 1), title: 'Launch column ' + (c + 1) + ' of deck ' + (deck + 1) + ' at beat ' + round2(beat + 1) + '.' })));
  };
  const decks = comp.decks.length > 1 ? makeSelect(comp.decks.map((d, i) => [i, (i + 1) + ' ' + d.name]), deck, (v) => { deck = Number(v); fill(); }) : null;
  if (decks) decks.el.setAttribute('aria-label', 'Deck for the cue');
  fill();
  popover(fakeAnchor(e.clientX, e.clientY), h('div', { class: 'menu tl-pop' }, h('span', { class: 'clabel', text: 'Cue at beat ' + round2(beat + 1) + ': launch column' }), decks ? decks.el : null, box));
}

function openLaneMenu(anchor) {
  const key = anchor.dataset.key === 'comp' ? 'comp' : layers()[Number(anchor.dataset.l)].uid;
  const li = Number(anchor.dataset.l);
  const have = new Set(lanePathsFor(key, li));
  const sel = h('select', { class: 'sel', 'aria-label': 'Pick a control' });
  for (const g of controlOptions(key, li)) {
    const og = h('optgroup', { label: g.group });
    for (const it of g.items) if (!have.has(it.path)) og.appendChild(h('option', { value: it.path, text: it.label }));
    if (og.children.length) sel.appendChild(og);
  }
  const add = btn('Add lane', () => {
    if (!sel.value) return;
    closePopover();
    let s = T.shownLanes.get(key);
    if (!s) { s = new Set(); T.shownLanes.set(key, s); }
    s.add(sel.value);
    T.open.add(key);
    T.need.rows = true;
  }, 'primary', { 'aria-label': 'Add lane', title: 'Give the chosen control an automation lane.' });
  add.disabled = !sel.children.length;
  popover(anchor, h('div', { class: 'menu tl-pop' }, sel.children.length ? sel : h('p', { class: 'dim', text: 'Every control of this layer already has a lane.' }), add));
}

function openPointMenu(el) {
  const id = el.dataset.id, p = T.byId.get(id);
  if (!p) return;
  select(id, false);
  const set = (curve) => () => { closePopover(); patch(id, { curve }); sendEdit({ cmd: 'tl_set', id, curve, g: newGesture() }); };
  const one = (label, curve, tip) => btn(label, set(curve), p.curve === curve ? 'on' : '', { 'aria-label': label, title: tip });
  popover(el, h('div', { class: 'menu tl-pop' },
    one('Hold', 'hold', 'This point keeps its value until the next point.'),
    one('Linear', 'linear', 'A straight line to the next point.'),
    one('Smooth', 'smooth', 'A soft curve to the next point.'),
    btn('Remove point', () => { closePopover(); removeIds([id]); }, 'danger', { 'aria-label': 'Remove point', title: 'Remove this point.' })));
}

// ---------------------------------------------------------------- adding things
function addPoint(rec, e) {
  if (!rec) return;
  const r = rec.lane.getBoundingClientRect();
  const beat = sn(beatOfClient(e.clientX));
  const value = valueOfY(rec, e.clientY - r.top);
  const c = { cmd: 'tl_add', kind: 'point', path: rec.path, beat, value, curve: 'linear', g: newGesture() };
  if (snapBeats()) c.snap = snapBeats();
  sendEdit(c);
}

const ghosts = new Set();
let ghostEl = null;
function showGhost(li, beat, text) {
  const tr = T.tracks.get(li);
  if (!tr) return;
  if (!ghostEl) ghostEl = h('div', { class: 'tl-blk ghost' }, h('span', { class: 'tl-name' }));
  if (ghostEl.parentNode !== tr.content) tr.content.appendChild(ghostEl);
  ghostEl.style.left = ((beat - T.base) * T.view.ppb).toFixed(2) + 'px';
  ghostEl.style.width = Math.max(24, 2 * T.view.ppb).toFixed(2) + 'px';
  ghostEl.firstChild.textContent = text || '';
}
function hideGhost() { if (ghostEl) ghostEl.remove(); }

function placingGhost(li, beat) {
  const tr = T.tracks.get(li);
  if (!tr) return () => {};
  const el = h('div', { class: 'tl-blk placing', title: 'Placing the clip.' }, h('span', { class: 'tl-name', text: 'placing...' }));
  el.style.left = ((beat - T.base) * T.view.ppb).toFixed(2) + 'px';
  el.style.width = Math.max(40, T.view.ppb * 2).toFixed(2) + 'px';
  tr.content.appendChild(el);
  T.placing.add(el);
  T.el.empty.hidden = true;
  return () => { el.remove(); T.placing.delete(el); T.need.data = true; };
}

function onDragOver(e) {
  const types = e.dataTransfer ? [...e.dataTransfer.types] : [];
  if (!types.includes('text/x-stage-clip')) return;
  const lane = e.target.closest && e.target.closest('.tracklane');
  if (!lane) return;
  e.preventDefault();
  e.dataTransfer.dropEffect = 'copy';
  showGhost(Number(lane.dataset.l), sn(beatOfClient(e.clientX)), 'drop to place');
}

function onDrop(e) {
  hideGhost();
  if (!e.dataTransfer) return;
  const id = e.dataTransfer.getData('text/x-stage-clip');
  const lane = e.target.closest && e.target.closest('.tracklane');
  if (!id || !lane) return;
  e.preventDefault();
  placeClip(id, Number(lane.dataset.uid), sn(beatOfClient(e.clientX)));
}

// Wait until the structure (S.comp) satisfies `pred`: the panel refetches it when the server's revision moves.
const waiters = new Set();
on('structure', () => { for (const w of [...waiters]) w(); });
function waitStructure(pred, ms = 8000) {
  return new Promise((res, rej) => {
    let timer = null;
    const check = () => { if (pred()) { cleanup(); res(); } };
    const cleanup = () => { clearTimeout(timer); waiters.delete(check); };
    timer = setTimeout(() => { cleanup(); rej(new Error('the grid did not change in time')); }, ms);
    waiters.add(check);
    check();
  });
}

function findClipSlot(li, clipId) {
  const comp = S.comp;
  const order = [comp.deck, ...comp.decks.map((_, i) => i).filter((i) => i !== comp.deck)];
  for (const di of order) {
    for (const [k, s] of Object.entries(comp.decks[di].slots)) if (Number(k.split(':')[0]) === li && s.clip.id === clipId) return s;
  }
  return null;
}
function firstEmpty(deck, li) {
  for (let c = 0; c < deck.columns; c++) if (!deck.slots[slotKey(li, c)]) return c;
  return -1;
}

// The uid of a grid slot of this layer that holds the clip. If there is none, the clip goes into the first empty cell of
// the layer in the current deck (a column is added first when the layer has no empty cell).
async function ensureSlot(layerUid, clipId, g) {
  let li = layerIndexOf(layerUid);
  if (li < 0) throw new Error('that layer is gone');
  const found = findClipSlot(li, clipId);
  if (found) return found.uid;
  const deck = S.comp.deck;
  for (let i = 0; i < 5; i++) {
    li = layerIndexOf(layerUid);
    if (li < 0) throw new Error('that layer is gone');
    let col = firstEmpty(S.comp.decks[deck], li);
    if (col < 0) {
      const want = S.comp.decks[deck].columns + 1;
      cmd({ cmd: 'column_add', deck, g });
      await waitStructure(() => S.comp.decks[deck].columns >= want);
      li = layerIndexOf(layerUid);
      col = firstEmpty(S.comp.decks[deck], li);
      if (col < 0) continue;
    }
    cmd({ cmd: 'slot_from_library', deck, layer: li, column: col, clip_id: clipId, only_empty: true, g });
    const at = () => { const l2 = layerIndexOf(layerUid); return l2 >= 0 ? S.comp.decks[deck].slots[slotKey(l2, col)] : null; };
    await waitStructure(() => !!at());
    const s = at();
    if (s.clip.id === clipId) return s.uid;                 // else another panel filled that cell first: take the next one
  }
  throw new Error('no free cell');
}

// One after the other: a second clip dropped quickly must see the cell the first one took.
let placing = Promise.resolve();
function placeClip(clipId, layerUid, beat) {
  const li = layerIndexOf(layerUid);
  if (li < 0) return;
  const remove = placingGhost(li, beat);
  placing = placing.then(() => placeOne(clipId, layerUid, beat, remove));
}

async function placeOne(clipId, layerUid, beat, remove) {
  const g = newGesture();
  try {
    const uid = await ensureSlot(layerUid, clipId, g);
    const hit = slotIndex().get(uid) || (T.slotRev = -2, slotIndex().get(uid));
    const len = hit ? hit.slot.clip.beats : 4;
    const c = { cmd: 'tl_add', kind: 'block', layer: layerUid, slot: uid, start: beat, length: len, g };
    if (snapBeats() && aligned(len, snapBeats())) c.snap = snapBeats();
    sendEdit(c);
  } catch (err) { pushNotice('Could not place the clip: ' + err.message); }
  finally { setTimeout(remove, 120); }
}

// ---------------------------------------------------------------- removing and copying
function removeIds(ids) {
  const g = newGesture();
  for (const id of ids) {
    cmd({ cmd: 'tl_remove', id, g });
    const it = T.byId.get(id);
    if (it) {
      const k = id[0];
      if (k === 'b') T.arr.blocks = T.arr.blocks.filter((x) => x.id !== id);
      else if (k === 'c') T.arr.cues = T.arr.cues.filter((x) => x.id !== id);
      else if (k === 'm') T.arr.markers = T.arr.markers.filter((x) => x.id !== id);
      else if (k === 's') T.arr.sections = T.arr.sections.filter((x) => x.id !== id);
      else if (k === 'p' && T.arr.lanes[it.path]) T.arr.lanes[it.path] = T.arr.lanes[it.path].filter((x) => x.id !== id);
      const el = T.itemEls.get(id);
      if (el) { el.remove(); T.itemEls.delete(id); }
    }
  }
  T.sel.clear();
  indexData();
  T.need.data = true;
  T.need.rows = true;
  verifySoon();
}

function duplicateSelection() {
  const g = newGesture();
  let n = 0;
  for (const id of T.sel) {
    const b = T.byId.get(id);
    if (!b || id[0] !== 'b') continue;
    const c = { cmd: 'tl_add', kind: 'block', layer: b.layer, start: round6(b.start + b.length), length: b.length, g };
    if (b.slot !== null && b.slot !== undefined) c.slot = b.slot; else c.clip = b.clip;
    if (b.transition) c.transition = b.transition;
    cmd(c);
    n += 1;
  }
  if (n) verifySoon();
}

// ---------------------------------------------------------------- keyboard (called first by main.js)
export function timelineKey(e) {
  const k = e.key;
  if (!e.ctrlKey && !e.metaKey && (k === 'g' || k === 'G')) { setView(T.mode === 'grid' ? 'timeline' : 'grid'); return true; }
  if (!e.ctrlKey && !e.metaKey && (k === 'm' || k === 'M')) { setView(T.mode === 'mapping' ? 'grid' : 'mapping'); return true; }
  if (!T.shown) return false;
  if (e.ctrlKey) {
    if (k === 'z' || k === 'Z') { sendEdit({ cmd: e.shiftKey ? 'tl_redo' : 'tl_undo' }); return true; }
    if (k === 'y' || k === 'Y') { sendEdit({ cmd: 'tl_redo' }); return true; }
    if (k === 'd' || k === 'D') { duplicateSelection(); return true; }
    return false;                                       // copy and paste of grid cells are not for the timeline
  }
  if (k === 'p' || k === 'P') { cmd({ cmd: T.live && T.live.playing ? 'tl_stop' : 'tl_play' }); return true; }
  if (k === 'Delete' || k === 'Backspace') { if (T.sel.size) removeIds([...T.sel]); return true; }
  if (k === 'Escape') {
    if (T.drag) { cancelDrag(); return true; }
    if (T.sel.size || T.range) { T.sel.clear(); T.range = null; paintSel(); T.need.view = true; return true; }
    return false;
  }
  if (k === '+' || k === '=') { zoomTo(T.view.ppb * 2); return true; }
  if (k === '-' || k === '_') { zoomTo(T.view.ppb / 2); return true; }
  return false;
}
