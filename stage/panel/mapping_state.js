// The Mapping view's shared state and small helpers: the last copy of GET /api/mapping, the local selection, the pieces
// of a drag that are drawn from the panel's own copy, and the one way a `surf` command is sent.
import { cmd, newGesture } from './api.js';

export const CORNER_WORDS = ['top left', 'top right', 'bottom right', 'bottom left'];
export const CORNER_SHORT = ['TL', 'TR', 'BR', 'BL'];

export const M = {
  shown: false,
  data: null,                // the last GET /api/mapping that was not "unchanged"
  rev: -1,                   // its revision
  live: null,                // the live packet's `mapping` key
  missing: false,            // the back end has no mapping (404)
  localSel: null, localSelAt: 0,
  corner: { i: 0, m: false },          // the point the arrow keys move
  local: new Map(),          // surface id -> {corners, mask, warp?}: what a drag in progress (or just finished) draws
  pendingPoly: null,         // {known: Set of ids, until}: a new surface that is to become a polygon as soon as it exists
  back: null,                // set by mapping_layers.js: takes the newest small picture of the program
  paint: () => {},           // set by mapping_view.js: draw the canvas
  side: () => {},            // set by mapping_view.js: bring the side cards up to date
};

export const out = () => {
  const d = M.data;
  if (!d || !Array.isArray(d.outputs) || !d.outputs.length) return null;
  return d.outputs[d.active] || d.outputs[0];
};
export const surfaces = () => { const o = out(); return o ? o.surfaces : []; };
export const limits = () => (M.data && M.data.limits) || {};

// A tap on a surface is shown at once; the engine's own answer takes over after a moment.
export function selId() {
  const o = out();
  const list = o ? o.surfaces : [];
  if (M.localSel !== null && performance.now() - M.localSelAt < 1500 && list.some((s) => s.id === M.localSel)) return M.localSel;
  return o && list.some((s) => s.id === o.sel) ? o.sel : (list.length ? list[0].id : null);
}
export const selected = () => { const id = selId(); return surfaces().find((s) => s.id === id) || null; };
export function select(id) {
  M.localSel = id; M.localSelAt = performance.now();
  M.corner = { i: 0, m: false };
  cmd({ cmd: 'surf', op: 'select', id });
  M.paint(); M.side();
}

// A surface as it is drawn: the panel's own copy of its points while a drag is running.
export function shown(s) {
  const l = M.local.get(s.id);
  return l ? Object.assign({}, s, { corners: l.corners, mask: l.mask }, l.warp ? { warp: l.warp } : null) : s;
}

export function surf(op, fields) { cmd(Object.assign({ cmd: 'surf', op }, fields || {})); }

// One gesture id per run of edits that is one undo step. A run continues while the same thing is edited within `gap` ms.
let run = { key: '', g: null, at: 0 };
export function gestureFor(key, gap = 800) {
  const now = performance.now();
  if (run.key !== key || now - run.at > gap || !run.g) run = { key, g: newGesture(), at: now };
  run.at = now;
  return run.g;
}

export const rgb = (c, a = 1) => 'rgba(' + c.map((v) => Math.round(Math.max(0, Math.min(1, v)) * 255)).join(',') + ',' + a + ')';
export const round = (v, n = 2) => Math.round(v * 10 ** n) / 10 ** n;
