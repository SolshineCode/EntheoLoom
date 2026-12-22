// Copy, paste, move, swap and clear for cells and effects, built only from commands the model already has:
// `slot_set` (the clip), `slot_opts` (name, sync, direction, actions), `set` (a control's value), `driver_add`,
// `fx_add` / `fx_set` / `fx_select`, `slot_motion`, `slot_clear`.
//
// A copy made with settings is a replay: the structure is read, and the same edits are sent to the target as one batch
// (the sender splits it at 64 commands, in order). What a replay cannot carry: a driver's running state (a step
// sequencer starts from its first step), the playing / cued state, and the clip's identity (the copy is a new clip
// slot). Each replayed edit is its own undo step, except that the clip, its options and its effects share the slot's.
import { cmd, getJson, BULK_TIMEOUT_MS } from './api.js';
import { S, slotKey, select, pushNotice, emit, limit } from './state.js';
import { runBinders, clone, plural } from './ui.js';
import { textCopy } from './text_panel.js';

const same = (a, b) => Math.abs(a - b) < 1e-9;

// The default of one control, from the registries, so a control still at its default needs no `set`.
function defaultOf(kind, type, name) {
  const m = S.meta || {};
  let list = null;
  if (kind === 'fx') list = m.effects && m.effects[type] && m.effects[type].params;
  else if (kind === 'sel') list = m.selections && m.selections[type] && m.selections[type].params;
  else if (kind === 'motion') list = m.motions && m.motions[type] && m.motions[type].params;
  else if (kind === 'gen') list = m.generators && m.generators[type] && m.generators[type].params;
  else if (kind === 'clip') list = [{ name: 'speed', default: 1 }, { name: 'scrub', default: 0 }, { name: 'opacity', default: 1 },
    { name: 'scale', default: 1 }, { name: 'x', default: 0 }, { name: 'y', default: 0 }, { name: 'rotate', default: 0 }];
  const p = Array.isArray(list) ? list.find((q) => q.name === name) : null;
  return p ? p.default : undefined;
}

// `set` for every control that is not at its default, then `driver_add` for every driver it carries.
function bankCmds(prefix, params, kind, type) {
  const out = [];
  for (const [name, b] of Object.entries(params || {})) {
    const def = defaultOf(kind, type, name);
    if (typeof b.base === 'number' && !(typeof def === 'number' && same(b.base, def))) out.push({ cmd: 'set', path: prefix + '/' + name, value: b.base });
    for (const spec of b.drivers || []) out.push({ cmd: 'driver_add', path: prefix + '/' + name, spec: clone(spec) });
  }
  return out;
}

// The commands that make an effect appear at `index` of `target` ("layer/2" or "clip/0/1/3"), settings included.
export function fxCmds(target, fx, index) {
  const out = [{ cmd: 'fx_add', target, type: fx.type }];
  const at = target + '/fx/' + index;
  if (fx.enabled === false) out.push({ cmd: 'fx_set', target, index, enabled: false });
  const sel = fx.selection || { kind: 'all', params: {} };
  if (sel.kind && sel.kind !== 'all') out.push({ cmd: 'fx_select', target, index, kind: sel.kind });
  out.push(...bankCmds(at, fx.params, 'fx', fx.type));
  if (sel.kind && sel.kind !== 'all') out.push(...bankCmds(at + '/sel', sel.params, 'sel', sel.kind));
  return out;
}

// ---------------------------------------------------------------- reading what to copy
// A plain `set` (a fader) does not change the structure, so the structure text can trail the faders. A copy therefore asks
// for a fresh structure and then lays the live packet's values over it (the live packet always has the selected layer's and
// clip's controls). An unreachable server falls back to what the panel already has.
async function freshComp() {
  try {
    const r = await getJson('/api/structure?rev=-1', BULK_TIMEOUT_MS);
    if (r && r.comp) return r.comp;
  } catch { /* use the structure we have */ }
  return S.comp;
}
function lay(prefix, bank) {
  for (const [name, b] of Object.entries(bank || {})) {
    const v = S.values && S.values[prefix + '/' + name];
    if (typeof v === 'number') b.base = v;
  }
}
function layFx(prefix, effects) {
  (effects || []).forEach((fx, j) => { lay(prefix + '/fx/' + j, fx.params); lay(prefix + '/fx/' + j + '/sel', fx.selection && fx.selection.params); });
}

export async function cellSnap(deck, l, c) {
  const comp = await freshComp();
  const s = comp && comp.decks[deck] && comp.decks[deck].slots[slotKey(l, c)];
  if (!s) return null;
  const snap = clone(s), base = 'clip/' + deck + '/' + l + '/' + c;
  lay(base, snap.params);
  layFx(base, snap.effects);
  if (snap.motion) lay(base + '/motion', snap.motion.params);
  return snap;
}

// The effect at `index` of `target`, with its current values.
export async function fxSnap(target, index) {
  const comp = await freshComp();
  const p = target.split('/').map(Number);
  const owner = target.startsWith('layer/') ? comp.layers[p[1]] : comp.decks[p[1]] && comp.decks[p[1]].slots[slotKey(p[2], p[3])];
  const fx = owner && owner.effects[index];
  if (!fx) return null;
  const snap = clone(fx), at = target + '/fx/' + index;
  lay(at, snap.params);
  lay(at + '/sel', snap.selection && snap.selection.params);
  return snap;
}

// ---------------------------------------------------------------- cells
// full: the clip with its name, options, controls, effects and Sound. Otherwise the clip alone, as a library drop would be.
export function slotCmds(deck, l, c, snap, full) {
  const out = [{ cmd: 'slot_set', deck, layer: l, column: c, clip: clone(snap.clip) }];
  if (!full) return out;
  const at = { deck, layer: l, column: c };
  out.push(Object.assign({ cmd: 'slot_opts' }, at, { name: snap.name, sync: snap.sync, direction: snap.direction, actions: clone(snap.actions || []) }));
  const base = 'clip/' + deck + '/' + l + '/' + c;
  out.push(...bankCmds(base, snap.params, 'clip'));
  const words = textCopy(at, snap);                   // a text cell: its words and its look
  if (words.length) out.push(...words, ...bankCmds(base + '/gen', snap.gen, 'gen', 'text'));
  if (snap.motion && snap.motion.kind && snap.motion.kind !== 'none') {
    out.push(Object.assign({ cmd: 'slot_motion', kind: snap.motion.kind }, at));
    out.push(...bankCmds(base + '/motion', snap.motion.params, 'motion', snap.motion.kind));
  }
  (snap.effects || []).forEach((fx, j) => out.push(...fxCmds(base, fx, j)));
  return out;
}

const send = (list) => { for (const c of list) cmd(c); };
export const cellKey = (d, l, c) => d + ':' + l + ':' + c;

export function selectedCells() {
  const cur = S.sel.cell;
  const keys = S.multi.size > 1 ? [...S.multi] : cur ? [cellKey(cur[0], cur[1], cur[2])] : [];
  return keys.map((k) => k.split(':').map(Number));
}

export async function copyCell(deck, l, c, full = true) {
  const snap = await cellSnap(deck, l, c);
  if (!snap) { pushNotice('That cell is empty: nothing to copy.'); return false; }
  S.cellClip = { snap, full, name: snap.name };
  pushNotice((full ? 'Copied "' : 'Copied the clip only: "') + snap.name + '". Select a cell and press Ctrl+V.', true);
  emit('ui');
  return true;
}

export function pasteInto(targets) {
  if (!S.cellClip) { pushNotice('Nothing copied yet. Select a clip and press Ctrl+C.'); return false; }
  if (!targets.length) { pushNotice('Select a cell to paste into.'); return false; }
  for (const [d, l, c] of targets) send(slotCmds(d, l, c, S.cellClip.snap, S.cellClip.full));
  const [d, l, c] = targets[targets.length - 1];
  select(l, [d, l, c]);
  return true;
}

// Move (or copy, with `copy`) the cell at `from` to `to`. The copy carries the settings; a move clears the source.
export async function moveCell(from, to, copy) {
  const snap = await cellSnap(...from);
  if (!snap) return false;
  if (from[0] === to[0] && from[1] === to[1] && from[2] === to[2]) return false;
  send(slotCmds(to[0], to[1], to[2], snap, true));
  if (!copy) cmd({ cmd: 'slot_clear', deck: from[0], layer: from[1], column: from[2] });
  select(to[1], [to[0], to[1], to[2]]);
  return true;
}

export async function swapCells(a, b) {
  const [sa, sb] = [await cellSnap(...a), await cellSnap(...b)];
  if (!sa || !sb) return false;
  send(slotCmds(a[0], a[1], a[2], sb, true));
  send(slotCmds(b[0], b[1], b[2], sa, true));
  select(b[1], [b[0], b[1], b[2]]);
  return true;
}

export function clearCells(list) {
  const filled = list.filter(([d, l, c]) => !!(S.comp && S.comp.decks[d] && S.comp.decks[d].slots[slotKey(l, c)]));
  for (const [d, l, c] of filled) cmd({ cmd: 'slot_clear', deck: d, layer: l, column: c });
  if (filled.length > 1) pushNotice('Cleared ' + plural(filled.length, 'cell') + '. Ctrl+Z brings them back one at a time.', true);
  clearMulti();
  return filled.length > 0;
}

// ---------------------------------------------------------------- Shift-tap multi-select
export function toggleMulti(deck, l, c) {
  const k = cellKey(deck, l, c);
  const first = !S.multi.size && !!S.sel.cell;
  if (first) S.multi.add(cellKey(...S.sel.cell));          // the selected cell is the first of the group
  if (!(first && S.multi.has(k))) { if (S.multi.has(k)) S.multi.delete(k); else S.multi.add(k); }
  emit('multi');
}
export function clearMulti() {
  if (!S.multi.size) return;
  S.multi.clear();
  emit('multi');
}

// ---------------------------------------------------------------- effects
export async function copyFx(target, index, label) {
  const fx = await fxSnap(target, index);
  if (!fx) { pushNotice('That effect is gone.'); return; }
  S.fxClip = { fx, label };
  pushNotice('Copied effect "' + label + '". Open a layer or a clip and press Paste effect.', true);
  runBinders(S.comp);
}

function ownerOf(target) {
  const p = target.split('/').map(Number);
  if (!S.comp) return null;
  return target.startsWith('layer/') ? S.comp.layers[p[1]] : S.comp.decks[p[1]] && S.comp.decks[p[1]].slots[slotKey(p[2], p[3])];
}

// Paste the copied effect at the end of `target`'s effects ("layer/2" or "clip/0/1/3").
export function pasteFx(target) {
  if (!S.fxClip) { pushNotice('No effect copied yet. Press Copy on an effect first.'); return false; }
  const owner = ownerOf(target);
  if (!owner) { pushNotice('Nothing to paste into.'); return false; }
  if (owner.effects.length >= limit('effects', 8)) { pushNotice('At most ' + limit('effects', 8) + ' effects here.'); return false; }
  send(fxCmds(target, S.fxClip.fx, owner.effects.length));
  return true;
}
