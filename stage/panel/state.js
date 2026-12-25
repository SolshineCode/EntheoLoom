// Shared state, the polling loop and small lookups over the structure.
import { getJson, sender, cmd, HttpError, BULK_TIMEOUT_MS, adjustMode } from './api.js';
import { computePollDelay, isConnectionStale, PHONE_DEFAULT_HZ } from './phone_logic.js';

export const S = {
  meta: null, comp: null, rev: -1, live: null, values: {},
  adjust: adjustMode,             // {next: bool}: ADJUST LIVE | NEXT (the same object api.js reads when it sends)
  next: { layers: [], slots: [] }, valuesNext: {}, pending: 0,       // the NEXT side: the structure's `next` section, values_next, adjust.pending
  sel: { layer: 0, cell: null }, selAt: 0,
  ui: { unit: 'bar', trKind: 'layer', trBeats: 1 },
  armed: null,                    // a library clip tapped and waiting for a cell: {id, name}
  multi: new Set(),               // cells picked with Shift-tap: 'deck:layer:column'
  cellClip: null,                 // the copied cell: {snap, full, name}
  fxClip: null,                   // the copied effect: {fx, label}
  edit: null,                     // a name being edited in place: {kind: 'layer' | 'deck', id, text, fresh}
  conn: { ok: true, fails: 0, denied: false, stale: false, lastOkAt: 0, retryMs: 0 },      // denied: the server answers 403 (it was restarted, this page's token is dead)
  telemetry: { phoneMode: false, rateHz: PHONE_DEFAULT_HZ },
  localErrors: [], shows: [],
};

const handlers = {};
export function on(ev, fn) { (handlers[ev] = handlers[ev] || []).push(fn); }
export function emit(ev, data) { for (const fn of handlers[ev] || []) { try { fn(data); } catch (e) { console.warn('handler', ev, e); } } }

// Fallbacks for controls the registry does not list (the model's own banks); /api/meta may override with meta.params.
const FALLBACK_PARAMS = {
  comp: [['master', 0, 1, 1], ['crossfade', 0, 1, 0], ...Array.from({ length: 8 }, (_, i) => ['macro' + i, 0, 1, 0]),
    // the room look (stage/mapping/room.py CONTROLS)
    ['room_on', 0, 1, 0],
    ['room_kind', 0, 10, 0],
    ['room_strength', 0, 2, 1],
    ['room_speed', -1, 1, 0.24],
    ['room_size', 10, 300, 57],
    ['room_width', 0.05, 1, 0.42],
    ['room_fine', 0, 1, 0.65],
    ['room_wave', 0, 1, 0.5],
    ['room_hue', 0, 1, 0],
    ['room_range', 0, 1, 0.6],
    ['room_film', 0, 1, 0],
    ['room_edge', 0, 1, 0.7],
    ['room_music', 0, 1, 0.3],
    ['room_from', 0, 1, 0.5],
    ['room_count', 1, 28, 24],
    ['room_blink', 0, 1, 0.4],
    ['room_watch', 0, 1, 0],
    ['room_x', 0, 1, 0.5],
    ['room_y', 0, 1, 0.5],
    ['room_things', 0, 1, 0],
    ['room_tint', 0, 1, 0.67],
    ['room_walls', 0, 1, 0.3],
    ['room_block', 0.015, 0.15, 0.024],
    ['room_depth', 0, 0.3, 0.09],
    ['room_gap', 0, 0.4, 0.09],
    ['room_metal', 0, 1, 0],
    ['room_light_x', -1, 1, 0.8],
    ['room_light_y', -1, 1, 0.55],
    ['room_light2', 0, 1, 0.4],
    ['room_shape', 0, 3, 0],
    ['room_big', 0.1, 1.2, 0.34],
    ['room_px', -1, 1, 0.2],
    ['room_py', -1, 1, 0],
    ['room_stand', 0, 1, 0.5],
    ['room_colours', 0, 1, 0],
    ['room_turn', -1, 1, 0.45],
    ['room_rise_s', 0.5, 30, 6],
    ['room_rise_hold', 0, 60, 4],
    ['room_rise_again', 0, 1, 0],
    ['room_ripple', 0, 1, 0.35],
    ['room_seen', 0, 1, 0],
    ['room_vx', -1.5, 1.5, 0],
    ['room_vy', -1.5, 1.5, 0],
    ['room_vz', -2, 0.9, 0],
    ['room_sway', 0, 1, 0.5],
    ['room_plants', 0, 1, 0.8],
    ['room_cloth_light', 0, 4, 0],
    ['room_rest_light', 0, 4, 0],
    ['room_mix', 0, 1, 1],
    ['room_near', 0, 2, 0.8],
    ['room_far', 0, 2, 1],
    ['room_pass', 0, 1, 0.6],
    ['room_pass_bars', 1, 32, 4],
    ['room_dash', 0, 1, 0.6],
    ['room_pattern', 0, 5, 0],
    ['room_act', 0, 1, 0.7],
    ['room_sweep', 0, 1, 0.5],
    ['room_sweep_at', 0, 1, 0.5],
    ['room_lift', 0, 1, 0.8],
    ['room_true', 0, 1, 0.5],
    ['room_front', -1, 1, 0],
    ['room_across', 0, 1, 0],
    ['room_hands', 0, 2, 0],
    ['room_hand_big', 0.1, 1.2, 0.56],
    ['room_hand_reach', 0, 1, 0.14],
    ['room_hand_apart', 0, 1, 0.32],
    ['room_hand_y', -1, 1, 0],
    ['room_hand_turn', 0, 1, 0],
    ['room_hand_life', 0, 1, 0.6],
    ['room_hand_skin', 0, 2, 0],
    ['room_play', 0, 1, 0],
    ['room_play_life', 0, 1, 0.5],
    ['room_play_dark', 0, 1, 0.5],
    ['room_play_knock', 0, 1, 1],
    ['room_play_stroke', 0, 1, 1],
    ['room_play_drum', 0, 1, 0.7],
    ['room_play_press', 0, 1, 0.6],
    ['room_play_pinch', 0, 1, 0.6],
    ['room_play_draw', 0, 1, 0.5],
    ['room_play_hold', 0, 1, 0.5],
    ['room_play_throw', 0, 1, 0.4],
    ['fairy_on', 0, 1, 0],
    ['fairy_count', 1, 7, 3],
    ['fairy_shy', 0, 1, 0.5],
    ['fairy_size', 28, 260, 130],
    ['fairy_light', 0, 2, 1],
    ['fairy_colour', 0, 1, 0],
    ['fairy_look', 0, 2, 0],
    ['fairy_music', 0, 1, 0.5],
    ['fairy_edge', 0, 16, 2],
    ['fairy_front', 0, 1, 0.25]],
  layer: [['opacity', 0, 1, 1]],
  clip: [['speed', -4, 4, 1], ['scrub', 0, 1, 0, 'wrap'], ['opacity', 0, 1, 1], ['scale', 0.1, 4, 1], ['x', -1, 1, 0], ['y', -1, 1, 0], ['rotate', 0, 1, 0, 'wrap']],
};
export function paramInfo(group, name) {
  const fromMeta = S.meta && S.meta.params && S.meta.params[group];
  if (Array.isArray(fromMeta)) { const p = fromMeta.find((x) => x.name === name); if (p) return p; }
  const f = FALLBACK_PARAMS[group].find((x) => x[0] === name);
  return f ? { name, lo: f[1], hi: f[2], default: f[3], kind: 'float', wrap: f[4] === 'wrap' } : { name, lo: 0, hi: 1, default: 0, kind: 'float', wrap: false };
}
export function paramList(group) {
  return FALLBACK_PARAMS[group].map((f) => paramInfo(group, f[0]));
}

const LABELS = {
  now: 'Now', beat: 'Next beat', bar: 'Next bar', '4bars': '4 bars', phrase: 'Phrase',
  tempo: 'Follow tempo', half: 'Half time', double: 'Double time', free: 'Free speed',
  forward: 'Forward', backward: 'Backward', bounce: 'Bounce', a: 'A', b: 'B', both: 'Both',
  kick: 'Kick', snare: 'Snare', hat: 'Hat', onset: 'Any hit', bar_: 'Bar',
  jump: 'Jump', restart: 'Restart', reverse: 'Reverse', random: 'Random spot',
};
const FALL = {
  units: ['now', 'beat', 'bar', '4bars', 'phrase'], transitions: ['cut', 'fade', 'iris', 'aperture', 'dive', 'morph', 'soup', 'morph3d', 'melt3d', 'unfold3d', 'evert3d', 'hollow3d', 'flat3d', 'pivot3d', 'nest3d', 'smoke3d', 'mercury3d', 'blocks'],
  syncs: ['tempo', 'half', 'double', 'free'], directions: ['forward', 'backward', 'bounce'], sides: ['a', 'b', 'both'],
  action_on: ['kick', 'snare', 'hat', 'onset', 'beat', 'bar'], action_do: ['jump', 'restart', 'reverse', 'random'],
};
// The option lists come from /api/meta; the fallbacks only matter before it has loaded.
function pairs(key, labels) {
  const m = S.meta && Array.isArray(S.meta[key]) && S.meta[key].length ? S.meta[key] : FALL[key];
  return m.map((v) => [v, (labels && labels[v]) || LABELS[v] || (v[0].toUpperCase() + v.slice(1))]);
}
const ON_LABELS = { beat: 'Beat', bar: 'Bar' };
// the four launch units added to the engine's list (`half` is also a sync word, 'Half time', so the units get their own words)
const UNIT_LABELS = { quarter: '1/4 bar', half: '1/2 bar', '2bars': '2 bars', '8bars': '8 bars' };
export const LISTS = {
  get units() { return pairs('units', UNIT_LABELS); },
  get transitions() { return (S.meta && Array.isArray(S.meta.transitions) && S.meta.transitions.length ? S.meta.transitions : FALL.transitions); },
  get syncs() { return pairs('syncs'); },
  get directions() { return pairs('directions'); },
  get sides() { return pairs('sides'); },
  get actionOn() { return pairs('action_on', ON_LABELS); },
  get actionDo() { return pairs('action_do'); },
};
export const TRANSITION_LABEL = { cut: 'Cut', fade: 'Fade', iris: 'Iris', aperture: 'Aperture', dive: 'Dive', morph: 'Morph', soup: 'Soup', morph3d: '3D morph', melt3d: '3D melt', unfold3d: '3D unfold', evert3d: '3D evert', hollow3d: '3D hollow flip', flat3d: '3D flatten', pivot3d: '3D pivot', nest3d: '3D nested', smoke3d: '3D smoke', mercury3d: '3D mercury', blocks: 'Brick wall' };
export const limit = (key, fallback) => (S.meta && S.meta.limits && S.meta.limits[key]) || fallback;

export const slotKey = (layer, col) => layer + ':' + col;
export function slotAt(deck, layer, col) {
  const d = S.comp && S.comp.decks[deck];
  return d ? (d.slots[slotKey(layer, col)] || null) : null;
}
export function selectedSlot() {
  const c = S.sel.cell;
  return c ? slotAt(c[0], c[1], c[2]) : null;
}

// ---------------------------------------------------------------- ADJUST: LIVE | NEXT
// In NEXT a layer or a clip that has a pending copy is read from the copy (the structure's `next` section).
export function layerView(i) {
  const l = S.comp && S.comp.layers[i];
  if (!l || !S.adjust.next) return l || null;
  const p = S.next.layers.find((e) => e.uid === l.uid);
  return p ? Object.assign({}, l, { blend: p.blend, transition: p.transition, selection: p.selection, effects: p.effects, params: p.params },
    'autopilot' in p ? { ignore_column: p.ignore_column, fader_start: p.fader_start, autopilot: p.autopilot } : {}) : l;      // the layer options are staged too
}
export function slotView(deck, layer, col) {
  const s = slotAt(deck, layer, col);
  if (!s || !S.adjust.next) return s;
  const p = S.next.slots.find((e) => e.uid === s.uid);
  return p ? p.slot : s;
}
const isPlayingCell = (c) => { const t = S.live && S.live.transport; const p = t && t.playing && t.playing[String(c[1])]; return !!p && Array.isArray(p.cell) && p.cell[0] === c[0] && p.cell[1] === c[2]; };
// A cue the co-pilot made is a proposal, not the person's choice: [layer, column] pairs of the idea shown in PREVIEW.
function copilotCued(layer, q) {
  const p = S.live && S.live.copilot && S.live.copilot.on ? S.live.copilot.proposal : null;
  return !!p && p.state === 'cued' && Array.isArray(p.cells) && p.cells.some((x) => Array.isArray(x) && x[0] === layer && x[1] === q[1]);
}
// The cell the Clip panel shows: LIVE, the selected cell. NEXT, the CUED clip of the selected layer (the selected cell
// when nothing is cued there, or when it is an empty cell the person is about to fill). Only the person's own cue moves it:
// an idea of the co-pilot never retargets the panel (a field being typed in or a slider being dragged would change owner).
export function viewCell() {
  const c = S.sel.cell;
  if (!S.adjust.next) return c;
  const t = S.live && S.live.transport;
  const q = t && t.cued && S.sel.layer !== null ? t.cued[String(S.sel.layer)] : null;
  if (!q || copilotCued(S.sel.layer, q)) return c;
  if (c && c[1] === S.sel.layer && !slotAt(c[0], c[1], c[2])) return c;
  return [q[0], S.sel.layer, q[1]];
}
export function viewSlot() {
  const c = viewCell();
  return c ? slotView(c[0], c[1], c[2]) : null;
}
export const sameCellAs = (a, b) => (!a && !b) || (!!a && !!b && a[0] === b[0] && a[1] === b[1] && a[2] === b[2]);
export function setAdjust(next) {
  next = !!next;
  if (S.adjust.next === next) return;
  S.adjust.next = next;
  document.body.classList.toggle('adj-next', next);
  document.body.classList.toggle('adj-live', !next);
  emit('adjust', next);
}
// A refused-on-NEXT action says why instead of sending a command that the back end would refuse. True when it was stopped.
export function refuseOnNext(what) {
  if (!S.adjust.next) return false;
  pushNotice('Switch ADJUST to LIVE to ' + what + '. NEXT only changes what is cued.', true);
  return true;
}
// Filling a cell whose clip is playing is refused on NEXT.
export function refuseFill(deck, layer, col) {
  if (!S.adjust.next || !isPlayingCell([deck, layer, col])) return false;
  return refuseOnNext('replace a clip that is playing');
}

// Resolve a control path to its {base, drivers} entry in the structure.
export function bankOf(path) {
  const comp = S.comp;
  if (!comp) return null;
  const p = path.split('/');
  if (p[0] === 'comp' && p[1] === 'fx') {                 // the composition's effect chain: comp/fx/<i>/<ctl> and comp/fx/<i>/sel/<ctl>
    const e = (comp.effects || [])[+p[2]];
    if (!e) return null;
    return p[3] === 'sel' ? (e.selection ? e.selection.params[p[4]] || null : null) : (e.params ? e.params[p[3]] || null : null);
  }
  if (p[0] === 'comp') return comp.params[p[1]] || null;
  let owner, rest;
  if (p[0] === 'layer') { owner = layerView(+p[1]); rest = p.slice(2); }
  else if (p[0] === 'clip') { owner = slotView(+p[1], +p[2], +p[3]); rest = p.slice(4); }
  else return null;
  if (!owner) return null;
  if (rest[0] === 'motion') return owner.motion && owner.motion.params ? owner.motion.params[rest[1]] || null : null;
  if (rest[0] === 'gen') return owner.gen ? owner.gen[rest[1]] || null : null;       // a generator slot's own controls
  if (rest[0] === 'fx') {
    owner = owner.effects[+rest[1]];
    rest = rest.slice(2);
    if (!owner) return null;
  }
  if (rest[0] === 'sel') return owner.selection ? owner.selection.params[rest[1]] || null : null;
  return owner.params ? owner.params[rest[0]] || null : null;
}

// The value a control shows: the live packet's base value when it has one (plain `set` commands no longer change the
// structure revision, so the structure's copy can be stale), else the structure's.
export function baseOf(path) {
  const src = S.adjust.next ? S.valuesNext : S.values;
  const v = src && src[path];
  if (typeof v === 'number') return v;
  const b = bankOf(path);
  return b ? b.base : undefined;
}

// What a control path points at, for an editor that must notice when its target moved: null when the path is gone,
// else {fx: effect type or null}. An effect is identified by its position and its type together.
export function describePath(path) {
  if (!bankOf(path)) return null;
  const p = path.split('/');
  let owner = null, rest = null;
  if (p[0] === 'layer') { owner = layerView(+p[1]); rest = p.slice(2); }
  else if (p[0] === 'clip') { owner = slotView(+p[1], +p[2], +p[3]); rest = p.slice(4); }
  // who owns the control: a layer or a clip slot is told apart by its uid, so a layer that shifted into this index is another owner
  const who = p[0] === 'layer' ? 'layer' + (owner && owner.uid) : p[0] === 'clip' ? 'slot' + (owner && owner.uid) + ':' + (owner && owner.clip && owner.clip.id) : 'comp';
  if (owner && rest && rest[0] === 'fx') { const e = owner.effects[+rest[1]]; return e ? { fx: e.type, owner: who } : null; }
  if (p[0] === 'comp' && p[1] === 'fx') { const e = (S.comp.effects || [])[+p[2]]; return e ? { fx: e.type, owner: who } : null; }
  return { fx: null, owner: who };
}

export function select(layer, cell) {
  S.sel = { layer, cell };
  S.selAt = performance.now();
  cmd({ cmd: 'select', layer, cell });
  emit('selection', S.sel);
}
// select is a partial update on the server: only the layer is sent, the selected clip stays.
export function selectLayer(layer) {
  S.sel = { layer, cell: S.sel.cell };
  S.selAt = performance.now();
  cmd({ cmd: 'select', layer });
  emit('selection', S.sel);
}

let localN = 0;
function pushLocal(entry) {
  localN += 1;
  S.localErrors.push(Object.assign({ id: 'local' + localN }, entry));
  if (S.localErrors.length > 16) S.localErrors.splice(0, S.localErrors.length - 16);
  emit('errors');
}
export function pushError(cmdName, message) { pushLocal({ cmd: cmdName, error: message }); }
// A plain message toast (no command name).
export function pushNotice(text, info = false, sticky = false) { pushLocal({ cmd: '', error: '', text, info, sticky }); }      // sticky: stays until dismissed

// An effect layer is explicit: the layer's `fx_layer` flag (its grid row is inert, its effects act on everything below).
export const isFxLayer = (l) => !!(S.comp && S.comp.layers[l] && S.comp.layers[l].fx_layer === true);

// ---------------------------------------------------------------- polling
let polling = false;
let structBusy = false;
let parked = false;
let pollTimer = null;
let tickInFlight = false;
let tickQueued = false;

function scheduleNow() {
  if (!polling) return;
  parked = false;
  if (pollTimer !== null) { clearTimeout(pollTimer); pollTimer = null; }
  if (tickInFlight) { tickQueued = true; return; }
  tick();
}

export function setTelemetryConfig({ phoneMode, rateHz } = {}) {
  if (typeof phoneMode === 'boolean') S.telemetry.phoneMode = phoneMode;
  if (typeof rateHz === 'number' && Number.isFinite(rateHz)) S.telemetry.rateHz = Math.min(15, Math.max(1, Math.round(rateHz)));
  if (polling && (pollTimer !== null || tickInFlight)) scheduleNow();
}

export function retryNow() {
  scheduleNow();
}

function adoptStructure(r) {
  if (r.unchanged) return;
  S.comp = r.comp;
  S.next = r.next && Array.isArray(r.next.layers) && Array.isArray(r.next.slots) ? r.next : { layers: [], slots: [] };
  S.rev = r.revision;
  S.shows = (r.meta && Array.isArray(r.meta.shows)) ? r.meta.shows : [];
  emit('structure', S.comp);
}

async function loadStructure(pre) {
  if (structBusy) return;
  structBusy = true;
  try { adoptStructure(pre || await getJson('/api/structure?rev=' + S.rev, BULK_TIMEOUT_MS)); } finally { structBusy = false; }
}

// A promise that never rejects (so a request that is not awaited yet cannot raise an unhandled rejection): {v} or {e}.
const settle = (p) => p.then((v) => ({ v }), (e) => ({ e }));
const got = (r) => { if (r.e) throw r.e; return r.v; };

function adoptSelection(live) {
  const s = live.selected;
  if (!s || performance.now() - S.selAt < 1500) return;
  const same = s.layer === S.sel.layer && JSON.stringify(s.cell) === JSON.stringify(S.sel.cell);
  if (!same) { S.sel = { layer: s.layer, cell: s.cell }; emit('selection', S.sel); }
}

async function tick() {
  if (!polling || tickInFlight) return;
  pollTimer = null;
  if (document.hidden && !S.telemetry.phoneMode) { parked = true; return; }      // desktop parks while hidden; phone drops to a low rate
  tickInFlight = true;
  tickQueued = false;
  const t0 = performance.now();
  let delay = computePollDelay({ phoneMode: S.telemetry.phoneMode, rateHz: S.telemetry.rateHz, hidden: document.hidden, fails: 0, denied: false });
  try {
    // The first round: meta, live and the structure are asked for together (they used to follow each other, three round trips
    // before the first picture), and each gets the long timeout, because a busy machine answers slowly at the start.
    // Back after an outage: it may be another engine (Stage restarted) whose revision numbers mean nothing here, so meta and
    // the whole structure are asked for again.
    const lost = !S.conn.ok;
    const first = !S.meta || S.live === null || lost;
    const pm = !S.meta || lost ? settle(getJson('/api/meta', BULK_TIMEOUT_MS)) : null;
    const ps = S.rev < 0 || lost ? settle(getJson('/api/structure?rev=-1', BULK_TIMEOUT_MS)) : null;
    const pl = settle(getJson('/api/live', first ? BULK_TIMEOUT_MS : undefined));
    if (pm) { S.meta = got(await pm); emit('meta'); }
    const live = got(await pl);
    if (ps) await loadStructure(got(await ps));
    S.live = live;
    S.values = (live.values && typeof live.values === 'object') ? live.values : {};
    S.valuesNext = (live.values_next && typeof live.values_next === 'object') ? live.values_next : S.values;
    S.pending = live.adjust && Number.isFinite(live.adjust.pending) ? live.adjust.pending : 0;
    if (live.revision !== S.rev) await loadStructure();
    const now = performance.now();
    const wasBad = !S.conn.ok || S.conn.fails > 0 || S.conn.stale || S.conn.denied;
    S.conn = { ok: true, fails: 0, denied: false, stale: false, lastOkAt: now, retryMs: 0 };
    if (wasBad) emit('conn');
    adoptSelection(live);
    emit('live', live);
    delay = Math.max(0, delay - (performance.now() - t0));
  } catch (err) {
    S.conn.fails += 1;
    const denied = err instanceof HttpError && err.status === 403;
    delay = computePollDelay({ phoneMode: S.telemetry.phoneMode, rateHz: S.telemetry.rateHz, hidden: document.hidden, fails: S.conn.fails, denied });
    S.conn.retryMs = delay;
    const nextOk = S.conn.ok && S.conn.fails < 2 && !denied;
    const nextStale = isConnectionStale({ ok: nextOk, fails: S.conn.fails, lastOkAt: S.conn.lastOkAt, now: performance.now(), intervalMs: delay });
    if (nextOk !== S.conn.ok || denied !== S.conn.denied || nextStale !== S.conn.stale || S.telemetry.phoneMode) {
      S.conn.ok = nextOk;
      S.conn.denied = denied;
      S.conn.stale = nextStale;
      emit('conn');
    }
  } finally {
    tickInFlight = false;
  }
  if (!polling) return;
  if (pollTimer !== null) { clearTimeout(pollTimer); pollTimer = null; }
  if (document.hidden && !S.telemetry.phoneMode) { parked = true; tickQueued = false; }
  else if (tickQueued) { tickQueued = false; pollTimer = setTimeout(tick, 0); }
  else pollTimer = setTimeout(tick, delay);
}

export function startPolling() {
  if (polling) return;
  polling = true;
  sender.onResult = (ok, info) => {
    if (!ok && info instanceof HttpError) pushError('request', String(info.message));
  };
  sender.onNotice = pushNotice;
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && (parked || S.telemetry.phoneMode)) scheduleNow();
  });
  tick();
}

// The transition chosen in the middle bar, as the optional `transition` field of go / launch_cell.
export function uiTransition() {
  if (S.ui.trKind === 'layer') return undefined;
  return { kind: S.ui.trKind, beats: Number(S.ui.trBeats) };
}
export function withTransition(c) {
  const t = uiTransition();
  if (t) c.transition = t;
  return c;
}
