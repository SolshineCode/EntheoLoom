// Pure logic for the mobile-first phone panel: mode detection, telemetry throttling,
// reconnect backoff, staleness detection, safe retry rules, 2D touch pad mapping,
// active 3D model lookup, and defensive Lean state formatting.
// Zero DOM dependencies so every function can be tested directly without a browser.

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

export const PHONE_DEFAULT_HZ = 4;
export const PHONE_MIN_HZ = 1;
export const PHONE_MAX_HZ = 15;
export const PHONE_HIDDEN_MIN_MS = 2000;

export const RETRY_SAFE_CMDS = new Set([
  'set', 'driver_update', 'layer_set', 'layer_select', 'fx_set', 'fx_select',
  'slot_opts', 'select', 'deck_select', 'deck_rename', 'bpm', 'settings',
]);

export const PERFORMANCE_CMDS = new Set([
  'go', 'launch_cell', 'cue_column', 'cue_cell', 'cue_only', 'uncue',
  'cancel', 'stop_layer', 'tap', 'resync', 'nudge',
]);

function queryParam(search, key) {
  if (!search || typeof search !== 'string') return null;
  const s = search.startsWith('?') ? search.slice(1) : search;
  for (const part of s.split('&')) {
    if (!part) continue;
    const eq = part.indexOf('=');
    const k = eq < 0 ? part : part.slice(0, eq);
    if (decodeURIComponent(k) === key) return eq < 0 ? '' : decodeURIComponent(part.slice(eq + 1));
  }
  return null;
}

// Explicit ?phone=1 / ?phone=0 always wins; otherwise auto-select on small touch screens.
export function detectPhoneMode({ search = '', width = 1280, coarsePointer = false, maxTouchPoints = 0 } = {}) {
  const explicit = queryParam(search, 'phone');
  if (explicit === '1' || explicit === 'true') return true;
  if (explicit === '0' || explicit === 'false') return false;
  const w = Number(width) || 0;
  if (w <= 768 && Boolean(coarsePointer)) return true;
  if (w <= 640 && Number(maxTouchPoints) > 0) return true;
  return false;
}

export function parseTelemetryRate(search = '', fallbackHz = PHONE_DEFAULT_HZ) {
  const raw = queryParam(search, 'rate');
  if (raw === null || raw === '') return clamp(Number(fallbackHz) || PHONE_DEFAULT_HZ, PHONE_MIN_HZ, PHONE_MAX_HZ);
  const n = Number(raw);
  if (!Number.isFinite(n)) return clamp(Number(fallbackHz) || PHONE_DEFAULT_HZ, PHONE_MIN_HZ, PHONE_MAX_HZ);
  return clamp(Math.round(n), PHONE_MIN_HZ, PHONE_MAX_HZ);
}

// Poll interval in ms: desktop stays at 15 Hz; phone throttles to rateHz (default 4 Hz) and drops lower when hidden.
export function computePollDelay({ phoneMode = false, rateHz = PHONE_DEFAULT_HZ, hidden = false, fails = 0, denied = false } = {}) {
  if (denied) return 3000;
  const f = Math.max(0, Number(fails) || 0);
  if (f > 0) {
    return phoneMode ? Math.min(10000, 250 * 2 ** Math.min(f, 6)) : Math.min(3000, 100 * 2 ** Math.min(f, 5));
  }
  if (!phoneMode) return Math.round(1000 / 15);
  const hz = clamp(Number(rateHz) || PHONE_DEFAULT_HZ, PHONE_MIN_HZ, PHONE_MAX_HZ);
  const base = Math.round(1000 / hz);
  return hidden ? Math.max(PHONE_HIDDEN_MIN_MS, base * 8) : base;
}

export function isConnectionStale({ ok = true, fails = 0, lastOkAt = 0, now = 0, intervalMs = 250 } = {}) {
  if (!ok || (Number(fails) || 0) >= 2) return true;
  if (lastOkAt > 0 && now > lastOkAt) {
    const budget = Math.max(2500, (Number(intervalMs) || 250) * 4);
    if (now - lastOkAt > budget) return true;
  }
  return false;
}

// Safe-to-retry policy for dropped Wi-Fi packets: only idempotent state-setting commands may be re-sent.
// Explicit blackout/freeze on|off are safe; toggle and timing-sensitive performance actions are never re-sent.
export function isSafeToRetry(cmd) {
  if (!cmd || typeof cmd !== 'object' || typeof cmd.cmd !== 'string') return false;
  const name = cmd.cmd;
  if (PERFORMANCE_CMDS.has(name)) return false;
  if (RETRY_SAFE_CMDS.has(name)) return true;
  if (name === 'blackout' || name === 'freeze') return cmd.op === 'on' || cmd.op === 'off';
  if (name === 'showpilot') return typeof cmd.on === 'boolean';
  return false;
}

// Map a touch/pointer coordinate inside a pad rectangle to normalized [-1, 1] axes.
export function padPointToAxes(clientX, clientY, rect, invertY = true) {
  const w = Math.max(1, Number(rect && rect.width) || 1);
  const h = Math.max(1, Number(rect && rect.height) || 1);
  const left = Number(rect && rect.left) || 0;
  const top = Number(rect && rect.top) || 0;
  const nx = clamp(((clientX - left) / w) * 2 - 1, -1, 1);
  const rawY = clamp(((clientY - top) / h) * 2 - 1, -1, 1);
  const ny = invertY ? -rawY : rawY;
  const round3 = (n) => {
    const r = Math.round(n * 1000) / 1000;
    return Object.is(r, -0) ? 0 : r;
  };
  return { x: round3(nx), y: round3(ny) };
}

// Locate the best 3D model clip slot for the Fly Move/Look pads:
// 1) selected cell if it is a model, 2) any currently playing model, 3) first model on the current deck.
export function findActiveModelCell(comp, live, selCell) {
  if (!comp || !Array.isArray(comp.decks) || !comp.decks.length) return null;
  const isModel = (s) => !!(s && s.clip && typeof s.clip.id === 'string' && s.clip.id.startsWith('model:'));
  const wrap = (deck, layer, column, slot) => ({
    deck, layer, column,
    name: slot.name || slot.clip.id.slice(6),
    clipId: slot.clip.id,
    pathPrefix: 'clip/' + deck + '/' + layer + '/' + column + '/gen',
  });
  const slotAt = (d, l, c) => {
    const dk = comp.decks[d];
    return dk && dk.slots ? dk.slots[l + ':' + c] || null : null;
  };
  if (Array.isArray(selCell) && selCell.length === 3) {
    const s = slotAt(selCell[0], selCell[1], selCell[2]);
    if (isModel(s)) return wrap(selCell[0], selCell[1], selCell[2], s);
  }
  const playing = live && live.transport && live.transport.playing;
  if (playing && typeof playing === 'object') {
    for (const [layerKey, info] of Object.entries(playing)) {
      const cell = info && info.cell;
      if (!Array.isArray(cell) || cell.length < 2) continue;
      const d = Number(cell[0]), l = Number(layerKey), c = Number(cell[1]);
      const s = slotAt(d, l, c);
      if (isModel(s)) return wrap(d, l, c, s);
    }
  }
  const deckIdx = Number.isInteger(comp.deck) ? comp.deck : 0;
  const dk = comp.decks[deckIdx];
  if (dk && dk.slots) {
    for (const [k, s] of Object.entries(dk.slots)) {
      if (!isModel(s)) continue;
      const [l, c] = k.split(':').map(Number);
      if (Number.isInteger(l) && Number.isInteger(c)) return wrap(deckIdx, l, c, s);
    }
  }
  return null;
}

// Format the capability gate from either a live `lean` packet or a `/api/lean` catalog response.
export function formatCapabilityGate(source) {
  if (!source || typeof source !== 'object' || Array.isArray(source)) return null;
  const pkt = (source.summary && typeof source.summary === 'object') ? source.summary : source;
  const featRaw = (source.features && typeof source.features === 'object' && !Array.isArray(source.features))
    ? source.features
    : (pkt.features && typeof pkt.features === 'object' && !Array.isArray(pkt.features) ? pkt.features : null);

  const on = [];
  const degraded = [];
  const off = [];
  if (featRaw) {
    for (const [k, v] of Object.entries(featRaw)) {
      const state = typeof v === 'string' ? v : (v && typeof v === 'object' ? v.state : null);
      const degTo = (v && typeof v === 'object' && typeof v.degraded_to === 'string' && v.degraded_to) ? v.degraded_to : null;
      const reason = (v && typeof v === 'object' && typeof v.reason === 'string' && v.reason) ? v.reason : '';
      const alt = (v && typeof v === 'object' && typeof v.baked_alternative === 'string' && v.baked_alternative) ? v.baked_alternative : null;
      const item = { id: k, state, degradedTo: degTo, reason, bakedAlternative: alt };
      if (state === 'ON') on.push(item);
      else if (state === 'DEGRADED') degraded.push(item);
      else if (state === 'OFF') off.push(item);
    }
  }

  const degTr = {};
  if (pkt.degraded_transitions && typeof pkt.degraded_transitions === 'object' && !Array.isArray(pkt.degraded_transitions)) {
    for (const [k, v] of Object.entries(pkt.degraded_transitions)) {
      if (typeof v === 'string' && v.trim()) degTr[k] = v.trim();
    }
  }
  const blockedEffects = Array.isArray(pkt.blocked_effects)
    ? pkt.blocked_effects.filter((x) => typeof x === 'string' && x.trim())
    : [];
  const blockedGenerators = Array.isArray(pkt.blocked_generators)
    ? pkt.blocked_generators.filter((x) => typeof x === 'string' && x.trim())
    : [];

  if (!on.length && !degraded.length && !off.length && !Object.keys(degTr).length
      && !blockedEffects.length && !blockedGenerators.length) {
    return null;
  }

  const parts = [];
  const degKeys = Object.keys(degTr);
  if (degKeys.length) {
    const targets = [...new Set(Object.values(degTr))];
    parts.push(degKeys.join('/') + ' -> ' + targets.join('/'));
  }
  const bakedCount = blockedEffects.length + blockedGenerators.length;
  if (bakedCount > 0) {
    parts.push(bakedCount + ' baked-only');
  }
  if (degraded.length) parts.push(degraded.length + ' degraded');
  if (off.length) parts.push(off.length + ' off');

  return {
    on,
    degraded,
    off,
    degradedTransitions: degTr,
    blockedEffects,
    blockedGenerators,
    summaryLine: parts.join(' · '),
  };
}

// Defensively read `lean` from live packet or nested `stage_state.lean`.
// Supports both the canonical Stage `lean` packet (`budgets`, `features`, `memory`,
// `degraded_transitions`, `blocked_effects`, `blocked_generators`) and legacy flat keys.
// Returns null when absent so the phone UI renders nothing.
export function formatLeanState(live) {
  if (!live || typeof live !== 'object') return null;
  let raw = live.lean;
  if (raw === undefined && live.stage_state && typeof live.stage_state === 'object') {
    raw = live.stage_state.lean;
  }
  if (raw === undefined || raw === null) return null;
  if (typeof raw === 'boolean') {
    return raw ? { active: true, preset: null, summary: 'LEAN ON', details: [], gate: null } : null;
  }
  if (typeof raw !== 'object' || Array.isArray(raw)) return null;

  const flag = raw.enabled !== undefined ? raw.enabled
    : raw.active !== undefined ? raw.active
      : raw.on !== undefined ? raw.on : true;
  const active = Boolean(flag);
  const preset = typeof raw.preset === 'string' && raw.preset.trim() ? raw.preset.trim() : null;
  if (!active) {
    return { active: false, preset, summary: 'Lean mode off', details: [], gate: null };
  }

  const budgets = (raw.budgets && typeof raw.budgets === 'object' && !Array.isArray(raw.budgets)) ? raw.budgets : {};
  const memObj = (raw.memory && typeof raw.memory === 'object' && !Array.isArray(raw.memory)) ? raw.memory : {};

  const head = ['LEAN'];
  if (preset) head.push(preset);
  const res = raw.resolution || raw.size || budgets.output_size;
  if (Array.isArray(res) && res.length === 2 && Number(res[0]) > 0 && Number(res[1]) > 0) {
    head.push(Math.round(Number(res[0])) + 'x' + Math.round(Number(res[1])));
  } else if (typeof res === 'string' && res.trim()) {
    head.push(res.trim());
  }
  const fps = raw.target_fps ?? raw.fps_cap ?? raw.fps ?? budgets.fps_cap;
  if (typeof fps === 'number' && Number.isFinite(fps) && fps > 0) {
    head.push(Math.round(fps) + ' fps');
  }

  const details = [];
  const tier = raw.hardware_tier || raw.tier;
  if (typeof tier === 'string' && tier.trim() && tier.trim() !== preset) details.push('Tier: ' + tier.trim());
  const cacheMb = raw.vram_budget_mb ?? raw.cache_mb ?? raw.cache_cap_mb ?? budgets.vram_budget_mb;
  if (typeof cacheMb === 'number' && Number.isFinite(cacheMb) && cacheMb > 0) {
    details.push('Cache cap: ' + Math.round(cacheMb) + ' MB');
  }
  const memMb = raw.memory_mb ?? raw.rss_mb ?? memObj.rss_mb;
  const memTarget = raw.memory_target_mb ?? memObj.budget_mb ?? budgets.process_memory_mb;
  if (typeof memMb === 'number' && Number.isFinite(memMb) && memMb >= 0) {
    const warnTag = (memObj.state === 'warn' || memObj.state === 'over') ? ' [' + memObj.state.toUpperCase() + ']' : '';
    details.push('Memory: ' + Math.round(memMb) + (typeof memTarget === 'number' && memTarget > 0 ? ' / ' + Math.round(memTarget) : '') + ' MB' + warnTag);
  }
  if (raw.software_gl === true || raw.llvmpipe === true || tier === 'software-gl') {
    details.push('Renderer: software GL (llvmpipe)');
  } else if (tier === 'no-gpu') {
    details.push('Renderer: no usable GPU');
  }
  const gpuWait = raw.gpu_wait_ms;
  if (typeof gpuWait === 'number' && Number.isFinite(gpuWait) && gpuWait >= 0) {
    details.push('GPU wait: ' + gpuWait.toFixed(1) + ' ms');
  }
  const gate = formatCapabilityGate(raw);
  if (gate && gate.summaryLine) {
    details.push('Gate: ' + gate.summaryLine);
  }
  const warns = raw.warnings || raw.notes;
  if (Array.isArray(warns)) {
    for (const w of warns) {
      if (typeof w === 'string' && w.trim()) details.push(w.trim());
    }
  }
  return { active: true, preset, summary: head.join(' · '), details, gate };
}
