// The Clip panel's PLAYBACK group: play mode, trigger style, the clip's own launch step, its own transition, in and out
// points, rate and its own autopilot. Everything goes out as `slot_opts` (DESIGN.md "Clip and layer launch options").
// Also the hold-to-play cells of the grid: a cell whose trigger is "gate" sends launch_cell down / up.
import { h, btn, makeSelect, bind, clamp } from './ui.js';
import { cmd, sender, newGesture } from './api.js';
import { S, LISTS, TRANSITION_LABEL, layerView, viewSlot, select, on } from './state.js';
import { plainSlider } from './control.js';

export const UNIT_LABEL = { now: 'At once', beat: 'Next beat', quarter: 'Next quarter bar', half: 'Next half bar', bar: 'Next bar',
  '2bars': 'Every 2 bars', '4bars': 'Every 4 bars', '8bars': 'Every 8 bars', phrase: 'Next phrase' };
const PLAY_LABEL = { loop: 'Loop', bounce: 'Bounce (forth and back)', random: 'Random jumps on the beat', once_clear: 'Play once, then clear', once_hold: 'Play once, then hold', once_next: 'Play once, then next' };
const TRIGGER_LABEL = { normal: 'Tap to launch', toggle: 'Toggle (tap again stops it)', gate: 'Hold to play' };
export const AUTO_LABEL = { off: 'Off', next: 'Next clip', prev: 'Previous clip', random: 'Random clip', first: 'First clip' };
const FALL = { play_modes: ['loop', 'bounce', 'random', 'once_clear', 'once_hold', 'once_next'], triggers: ['normal', 'toggle', 'gate'],
  units: ['now', 'beat', 'quarter', 'half', 'bar', '2bars', '4bars', '8bars', 'phrase'], rate: [0.1, 8] };
const metaList = (key) => (S.meta && Array.isArray(S.meta[key]) && S.meta[key].length ? S.meta[key] : FALL[key]);
export const unitPairs = () => metaList('units').map((u) => [u, UNIT_LABEL[u] || u]);
const r2 = (v) => Math.round(v * 100) / 100;

// One fold remembered for the page; a rebuild of the panel keeps it as the person left it.
const folds = {};
export function nfold(key, title, ui, summary, kids) {
  const sum = h('span', { class: 'foldsum' });
  const d = h('details', { class: 'nfold', 'data-nfold': key }, h('summary', { 'data-ui': ui, title: title + ': tap to show or hide.' }, h('span', { class: 'sub', text: title }), sum), kids);
  d.open = !!folds[key];
  d.addEventListener('toggle', () => { folds[key] = d.open; });
  bind(d, () => { const t = summary(); if (sum.textContent !== t) sum.textContent = t; });
  return d;
}

const pick = (label, tip, pairs, value, onChange) => {
  const s = makeSelect(pairs, value, onChange);
  s.el.setAttribute('aria-label', label);
  s.el.title = tip;
  return s;
};
const field = (label, el, cls = '') => h('label', { class: 'fld ' + cls }, h('span', { class: 'clabel', text: label }), el);

// A synced clip plays at the nearest power of two from 1/8 to 8 (transport.effective_rate), so its loop still divides the bar.
export function playedRate(rate, sync) {
  const r = Number(rate) || 1;
  if (sync === 'free') return r;
  return 2 ** Math.min(3, Math.max(-3, Math.round(Math.log2(r))));
}
const rateWords = (r) => (r < 1 ? '1/' + r2(1 / r) : r2(r)) + 'x';

export function playbackGroup(cell, s0) {
  const [d, l, col] = cell;
  const slot = () => viewSlot() || s0;
  const base = { cmd: 'slot_opts', deck: d, layer: l, column: col };
  const send = (extra) => cmd(Object.assign({}, base, extra));
  const sendG = (key, extra, g) => sender.sendCoalesced('so:' + cell.join(',') + ':' + key, Object.assign({}, base, extra, { g }));
  const noPicture = s0.clip.frames <= 1;          // a still or a generator: no frames to set points in, rate means nothing

  const play = pick('Play mode', 'Play mode: loop, bounce forth and back, jump around on the beat, or play once and then clear the layer or hold the last frame.',
    metaList('play_modes').map((m) => [m, PLAY_LABEL[m] || m]), s0.play || 'loop', (v) => send({ play: v }));
  bind(play.el, () => { const x = slot(); if (x) play.set(x.play || 'loop'); });
  // ---- play to the end (long clips, LONG_CLIPS_DESIGN.md): automatic drivers wait for the clip's end; a hand never does
  const isLong = () => { const x = slot(); return !!(x && x.clip && x.clip.kind === 'long'); };
  const protectDefault = () => { const x = slot(); return !!(x && x.clip && (x.clip.protect !== undefined ? x.clip.protect : x.clip.kind === 'long')); };
  const prot = pick('Play to end', 'Play to end: the Full show, the co-pilot, the autopilot and AI helpers wait until this clip has played to its end (or its out point) before they change it. You can always change it by hand.',
    [['', 'Auto'], ['on', 'On: plays to its end'], ['off', 'Off']], s0.protect === true ? 'on' : s0.protect === false ? 'off' : '',
    (v) => send({ protect: v === 'on' ? true : v === 'off' ? false : null }));
  bind(prot.el, () => {
    const x = slot();
    if (!x) return;
    prot.set(x.protect === true ? 'on' : x.protect === false ? 'off' : '');
    const auto = prot.el.querySelector('option[value=""]');
    if (auto) auto.textContent = 'Auto (' + (protectDefault() ? 'on' : 'off') + ')';
  });
  const longInfo = h('p', { class: 'dim small-note long-info', 'data-ui': 'clippanel.long', hidden: true });
  const fmtT = (s) => { s = Math.max(0, Math.round(Number(s) || 0)); return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0'); };
  const paintLong = () => {
    if (!longInfo.isConnected && longInfo.dataset.seen) return false;
    longInfo.dataset.seen = '1';
    const x = slot();
    const long = isLong();
    longInfo.hidden = !long;
    if (!long || !x) return true;
    const len = x.clip.frames / (x.clip.fps || 30);
    const p = S.live && S.live.transport && S.live.transport.playing && S.live.transport.playing[String(l)];
    const here = !!p && Array.isArray(p.cell) && p.cell[0] === d && p.cell[1] === col;
    const t = 'Long clip, ' + fmtT(len) + (here && p.left_s !== undefined && p.left_s !== null ? ', ' + fmtT(p.left_s) + ' left' : '') +
      '. Plays on time, not stretched to the beat' + (here && p.protected ? '; plays to its end' : '') + '.';
    if (longInfo.textContent !== t) longInfo.textContent = t;
    return true;
  };
  bind(longInfo, paintLong);
  liveHooks.add(paintLong);
  const trig = pick('Trigger', 'Trigger: what a tap on the cell does. Hold to play: the clip plays only while you hold the cell down, and stops when you let go.',
    metaList('triggers').map((m) => [m, TRIGGER_LABEL[m] || m]), s0.trigger || 'normal', (v) => send({ trigger: v }));
  bind(trig.el, () => { const x = slot(); if (x) trig.set(x.trigger || 'normal'); });
  const unit = pick('Launch on, this clip', 'Launch on for this clip only: when it starts after a launch. Follow uses the column\'s setting, else Launch on in the middle bar.',
    [['', 'Follow column / middle bar'], ...unitPairs()], s0.launch_unit || '', (v) => send({ launch_unit: v || null }));
  bind(unit.el, () => { const x = slot(); if (x) unit.set(x.launch_unit || ''); });

  // ---- transition override
  const kinds = [['', 'Layer\'s own'], ...LISTS.transitions.map((k) => [k, TRANSITION_LABEL[k] || k])];
  const startTr = () => { const x = slot(); const L = layerView(l); return Object.assign({ kind: 'fade', beats: 1, unit: 'beats', seconds: 1 }, (L && L.transition) || {}, (x && x.transition) || {}); };
  let trLocal = startTr(), trAt = -1e9;
  const sendTr = (patch, g) => { trAt = performance.now(); trLocal = Object.assign(startTr(), trLocal, patch); sendG('tr', { transition: Object.assign({}, trLocal) }, g || newGesture()); };
  const trKind = pick('Transition, this clip', 'Transition for this clip: how the picture changes when this clip is launched. Layer\'s own uses the layer\'s transition.',
    kinds, (s0.transition && s0.transition.kind) || '', (v) => { if (!v) { trLocal = startTr(); send({ transition: null }); return; } trLocal = startTr(); sendTr(v === 'blocks' && trLocal.beats < 4 ? { kind: v, beats: 8 } : { kind: v }); });
  const trBox = h('div', { class: 'tr-own' });
  const lenSlider = (unitWord) => {
    const sec = unitWord === 'seconds';
    const sl = plainSlider({ label: sec ? 'Length (seconds)' : 'Length (beats)', lo: 0, hi: sec ? 60 : 64, value: sec ? trLocal.seconds : trLocal.beats, step: sec ? 0.05 : 0.25,
      format: (v) => v.toFixed(2), onInput: (v, g) => sendTr(sec ? { seconds: v } : { beats: v }, g) });
    sl.input.title = sec ? 'How many seconds the transition takes, whatever the tempo.' : 'How many beats the transition takes: it follows the tempo.';
    return sl;
  };
  const uBeats = btn('Beats', () => sendTr({ unit: 'beats' }), 'small', { 'data-act': 'tr-beats', title: 'Count the transition in beats, so it follows the tempo.' });
  const uSecs = btn('Seconds', () => sendTr({ unit: 'seconds' }), 'small', { 'data-act': 'tr-seconds', title: 'Count the transition in seconds, whatever the tempo.' });
  let shownUnit = null, slider = null;
  const paintTr = () => {
    const x = slot();
    const t = x && x.transition;
    if (performance.now() - trAt > 800) { trKind.set(t ? t.kind : ''); if (t) trLocal = Object.assign(startTr(), t); }
    const show = performance.now() - trAt < 800 ? !!trKind.el.value : !!t;
    trBox.hidden = !show || trLocal.kind === 'cut';
    const u = trLocal.unit === 'seconds' ? 'seconds' : 'beats';
    uBeats.classList.toggle('on', u === 'beats'); uBeats.setAttribute('aria-pressed', String(u === 'beats'));
    uSecs.classList.toggle('on', u === 'seconds'); uSecs.setAttribute('aria-pressed', String(u === 'seconds'));
    if (u !== shownUnit) { shownUnit = u; slider = lenSlider(u); trBox.replaceChildren(h('div', { class: 'row-inline' }, h('span', { class: 'clabel', text: 'Count in' }), uBeats, uSecs), slider.el); }
    else if (slider) slider.set(u === 'seconds' ? trLocal.seconds : trLocal.beats);
  };
  bind(trBox, paintTr);

  // ---- rate (log scale: 0.1x to 8x)
  const [rlo, rhi] = metaList('rate');
  const rateNote = h('p', { class: 'dim small-note' });
  const rate = plainSlider({ label: 'Rate', lo: Math.log2(rlo), hi: Math.log2(rhi), value: Math.log2(s0.rate || 1), step: 0.01,
    format: (v) => rateWords(2 ** v), onInput: (v, g) => sendG('rate', { rate: clamp(Math.round(2 ** v * 1000) / 1000, rlo, rhi) }, g) });
  rate.input.title = 'Rate: how fast this clip plays, from 0.1 times to 8 times. A clip that follows the tempo snaps to half, double and so on, so it stays on the beat.';
  bind(rate.el, () => {
    const x = slot();
    if (!x) return;
    rate.set(Math.log2(x.rate || 1));
    const played = playedRate(x.rate || 1, x.sync);
    const t = x.sync === 'free' ? '' : 'Follows the tempo, so it plays at ' + rateWords(played) + '.';
    if (rateNote.textContent !== t) rateNote.textContent = t;
    rateNote.hidden = !t;
  });

  // ---- autopilot override
  const autoPairs = [['', 'Follow the layer'], ['off', 'Hold this clip (no autopilot)'], ...['next', 'prev', 'random', 'first'].map((a) => [a, 'Then: ' + AUTO_LABEL[a].toLowerCase()])];
  const ap = () => { const x = slot(); return x && x.autopilot; };
  const auto = pick('Autopilot, this clip', 'Autopilot for this clip: what plays after it while AUTOPILOT is on. Follow the layer uses the layer\'s setting.',
    autoPairs, (s0.autopilot && s0.autopilot.action) || '', (v) => send({ autopilot: v ? Object.assign({ after: 4, unit: 'loops' }, ap() || {}, { action: v }) : null }));
  const after = h('input', { type: 'number', class: 'num', min: 1, max: 256, step: 1, 'aria-label': 'Autopilot after, this clip', title: 'After how many loops or bars the autopilot moves on.' });
  after.addEventListener('change', () => { const v = Math.round(Number(after.value)); if (after.value.trim() !== '' && v >= 1 && v <= 256 && ap()) send({ autopilot: Object.assign({}, ap(), { after: v }) }); });
  const aunit = pick('Autopilot counts, this clip', 'Count loops of this clip, or bars of the music.', [['loops', 'loops'], ['bars', 'bars']], 'loops', (v) => { if (ap()) send({ autopilot: Object.assign({}, ap(), { unit: v }) }); });
  const autoMore = h('div', { class: 'row-inline auto-more' }, h('span', { class: 'clabel', text: 'after' }), after, aunit.el);
  bind(auto.el, () => {
    const a = ap();
    auto.set(a ? a.action : '');
    autoMore.hidden = !a || a.action === 'off';
    if (a && document.activeElement !== after) after.value = a.after;
    if (a) aunit.set(a.unit);
  });

  const kids = [
    longInfo,
    h('div', { class: 'two' }, field('Play mode', play.el), field('Trigger', trig.el)),
    field('Play to end', prot.el),
    h('div', { class: 'two' }, field('Launch on, this clip', unit.el), field('Transition, this clip', trKind.el)),
    trBox,
    noPicture ? null : pointsStrip(cell, slot, sendG),
    noPicture ? null : h('div', { class: 'rate-row' }, rate.el, rateNote),
    field('Autopilot, this clip', auto.el), autoMore,
  ];
  return nfold('playback', 'PLAYBACK', 'clippanel.playback', () => {
    const x = slot();
    if (!x) return '';
    const parts = [PLAY_LABEL[x.play] ? PLAY_LABEL[x.play].split(' (')[0] : x.play];
    if (x.clip && x.clip.kind === 'long') parts.unshift('long clip');
    if (x.protect === true || (x.protect !== false && protectDefault())) parts.push('plays to its end');
    if (x.trigger && x.trigger !== 'normal') parts.push(TRIGGER_LABEL[x.trigger].split(' (')[0]);
    if (x.launch_unit) parts.push(UNIT_LABEL[x.launch_unit] || x.launch_unit);
    if (x.rate && x.rate !== 1) parts.push(rateWords(playedRate(x.rate, x.sync)));
    if (x.loop_in > 0 || x.loop_out < 1) parts.push('part of the clip');
    return parts.join(' · ');
  }, kids);
}

// ---------------------------------------------------------------- in and out points
let snap = true;          // Snap to beats: the handles move in whole clip beats and send in_beats / out_beats
function pointsStrip(cell, slot, sendG) {
  const [, l, col] = cell;
  const win = h('div', { class: 'io-win' });
  const head = h('i', { class: 'io-head', hidden: true });
  const ticks = h('div', { class: 'io-ticks' });
  const mk = (which) => h('div', { class: 'io-handle ' + which, role: 'slider', tabindex: 0, 'aria-label': which === 'in' ? 'In point' : 'Out point',
    'aria-valuemin': 0, 'aria-valuemax': 100, title: (which === 'in' ? 'In point: where the loop starts.' : 'Out point: where the loop ends.') + ' Drag it, or use the arrow keys.' });
  const hin = mk('in'), hout = mk('out');
  const bar = h('div', { class: 'io-strip', title: 'The whole clip, left to right. The lit part is the loop that plays, between the in and out points.' }, ticks, win, head, hin, hout);
  const label = h('span', { class: 'dim io-text' });
  const snapBtn = btn('Snap to beats', () => { snap = !snap; paint(true); }, 'small', { 'data-act': 'snap', 'aria-pressed': 'true', title: 'Snap to beats: the points move in whole beats of the clip, so the loop stays on the beat.' });
  const reset = btn('Whole clip', () => { local = { a: 0, b: 1 }; at = performance.now(); sendG('io', { loop_in: 0, loop_out: 1 }, newGesture()); paint(true); }, 'small', { title: 'Play the whole clip again (in at the start, out at the end).' });
  let local = null, at = -1e9, drag = null, g = null;
  const frames = () => { const x = slot(); return x ? Math.max(2, x.clip.frames) : 2; };
  const beats = () => { const x = slot(); return x ? x.clip.beats : 4; };
  const cur = () => { const x = slot(); return local && performance.now() - at < 900 ? local : { a: x ? x.loop_in : 0, b: x ? x.loop_out : 1 }; };
  const minGap = () => (snap && beats() >= 1 ? 1 / beats() : 1 / frames());
  const quant = (v) => (snap && beats() >= 1 ? Math.round(v * beats()) / beats() : Math.round(v * 1000) / 1000);
  function paint(force) {
    const { a, b } = cur();
    win.style.left = (a * 100) + '%'; win.style.width = ((b - a) * 100) + '%';
    hin.style.left = (a * 100) + '%'; hout.style.left = (b * 100) + '%';
    hin.setAttribute('aria-valuenow', String(Math.round(a * 100))); hout.setAttribute('aria-valuenow', String(Math.round(b * 100)));
    const bt = beats();
    const t = 'Loop: beat ' + r2(a * bt) + ' to ' + r2(b * bt) + ' of ' + r2(bt);
    if (label.textContent !== t) label.textContent = t;
    snapBtn.classList.toggle('on', snap); snapBtn.setAttribute('aria-pressed', String(snap));
    if (force || ticks.childElementCount !== Math.min(64, Math.round(bt))) {
      const n = Math.round(bt) <= 64 ? Math.round(bt) : 0;
      ticks.replaceChildren(...Array.from({ length: Math.max(0, n - 1) }, (_, i) => { const s = h('span'); s.style.left = ((i + 1) / n * 100) + '%'; return s; }));
    }
  }
  const put = (which, v) => {
    const { a, b } = cur(), gap = minGap();
    let na = a, nb = b;
    if (which === 'in') na = clamp(quant(v), 0, b - gap); else nb = clamp(quant(v), a + gap, 1);
    if (na === a && nb === b) return;
    local = { a: na, b: nb }; at = performance.now();
    const bt = beats();
    const useBeats = snap && bt >= 1;
    sendG('io', which === 'in' ? (useBeats ? { in_beats: r2(na * bt) } : { loop_in: na }) : (useBeats ? { out_beats: r2(nb * bt) } : { loop_out: nb }), g || newGesture());
    paint();
  };
  const share = (e) => { const r = bar.getBoundingClientRect(); return clamp((e.clientX - r.left) / r.width, 0, 1); };
  for (const [el, which] of [[hin, 'in'], [hout, 'out']]) {
    el.addEventListener('pointerdown', (e) => { e.preventDefault(); drag = which; g = newGesture(); try { el.setPointerCapture(e.pointerId); } catch { /* gone */ } el.focus(); });
    el.addEventListener('pointermove', (e) => { if (drag === which) put(which, share(e)); });
    for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture']) el.addEventListener(ev, () => { if (drag === which) { drag = null; g = null; at = performance.now(); } });
    el.addEventListener('keydown', (e) => {
      const step = snap && beats() >= 1 ? 1 / beats() : 0.01;
      const v = which === 'in' ? cur().a : cur().b;
      let nv = null;
      if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') nv = v - step;
      else if (e.key === 'ArrowRight' || e.key === 'ArrowUp') nv = v + step;
      else if (e.key === 'Home') nv = 0;
      else if (e.key === 'End') nv = 1;
      if (nv === null) return;
      e.preventDefault(); e.stopPropagation();
      g = e.repeat && g ? g : newGesture();
      put(which, nv);
    });
  }
  bind(bar, () => paint());
  // the playhead of this clip while it plays (the live packet's position is a share of the whole clip)
  const live = () => {
    if (!bar.isConnected) return false;
    const p = S.live && S.live.transport && S.live.transport.playing && S.live.transport.playing[String(l)];
    const on_ = !!p && Array.isArray(p.cell) && p.cell[0] === cell[0] && p.cell[1] === col;
    head.hidden = !on_;
    if (on_) head.style.left = ((Number(p.position) || 0) * 100).toFixed(1) + '%';
    return true;
  };
  liveHooks.add(live);
  return h('div', { class: 'io' }, h('div', { class: 'row-inline io-top' }, h('span', { class: 'clabel', text: 'In and out' }), label, snapBtn, reset), bar);
}
const liveHooks = new Set();

// ---------------------------------------------------------------- hold-to-play cells
const slotFor = (deck, l, c) => { const dk = S.comp && S.comp.decks[deck]; return dk ? dk.slots[l + ':' + c] || null : null; };
function cellInfo(el) {
  const g = el.closest('.grid');
  return { deck: g ? Number(g.dataset.deck) : (S.comp ? S.comp.deck : 0), l: Number(el.dataset.l), c: Number(el.dataset.c) };
}
const isGate = (el) => { if (!el || !el.classList.contains('cell')) return false; const i = cellInfo(el); const s = slotFor(i.deck, i.l, i.c); return !!s && s.trigger === 'gate'; };

function markGates() {
  for (const el of document.querySelectorAll('#grid .cell')) {
    const gate = isGate(el);
    if (el.classList.contains('gate') !== gate) {
      el.classList.toggle('gate', gate);
      let tag = el.querySelector('.gatetag');
      if (gate && !tag) { tag = h('span', { class: 'gatetag', text: 'HOLD', title: 'Hold to play: this clip plays while you hold the cell down.' }); el.appendChild(tag); }
      else if (!gate && tag) tag.remove();
    }
  }
}

function wireGates(root) {
  let held = null;           // {el, deck, l, c}
  const down = (el) => {
    const i = cellInfo(el);
    held = Object.assign({ el }, i);
    el.classList.add('held');
    cmd({ cmd: 'launch_cell', deck: i.deck, layer: i.l, column: i.c, op: 'down' });     // no unit: the clip's and column's own apply
  };
  const up = () => {
    if (!held) return;
    const i = held;
    held = null;
    i.el.classList.remove('held');
    cmd({ cmd: 'launch_cell', deck: i.deck, layer: i.l, column: i.c, op: 'up' });
  };
  let lastHeld = 0;
  root.addEventListener('pointerdown', (e) => {
    const el = e.target.closest && e.target.closest('.cell');
    if (!el || e.button > 0 || e.target.closest('.cmenu') || !isGate(el)) return;
    e.stopPropagation();                  // no long-press menu over a cell that is being held to play
    up();
    down(el);
    lastHeld = performance.now();
  }, true);
  for (const ev of ['pointerup', 'pointercancel']) window.addEventListener(ev, up);
  window.addEventListener('blur', up);
  root.addEventListener('pointerout', (e) => { if (held && e.target === held.el && !held.el.contains(e.relatedTarget)) up(); }, true);
  // the tap that held the cell only selects it (a cue or a double-tap launch would fight the hold)
  root.addEventListener('click', (e) => {
    const el = e.target.closest && e.target.closest('.cell');
    if (!el || e.target.closest('.cmenu') || !isGate(el) || performance.now() - lastHeld > 5000) return;
    e.stopPropagation();
    const i = cellInfo(el);
    select(i.l, [i.deck, i.l, i.c]);
  }, true);
  root.addEventListener('keydown', (e) => {
    const el = e.target;
    if (!(e.key === 'Enter' || e.key === ' ') || !el.classList || !isGate(el)) return;
    e.preventDefault(); e.stopPropagation();
    if (!e.repeat && !held) down(el);
  }, true);
  root.addEventListener('keyup', (e) => {
    if (!(e.key === 'Enter' || e.key === ' ') || !held || e.target !== held.el) return;
    e.preventDefault(); e.stopPropagation();
    up();
  }, true);
}

export function initPlayback() {
  const grid = document.getElementById('grid');
  if (grid) wireGates(grid);
  on('structure', () => requestAnimationFrame(markGates));
  on('live', () => { markGates(); for (const f of [...liveHooks]) { let keep = false; try { keep = f(); } catch { keep = false; } if (!keep) liveHooks.delete(f); } });
}
