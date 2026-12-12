// The driver ("Sound") editor: a sheet that lists the drivers on one control and edits every field of each kind.
import { h, btn, makeSelect, clone, clamp, tapOnce } from './ui.js';
import { sender, newGesture, cmd } from './api.js';
import { S, bankOf, baseOf, describePath, pushNotice, on } from './state.js';
import { plainSlider } from './control.js';
import { KIND_FIELDS, KIND_TIP, srcWords, sourceFields, SOUND_FALLBACK, paintEqSpectra, segRow } from './driver_kinds.js';
import { learn as midiLearn } from './midi_view.js';

const FALLBACK = {
  kinds: ['audio', 'eq_band', 'sidechain', 'trigger', 'lfo', 'step', 'clip', 'macro'],
  modes: ['add', 'scale', 'range'],
  curves: ['lin', 'exp', 'log', 'scurve'],
  audio: SOUND_FALLBACK,
  trigger: ['kick', 'snare', 'hat', 'onset', 'beat', 'bar', 'voice_start'],
  shapes: ['sine', 'triangle', 'saw', 'ramp', 'square', 'random', 'noise'],
  defaults: {
    audio: { kind: 'audio', source: 'low' }, eq_band: { kind: 'eq_band', lo_hz: 60, hi_hz: 250, moves_with: 'level' }, sidechain: { kind: 'sidechain', moves_with: 'hit' }, trigger: { kind: 'trigger', source: 'kick' }, lfo: { kind: 'lfo' },
    step: { kind: 'step', steps: [1, 0, 0.5, 0] }, clip: { kind: 'clip', points: [[0, 0], [1, 1]] }, macro: { kind: 'macro', index: 0 },
  },
};
const dm = () => (S.meta && S.meta.drivers) || {};
const list = (key, fb) => { const m = dm(); return Array.isArray(m[key]) && m[key].length ? m[key] : fb; };
const KINDS = () => { const k = dm().kinds; return Array.isArray(k) && k.length ? k : (k && typeof k === 'object' && Object.keys(k).length ? Object.keys(k) : FALLBACK.kinds); };
const defaultSpec = (k) => { const m = dm().kinds; return clone((m && !Array.isArray(m) && m[k]) || (dm().default_spec && dm().default_spec[k]) || FALLBACK.defaults[k]); };

const KIND_LABEL = { audio: 'Sound band', eq_band: 'EQ band', sidechain: 'Sidechain', trigger: 'Hit', lfo: 'Wave', step: 'Steps', clip: 'Clip curve', macro: 'Dial', transition: 'Transition', breath: 'Breath' };
const srcLabel = srcWords;                    // one list of words for every source (driver_kinds.js)
const MODE_LABEL = { add: 'Add to the slider', scale: 'Scale the slider', range: 'Own a range' };
const CURVE_LABEL = { lin: 'Straight', exp: 'Slow start', log: 'Fast start', scurve: 'S shape' };
const SHAPE_LABEL = { sine: 'Sine', triangle: 'Triangle', saw: 'Saw up', ramp: 'Saw down', square: 'Square', random: 'Random steps', noise: 'Smooth random' };
const opt = (arr, lab) => arr.map((v) => [v, lab(v)]);

// Where the slider sits in its range, 0 (bottom) to 1 (top), or null for a switch or a control with no usable range.
function position(path, p) {
  const v = baseOf(path);
  if (typeof v !== 'number' || !p || p.kind === 'bool' || !(p.hi > p.lo)) return null;
  return Math.min(1, Math.max(0, (v - p.lo) / (p.hi - p.lo)));
}
// A new driver adds half the range upward. On a slider already near its top that does nothing visible (the sum is cut off at the
// top), so the sound pulls it down from the slider instead. Returns the sentence that tells the person, or ''.
function tuneSpec(spec, path, p) {
  const n = position(path, p);
  if (n === null || spec.mode !== 'add' || !(spec.amount > 0)) return '';
  if (1 - n < 0.3 && n >= 0.3) {
    spec.amount = -Math.min(0.5, n);
    return 'This control sits near its top, so the sound pulls it down from where the slider is. "Effect on the control" below changes that.';
  }
  return '';
}
// A driver that cannot show against the slider's present position.
function stuckHint(spec, path, p) {
  const n = position(path, p);
  if (n === null) return '';
  if (spec.mode === 'add' && spec.amount > 0 && n >= 0.999) return 'The slider is at its top, so adding sound does nothing you can see. Use a negative amount, or Scale.';
  if (spec.mode === 'add' && spec.amount < 0 && n <= 0.001) return 'The slider is at its bottom, so taking sound away does nothing you can see. Use a positive amount.';
  if (spec.mode === 'scale' && n <= 0.001) return 'The slider is at its bottom, so Scale has nothing to scale. Use Add, or raise the slider.';
  return '';
}

let overlay = null, cur = null;
let down = false, gcur = null, glast = 0;

function gid() {
  const n = performance.now();
  if (!down && (gcur === null || n - glast > 700)) gcur = newGesture();
  glast = n;
  return gcur;
}
// `down` is cleared by a release anywhere, a window blur, or 5 s without any pointer event (a lost release).
let downTimer = null;
const setDown = (v) => { down = v; clearTimeout(downTimer); downTimer = v ? setTimeout(() => { down = false; }, 5000) : null; };
window.addEventListener('pointerup', () => setDown(false));
window.addEventListener('pointercancel', () => setDown(false));
window.addEventListener('blur', () => setDown(false));
window.addEventListener('pointermove', () => { if (down) setDown(true); });

export function closeDrivers() {
  if (cur && cur.timer) clearTimeout(cur.timer);
  if (overlay) { overlay.remove(); overlay = null; cur = null; }
}
export const driversOpen = () => !!overlay;

// The editor addresses drivers by position. It remembers what it opened on (the control path and, for an effect's
// control, the effect's type at that position) and closes instead of committing when that no longer holds.
function intact(index, kind) {
  const d = describePath(cur.path);
  if (!d || d.fx !== cur.fx || d.owner !== cur.owner) return false;
  const b = bankOf(cur.path);
  if (!b) return false;
  if (index === undefined) return true;
  return index < b.drivers.length && (kind === undefined || b.drivers[index].kind === kind);     // the driver at that index is still the same kind
}
function bail() {
  closeDrivers();
  pushNotice('That control changed, editor closed');
}

export function openDrivers(path, label, p) {
  closeDrivers();
  const body = h('div', { class: 'drv-body' });
  const note = h('p', { class: 'drv-note', hidden: true, role: 'status' });
  const sheet = h('div', { class: 'drv-sheet', role: 'dialog', 'aria-label': 'Sound for ' + label },
    h('div', { class: 'drv-head' },
      h('h2', { text: 'Sound: ' + label }),
      h('div', { class: 'drv-head-actions' },
        btn('MIDI Learn', () => { midiLearn(path); pushNotice('MIDI Learn: move a knob or fader for ' + label); }, '', { title: 'Map a MIDI knob or fader to this control.' }),
        btn('Done', closeDrivers, 'primary'))),
    h('p', { class: 'dim', text: 'Sound moves this control. Each source below adds its own push. Up to 4.' }),
    note,
    body);
  overlay = h('div', { class: 'drv-overlay' }, sheet);
  overlay.addEventListener('pointerdown', (e) => { if (e.target === overlay) closeDrivers(); else { setDown(true); gcur = newGesture(); } });
  document.body.appendChild(overlay);
  const d = describePath(path);
  cur = { path, label, p, note, body, specs: [], bars: [], steps: [], fx: d ? d.fx : null, owner: d ? d.owner : null, rev: S.rev, lastEdit: new Map(), lastAny: 0, timer: null };
  render();
}

function render() {
  const b = bankOf(cur.path);
  if (!b) { closeDrivers(); return; }
  cur.specs = clone(b.drivers);
  cur.bars = [];
  cur.steps = [];
  cur.rev = S.rev;
  cur.body.replaceChildren();
  cur.specs.forEach((spec, i) => cur.body.appendChild(card(spec, i)));
  const limit = dm().max_per_control || 4;
  cur.body.appendChild(h('div', { class: 'drv-add' },
    h('span', { class: 'dim', text: 'Add:' }),
    KINDS().map((k) => btn(KIND_LABEL[k] || k, () => {
      if (!intact()) { bail(); return; }
      const spec = defaultSpec(k), said = tuneSpec(spec, cur.path, cur.p);
      cur.note.textContent = said; cur.note.hidden = !said;
      cmd({ cmd: 'driver_add', path: cur.path, spec });
    }, '', { disabled: cur.specs.length >= limit, title: KIND_TIP[k] }))));
}

// A new structure arrived: close if the target moved, else refresh the fields (not while one is being dragged).
function onStructure() {
  if (!overlay) return;
  if (cur.timer) { clearTimeout(cur.timer); cur.timer = null; }
  if (!intact()) { bail(); return; }
  const b = bankOf(cur.path), now = performance.now();
  for (const [i, t] of cur.lastEdit) if (now - t < 2000 && (i >= b.drivers.length || (cur.specs[i] && b.drivers[i].kind !== cur.specs[i].kind))) { bail(); return; }
  const a = document.activeElement;
  const busy = down || (a && overlay.contains(a) && a.tagName === 'SELECT') || now - cur.lastAny < 600;
  if (busy) { cur.timer = setTimeout(onStructure, 700); return; }     // look again once the hand is off
  cur.rev = S.rev;
  if (JSON.stringify(b.drivers) !== JSON.stringify(cur.specs)) render();
}
on('structure', onStructure);

on('live', (live) => {
  if (!overlay) return;
  paintEqSpectra(live);
  const m = live.meters && live.meters[cur.path];
  cur.bars.forEach((bar, i) => { bar.style.width = (clamp(Number(m && m[i]) || 0, 0, 1) * 100).toFixed(1) + '%'; });
  // the step that is playing: clock.beat divided by the driver's beats per step
  const beat = live.clock && live.clock.beat;
  if (typeof beat !== 'number') return;
  cur.steps = cur.steps.filter((r) => r.row.isConnected);
  for (const r of cur.steps) {
    const n = r.spec.steps.length;
    if (!n || r.row.children.length !== n) continue;
    const idx = (((Math.floor(beat / (Number(r.spec.rate_beats) || 1)) % n) + n) % n);
    if (idx === r.idx) continue;
    if (r.row.children[r.idx]) r.row.children[r.idx].classList.remove('now');
    r.row.children[idx].classList.add('now');
    r.idx = idx;
  }
});

function card(spec, index) {
  const path = cur.path;
  const commit = () => {
    if (!cur || cur.path !== path || !intact(index, spec.kind)) { bail(); return; }
    cur.lastEdit.set(index, performance.now());
    cur.lastAny = performance.now();
    sender.sendCoalesced('drv:' + path + ':' + index, { cmd: 'driver_update', path, index, spec: clone(spec), g: gid() });
  };
  const fields = h('div', { class: 'drv-fields' });
  const redraw = () => { fields.replaceChildren(...fieldsFor(spec, commit, redraw, path, cur && cur.p)); };
  const bar = h('i');
  cur.bars.push(bar);
  const enabled = h('button', { type: 'button', class: 'btn toggle' + (spec.enabled ? ' on' : ''), 'aria-pressed': String(!!spec.enabled), text: spec.enabled ? 'On' : 'Off' });
  enabled.addEventListener('click', () => {
    spec.enabled = !spec.enabled;
    enabled.classList.toggle('on', spec.enabled);
    enabled.setAttribute('aria-pressed', String(spec.enabled));
    enabled.textContent = spec.enabled ? 'On' : 'Off';
    commit();
  });
  redraw();
  return h('div', { class: 'drv-card' },
    h('div', { class: 'drv-card-head' },
      h('strong', { text: (index + 1) + '. ' + (KIND_LABEL[spec.kind] || spec.kind) }),
      h('span', { class: 'livebars inline' }, h('span', { class: 'lb' }, bar)),
      enabled,
      btn('Remove', tapOnce(() => { if (!cur || !intact(index)) { bail(); return; } cur.lastEdit.clear(); cur.lastAny = performance.now(); cmd({ cmd: 'driver_remove', path, index }); }), 'danger')),
    fields);
}

function sld(label, spec, key, lo, hi, commit, o = {}) {
  let slo = lo, shi = hi, v = spec[key] ?? lo, format = o.format;
  const log = !!o.log;
  if (log) { slo = Math.log2(lo); shi = Math.log2(hi); v = Math.log2(Math.max(lo, v)); format = (x) => (2 ** x < 1 ? '1/' + Math.round(1 / 2 ** x) : (2 ** x).toFixed(2).replace(/\.?0+$/, '')); }
  const s = plainSlider({
    label, lo: slo, hi: shi, value: v, step: o.step, format,
    onInput: (x) => { spec[key] = log ? 2 ** x : x; commit(); },
  });
  return s.el;
}
const sel = (label, options, value, onChange) => h('label', { class: 'fld' }, h('span', { class: 'clabel', text: label }), makeSelect(options, value, onChange).el);

function fieldsFor(spec, commit, redraw, path, p) {
  const out = [];
  const set = (k, redo) => (v) => { spec[k] = v; commit(); if (redo) redraw(); };
  if (spec.kind === 'audio') {
    out.push(...sourceFields('Listens to', 'What the control follows: a part of the sound, a voice in the music, or movement seen by a camera.',
      list('audio_sources', FALLBACK.audio), spec, 'low', commit, redraw));
    out.push(sld('Gain', spec, 'gain', 0, 8, commit, { format: (x) => x.toFixed(2) }));
    out.push(sld('Floor (ignore quiet sound)', spec, 'floor', 0, 0.95, commit));
    out.push(sld('Attack (ms)', spec, 'attack_ms', 0, 2000, commit, { step: 1, format: (x) => Math.round(x) + '' }));
    out.push(sld('Fall (ms)', spec, 'release_ms', 0, 5000, commit, { step: 1, format: (x) => Math.round(x) + '' }));
  } else if (spec.kind === 'trigger') {
    out.push(sel('Fires on', opt(list('trigger_sources', FALLBACK.trigger), srcLabel), spec.source, set('source')));
    out.push(sld('Decay (beats)', spec, 'decay_beats', 0, 64, commit, { format: (x) => x.toFixed(2) }));
    out.push(sld('Decay (ms, 0 = use beats)', spec, 'decay_ms', 0, 10000, commit, { step: 1, format: (x) => Math.round(x) + '' }));
  } else if (spec.kind === 'lfo') {
    const shapes = list('lfo_shapes', FALLBACK.shapes);
    out.push(segRow('Shape', 'Choose the wave shape.', shapes.map((s) => [s, SHAPE_LABEL[s] || s]), spec.shape || 'sine', (v) => { spec.shape = v; commit(); redraw(); }));
    out.push(segRow('Timing', 'Lock the wave to the tempo (bars/beats) or run freely in Hz.', [['beat', 'Tempo'], ['free', 'Free (Hz)']], spec.sync || 'beat', (v) => { spec.sync = v; commit(); redraw(); }));
    if (spec.sync === 'free') {
      out.push(sld('Rate (Hz)', spec, 'rate_hz', 0.001, 30, commit, { log: true }));
    } else {
      out.push(segRow('Speed (bars)', 'Quick musical bar lengths.', [[1, '1/4 bar'], [2, '1/2 bar'], [4, '1 bar'], [8, '2 bars'], [16, '4 bars']], Number(spec.rate_beats) || 4, (v) => { spec.rate_beats = v; commit(); redraw(); }));
      out.push(sld('Rate (beats per cycle)', spec, 'rate_beats', 1 / 64, 256, commit, { log: true }));
    }
    if ((spec.mode || 'add') === 'add') {               // Both is only defined for Add (the engine ignores it otherwise)
      out.push(segRow('Direction', 'One way pushes in one direction from the slider; Both swings equally above and below it.',
        [['one_way', 'One way'], ['both', 'Both']], spec.direction || 'one_way', (v) => { spec.direction = v; commit(); }));
    }
    out.push(sld('Phase', spec, 'phase', 0, 1, commit));
    if (spec.shape === 'square') out.push(sld('Width', spec, 'width', 0.01, 0.99, commit));
    if (spec.shape === 'random' || spec.shape === 'noise') out.push(sld('Seed', spec, 'seed', 0, 9999, commit, { step: 1, format: (x) => Math.round(x) + '' }));
  } else if (spec.kind === 'step') {
    out.push(stepsEditor(spec, commit));
    out.push(sld('Rate (beats per step)', spec, 'rate_beats', 1 / 64, 64, commit, { log: true }));
    out.push(sld('Glide', spec, 'glide', 0, 1, commit));
  } else if (spec.kind === 'clip') {
    out.push(pointsEditor(spec, commit));
  } else if (spec.kind === 'macro') {
    out.push(sel('Dial', Array.from({ length: 8 }, (_, i) => [i, 'Dial ' + (i + 1)]), spec.index, (v) => { spec.index = Number(v); commit(); }));
  } else if (KIND_FIELDS[spec.kind]) {
    out.push(...KIND_FIELDS[spec.kind](spec, commit, redraw));          // transition, breath (driver_kinds.js)
  }
  out.push(h('div', { class: 'drv-sep' }));
  out.push(sel('Effect on the control', opt(list('modes', FALLBACK.modes), (m) => MODE_LABEL[m] || m), spec.mode, set('mode', true)));
  if (spec.mode === 'add') out.push(sld('Amount (can be negative)', spec, 'amount', -1, 1, commit));
  else if (spec.mode === 'scale') out.push(sld('Depth', spec, 'depth', 0, 1, commit));
  else { out.push(sld('Control at 0', spec, 'lo', 0, 1, commit)); out.push(sld('Control at 1', spec, 'hi', 0, 1, commit)); }
  out.push(sel('Response curve', opt(list('curves', FALLBACK.curves), (c) => CURVE_LABEL[c] || c), spec.curve, set('curve')));
  const inv = h('button', { type: 'button', class: 'btn toggle' + (spec.invert ? ' on' : ''), 'aria-pressed': String(!!spec.invert), text: spec.invert ? 'Flipped' : 'Flip' });
  inv.addEventListener('click', () => {
    spec.invert = !spec.invert;
    inv.classList.toggle('on', spec.invert);
    inv.setAttribute('aria-pressed', String(spec.invert));
    inv.textContent = spec.invert ? 'Flipped' : 'Flip';
    commit();
  });
  out.push(h('div', { class: 'fld' }, h('span', { class: 'clabel', text: 'Upside down' }), inv));
  const stuck = stuckHint(spec, path, p);
  if (stuck) out.push(h('p', { class: 'drv-hint', text: stuck }));
  return out;
}

function stepsEditor(spec, commit) {
  const wrap = h('div', { class: 'fld wide' });
  const row = h('div', { class: 'steps', role: 'group', 'aria-label': 'Step values' });
  const rec = { row, spec, idx: -1 };
  if (cur) cur.steps.push(rec);
  const draw = () => {
    rec.idx = -1;
    row.replaceChildren(...spec.steps.map((v) => h('span', { class: 'stepbar' }, h('i', { style: 'height:' + (v * 100).toFixed(0) + '%' }))));
  };
  const hit = (e) => {
    const r = row.getBoundingClientRect();
    const n = spec.steps.length;
    const i = clamp(Math.floor(((e.clientX - r.left) / r.width) * n), 0, n - 1);
    spec.steps[i] = clamp(1 - (e.clientY - r.top) / r.height, 0, 1);
    row.children[i].firstChild.style.height = (spec.steps[i] * 100).toFixed(0) + '%';
    commit();
  };
  let drag = false;
  row.addEventListener('pointerdown', (e) => { drag = true; row.setPointerCapture(e.pointerId); hit(e); });
  row.addEventListener('pointermove', (e) => { if (drag) hit(e); });
  const end = () => { drag = false; };
  row.addEventListener('pointerup', end);
  row.addEventListener('pointercancel', end);
  const count = h('span', { class: 'dim' });
  const resize = (d) => {
    const n = clamp(spec.steps.length + d, 1, 64);
    if (n > spec.steps.length) while (spec.steps.length < n) spec.steps.push(0.5); else spec.steps.length = n;
    draw(); count.textContent = n + ' steps'; commit();
  };
  draw(); count.textContent = spec.steps.length + ' steps';
  wrap.append(h('span', { class: 'clabel', text: 'Steps (drag to draw)' }), row,
    h('div', { class: 'row-inline' }, btn('Fewer', () => resize(-1)), btn('More', () => resize(1)), btn('Double', () => resize(spec.steps.length)), count));
  return wrap;
}

const NS = 'http://www.w3.org/2000/svg';
function pointsEditor(spec, commit) {
  const W = 300, H = 120;
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.setAttribute('class', 'curve');
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', 'Curve over the clip, left is the start, right is the end');
  const line = document.createElementNS(NS, 'polyline');
  line.setAttribute('class', 'curve-line');
  svg.appendChild(line);
  const dots = [];
  const sorted = () => spec.points.slice().sort((a, b) => a[0] - b[0]);
  const px = (p) => [p[0] * W, (1 - p[1]) * H];
  const draw = () => {
    line.setAttribute('points', sorted().map((p) => px(p).join(',')).join(' '));
    dots.forEach((d) => d.remove());
    dots.length = 0;
    spec.points.forEach((p) => {
      const c = document.createElementNS(NS, 'circle');
      const [x, y] = px(p);
      c.setAttribute('cx', x); c.setAttribute('cy', y); c.setAttribute('r', 9); c.setAttribute('class', 'curve-dot');
      c._pt = p;
      svg.appendChild(c); dots.push(c);
    });
  };
  const toPt = (e) => {
    const r = svg.getBoundingClientRect();
    return [clamp((e.clientX - r.left) / r.width, 0, 1), clamp(1 - (e.clientY - r.top) / r.height, 0, 1)];
  };
  let drag = null, lastTap = { t: -1e9, target: null };
  svg.addEventListener('pointerdown', (e) => {
    const now = performance.now();
    const dbl = now - lastTap.t < 350;
    const pt = e.target._pt || null;
    if (dbl && pt && lastTap.target === pt) {
      if (spec.points.length > 2) { spec.points.splice(spec.points.indexOf(pt), 1); draw(); commit(); }
      lastTap = { t: -1e9, target: null };
      return;
    }
    if (dbl && !pt && !lastTap.target) {
      if (spec.points.length < 16) { spec.points.push(toPt(e)); draw(); commit(); }
      lastTap = { t: -1e9, target: null };
      return;
    }
    lastTap = { t: now, target: pt };
    if (pt) { drag = pt; svg.setPointerCapture(e.pointerId); }
  });
  svg.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const [x, y] = toPt(e);
    drag[0] = x; drag[1] = y;
    draw(); commit();
  });
  const end = () => {
    if (drag) { spec.points.sort((a, b) => a[0] - b[0]); drag = null; draw(); commit(); }
  };
  svg.addEventListener('pointerup', end);
  svg.addEventListener('pointercancel', end);
  draw();
  return h('div', { class: 'fld wide' }, h('span', { class: 'clabel', text: 'Curve over the clip (drag points, double-tap to add or remove)' }), svg);
}
