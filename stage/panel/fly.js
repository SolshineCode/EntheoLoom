// FLY: fly the playing 3D model by hand. Its button sits on the OUTPUT monitor, the picture being flown (the middle bar
// has no room for a fourth mode button in two rows at 1280 x 720): it shows what the keys move (FLY: CAMERA or
// FLY: MODEL) and opens a small panel with the same controls for a finger or a mouse: two
// pads, up / down, the speed, Stop, Put back, the camera / model switch, how long the Full show's camera waits after
// your last move, and whether the FLY sign is drawn on the output. Keys (only while FLY is on, never while typing):
// W A S D forward / left / back / right, Q E down / up, the arrows or J L K I look / turn, Shift fast, Z slow,
// Space stop, R put back, C camera / model, V on / off. The engine does the moving (stage/humanfly.py, DESIGN.md
// "Hands-on flying"): this file only says which way, and says it again twice a second while something is held (the
// engine lets go by itself when the panel goes quiet).
import { h, btn, makeSelect, popover } from './ui.js';
import { cmd, sender } from './api.js';
import { S, on } from './state.js';

export const FLY_KEYS = { w: ['z', 1], s: ['z', -1], a: ['x', -1], d: ['x', 1], q: ['y', -1], e: ['y', 1],
  arrowleft: ['lx', -1], arrowright: ['lx', 1], arrowup: ['ly', 1], arrowdown: ['ly', -1], j: ['lx', -1], l: ['lx', 1], i: ['ly', 1], k: ['ly', -1] };
const AXES = ['x', 'y', 'z', 'lx', 'ly'];
const KEEP_MS = 500;
const IDLE = [[4, '4 seconds'], [8, '8 seconds'], [15, '15 seconds'], [30, '30 seconds'], [60, '1 minute']];

const held = new Set();                       // fly keys that are down
const pad = { x: 0, y: 0, z: 0, lx: 0, ly: 0 };      // what the on-screen pads ask for
let shiftKey = false, slowKey = false, speed = 'normal';       // speed: the panel's Slow / Normal / Fast buttons
let flyBtn = null, modeEl = null, pop = null, parts = null, keep = null;
let wantOn = null, wantAt = -1e9, wired = false;

const pk = () => (S.live && S.live.humanfly && typeof S.live.humanfly === 'object' ? S.live.humanfly : null);
export const flyOn = () => (performance.now() - wantAt < 1500 && wantOn !== null ? wantOn : !!(pk() && pk().on));

export function flyAxes() {
  const a = {};
  for (const k of AXES) a[k] = pad[k];
  for (const k of AXES) {
    const ways = new Set();
    for (const key of held) if (FLY_KEYS[key][0] === k) ways.add(FLY_KEYS[key][1]);
    for (const w of ways) a[k] += w;
    a[k] = Math.max(-1, Math.min(1, a[k]));
  }
  return a;
}
const anyAxis = (a) => AXES.some((k) => a[k] !== 0);

function sendAxes() {
  const a = flyAxes();
  sender.sendCoalesced('humanfly.axes', { cmd: 'humanfly', axes: a, fast: shiftKey || speed === 'fast', slow: slowKey || speed === 'slow' });
  if (anyAxis(a) && !keep) keep = setInterval(() => { if (anyAxis(flyAxes()) && flyOn()) sendAxes(); else { clearInterval(keep); keep = null; } }, KEEP_MS);
}

function letGo(send = true) {
  const was = anyAxis(flyAxes()) || shiftKey || slowKey;
  held.clear();
  for (const k of AXES) pad[k] = 0;
  shiftKey = false; slowKey = false;
  if (was && send && flyOn()) sendAxes();
  paintPads();
}

function setOn(next) {
  wantOn = next; wantAt = performance.now();
  if (!next) letGo(false);
  cmd({ cmd: 'humanfly', on: next });
  paint();
}

export const flyPopOpen = () => !!(pop && pop.isConnected);

// A key went down (main.js calls this after its typing guard). True: the key was this mode's and is used up.
// `menu`: another menu is open (not this one's panel). Its letters and arrows are then its own; only Space and R, which
// keep their meaning behind every menu, keep their FLY meaning (Stop, Put back) while FLY is on.
export function flyKey(e, menu = false) {
  if (e.ctrlKey || e.altKey || e.metaKey) return false;
  const k = String(e.key || '').toLowerCase();
  if (menu) {
    if (!flyOn() || (k !== ' ' && k !== 'r')) return false;
    if (!e.repeat) { if (k === ' ') { letGo(false); cmd({ cmd: 'humanfly', stop: true }); } else cmd({ cmd: 'humanfly', reset: true }); }
    return true;
  }
  if (k === 'v') { if (!e.repeat) setOn(!flyOn()); return true; }
  if (!flyOn()) return false;
  if (k === 'shift') { if (!shiftKey) { shiftKey = true; if (held.size) sendAxes(); } return false; }
  if (FLY_KEYS[k]) {
    if (!e.repeat) { held.add(k); shiftKey = !!e.shiftKey; sendAxes(); }
    return true;
  }
  if (k === 'z') { if (!slowKey) { slowKey = true; if (held.size) sendAxes(); } return true; }
  if (e.repeat) return k === ' ' || k === 'r' || k === 'c';
  if (k === ' ') { letGo(false); cmd({ cmd: 'humanfly', stop: true }); return true; }
  if (k === 'r') { cmd({ cmd: 'humanfly', reset: true }); return true; }
  if (k === 'c') { cmd({ cmd: 'humanfly', toggle: 'mode' }); return true; }
  return false;
}

function keyUp(e) {
  const k = String(e.key || '').toLowerCase();
  if (k === 'shift') { if (shiftKey) { shiftKey = false; if (held.size) sendAxes(); } return; }
  if (k === 'z') { if (slowKey) { slowKey = false; if (held.size) sendAxes(); } return; }
  if (held.delete(k)) sendAxes();
}

// ---------------------------------------------------------------- the on-screen pads
function paintPads() {
  if (!parts || !pop || !pop.isConnected) return;
  for (const p of parts.pads) {
    p.knob.style.left = (50 + 38 * pad[p.ax]) + '%';
    p.knob.style.top = (50 - 38 * pad[p.ay]) + '%';
  }
}

// One square pad: drag from anywhere in it; the further from the middle, the faster. Letting go springs back to rest.
function makePad(label, ax, ay) {
  const knob = h('span', { class: 'fly-knob' });
  const el = h('div', { class: 'fly-pad', role: 'button', tabindex: '0', 'aria-label': label + ' pad' }, h('span', { class: 'fly-padname', text: label }), knob);
  const at = (e) => {
    const r = el.getBoundingClientRect();
    const dead = (v) => (Math.abs(v) < 0.12 ? 0 : Math.max(-1, Math.min(1, v)));
    pad[ax] = dead(((e.clientX - r.left) / r.width - 0.5) * 2.4);
    pad[ay] = dead((0.5 - (e.clientY - r.top) / r.height) * 2.4);
    sendAxes(); paintPads();
  };
  const up = () => { if (pad[ax] || pad[ay]) { pad[ax] = 0; pad[ay] = 0; sendAxes(); paintPads(); } };
  el.addEventListener('pointerdown', (e) => { e.preventDefault(); try { el.setPointerCapture(e.pointerId); } catch (err) { /* a synthetic pointer */ } if (!flyOn()) setOn(true); at(e); });
  el.addEventListener('pointermove', (e) => { if (e.buttons || e.pointerType === 'touch') { if (el.hasPointerCapture && el.hasPointerCapture(e.pointerId)) at(e); } });
  for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture']) el.addEventListener(ev, up);
  return { el, knob, ax, ay };
}

// A button that flies while it is held (up, down).
function holdBtn(text, label, axis, way) {
  const b = btn(text, () => {}, 'fly-hold', { 'aria-label': label });
  const up = () => { if (pad[axis]) { pad[axis] = 0; sendAxes(); } };
  b.addEventListener('pointerdown', (e) => { try { b.setPointerCapture(e.pointerId); } catch (err) { /* a synthetic pointer */ } if (!flyOn()) setOn(true); pad[axis] = way; sendAxes(); });
  for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture']) b.addEventListener(ev, up);
  return b;
}

// What it is doing, in plain words.
export function flyStatus(p) {
  if (!p || !p.on) return 'Off. Press Start (or V): then W A S D, Q E and the arrow keys fly the 3D model that is playing.';
  if (!p.target) return 'On, but no 3D model is playing. Launch one and the keys fly it.';
  const what = p.mode === 'model' ? 'the model itself (turn, tilt, roll, size)' : (p.view === 'fly' ? 'the camera through the fly-through' : 'the camera round the model');
  return 'You fly ' + what + '. ' + (p.active ? 'The Full show’s camera waits ' + p.idle_s + ' s after your last move.' : 'The Full show’s camera may move it until you do.');
}

function paint() {
  if (!flyBtn) return;
  const p = pk(), on_ = flyOn();
  flyBtn.classList.toggle('on', on_);
  flyBtn.setAttribute('aria-pressed', String(on_));
  const word = on_ ? (p && p.mode === 'model' ? ': MODEL' : ': CAMERA') : ' OFF';
  if (modeEl.textContent !== word) modeEl.textContent = word;
  if (!on_ && (held.size || anyAxis(pad))) letGo(false);
  if (!pop || !pop.isConnected) return;
  const st = on_ ? 'Stop' : 'Start';
  if (parts.start.textContent !== st) parts.start.textContent = st;
  parts.start.classList.toggle('on', on_);
  const mode = (p && p.mode) || 'camera';
  for (const b of parts.modes) { const yes = b.dataset.mode === mode; b.classList.toggle('on', yes); b.setAttribute('aria-pressed', String(yes)); }
  for (const b of parts.speeds) { const yes = b.dataset.speed === speed; b.classList.toggle('on', yes); b.setAttribute('aria-pressed', String(yes)); }
  if (p) {
    parts.idle.set(IDLE.some(([v]) => v === p.idle_s) ? p.idle_s : 8);
    if (document.activeElement !== parts.sign) parts.sign.checked = !!p.on_output;
  }
  const t = flyStatus(p);
  if (parts.status.textContent !== t) parts.status.textContent = t;
}

function openPop() {
  const p = pk() || {};
  const start = btn('Start', () => setOn(!flyOn()), 'sp-start wide', { 'aria-label': 'Start or stop flying by hand' });
  const modes = [['camera', 'Camera'], ['model', 'Model']].map(([v, l]) => btn(l, () => cmd({ cmd: 'humanfly', mode: v }), 'sp-style', { 'data-mode': v, 'aria-pressed': 'false', 'aria-label': 'Fly the ' + v }));
  const speeds = [['slow', 'Slow'], ['normal', 'Normal'], ['fast', 'Fast']].map(([v, l]) => btn(l, () => { speed = v; sendAxes(); paint(); }, 'sp-style', { 'data-speed': v, 'aria-pressed': 'false', 'aria-label': 'Fly speed ' + v }));
  const move = makePad('Move', 'x', 'z'), look = makePad('Look', 'lx', 'ly');
  const idle = makeSelect(IDLE, IDLE.some(([v]) => v === p.idle_s) ? p.idle_s : 8, (v) => cmd({ cmd: 'humanfly', idle_s: Number(v) }));
  idle.el.setAttribute('aria-label', 'Full show camera waits');
  const sign = h('input', { type: 'checkbox', 'aria-label': 'Show the FLY sign on the output', checked: !!p.on_output });
  sign.addEventListener('change', () => cmd({ cmd: 'humanfly', on_output: sign.checked }));
  const status = h('p', { class: 'sp-status', role: 'status', 'aria-live': 'polite', text: flyStatus(p) });
  parts = { start, modes, speeds, pads: [move, look], idle, sign, status };
  const body = h('div', { class: 'sp-pop fly-pop', 'data-ui': 'monitors.fly_menu' },
    h('div', { class: 'sp-head' }, h('strong', { text: 'Fly by hand' }), start),
    h('div', { class: 'sp-row', role: 'group', 'aria-label': 'What the keys fly' }, h('span', { class: 'clabel', text: 'Fly' }), ...modes),
    h('div', { class: 'fly-pads' }, move.el,
      h('div', { class: 'fly-updown' }, holdBtn('Up', 'Fly up', 'y', 1), holdBtn('Down', 'Fly down', 'y', -1)), look.el),
    h('div', { class: 'sp-row', role: 'group', 'aria-label': 'Speed' }, h('span', { class: 'clabel', text: 'Speed' }), ...speeds),
    h('div', { class: 'sp-row' }, btn('Stop', () => { letGo(false); cmd({ cmd: 'humanfly', stop: true }); }, '', { 'aria-label': 'Stop flying where it is' }),
      btn('Put back', () => cmd({ cmd: 'humanfly', reset: true }), '', { 'aria-label': 'Put back what you moved' })),
    h('label', { class: 'fld inline' }, h('span', { class: 'clabel', text: 'Full show waits' }), idle.el),
    h('label', { class: 'fld inline sp-ai' }, sign, h('span', { text: 'Show the FLY sign on the output' })),
    h('p', { class: 'dim fly-keys', text: 'Keys: W A S D move, Q E down / up, arrows or J L K I look, Shift fast, Z slow, Space stop, R put back, C camera / model, V on / off.' }),
    status);
  pop = popover(flyBtn, body);
  paint(); paintPads();
}

export function flyButton() {
  modeEl = h('span', { class: 'fly-mode', text: ' OFF' });
  flyBtn = h('button', { type: 'button', class: 'btn flybtn', 'aria-pressed': 'false', 'aria-label': 'Fly by hand', 'data-ui': 'monitors.fly' },
    h('span', { text: 'FLY' }), modeEl);
  flyBtn.addEventListener('click', openPop);
  if (!wired) {                                                         // once, however often the button is made
    wired = true;
    on('live', paint);
    document.addEventListener('keyup', keyUp);
    window.addEventListener('blur', () => letGo());                     // no key-up will come from another window
    document.addEventListener('visibilitychange', () => { if (document.hidden) letGo(); });
  }
  return flyBtn;
}
