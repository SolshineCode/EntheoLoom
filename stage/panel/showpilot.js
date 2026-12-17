// FULL SHOW: the second mode of the autopilot, next to the AUTOPILOT switch in the middle bar. Pressing it opens a small
// popover: Start / Stop, the style (Calm, Flow, Peak), how often the scene changes, when it takes over again after you
// touch a control, and whether the AI may set the direction. The status line reads the live packet's `showpilot`
// (DESIGN.md "Full show (show pilot)"). The per-layer AUTOPILOT switch is unchanged (layer_opts.js).
import { h, btn, makeSelect, popover } from './ui.js';
import { cmd } from './api.js';
import { S, on } from './state.js';
import { openTheme, statusText as themeText } from './theme.js';

const STYLES = [['calm', 'Calm'], ['flow', 'Flow'], ['peak', 'Peak']];
const EVERY = [4, 8, 16, 32].map((n) => [n, 'every ' + n + ' bars']);
const RESUME = [[0, 'Never (press Start)'], [8, 'after 8 quiet bars'], [16, 'after 16 quiet bars'], [32, 'after 32 quiet bars']];

let spBtn = null, pop = null, statusEl = null, startBtn = null, styleBtns = [], everySel = null, resumeSel = null, aiBox = null, flyBox = null, flyEl = null, morphBox = null;
let wantOn = null, wantAt = -1e9, themeEl = null;

const pk = () => (S.live && S.live.showpilot && typeof S.live.showpilot === 'object' ? S.live.showpilot : null);
const isOn = () => (performance.now() - wantAt < 1500 && wantOn !== null ? wantOn : !!(pk() && pk().on));

// Only the field that changed, with `on` as it is (the engine keeps the others): two quick changes never undo each other
// before the packet catches up. While the show is paused a setting change never hands control back: only the Hand back
// button does (it adds `resume`).
function send(fields) {
  cmd(Object.assign({ cmd: 'showpilot', on: isOn() }, fields));
}

// The status line: what it is doing now, in plain words.
export function statusText(p) {
  if (!p || !p.on) return 'Full show is off. Press Start and it plays the set by itself.';
  if (p.paused_by_operator) {
    return 'Paused: you took the controls. ' + (p.resume_after_bars ? 'It takes over again after ' + p.resume_after_bars + ' bars without a touch.' : 'Press Hand back when you are done.');
  }
  if (/^nothing to play|^no layer|^no clip would show|^nothing that would show/.test(p.reason || '')) return 'Full show: ' + p.reason;
  if (p.quiet) return 'Full show: no sound, so scenes change slowly. It picks up when the music is back.';
  const n = typeof p.next_change_in_bars === 'number' ? Math.max(1, Math.ceil(p.next_change_in_bars - 1e-6)) : null;
  const style = (p.direction && p.direction.style) || p.style;
  return 'Full show: ' + style + (n !== null ? ', next scene in ' + n + (n === 1 ? ' bar' : ' bars') : '') +
    ', energy ' + (Number(p.energy) || 0).toFixed(2) + (p.vocal ? ', vocals' : '') + (p.direction && p.direction.mood ? ' (AI: ' + p.direction.mood.join(', ') + ')' : '');
}

function paint() {
  if (!spBtn) return;
  const p = pk();
  const on_ = isOn(), paused = !!(p && p.on && p.paused_by_operator);
  spBtn.classList.toggle('on', on_ && !paused);
  spBtn.classList.toggle('paused', on_ && paused);
  spBtn.setAttribute('aria-pressed', String(on_));
  if (!pop || !pop.isConnected) return;
  const t = statusText(p);
  if (statusEl.textContent !== t) statusEl.textContent = t;
  const st = on_ ? (paused ? 'Hand back' : 'Stop') : 'Start';
  if (startBtn.textContent !== st) startBtn.textContent = st;
  startBtn.classList.toggle('on', on_ && !paused);
  const cur = (p && p.style) || 'flow';
  for (const b of styleBtns) {
    const yes = b.dataset.style === cur;
    b.classList.toggle('on', yes);
    b.setAttribute('aria-pressed', String(yes));
  }
  if (p) {
    everySel.set(p.scene_bars || 8);
    resumeSel.set(p.resume_after_bars || 0);
    if (document.activeElement !== aiBox) aiBox.checked = !!p.ai;
    if (document.activeElement !== flyBox) flyBox.checked = p.flight !== false;
    if (morphBox && document.activeElement !== morphBox) morphBox.checked = p.morph !== false;
  }
  const fl = S.live && S.live.flight;
  const ft = fl && fl.on && fl.reason ? 'Camera: ' + fl.reason : '';
  if (flyEl.textContent !== ft) flyEl.textContent = ft;
  if (flyEl.hidden !== !ft) flyEl.hidden = !ft;
  const th = S.live && S.live.theme && S.live.theme.run ? themeText(S.live.theme) : '';
  if (themeEl.textContent !== th) themeEl.textContent = th;
  if (themeEl.hidden !== !th) themeEl.hidden = !th;
}

function openPop() {
  const p = pk() || {};
  statusEl = h('p', { class: 'sp-status', role: 'status', 'aria-live': 'polite', text: statusText(p) });
  startBtn = btn('Start', () => {
    const p2 = pk();
    const paused = !!(p2 && p2.on && p2.paused_by_operator);
    const next = !(isOn() && !paused);                             // Start, Stop, or (paused) Hand back = on again
    wantOn = next; wantAt = performance.now();
    send(paused ? { on: true, resume: true } : { on: next });
    paint();
  }, 'sp-start wide', { 'aria-label': 'Start or stop the full show' });
  styleBtns = STYLES.map(([v, l]) => btn(l, () => { send({ style: v }); }, 'sp-style', { 'data-style': v, 'aria-pressed': 'false',
    title: { calm: 'Calm: one layer at a time, quiet clips, long fades.', flow: 'Flow: follows the music, one or two layers, medium fades.', peak: 'Peak: two or three layers, lively clips, short fades.' }[v] }));
  everySel = makeSelect(EVERY, p.scene_bars || 8, (v) => send({ scene_bars: Number(v) }));
  everySel.el.setAttribute('aria-label', 'Change the scene');
  resumeSel = makeSelect(RESUME, p.resume_after_bars || 0, (v) => send({ resume_after_bars: Number(v) }));
  resumeSel.el.setAttribute('aria-label', 'Take over again');
  aiBox = h('input', { type: 'checkbox', 'aria-label': 'Let the AI set direction', checked: !!p.ai });
  aiBox.addEventListener('change', () => send({ ai: aiBox.checked }));
  flyBox = h('input', { type: 'checkbox', 'aria-label': 'Fly 3D models', checked: p.flight !== false, 'data-ui': 'midbar.showpilot_flight' });
  flyBox.addEventListener('change', () => send({ flight: flyBox.checked }));
  morphBox = h('input', { type: 'checkbox', 'aria-label': 'Morph 3D models into each other', checked: p.morph !== false, 'data-ui': 'midbar.showpilot_morph' });
  morphBox.addEventListener('change', () => send({ morph: morphBox.checked }));
  flyEl = h('p', { class: 'sp-flight dim', role: 'status', hidden: true });
  themeEl = h('p', { class: 'sp-flight dim', role: 'status', hidden: true });
  const body = h('div', { class: 'sp-pop', 'data-ui': 'midbar.showpilot_menu' },
    h('div', { class: 'sp-head' }, h('strong', { text: 'Full show' }), startBtn),
    h('p', { class: 'dim sp-intro', text: 'Plays the whole set by itself: it changes scenes on the phrase lines, follows the energy of the music and lets the picture breathe. Never touches master or BLACKOUT.' }),
    h('div', { class: 'sp-row', role: 'group', 'aria-label': 'Style' }, h('span', { class: 'clabel', text: 'Style' }), ...styleBtns),
    h('label', { class: 'fld inline' }, h('span', { class: 'clabel', text: 'Change' }), everySel.el),
    h('label', { class: 'fld inline' }, h('span', { class: 'clabel', text: 'After you touch' }), resumeSel.el),
    h('label', { class: 'fld inline sp-ai' }, aiBox, h('span', { text: 'Let the AI set direction' })),
    h('label', { class: 'fld inline sp-ai', title: 'Morph 3D models: when the Full show changes a layer from one 3D model to another, the first model re-forms into the next (melting, unfolding or opening from the middle) instead of fading. Anything else still fades.' }, morphBox, h('span', { text: 'Morph 3D models into each other' })),
    h('label', { class: 'fld inline sp-ai', title: "Fly 3D models: while the Full show runs it moves the camera of a playing 3D model slowly, phrase by phrase (in close, round it, back out). It never jumps. Touch any of the model's Close, Aim, Orbit, Graze or Glide controls and the camera is yours. When it stops, the clip gets its own values back." }, flyBox, h('span', { text: 'Fly 3D models' })),
    statusEl, flyEl,
    btn('Theme show...', () => openTheme(spBtn), 'wide', { 'data-ui': 'midbar.showpilot_theme', title: 'A show on a theme you state ("Human Evolution"): Stage makes a storyboard of chapters from your clips and 3D models, and the Full show plays it. It can also record it as a video.' }),
    themeEl);
  pop = popover(spBtn, body);
  paint();
}

export function showpilotButton() {
  spBtn = h('button', { type: 'button', class: 'btn autopilot showpilot', 'aria-pressed': 'false', 'aria-label': 'Full show', 'data-ui': 'midbar.showpilot' },
  h('span', { text: 'FULL' }), h('span', { text: 'SHOW' }));
  spBtn.addEventListener('click', openPop);
  on('live', paint);
  return spBtn;
}
