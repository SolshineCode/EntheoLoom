// Fields of the newer driver kinds in the Sound sheet: "eq_band" (live FFT spectrum frequency window), "sidechain"
// (secondary audio input), "transition" (follow a transition's progress) and "breath" (weighted breathing follower).
// Ranges and defaults from stage/drivers.py validate().
import { h, btn, makeSelect, clamp } from './ui.js';
import { S } from './state.js';
import { plainSlider } from './control.js';

export const KIND_TIP = {
  audio: 'Sound band: the control follows how loud one part of the sound is, a voice in the music, or movement seen by a camera.',
  eq_band: 'EQ band: pick any frequency range on the live spectrum (or a quick preset like Kick, Snare, Vocal, Hats) and follow its level or each hit.',
  sidechain: 'Sidechain: follow a separate audio input (such as a DAW send or kick bus) by its level or each hit.',
  trigger: 'Hit: the control jumps on each kick, snare, hat or beat, or when singing starts, then falls back.',
  lfo: 'Wave: the control swings up and down by itself, in time or free, one way or both ways.',
  step: 'Steps: the control walks through steps you draw, in time with the beat.',
  clip: 'Clip curve: the control follows a curve over the playing clip.',
  macro: 'Dial: the control follows one of the eight dials.',
  transition: 'Transition: the control follows a transition as it runs, rising through it or peaking half way.',
  breath: 'Breath: follows a sound band like breathing: it has weight, can swing a little past, lets go slowly and keeps moving gently in silence.',
};
const SRC_WORDS = {
  level: 'Level', low: 'Low', mid: 'Mid', high: 'High', flux: 'Change', kick: 'Kick', snare: 'Snare', hat: 'Hat', onset: 'Any hit', beat: 'Every beat', bar: 'Every bar',
  voice: 'Voice (singing or speech)', voice_start: 'Singing starts',
  'room.motion': 'Room: movement', 'room.crowd': 'Room: crowd energy', 'room.x': 'Room: movement left-right', 'room.y': 'Room: movement up-down',
  'room.sway': 'Room: sway with the beat', 'room.hands': 'Room: hands up',
  'hand.seen': 'My hands: seen',
  ...Object.fromEntries(['left', 'right'].flatMap((s) => [['x', 'left-right'], ['y', 'height'], ['open', 'how open'], ['pinch', 'thumb to index finger'], ['speed', 'speed'], ['near', 'towards the camera']]
    .map(([k, l]) => ['hand.' + s + '_' + k, 'My ' + s + ' hand: ' + l]))),
};
// play.*: what somebody plays on the Play along card (stage/player.py). The numbered ones keep their number.
const PLAY_WORDS = {
  hit: 'hit', hard: 'how hard', held: 'note held', since: 'time since the hit', pitch: 'low to high', bright: 'dull to bright', level: 'loudness', busy: 'how fast',
  bend: 'pitch bend', press: 'pressing', light: 'light (never flashes)', turn: 'turning', pad: 'pad', move: 'movement', age: 'age of ring', power: 'strength of ring', place: 'place of ring',
};
function playWords(s) {
  const m = /^play\.([a-z]+)(\d*)$/.exec(s);
  return m && PLAY_WORDS[m[1]] ? 'Playing: ' + PLAY_WORDS[m[1]] + (m[2] ? ' ' + m[2] : '') : null;
}
export const srcWords = (s) => SRC_WORDS[s] || playWords(s) || (s.startsWith('band') ? 'Band ' + (Number(s.slice(4)) + 1) : s);
export const SOUND_FALLBACK = ['level', 'low', 'mid', 'high', 'flux', 'band0', 'band1', 'band2', 'band3', 'band4', 'band5', 'band6', 'band7',
  'voice', 'room.motion', 'room.crowd', 'room.x', 'room.y', 'room.sway', 'room.hands'];
const SRC_HELP = {
  voice: 'Voice: rises while someone sings or speaks in the music and falls back between phrases. Drums, pads and noise do not move it.',
  'room.motion': 'Room movement: how much of the camera picture is moving right now, against the most it has seen lately.',
  'room.crowd': 'Crowd energy: a slow average of the movement in the room. It rises over a few seconds when people start to dance.',
  'room.x': 'Left-right: where the movement is in the camera picture. The middle of the range is the centre of the picture.',
  'room.y': 'Up-down: where the movement is in the camera picture. The middle of the range is the centre of the picture.',
  'room.sway': 'Sway: rises when the movement in the room repeats in time with the tempo.',
  'room.hands': 'Hands up: the share of raised hands the pose model sees. Switch on Raised hands in Setup, Senses.',
  'hand.seen': 'My hands: full while the hands\' camera sees at least one of your hands.',
};
const isRoom = (s) => typeof s === 'string' && s.startsWith('room.');
const roomOn = () => !!(S.live && S.live.room && S.live.room.on);
const isHand = (s) => typeof s === 'string' && s.startsWith('hand.');
const handsOn = () => !!(S.live && S.live.livehands && S.live.livehands.on);
const ROOM_HINT = 'Room (camera) sources show here while a camera plays. In the Sources tab press Look for cameras, put the camera in a cell and launch it. '
  + 'Stage reads only movement from the picture: no frame is kept or sent anywhere.';

const EQ_LO = 20, EQ_HI = 20000;
const EQ_PRESET_FB = [
  { id: 'sub', lo_hz: 20, hi_hz: 80 }, { id: 'kick', lo_hz: 60, hi_hz: 150 },
  { id: 'snare', lo_hz: 150, hi_hz: 1200 }, { id: 'vocal', lo_hz: 300, hi_hz: 3400 },
  { id: 'hats', lo_hz: 5000, hi_hz: 16000 },
];
const EQ_PRESET_LABEL = { sub: 'Sub', kick: 'Kick', snare: 'Snare', vocal: 'Vocal', hats: 'Hats' };

const hzToX = (hz) => Math.log(clamp(hz, EQ_LO, EQ_HI) / EQ_LO) / Math.log(EQ_HI / EQ_LO);
const xToHz = (x) => EQ_LO * Math.pow(EQ_HI / EQ_LO, clamp(x, 0, 1));
const fmtHz = (hz) => (hz >= 1000 ? (hz / 1000).toFixed(hz >= 10000 ? 0 : 1).replace(/\.0$/, '') + ' kHz' : Math.round(hz) + ' Hz');

// Connected EQ spectrum canvases redrawn on every live packet.
let eqWidgets = [];

export function paintEqSpectra(live) {
  eqWidgets = eqWidgets.filter((w) => w.canvas.isConnected);
  const bins = live && live.audio && Array.isArray(live.audio.spectrum) ? live.audio.spectrum : null;
  for (const w of eqWidgets) w.draw(bins);
}

// Segmented two-or-more-option button row.
export function segRow(label, tip, pairs, value, onChange) {
  const row = h('div', { class: 'drv-seg', role: 'group', 'aria-label': label });
  const paint = (cur) => {
    row.replaceChildren(...pairs.map(([v, txt]) => btn(txt, () => { onChange(v); paint(v); }, v === cur ? 'on' : '',
      { 'aria-pressed': String(v === cur), title: tip })));
  };
  paint(value);
  return h('div', { class: 'fld fld-wide' }, h('span', { class: 'clabel', text: label }), row);
}

function eqSpectrumEditor(spec, commit) {
  const canvas = h('canvas', { class: 'eq-spec', width: 420, height: 84, 'aria-label': 'EQ frequency band selector' });
  const readout = h('span', { class: 'eq-range' });
  const updateReadout = () => { readout.textContent = fmtHz(spec.lo_hz || 60) + ' to ' + fmtHz(spec.hi_hz || 250); };
  updateReadout();

  const draw = (bins) => {
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#0e1118';
    ctx.fillRect(0, 0, W, H);
    // Subtle octave gridlines (100 Hz, 1 kHz, 10 kHz)
    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.lineWidth = 1;
    for (const f of [50, 100, 250, 500, 1000, 2500, 5000, 10000]) {
      const gx = Math.round(hzToX(f) * W) + 0.5;
      ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, H); ctx.stroke();
    }
    // Selected frequency window
    const x0 = hzToX(spec.lo_hz || 60) * W, x1 = hzToX(spec.hi_hz || 250) * W;
    ctx.fillStyle = 'rgba(84, 178, 255, 0.22)';
    ctx.fillRect(x0, 0, Math.max(2, x1 - x0), H);
    // Live 64-bin FFT bars
    if (bins && bins.length) {
      const n = bins.length;
      const bw = W / n;
      for (let i = 0; i < n; i++) {
        const v = clamp(Number(bins[i]) || 0, 0, 1);
        const bx = i * bw;
        const inBand = bx + bw >= x0 && bx <= x1;
        ctx.fillStyle = inBand ? 'rgba(110, 212, 255, 0.92)' : 'rgba(160, 175, 200, 0.32)';
        const bh = Math.max(1, v * (H - 6));
        ctx.fillRect(bx + 0.5, H - bh, Math.max(1, bw - 1), bh);
      }
    }
    // Draggable edge handles
    ctx.strokeStyle = '#7ad4ff';
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(x0, 0); ctx.lineTo(x0, H); ctx.moveTo(x1, 0); ctx.lineTo(x1, H); ctx.stroke();
    ctx.fillStyle = '#bfe8ff';
    ctx.fillRect(x0 - 3, H / 2 - 9, 6, 18);
    ctx.fillRect(x1 - 3, H / 2 - 9, 6, 18);
  };

  let drag = null;
  const relX = (e) => { const r = canvas.getBoundingClientRect(); return clamp((e.clientX - r.left) / (r.width || 1), 0, 1); };
  canvas.addEventListener('pointerdown', (e) => {
    const x = relX(e);
    const x0 = hzToX(spec.lo_hz || 60), x1 = hzToX(spec.hi_hz || 250);
    if (Math.abs(x - x0) < 0.04) drag = { mode: 'lo' };
    else if (Math.abs(x - x1) < 0.04) drag = { mode: 'hi' };
    else if (x > x0 && x < x1) drag = { mode: 'move', startX: x, x0, x1 };
    else drag = { mode: 'sweep', anchor: x };
    canvas.setPointerCapture(e.pointerId);
    e.stopPropagation();
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const x = relX(e);
    let nx0 = hzToX(spec.lo_hz || 60), nx1 = hzToX(spec.hi_hz || 250);
    if (drag.mode === 'lo') nx0 = Math.min(x, nx1 - 0.02);
    else if (drag.mode === 'hi') nx1 = Math.max(x, nx0 + 0.02);
    else if (drag.mode === 'move') {
      const span = drag.x1 - drag.x0;
      nx0 = clamp(drag.x0 + (x - drag.startX), 0, 1 - span);
      nx1 = nx0 + span;
    } else if (drag.mode === 'sweep') {
      nx0 = Math.min(drag.anchor, x);
      nx1 = Math.max(drag.anchor, x);
      if (nx1 - nx0 < 0.02) nx1 = Math.min(1, nx0 + 0.02);
    }
    spec.lo_hz = Math.round(xToHz(nx0));
    spec.hi_hz = Math.max(spec.lo_hz + 5, Math.round(xToHz(nx1)));
    updateReadout();
    draw(S.live && S.live.audio && S.live.audio.spectrum);
    commit();
  });
  const endDrag = () => { drag = null; };
  canvas.addEventListener('pointerup', endDrag);
  canvas.addEventListener('pointercancel', endDrag);

  const rawPre = S.meta && S.meta.drivers && S.meta.drivers.eq_presets;
  const presets = Array.isArray(rawPre) && rawPre.length ? rawPre : EQ_PRESET_FB;
  const presetBtns = presets.map((pr) => btn(EQ_PRESET_LABEL[pr.id] || pr.id, () => {
    spec.lo_hz = pr.lo_hz;
    spec.hi_hz = pr.hi_hz;
    updateReadout();
    draw(S.live && S.live.audio && S.live.audio.spectrum);
    commit();
  }, 'eq-pre', { title: 'Set EQ range to ' + fmtHz(pr.lo_hz) + ' – ' + fmtHz(pr.hi_hz) }));

  eqWidgets.push({ canvas, draw });
  draw(S.live && S.live.audio && S.live.audio.spectrum);
  return h('div', { class: 'eq-wrap' },
    h('div', { class: 'eq-head' }, h('span', { class: 'clabel', text: 'Frequency range' }), readout),
    canvas,
    h('div', { class: 'eq-presets' }, presetBtns));
}

// The "Listens to" field of a sound-following driver, with its groups: Sound, Voice, and Room (camera). The Room group is listed while
// a camera source feeds the room sensing (live.room.on), or when this driver already follows the room. Under it one line of help.
export function sourceFields(label, tip, sources, spec, dflt, commit, redraw) {
  const cur = spec.source || dflt;
  const groups = [['Sound', []], ['Voice', []], ['Room (camera)', []], ['My hands (camera)', []]];
  const showRoom = roomOn() || isRoom(cur), showHands = handsOn() || isHand(cur);
  for (const v of sources) {
    if (isHand(v)) { if (showHands) groups[3][1].push(v); } else if (isRoom(v)) { if (showRoom) groups[2][1].push(v); } else groups[v === 'voice' ? 1 : 0][1].push(v);
  }
  const el = h('select', { class: 'sel ', 'aria-label': label, title: tip },
    groups.filter((g) => g[1].length).map(([name, vals]) => h('optgroup', { label: name }, vals.map((v) => h('option', { value: v, text: srcWords(v) })))));
  el.value = cur;
  el.addEventListener('change', () => { spec.source = el.value; commit(); if (redraw) redraw(); });
  const out = [h('label', { class: 'fld' }, h('span', { class: 'clabel', text: label }), el)];
  const st = S.live && S.live.audio && S.live.audio.voice_status;
  let help = SRC_HELP[cur] || '';
  if (cur === 'voice' && st && (st.state === 'unavailable' || st.state === 'disabled')) help += ' Not running: ' + st.detail + '.';
  if (isRoom(cur) && !roomOn()) help += ' No camera is playing, so it reads 0 for now.';
  if (isHand(cur) && !handsOn()) help += ' The hands\' camera is off, so it reads 0 for now.';
  if (help) out.push(h('p', { class: 'drv-help', 'data-ui': 'drv.source_help', text: help }));
  if (!showRoom && sources.some(isRoom)) out.push(h('p', { class: 'drv-help', 'data-ui': 'drv.room_hint', text: ROOM_HINT }));
  return out;
}
const dm = () => (S.meta && S.meta.drivers) || {};
const list = (key, fb) => (Array.isArray(dm()[key]) && dm()[key].length ? dm()[key] : fb);

function pick(label, tip, pairs, value, onChange) {
  const s = makeSelect(pairs, value, onChange);
  s.el.setAttribute('aria-label', label);
  s.el.title = tip;
  return h('label', { class: 'fld' }, h('span', { class: 'clabel', text: label }), s.el);
}
function slide(label, tip, spec, key, lo, hi, dflt, commit, o = {}) {
  const v = spec[key] ?? dflt;
  const s = plainSlider({ label, lo, hi, value: v, step: o.step, format: o.format || ((x) => x.toFixed(2)), onInput: (x) => { spec[key] = o.int ? Math.round(x) : x; commit(); } });
  s.input.title = tip;
  s.el.title = tip;
  return s.el;
}

export const KIND_FIELDS = {
  eq_band: (spec, commit) => [
    eqSpectrumEditor(spec, commit),
    segRow('Moves with', 'Each hit reacts to sudden transients in this band; The level follows sustained loudness.',
      [['hit', 'Each hit'], ['level', 'The level']], spec.moves_with || 'level', (v) => { spec.moves_with = v; commit(); }),
    slide('Gain', 'How strongly this frequency band pushes the control (0 to 8).', spec, 'gain', 0, 8, 1.5, commit),
    slide('Floor (ignore quiet sound)', 'Ignore energy below this level.', spec, 'floor', 0, 0.95, 0, commit),
    slide('Attack (ms)', 'How fast it rises (ms).', spec, 'attack_ms', 0, 2000, 10, commit, { step: 1, format: (x) => Math.round(x) + '' }),
    slide('Release (ms)', 'How fast it falls back (ms).', spec, 'release_ms', 0, 5000, 160, commit, { step: 1, format: (x) => Math.round(x) + '' }),
  ],
  sidechain: (spec, commit) => {
    const sc = S.live && S.live.audio && S.live.audio.sidechain && S.live.audio.sidechain.input;
    const scName = (sc && sc.name && sc.name !== 'none') ? sc.name : 'No sidechain input selected';
    const scTip = sc && sc.name && sc.name !== 'none'
      ? 'Listening to sidechain input: ' + sc.name + (sc.ok === false ? ' (not working)' : '') + '. Change it from the Sound meters menu.'
      : 'Tap the Sound meters in the middle bar to choose a sidechain audio input (e.g. a DAW send or external bus).';
    return [
      h('p', { class: 'drv-help', text: 'Sidechain: ' + scName + '. ' + scTip }),
      segRow('Moves with', 'Each hit reacts to transients on the sidechain bus; The level follows sustained loudness.',
        [['hit', 'Each hit'], ['level', 'The level']], spec.moves_with || 'hit', (v) => { spec.moves_with = v; commit(); }),
      slide('Gain', 'How strongly the sidechain bus pushes the control (0 to 8).', spec, 'gain', 0, 8, 1.5, commit),
      slide('Floor (ignore quiet sound)', 'Ignore sidechain sound below this level.', spec, 'floor', 0, 0.95, 0, commit),
      slide('Attack (ms)', 'How fast it rises (ms).', spec, 'attack_ms', 0, 2000, 5, commit, { step: 1, format: (x) => Math.round(x) + '' }),
      slide('Release (ms)', 'How fast it falls back (ms).', spec, 'release_ms', 0, 5000, 140, commit, { step: 1, format: (x) => Math.round(x) + '' }),
    ];
  },
  transition: (spec, commit) => [
    pick('Follows', 'Which transition to follow: this layer\'s own, or the most recent launch of a whole column (it ends when the last layer\'s transition ends).',
      list('transition_sources', ['layer', 'comp']).map((v) => [v, v === 'comp' ? 'Whole column launch' : 'This layer\'s transition']), spec.source || 'layer',
      (v) => { spec.source = v; commit(); }),
    pick('Shape', 'Rise: the control climbs from 0 to 1 as the transition runs. Peak: strongest half way, back to 0 at both ends.',
      list('transition_shapes', ['ramp', 'peak']).map((v) => [v, v === 'peak' ? 'Peak half way' : 'Rise through it']), spec.shape || 'ramp',
      (v) => { spec.shape = v; commit(); }),
    h('p', { class: 'dim small-note', text: 'Nothing moves while no transition runs.' }),
  ],
  breath: (spec, commit, redraw) => [
    ...sourceFields('Listens to', 'What it breathes with: a part of the sound, a voice, or movement seen by a camera.', list('audio_sources', SOUND_FALLBACK), spec, 'low', commit, redraw),
    slide('Strength', 'Strength: how much the sound pushes it (0 to 8).', spec, 'gain', 0, 8, 1, commit),
    slide('Ignore quiet sound', 'Sound below this level is ignored.', spec, 'floor', 0, 0.95, 0, commit),
    slide('Weight (seconds)', 'Weight: how long it takes to arrive at a new level, in seconds. Heavier is slower and smoother.', spec, 'weight_s', 0.1, 4, 0.6, commit),
    slide('Bounce', 'Bounce: 0 arrives without overshooting, 1 swings clearly past and settles back.', spec, 'bounce', 0, 1, 0.15, commit),
    slide('Slow exhale', 'Slow exhale: letting go is this many times slower than taking in (1 to 8).', spec, 'exhale', 1, 8, 2, commit),
    slide('Wander', 'Wander: how much of the range keeps moving by itself on slow waves, even in silence.', spec, 'drift', 0, 1, 0.2, commit),
    slide('Wander time (seconds)', 'Wander time: seconds for one slow wave (4 to 120).', spec, 'drift_s', 4, 120, 20, commit, { step: 1, format: (x) => Math.round(x) + ' s' }),
    slide('Wander pattern', 'Wander pattern: a different number gives a different, repeatable wander.', spec, 'seed', 0, 9999, 0, commit, { step: 1, int: true, format: (x) => String(Math.round(x)) }),
  ],
};
