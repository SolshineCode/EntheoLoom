// Fields of the newer driver kinds in the Sound sheet: "transition" (follow a transition's progress) and "breath" (a weighted,
// breathing follower of a sound band). Ranges and defaults from stage/drivers.py validate().
import { h, makeSelect } from './ui.js';
import { S } from './state.js';
import { plainSlider } from './control.js';

export const KIND_TIP = {
  audio: 'Sound band: the control follows how loud one part of the sound is, a voice in the music, or movement seen by a camera.',
  trigger: 'Hit: the control jumps on each kick, snare, hat or beat, or when singing starts, then falls back.',
  lfo: 'Wave: the control swings up and down by itself, in time or free.',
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
};
export const srcWords = (s) => SRC_WORDS[s] || (s.startsWith('band') ? 'Band ' + (Number(s.slice(4)) + 1) : s);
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
};
const isRoom = (s) => typeof s === 'string' && s.startsWith('room.');
const roomOn = () => !!(S.live && S.live.room && S.live.room.on);
const ROOM_HINT = 'Room (camera) sources show here while a camera plays. In the Sources tab press Look for cameras, put the camera in a cell and launch it. '
  + 'Stage reads only movement from the picture: no frame is kept or sent anywhere.';

// The "Listens to" field of a sound-following driver, with its groups: Sound, Voice, and Room (camera). The Room group is listed while
// a camera source feeds the room sensing (live.room.on), or when this driver already follows the room. Under it one line of help.
export function sourceFields(label, tip, sources, spec, dflt, commit, redraw) {
  const cur = spec.source || dflt;
  const groups = [['Sound', []], ['Voice', []], ['Room (camera)', []]];
  const showRoom = roomOn() || isRoom(cur);
  for (const v of sources) {
    if (isRoom(v)) { if (showRoom) groups[2][1].push(v); } else groups[v === 'voice' ? 1 : 0][1].push(v);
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
