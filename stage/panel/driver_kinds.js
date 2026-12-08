// Fields of the newer driver kinds in the Sound sheet: "transition" (follow a transition's progress) and "breath" (a weighted,
// breathing follower of a sound band). Ranges and defaults from stage/drivers.py validate().
import { h, makeSelect } from './ui.js';
import { S } from './state.js';
import { plainSlider } from './control.js';

export const KIND_TIP = {
  audio: 'Sound band: the control follows how loud one part of the sound is.',
  trigger: 'Hit: the control jumps on each kick, snare, hat or beat, then falls back.',
  lfo: 'Wave: the control swings up and down by itself, in time or free.',
  step: 'Steps: the control walks through steps you draw, in time with the beat.',
  clip: 'Clip curve: the control follows a curve over the playing clip.',
  macro: 'Dial: the control follows one of the eight dials.',
  transition: 'Transition: the control follows a transition as it runs, rising through it or peaking half way.',
  breath: 'Breath: follows a sound band like breathing: it has weight, can swing a little past, lets go slowly and keeps moving gently in silence.',
};
const SRC_WORDS = { level: 'Level', low: 'Low', mid: 'Mid', high: 'High', flux: 'Change' };
const srcWords = (s) => SRC_WORDS[s] || (s.startsWith('band') ? 'Band ' + (Number(s.slice(4)) + 1) : s);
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
  breath: (spec, commit) => [
    pick('Listens to', 'The part of the sound it breathes with.', list('audio_sources', ['level', 'low', 'mid', 'high']).map((v) => [v, srcWords(v)]), spec.source || 'low',
      (v) => { spec.source = v; commit(); }),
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
