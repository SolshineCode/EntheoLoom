// The Motion section of the Clip panel: a kind (None, Pass, Approach, Recede, Orbit, Drift), that kind's controls built from
// meta().motions with the standard control component, and one-tap presets that only set ordinary values.
import { h, btn } from './ui.js';
import { cmd, newGesture } from './api.js';
import { S } from './state.js';
import { makeControl } from './control.js';
import { pretty } from './fxlist.js';

const KINDS = [
  ['none', 'None', 'The clip fills the frame.'],
  ['pass', 'Pass', 'Crosses the picture in a straight line, from any direction.'],
  ['approach', 'Approach', 'Starts as a point in the distance and grows as it comes toward you, passing through or beside you.'],
  ['recede', 'Recede', 'The reverse of Approach: from around you into the distance.'],
  ['orbit', 'Orbit', 'Circles a centre, passing in front and behind, bigger and brighter when near.'],
  ['drift', 'Drift', 'Wanders slowly with no fixed path.'],
];
export const MOTION_KINDS = KINDS.map((k) => k[0]);

const LABELS = {
  angle: 'Direction', speed: 'Speed', count: 'How many', spread: 'Spread', size: 'Size', spin: 'Spin', bob: 'Sway', seed: 'Variation',
  x: 'Centre across', y: 'Centre up', far_fade: 'Fade in from far', near_fade: 'Fade out when near', radius: 'Radius', tilt: 'Tilt', range: 'Range',
};
const TIPS = {
  angle: 'Which way it travels. 0 is to the right, a quarter turn is up.', speed: 'How fast it goes. At 1 one trip takes 4 beats. Below 0 it runs backwards.',
  count: 'How many copies travel at once.', spread: 'How far apart the paths are. At 0 they all take the same line.',
  size: 'How big it is.', spin: 'How fast it turns as it goes.', bob: 'A gentle sideways sway.', seed: 'Change this number for a different arrangement of the copies.',
  x: 'The middle point, from left to right.', y: 'The middle point, from bottom to top.', far_fade: 'How long it fades in at a distance.',
  near_fade: 'How long it fades out as it fills the view.', radius: 'How wide the circle is.', tilt: 'How much the circle leans away from you.', range: 'How far it wanders.',
};
// What the phase does, in a sentence for each kind.
const HINTS = {
  none: '',
  pass: 'One crossing takes 4 beats at speed 1. With several copies they follow each other along the same trip.',
  approach: 'Each copy takes 4 beats to arrive at speed 1. Several copies are spaced evenly in depth, so the stream never stops.',
  recede: 'Each copy takes 4 beats to leave at speed 1. Several copies are spaced evenly in depth.',
  orbit: 'One full circle takes 4 beats at speed 1. Copies are spaced evenly around the circle.',
  drift: 'The wandering repeats about every 4 beats at speed 1. More copies fill more of the picture.',
};
// One tap, ordinary values: nothing is locked, every slider can still be moved or driven afterwards.
const PRESETS = {
  pass: [['Left to right', { angle: 0 }], ['Right to left', { angle: 0.5 }], ['Rising', { angle: 0.25 }], ['Falling', { angle: 0.75 }]],
  approach: [['Straight through you', { spread: 0 }], ['Swarm past', { count: 12, spread: 0.6 }], ['Slow and huge', { speed: 0.4, size: 1.0 }]],
  recede: [['Straight away', { spread: 0 }], ['Scatter into the distance', { count: 12, spread: 0.8 }]],
  orbit: [['Halo', { count: 1, radius: 0.4, tilt: 0.1, size: 0.5 }], ['Ring of copies', { count: 8, radius: 0.6, tilt: 0.3 }]],
  drift: [['Slow cloud', { count: 8, range: 0.9, speed: 0.3 }]],
};

export const motionOf = (slot) => (slot && slot.motion && slot.motion.kind) || 'none';

// target: "clip/<deck>/<layer>/<column>"; slot: the slot as the panel shows it (live, or its pending copy on NEXT).
export function motionSection(target, slot, cell) {
  const kind = motionOf(slot);
  const defs = (S.meta && S.meta.motions) || {};
  const [deck, layer, column] = cell;
  const kinds = h('div', { class: 'motion-kinds row-inline', role: 'group', 'aria-label': 'Motion kind' });
  for (const [k, label, desc] of KINDS) {
    kinds.appendChild(h('button', { type: 'button', class: 'btn' + (k === kind ? ' on' : ''), text: label, 'data-kind': k, 'aria-pressed': String(k === kind),
      title: label + ': ' + desc, onclick: () => { if (k !== kind) cmd({ cmd: 'slot_motion', deck, layer, column, kind: k }); } }));
  }
  const desc = KINDS.find((k) => k[0] === kind) || KINDS[0];
  const box = h('div', { class: 'motion', 'data-ui': 'clippanel.motion' },
    h('div', { class: 'sub', text: 'MOTION' }), kinds, h('p', { class: 'dim motion-desc', text: desc[2] }));
  const def = defs[kind];
  if (kind !== 'none' && def) {
    const presets = PRESETS[kind] || [];
    if (presets.length) {
      box.appendChild(h('div', { class: 'motion-presets row-inline' }, presets.map(([label, vals]) =>
        btn(label, () => { const g = newGesture(); for (const [name, value] of Object.entries(vals)) cmd({ cmd: 'set', path: target + '/motion/' + name, value, g }); }, '',
          { title: label + ': sets ' + Object.keys(vals).map((n) => (LABELS[n] || pretty(n)).toLowerCase()).join(', ') + ' to a ready-made value. You can still move every slider.' }))));
    }
    box.appendChild(h('div', { class: 'ctlgrid' }, def.params.map((p) => {
      const c = makeControl({ path: target + '/motion/' + p.name, label: LABELS[p.name] || pretty(p.name), p, compact: true });
      c.el.title = TIPS[p.name] || '';
      return c.el;
    })));
    if (HINTS[kind]) box.appendChild(h('p', { class: 'dim motion-hint', text: HINTS[kind] }));
  }
  return box;
}
