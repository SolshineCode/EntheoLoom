// The gestures the hands on the wall can hold (stage/mapping/mudras.py): a picker with small pictures, several in turn, and a pose of one's own.
import { h, btn } from './ui.js';
import { cmd } from './api.js';
import { M } from './mapping_state.js';
import { nfold } from './clip_opts.js';

const state = () => (M.data && M.data.mudras) || { all: [], names: [], every: 0, own: {}, steps: [0, 1, 2, 4, 8, 16] };
const SLIDERS = [['Thumb', 0, 1], ['Index finger', 0, 1], ['Middle finger', 0, 1], ['Ring finger', 0, 1], ['Little finger', 0, 1],
  ['Thumb against the fingers', 0, 1], ['Spread', 0, 1], ['Wrist up or down', -1, 1], ['Wrist to the side', -0.6, 0.6]];
const own = { v: [0.1, 0.05, 0.05, 0.05, 0.05, 0.1, 0.3, 0.3, 0], timer: null };
let box = null, several = false;

// Nine sliders make the 19 numbers of a pose: a finger's three joints close together.
export function poseOf(v) {
  const j = [];
  for (let d = 0; d < 5; d++) j.push(0.85 * v[d], v[d], 0.75 * v[d]);
  return [...j, v[6], v[7], v[8], v[5]].map((x) => Math.round(x * 1000) / 1000);
}

function play(name) {
  const s = state();
  let names = [name];
  if (several) names = s.names.includes(name) ? s.names.filter((n) => n !== name) : [...s.names, name];
  cmd({ cmd: 'mudra', names, every: several && names.length > 1 ? s.every || 4 : 0 });
}

function tile(name, label, tip, i, on) {
  const pic = h('span', { class: 'mudra-pic', style: i >= 0 ? `background-position: ${-64 * i}px 0` : 'background-image: none' });
  const b = btn('', () => play(name), 'mudra' + (on ? ' on' : ''), { 'aria-label': 'Hold ' + label, 'aria-pressed': String(on), title: tip });
  b.append(pic, h('span', { class: 'mudra-name', text: label }));
  return b;
}

function tryPose() {
  clearTimeout(own.timer);
  own.timer = setTimeout(() => { cmd({ cmd: 'mudra', save: 'draft', pose: poseOf(own.v) }); cmd({ cmd: 'mudra', names: ['draft'], every: 0 }); }, 60);
}

function editor() {
  const name = h('input', { type: 'text', class: 'txt', maxlength: 32, 'aria-label': 'Name of the pose', placeholder: 'name of the pose' });
  return nfold('ownpose', 'A POSE OF YOUR OWN', 'mapping.own_pose', () => '', [
    ...SLIDERS.map(([label, lo, hi], i) => h('label', { class: 'fld' }, h('span', { class: 'clabel', text: label }),
      h('input', { type: 'range', min: lo, max: hi, step: 0.01, value: own.v[i], 'aria-label': 'Pose: ' + label.toLowerCase(), oninput: (e) => { own.v[i] = Number(e.target.value); tryPose(); } }))),
    h('div', { class: 'row-inline' }, name, btn('Save', () => {
      const n = name.value.trim().toLowerCase().replace(/[^a-z0-9_-]+/g, '-').replace(/^[-_]+|[-_]+$/g, '');
      if (n) { cmd({ cmd: 'mudra', save: n, pose: poseOf(own.v) }); cmd({ cmd: 'mudra', names: [n], every: 0 }); if (state().own.draft) cmd({ cmd: 'mudra', forget: 'draft' }); name.value = ''; }
    }, '', { title: 'Keeps this pose under its name, with this mapping.' }))]);
}

export function paintMudras() {
  if (!box) return;
  const s = state(), sig = JSON.stringify([s, several]);
  if (box.dataset.sig === sig) return;
  box.dataset.sig = sig;
  const mine = Object.keys(s.own).filter((n) => n !== 'draft');
  box.replaceChildren(
    h('div', { class: 'row-inline' },
      btn('Free movement', () => cmd({ cmd: 'mudra', names: [] }), 'toggle' + (s.names.length ? '' : ' on'), { 'aria-pressed': String(!s.names.length), title: 'The hands move by themselves and cast on strong beats.' }),
      btn('Several', () => { several = !several; paintMudras(); }, 'toggle' + (several ? ' on' : ''), { 'aria-pressed': String(several), title: 'Tap several gestures: the hands hold them in turn.' }),
      s.names.length > 1 ? h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Next after' }), h('select', { class: 'sel', 'aria-label': 'Bars until the next gesture', onchange: (e) => cmd({ cmd: 'mudra', every: Number(e.target.value) }) },
        s.steps.map((n) => h('option', { value: n, selected: n === s.every, text: n === 0 ? 'stay' : n === 1 ? '1 bar' : n + ' bars' })))) : null),
    h('div', { class: 'mudras' }, s.all.map((m, i) => tile(m.name, m.label, m.what + ' (' + m.tradition + ')', i, s.names.includes(m.name))),
      mine.map((n) => h('span', { class: 'mudra-own' }, tile(n, n, 'A pose of your own', -1, s.names.includes(n)),
        btn('×', () => cmd({ cmd: 'mudra', forget: n }), 'mudra-x', { 'aria-label': 'Forget ' + n, title: 'Forget this pose' })))));
}

export function mudraPicker() {
  box = h('div', { class: 'mudrabox', role: 'group', 'aria-label': 'Mudras' });
  paintMudras();
  return [box, h('p', { class: 'dim hint', text: 'These gestures belong to Buddhist and Hindu traditions and to yoga. Show them whole and calmly. Where they come from: docs/MUDRAS.md.' }), editor()];
}
