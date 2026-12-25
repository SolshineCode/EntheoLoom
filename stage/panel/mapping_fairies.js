// Fairies that live behind the mapped things (stage/mapping/fairies.py). Their controls belong to the show (comp/fairy_...); which surface hides them
// is a choice of each surface (surf set fairy); one act at once is the command `fairy`.
import { h, btn } from './ui.js';
import { cmd, sender, newGesture } from './api.js';
import { selId, surfaces } from './mapping_state.js';
import { baseOf, paramInfo } from './state.js';
import { makeControl } from './control.js';
import { nfold } from './clip_opts.js';

// name: [label, what it does] as in fairies.py CONTROLS
export const FAIRY = {
  fairy_on: ['Fairies', 'Small glowing fairies live behind the mapped things. Switched off, each one hides first.'],
  fairy_count: ['How many', 'Fairies in the room.'],
  fairy_shy: ['How shy', '0 they are out most of the time, 1 they mostly peek and hide.'],
  fairy_size: ['Size', 'How tall, in projector pixels. Smaller by themselves where the leaves are too small to hide them.'],
  fairy_light: ['Light', 'How bright they and their light on the wall are.'],
  fairy_colour: ['Colour', '0 each has its own colours, else one place in the rainbow for their light.'],
  fairy_look: ['Soft or neon', '0 neon lines while the neon look is on and soft light otherwise, 1 soft light, 2 neon lines.'],
  fairy_music: ['Follow the music', 'Calm music brings them out, some beats make one dart, a loud drop sends them hiding or whirling.'],
  fairy_edge: ['Dark edge', 'Projector pixels beside a real thing that stay dark. More where light falls on the rim of a leaf.'],
  fairy_front: ['Pass in front', 'How often one flies before a leaf instead of behind it, or sits down on its edge.'],
};
export const FAIRY_WORDS = { auto: 'By itself', behind: 'They hide behind it', front: 'They pass before it', off: 'They keep off it' };
export const FAIRY_TIP = 'What this surface is for the fairies. By itself: things hide them, walls are flown over, a ceiling is left alone, and a cloth that hangs on a wall hides them. They keep off it: nothing of them is ever drawn on it.';
const ACTS = [['Peek', 'peek', 'One looks out and hides again.'], ['Cross', 'cross', 'One comes out, flies across the wall and hides behind something else.'], ['Wave', 'wave', 'One waves at the audience.'],
  ['Sit down', 'land', 'One sits down on an edge and swings its legs.'], ['Caught', 'caught', 'One peeks, sees that it is seen, ducks, and dares another look.'], ['Chase', 'chase', 'Two chase each other.'], ['Hands', 'hands', 'Two take hands and dance.'], ['Whisper', 'whisper', 'One tells another a secret.'], ['Whirl', 'whirl', 'Those that are out whirl round each other. It needs two in the air.'], ['Hide', 'hide', 'All of them hide.']];

function control(name) {
  const c = makeControl({ path: 'comp/' + name, label: FAIRY[name][0], p: paramInfo('comp', name), tip: FAIRY[name][1] }).el;
  c.querySelector('input').setAttribute('aria-label', 'Fairies: ' + FAIRY[name][0].toLowerCase());
  const s = c.querySelector('.sound');
  if (s) s.setAttribute('aria-label', 'Sound for fairies: ' + FAIRY[name][0].toLowerCase());
  return c;
}
const on = () => (baseOf('comp/fairy_on') || 0) > 0.02;
let sw = null;
export function paintFairies() {
  if (!sw) return;
  sw.textContent = on() ? 'On' : 'Off';
  sw.classList.toggle('on', on());
  sw.setAttribute('aria-pressed', String(on()));
}
function act(name) {
  const s = surfaces().find((x) => x.id === selId());
  const c = { cmd: 'fairy', act: name };
  if (s && s.role === 'object' && (name === 'peek' || name === 'land' || name === 'cross' || name === 'caught')) c.at = s.id;
  cmd(c);
}
export function fairiesCard() {
  sw = btn('Off', () => sender.sendNow({ cmd: 'set', path: 'comp/fairy_on', value: on() ? 0 : 1, g: newGesture() }), 'toggle',
    { 'aria-label': 'Fairies behind the mapped things', title: FAIRY.fairy_on[1] });
  paintFairies();
  return h('section', { class: 'mcard', 'aria-label': 'Fairies' }, h('h3', { class: 'mcard-h', text: 'Fairies' }),
    h('div', { class: 'row-inline' }, sw, h('span', { class: 'dim hint', text: 'They look out from behind the real things, over any film or look.' })),
    ['fairy_count', 'fairy_shy', 'fairy_size', 'fairy_colour'].map(control),
    h('div', { class: 'row-inline', 'data-ui': 'mapping.fairy_acts' }, h('span', { class: 'clabel', text: 'Now' }), ACTS.map(([text, name, title]) => btn(text, () => act(name), 'small', { 'aria-label': 'Fairies: ' + text.toLowerCase(), title }))),
    nfold('fairies', 'MORE', 'mapping.fairies_more', () => '', ['fairy_light', 'fairy_look', 'fairy_music', 'fairy_front', 'fairy_edge'].map(control)),
    h('p', { class: 'dim hint', text: 'Peek, Cross and Sit down begin at the selected surface when it is an object. Each surface can say what it is for them. They need outlines that fit: a leaf drawn too small shows it at once.' }));
}
