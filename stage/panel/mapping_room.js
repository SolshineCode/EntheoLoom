// The room look: light that flows round the outlines of whatever is mapped (stage/mapping/room.py). Its controls belong to the show
// (comp/room_...); which surface shows it is a choice of each surface (surf set look).
import { h, btn } from './ui.js';
import { sender, newGesture } from './api.js';
import { baseOf, paramInfo } from './state.js';
import { ROOM, roomLabel } from './room_words.js';
import { makeControl } from './control.js';
import { nfold } from './clip_opts.js';

const FIRST = ['room_strength', 'room_speed', 'room_size', 'room_music'];
const REST = ['room_width', 'room_fine', 'room_wave', 'room_hue', 'room_range', 'room_tint', 'room_walls', 'room_film', 'room_edge', 'room_from', 'room_mix'];
const EYES = ['room_count', 'room_blink', 'room_watch', 'room_x', 'room_y'];

function control(name) {
  const c = makeControl({ path: 'comp/' + name, label: ROOM[name][0], p: paramInfo('comp', name), tip: ROOM[name][1] }).el;
  c.querySelector('input').setAttribute('aria-label', roomLabel(name));          // "Brightness" alone is the surface's own
  const s = c.querySelector('.sound');
  if (s) s.setAttribute('aria-label', 'Sound for ' + roomLabel(name));
  return c;
}
export const roomOn = () => (baseOf('comp/room_on') || 0) > 0.002;

let switchBtn = null, kindBtns = [], thingsBtn = null;
export function paintRoom() {
  if (!switchBtn) return;
  const on = roomOn();
  switchBtn.textContent = on ? 'On' : 'Off';
  switchBtn.classList.toggle('on', on);
  switchBtn.setAttribute('aria-pressed', String(on));
  const eyes = (baseOf('comp/room_kind') || 0) > 0.5;
  const things = (baseOf('comp/room_things') || 0) > 0.5;
  thingsBtn.classList.toggle('on', things);
  thingsBtn.setAttribute('aria-pressed', String(things));
  kindBtns.forEach((b, i) => { b.classList.toggle('on', eyes === (i === 1)); b.setAttribute('aria-pressed', String(eyes === (i === 1))); });
}

export function roomCard() {
  const sw = btn('Off', () => sender.sendNow({ cmd: 'set', path: 'comp/room_on', value: roomOn() ? 0 : 1, g: newGesture() }), 'toggle',
    { 'aria-label': 'Flowing lines on the mapping', title: 'Bands of light that flow round the outlines of the mapped things. Walls show them by themselves; each surface can choose. Without a mapping they flow from the border of the picture.' });
  switchBtn = sw;
  kindBtns = ['Lines', 'Eyes'].map((text, i) => btn(text, () => sender.sendNow({ cmd: 'set', path: 'comp/room_kind', value: i, g: newGesture() }), 'toggle',
    { 'aria-label': 'Room shows ' + text.toLowerCase(), title: i ? 'Eyes open wherever one fits whole, and all of them watch the same moving point.' : 'Bands of colour that flow round the outlines.' }));
  thingsBtn = btn('On things too', () => sender.sendNow({ cmd: 'set', path: 'comp/room_things', value: (baseOf('comp/room_things') || 0) > 0.5 ? 0 : 1, g: newGesture() }), 'toggle',
    { 'aria-label': 'Leaves and objects get looks too', title: 'Every leaf and object gets a look of its own: veins, scales, stripes, running light and more. Each surface can choose one.' });
  paintRoom();
  return h('section', { class: 'mcard', 'aria-label': 'Room look' }, h('h3', { class: 'mcard-h', text: 'Room look' }),
    h('div', { class: 'row-inline' }, sw, kindBtns, thingsBtn, h('span', { class: 'dim hint', text: 'Light that follows the real things.' })),
    FIRST.map(control), nfold('roomlook', 'MORE', 'mapping.room_more', () => '', REST.map(control)),
    nfold('roomeyes', 'EYES', 'mapping.room_eyes', () => '', EYES.map(control)),
    h('p', { class: 'dim hint', text: 'It is drawn on the projector only: the preview and recordings show the film without it.' }));
}
