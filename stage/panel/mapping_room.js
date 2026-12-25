// The room look: light that flows round the outlines of whatever is mapped (stage/mapping/room.py). Its controls belong to the show
// (comp/room_...); which surface shows it is a choice of each surface (surf set look).
import { h, btn } from './ui.js';
import { cmd, sender, newGesture, getJson } from './api.js';
import { M } from './mapping_state.js';
import { seenPhoto } from './seen_photo.js';
import { S, baseOf, paramInfo } from './state.js';
import { ROOM, roomLabel, WALL_LOOKS, wallLookName } from './room_words.js';
import { makeControl } from './control.js';
import { nfold } from './clip_opts.js';
import { mudraPicker, paintMudras } from './mudras.js';

const FIRST = ['room_strength', 'room_speed', 'room_size', 'room_music'];
const REST = ['room_width', 'room_fine', 'room_wave', 'room_hue', 'room_range', 'room_tint', 'room_walls', 'room_film', 'room_edge', 'room_from', 'room_cloth_light', 'room_rest_light', 'room_mix'];
const BLOCKS = ['room_depth', 'room_block', 'room_shape', 'room_big', 'room_front', 'room_across', 'room_stand', 'room_colours', 'room_px', 'room_py', 'room_turn', 'room_ripple', 'room_gap', 'room_metal', 'room_light_x', 'room_light_y', 'room_light2'];
const RISE = ['room_rise_s', 'room_rise_hold', 'room_rise_again'];
// Looks that worked on a real wall. They set everything but the model, the place where people sit and the switch.
const WALL_LOOK = { room_kind: 2, room_shape: 2, room_stand: 0.85, room_block: 0.018, room_big: 0.32, room_px: 0.17, room_py: 0.03, room_depth: 0.22, room_gap: 0.06, room_metal: 0,
  room_turn: 0.2, room_ripple: 0.1, room_light_x: 0.3, room_light_y: 0.45, room_light2: 0.35, room_music: 0.3 };
const READY = [['One stone', 0, 'The model in the same stone as the wall: only light and shadow show it.'], ['Pixel art', 1, 'Every block takes the model\'s own colour, and glowing parts glow. For a model that has colours.']];
const SEEN = ['room_seen', 'room_vx', 'room_vy', 'room_vz'];
const HALL = ['room_sway', 'room_plants'];
const NEON = ['room_act', 'room_dash', 'room_pattern', 'room_sweep', 'room_sweep_at', 'room_lift', 'room_true'];
const DEPTH = ['room_near', 'room_far', 'room_pass', 'room_pass_bars'];
const HANDS = ['room_hands', 'room_hand_big', 'room_hand_reach', 'room_hand_apart', 'room_hand_y', 'room_hand_turn', 'room_hand_life', 'room_hand_skin'];
const PLAY = ['room_play_life', 'room_play_dark', 'room_play_knock', 'room_play_stroke', 'room_play_drum', 'room_play_press', 'room_play_pinch', 'room_play_draw', 'room_play_hold', 'room_play_throw'];
const ACTS = [['knock', 'Knock'], ['stroke', 'Stroke a leaf'], ['drum', 'Drum'], ['press', 'Press the palm'], ['pinch', 'Pluck a line'], ['draw', 'Draw'], ['hold', 'Hold'], ['throw', 'Throw']];
const KINDS = [['Lines', 0, 'Bands of colour that flow round the outlines.'], ['Eyes', 1, 'Eyes open wherever one fits whole, and all of them watch the same moving point.'],
  ['Blocks', 2, 'The walls become blocks that push out into the room, lit from the side.'], ['Lamp', 3, 'On a trunk, a bush, rocks: a lamp wanders round and the true form throws shadows. Needs a scan of the form, or outlines drawn by hand.'],
  ['Waves', 4, 'On a trunk, a bush, rocks: thick bands of light that bend over the true form.'], ['Crystals', 5, 'On a trunk, a bush, rocks: crystals grow out of the surface.'],
  ['Neon', 6, 'Only the real contours light up: thin lines, dashes, rosettes and rings, with soft fronts that switch their colours.'],
  ['Neon in depth', 7, 'Lines along the true form: leaves from stem to tip, folds in the cloth, sparks that go behind the plant. Needs a scan of the room; it is worked out for a minute first.'],
  ['Shadows of light', 8, 'The room is dark, and the shadows of the real plants shine: a golden and a blue plant step out from behind them, wander and pass through each other. For a room measured with rig space.'],
  ['Sanctuary', 9, 'The cloth opens on a hall of light, right from where you sit. For a room measured with rig space.'],
  ['Two lamps', 10, 'Two lamps nobody sees, a golden and a blue one, wander through the room, and the plants\' shadows with them. For a room measured with rig space.']];
const EYES = ['room_count', 'room_blink', 'room_watch', 'room_x', 'room_y'];

function control(name) {
  const c = makeControl({ path: 'comp/' + name, label: ROOM[name][0], p: paramInfo('comp', name), tip: ROOM[name][1] }).el;
  c.querySelector('input').setAttribute('aria-label', roomLabel(name));          // "Brightness" alone is the surface's own
  const s = c.querySelector('.sound');
  if (s) s.setAttribute('aria-label', 'Sound for ' + roomLabel(name));
  return c;
}
export const roomOn = () => (baseOf('comp/room_on') || 0) > 0.002;

// The drop (stage/mapping/drop.py): one button; the live packet says how many beats are left.
let dropBtn = null;
export function dropWords(d) { return d && d.state ? 'DROP in ' + d.beats + (d.beats === 1 ? ' beat' : ' beats') : 'Drop'; }
export function paintDrop(live) {
  if (!dropBtn) return;
  const d = live && live.mapping && live.mapping.drop, on = !!(d && d.state), text = dropWords(d);
  if (dropBtn.textContent !== text) dropBtn.textContent = text;
  dropBtn.classList.toggle('on', on);
  dropBtn.setAttribute('aria-pressed', String(on));
}
function dropRow() {
  dropBtn = btn('Drop', () => cmd({ cmd: 'drop' }), 'toggle', { 'aria-pressed': 'false',
    title: 'The wall goes dark for two beats and bursts open on the next bar. Hands that play, or a chosen clip with hands, come out on it. Press again before the beat to take it back. It needs to know the tempo: tap it, and RESYNC on the one.' });
  return h('div', { class: 'row-inline', 'data-ui': 'mapping.drop' }, dropBtn);
}

let switchBtn = null, kindBtns = [], thingsBtn = null, playBtn = null, playPick = null, playAt = null, playKey = '';
const playOn = () => (baseOf('comp/room_play') || 0) > 0.5;
const surfaces = () => { const o = M.data && (M.data.outputs || [])[0]; return ((o && o.surfaces) || []).filter((s) => s.enabled !== false); };
// Surfaces with a look of their own do not show the room look: said in one sentence, with one button and the way back. Never done by itself.
let dressEl = null, dressKey = '';
export function dressNote(list, on) {
  const main = list.filter((s) => s.enabled !== false && s.content === 'main');
  const own = main.filter((s) => s.look && s.look !== 'auto'), kept = main.filter((s) => s.look_own);
  const many = (n) => (n === 1 ? '1 surface' : n + ' surfaces');
  if (on && own.length) return { text: many(own.length) + ' of ' + main.length + (own.length === 1 ? ' has a look of its own and does' : ' have a look of their own and do') + ' not show this one'
    + (own.every((s) => s.look === 'film') ? ': ' + (own.length === 1 ? 'it stays' : 'they stay') + ' with the film, dark when the film is dark.' : '.'), button: 'Let the room look dress everything', on: true };
  if (kept.length) return { text: 'The room look dresses everything. ' + many(kept.length) + (kept.length === 1 ? ' had a look of its own.' : ' had looks of their own.'), button: 'Back to their own looks', on: false };
  return null;
}
// Neon in depth: its lines are worked out beside the show; meanwhile, or when it cannot be, one sentence says so.
let depthEl = null;
export const depthWords = (says) => (!says ? '' : says === 'working' ? 'Neon in depth: its lines are being worked out, for a minute or two. Until then the show, or the lines from before, are seen.' : 'Neon in depth cannot be shown: ' + says + '.');
// The ready-made wall looks (stage/mapping/wall_looks.py): one button sets everything; the live packet says which one is on, and which goes with the next GO.
let wallBtns = [], wallSays = null;
function wallRow() {
  wallBtns = WALL_LOOKS.map(([name, text, says]) => btn(text, () => cmd({ cmd: 'wall_look', name }), 'toggle small',
    { 'aria-label': 'Wall look ' + text.toLowerCase(), 'aria-pressed': 'false', 'data-midi': 'wall_look:' + name, title: says + ' It sets the whole Room look, on the beat chosen in Launch on.' }));
  wallSays = h('span', { class: 'hint', role: 'status', hidden: true });
  return h('div', { class: 'row-inline', 'data-ui': 'mapping.wall_looks' }, h('span', { class: 'clabel', text: 'Ready looks' }), wallBtns, wallSays);
}
function paintWall(live) {
  if (!wallSays) return;
  const now = live && live.mapping && live.mapping.wall_look, t = (live && live.transport) || {};
  wallBtns.forEach((b, i) => { const on = WALL_LOOKS[i][0] === now; b.classList.toggle('on', on); b.setAttribute('aria-pressed', String(on)); });
  const text = t.look_waits ? wallLookName(t.look_waits) + ' comes on the next beat chosen in Launch on.' : t.cued_look ? 'Cued: ' + wallLookName(t.cued_look) + '. It comes with GO.' : '';
  if (wallSays.textContent !== text) { wallSays.textContent = text; wallSays.hidden = !text; }
}
// "Neon in depth" draws its own lines: these controls belong to Neon and do nothing there. Said where they are; they stay as they are for when Neon is chosen again.
const notHere = [];
function onlyNeon(what) {
  const el = h('p', { class: 'hint', role: 'status', 'data-ui': 'mapping.room_only_neon', hidden: true, text: what });
  notHere.push(el);
  return el;
}
let spaceEl = null;
export const spaceWords = (says) => (!says ? '' : says === 'working' ? 'This look: your room is being worked out for it, for a few seconds up to half a minute. Until then the film is seen, or the wall stays dark.' : 'This look cannot be shown: ' + says + '.');
function paintSpace(live) {
  if (!spaceEl) return;
  const text = spaceWords(live && live.mapping && live.mapping.space_look);
  if (spaceEl.textContent !== text) { spaceEl.textContent = text; spaceEl.hidden = !text; }
}
export function paintDepth(live) {
  paintSpace(live);
  paintWall(live);
  if (!depthEl) return;
  const text = depthWords(live && live.mapping && live.mapping.depth_look);
  if (depthEl.textContent !== text) { depthEl.textContent = text; depthEl.hidden = !text; }
}
function paintDress() {
  if (!dressEl) return;
  const n = dressNote(surfaces(), roomOn()), key = JSON.stringify(n);
  if (key === dressKey) return;
  dressKey = key;
  dressEl.hidden = !n;
  dressEl.replaceChildren(...(n ? [h('span', { class: 'hint', text: n.text }), btn(n.button, () => cmd({ cmd: 'surf', op: 'dress', on: n.on }), 'small',
    { title: n.on ? 'Every surface shows the room look. What was chosen for each is kept, and one press brings it back.' : 'Each surface shows again what was chosen for it.' })] : []));
}
export function paintRoom() {
  paintMudras();
  if (!switchBtn) return;
  paintDress();
  const on = roomOn();
  switchBtn.textContent = on ? 'On' : 'Off';
  switchBtn.classList.toggle('on', on);
  switchBtn.setAttribute('aria-pressed', String(on));
  if (playBtn) { playBtn.classList.toggle('on', playOn()); playBtn.setAttribute('aria-pressed', String(playOn())); paintPlay(); }
  const kind = Math.round(baseOf('comp/room_kind') || 0);
  if (harvestWords) harvestWords.textContent = (S.live && S.live.bake && S.live.bake.words) || '';
  const things = (baseOf('comp/room_things') || 0) > 0.5;
  for (const el of notHere) el.hidden = !(on && kind === 7);
  thingsBtn.classList.toggle('on', things);
  thingsBtn.setAttribute('aria-pressed', String(things));
  kindBtns.forEach((b, i) => { const on_ = kind === KINDS[i][1]; b.classList.toggle('on', on_); b.setAttribute('aria-pressed', String(on_)); });
}

// Which 3D model pushes the blocks. The list is read when the card is made.
function modelPick() {
  const sel = h('select', { class: 'sel', 'aria-label': 'Model that pushes the blocks', title: 'A 3D model from the library: its height pushes the blocks out.' }, h('option', { value: '', text: 'No model' }));
  sel.addEventListener('change', () => { cmd({ cmd: 'surf', op: 'wall', model: sel.value }); if (sel.value) sender.sendNow({ cmd: 'set', path: 'comp/room_shape', value: 2, g: newGesture() }); });
  getJson('/api/models').then((r) => { for (const m of (r && r.models) || []) { const n = String(m.name || m.id || '').replace(/^model:/, ''); if (n) sel.appendChild(h('option', { value: n, text: n.replace(/_/g, ' ') })); }
    sel.value = (M.data && M.data.wall_model) || ''; }).catch(() => {});
  return h('label', { class: 'fld' }, h('span', { class: 'clabel', text: '3D model' }), sel);
}

function readyLooks() {
  const set = (colours) => { const g = newGesture(); const all = Object.assign({}, WALL_LOOK, { room_colours: colours });
    for (const [k, value] of Object.entries(all)) cmd({ cmd: 'set', path: 'comp/' + k, value, g }); };
  return h('div', { class: 'row-inline', 'data-ui': 'mapping.wall_ready' }, h('span', { class: 'clabel', text: 'Ready looks' }),
    READY.map(([text, colours, title]) => btn(text, () => set(colours), 'small', { 'aria-label': 'Wall look ' + text.toLowerCase(), title: title + ' Undo takes it back.' })));
}
function riseButtons() {
  const go = (rise) => () => cmd({ cmd: 'surf', op: 'wall', rise });
  return h('div', { class: 'row-inline', 'data-ui': 'mapping.wall_rise' }, h('span', { class: 'clabel', text: 'Rise' }),
    btn('Rise now', go('go'), 'small', { title: 'The shape comes slowly out of the flat wall, stays, and sinks again. If it stands out already it sinks first.' }),
    btn('Stand out', go('stop'), 'small', { title: 'End the rise: the shape comes out and stays.' }));
}

// Another look through the wall of blocks, by one command: what is chosen here comes when the wall breaks open.
function changeRow() {
  const pick = h('select', { class: 'sel', 'aria-label': 'Look behind the wall', title: 'What is there when the wall breaks open.' },
    [['off', 'The film alone'], ['0', 'Lines'], ['1', 'Eyes'], ['2', 'Blocks']].map(([value, text]) => h('option', { value, text })));
  const go = btn('Change behind the wall', () => cmd({ cmd: 'room_go', look: pick.value === 'off' ? { room_on: 0 } : { room_on: 1, room_kind: Number(pick.value) } }), 'small',
    { title: 'Blocks cover everything, then break open on the chosen look. It starts on Launch on, like GO, and takes 8 beats. A column can bring a look along too: hold its number.' });
  return h('div', { class: 'row-inline', 'data-ui': 'mapping.room_change' }, h('span', { class: 'clabel', text: 'Next look' }), pick, go);
}

// Drawn hands that touch the real things (stage/mapping/handplay.py): the switch, one action now, and which things.
function paintPlay() {
  const list = surfaces(), only = ((M.data && M.data.play_with) || []).filter((i) => list.some((s) => s.id === i)), key = JSON.stringify([only, list.map((s) => [s.id, s.name])]);
  if (key === playKey) return;
  playKey = key;
  const was = playAt.value;
  playAt.replaceChildren(h('option', { value: '', text: 'It chooses' }), ...list.map((s) => h('option', { value: String(s.id), text: s.name || 'Surface ' + s.id })));
  playAt.value = list.some((s) => String(s.id) === was) ? was : '';
  playPick.replaceChildren(...list.map((s) => { const name = s.name || 'Surface ' + s.id, on = only.includes(s.id);
    return btn(name, () => cmd({ cmd: 'hands_play', things: on ? only.filter((i) => i !== s.id) : [...only, s.id] }), 'toggle small' + (on ? ' on' : ''),
      { 'aria-pressed': String(on), 'aria-label': 'Hands play with ' + name, title: 'With none chosen the hands play with all of them.' }); }));
}
function playPart() {
  playKey = '';
  playBtn = btn('Hands play with the room', () => cmd({ cmd: 'hands_play', on: !playOn() }), 'toggle',
    { title: 'Two hands come out of the wall and turn to the real things: they knock on the wall, stroke the leaves, drum on the table, on the beat, and the light there answers. Switches to Neon unless Blocks are shown.' });
  playAt = h('select', { class: 'sel', 'aria-label': 'Where the hands do it', title: 'The thing one action is for.' });
  playPick = h('div', { class: 'row-inline', 'data-ui': 'mapping.play_things' });
  const now = ACTS.map(([act, text]) => btn(text, () => cmd({ cmd: 'hands_play', do: act, when: 'bar', ...(playAt.value ? { at: Number(playAt.value) } : {}), ...(playOn() ? {} : { on: true }) }), 'small',
    { 'aria-label': 'Hands now: ' + text.toLowerCase(), title: 'Once, on the next bar the hand can reach.' }));
  return [h('p', { class: 'dim hint', text: 'On trial: look at it on your own wall before you show it to anybody. The pilots never switch it on.' }), h('div', { class: 'row-inline' }, playBtn), h('div', { class: 'row-inline', 'data-ui': 'mapping.play_now' }, h('span', { class: 'clabel', text: 'Now' }), playAt, now),
    h('div', { class: 'row-inline' }, h('span', { class: 'clabel', text: 'Only with' }), playPick), ...PLAY.map(control)];
}

// The look as it stands, drawn as a loop into the library (command `bake`, stage/bake/job.py). It stands in a room of our own there, not in the mapped one.
let harvestWords = null;
function harvestRow() {
  const bpm = h('input', { type: 'number', class: 'num', min: 60, max: 200, step: 1, value: Math.round((S.live && S.live.clock && S.live.clock.bpm) || 120), 'aria-label': 'Tempo of the loop' });
  const beats = h('select', { class: 'sel', 'aria-label': 'Length of the loop' }, [8, 16, 32].map((n) => h('option', { value: n, text: n + ' beats' })));
  beats.value = '16';
  harvestWords = h('span', { class: 'dim hint', role: 'status', text: '' });
  return h('div', { class: 'row-inline', 'data-ui': 'mapping.room_harvest' },
    btn('Harvest this look as a loop', () => cmd({ cmd: 'bake', op: 'harvest', scene: 'look', bpm: Math.min(200, Math.max(60, Number(bpm.value) || 120)), beats: Number(beats.value) }), 'small',
      { title: 'Draws blocks or neon, as set here, as a small loop into the library, with a set whose light follows the bass. It takes minutes and shares the graphics card, so not during a show. The loop shows a room of its own, not yours.' }),
    bpm, h('span', { class: 'dim', text: 'BPM' }), beats, harvestWords);
}

export function roomCard() {
  const sw = btn('Off', () => sender.sendNow({ cmd: 'set', path: 'comp/room_on', value: roomOn() ? 0 : 1, g: newGesture() }), 'toggle',
    { 'aria-label': 'Flowing lines on the mapping', title: 'Bands of light that flow round the outlines of the mapped things. Walls show them by themselves; each surface can choose. Without a mapping they flow from the border of the picture.' });
  switchBtn = sw;
  kindBtns = KINDS.map(([text, value, title]) => btn(text, () => sender.sendNow({ cmd: 'set', path: 'comp/room_kind', value, g: newGesture() }), 'toggle',
    { 'aria-label': 'Room shows ' + text.toLowerCase(), title }));
  thingsBtn = btn('On things too', () => sender.sendNow({ cmd: 'set', path: 'comp/room_things', value: (baseOf('comp/room_things') || 0) > 0.5 ? 0 : 1, g: newGesture() }), 'toggle',
    { 'aria-label': 'Leaves and objects get looks too', title: 'Every leaf and object gets a look of its own: veins, scales, stripes, running light and more. Each surface can choose one.' });
  dressEl = h('div', { class: 'row-inline', role: 'status', 'data-ui': 'mapping.room_dress', hidden: true });
  spaceEl = h('p', { class: 'hint', role: 'status', 'data-ui': 'mapping.room_space_says', hidden: true });
  depthEl = h('p', { class: 'hint', role: 'status', 'data-ui': 'mapping.room_depth_says', hidden: true });
  dressKey = '';
  notHere.length = 0;
  const card = h('section', { class: 'mcard', 'aria-label': 'Room look' }, h('h3', { class: 'mcard-h', text: 'Room look' }),
    h('div', { class: 'row-inline' }, sw, kindBtns, thingsBtn, h('span', { class: 'dim hint', text: 'Light that follows the real things.' })),
    wallRow(), dressEl, depthEl, spaceEl, dropRow(), changeRow(), harvestRow(), FIRST.map(control), nfold('roomlook', 'MORE', 'mapping.room_more', () => '', REST.map(control)),
    nfold('roomblocks', 'BLOCKS', 'mapping.room_blocks', () => '', [modelPick(), readyLooks(), riseButtons(), ...RISE.map(control), ...BLOCKS.map(control)]),
    nfold('roomhall', 'SHADOWS AND SANCTUARY', 'mapping.room_hall', () => '', [...HALL.map(control), h('p', { class: 'dim hint', text: 'Brightness, speed and music are the ones above, Second lamp is under BLOCKS. Where you watch from: SEEN FROM; at 0 it is the place the room was scanned from. All three are also sources for a layer of the grid.' })]),
    nfold('roomneon', 'NEON', 'mapping.room_neon', () => '', [onlyNeon('Neon in depth is on: it draws lines of its own, and Pattern, Dashes and the other controls here change nothing. They work with Neon.'), ...NEON.map(control), h('p', { class: 'dim hint', text: 'Spacing, line width, speed, colours and music are the ones above. A 3D model chosen under BLOCKS stands in front as neon.' })]),
    nfold('roomdepth', 'NEON IN DEPTH', 'mapping.room_depth_neon', () => '', [...DEPTH.map(control), h('p', { class: 'dim hint', text: 'Brightness, colour, speed and music are the ones above. After a new scan or a change of the mapping the lines are worked out again, beside the show.' })]),
    nfold('roomhands', 'HANDS', 'mapping.room_hands', () => '', [onlyNeon('Neon in depth is on: it has no hands. Choose Neon, or the ready look Mandala with hands.'), ...HANDS.map(control), ...mudraPicker(), h('p', { class: 'dim hint', text: 'With Neon. They come out of the wall and reach at the viewer\'s place (SEEN FROM).' })]),
    nfold('roomplay', 'HANDS PLAY (TRIAL)', 'mapping.room_play', () => '', playPart()),
    nfold('roomseen', 'SEEN FROM', 'mapping.room_seen', () => '', [seenPhoto(), ...SEEN.map(control),
      h('p', { class: 'dim hint', text: 'Set the place where people sit. Relief near the wall holds from everywhere. What is drawn deep behind the wall is right from this one place only.' })]),
    nfold('roomeyes', 'EYES', 'mapping.room_eyes', () => '', EYES.map(control)),
    h('p', { class: 'dim hint', text: 'It is drawn on the projector only: the preview and recordings show the film without it.' }));
  paintRoom();
  return card;
}
