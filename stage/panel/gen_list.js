// Generators: pictures made live with no file (GET /api/meta `generators`). Listed at the top of the browser's Sources tab;
// drag one onto a cell, or tap it and then a cell, to send slot_from_generator. The Clip panel shows a generator slot's own
// controls (clip/<d>/<l>/<c>/gen/<ctl>) under GENERATOR, each with its Sound button like any control, plus factory presets,
// Randomize scene, and Save preset.
import { h, btn } from './ui.js';
import { cmd, getJson } from './api.js';
import { S, selectedSlot, select, on, emit, refuseFill, pushNotice, slotView } from './state.js';
import { makeControl } from './control.js';
import { pretty } from './fxlist.js';
import { textDialog } from './dialog.js';
import { openAnchors } from './anchors.js';
import { TEXT_ID, TEXT_TIPS, textControls, textSection } from './text_panel.js';
import { isfWords, isfBox } from './isf_list.js';

const GEN_TIPS = {
  solid: 'One colour that fills the frame.', gradient: 'A straight blend between two colours, which can turn and slide.',
  radial: 'A round blend from a centre outward.', noise: 'Soft moving clouds of noise.', tunnel_lines: 'Lines that rush down a tunnel.',
  rings: 'Rings that grow from a centre.', ripples: 'Dark water. Each hit you play starts a ring (Play along); by itself it only swells slowly.', grid: 'A grid of lines that can scroll.', stripes: 'Stripes or a checkerboard that move.',
  text: 'Words over the picture: a name, a title, a ticker. Nothing shows until you type.', starfield: 'Stars flying towards you.', spectrum: 'The sound as moving bars or a line.',
  liquid: 'Glossy marbled ink that flows. Give Hit a drum or a note, Where the pitch, Stream a held note.',
  smoke: 'Lit neon smoke that flows and curls. Played like Liquid.',
  ascend_portal: 'Crystalline fractal triangular-hexagonal stained-glass portal tunnel.',
  glass_torus: '3D toroidal lattice of iridescent glass spheres spiraling into symmetric vortices.',
  hilbert_torus: '3D torus interior sculpted with recursive space-filling Hilbert ribbons.',
  twirl_tunnel: '3D spiraling vortex tunnel of luminous neon filaments and trails.',
  sacred_lotus: 'Layered sacred-geometry flower-of-life and lotus petal mandala blooming in depth.',
  hyper_cube: '3D raymarched nested glowing tesseract lattice tumbling through infinite space.',
  plasma_nebula: 'Domain-warped cosmic nebula and bioluminescent fluid plasma currents with stardust.',
  fractal_temple: '3D raymarched sacred fractal cathedral arches and carved luminous pillars.',
};
export const isGenId = (id) => typeof id === 'string' && id.startsWith('gen:');
export const isModelId = (id) => typeof id === 'string' && id.startsWith('model:');

let list = null;
function rows() {
  const gens = (S.meta && S.meta.generators) || {};
  return Object.entries(gens).map(([name, g]) => h('div', { class: 'genrow', role: 'button', tabindex: 0, draggable: 'true', 'data-gen': name, 'data-label': g.label || name,
    title: (g.label || name) + ': ' + (GEN_TIPS[name] || (g.isf ? isfWords(g) : 'A picture made live.')) + ' Drag it onto a grid cell, or tap it and then tap a cell.' },
  h('span', { class: 'gen-swatch g-' + name, 'aria-hidden': 'true' }), h('b', { text: g.label || name })));
}

function place(name, label) {
  const cell = S.sel.cell;
  if (cell && !selectedSlot()) {             // an empty cell is the target: fill it
    if (refuseFill(cell[0], cell[1], cell[2])) return;
    cmd({ cmd: 'slot_from_generator', deck: cell[0], layer: cell[1], column: cell[2], generator: name, only_empty: true });
    S.armed = null; emit('ui');
    select(cell[1], cell);
    return;
  }
  S.armed = S.armed && S.armed.gen && S.armed.id === name ? null : { id: name, name: label, gen: true };
  emit('ui');
}
function paintArmed() {
  if (list) for (const el of list.querySelectorAll('.genrow')) el.classList.toggle('armed', !!S.armed && !!S.armed.gen && S.armed.id === el.dataset.gen);
  if (models.list) for (const el of models.list.querySelectorAll('.modelrow')) el.classList.toggle('armed', !!S.armed && !!S.armed.model && S.armed.id === el.dataset.model);
}

// 3D models: the .glb files in the library's models folder (GET /api/models), made elsewhere and played here. Listed under
// the generators; read again each time the Sources tab opens (or Refresh is pressed). Drag one onto a cell, or tap it and
// then a cell, to send slot_from_model. Its controls (spin, tilt, outlines, colour...) are in the Clip panel.
const models = { list: null, note: null, rows: [] };
function modelRows() {
  return models.rows.map((m) => h('div', { class: 'modelrow', role: 'button', tabindex: 0, draggable: 'true', 'data-model': m.name, 'data-label': m.name,
    title: m.name + ': a 3D model (' + m.name + '.glb). Drag it onto a grid cell, or tap it and then tap a cell.' },
  h('span', { class: 'gen-swatch g-model', 'aria-hidden': 'true' }), h('b', { text: m.name })));
}
export async function loadModels() {
  if (!models.list) return;
  try {
    const r = await getJson('/api/models');
    models.rows = Array.isArray(r.models) ? r.models.filter((m) => m && typeof m.name === 'string') : [];
    models.note.textContent = models.rows.length ? '' : 'No models yet. Put .glb files in the library\'s models folder, then press Refresh.';
  } catch {
    models.note.textContent = 'Could not list the models.';
  }
  models.list.replaceChildren(...modelRows());
  paintArmed();
}
function placeModel(name) {
  const cell = S.sel.cell;
  if (cell && !selectedSlot()) {
    if (refuseFill(cell[0], cell[1], cell[2])) return;
    cmd({ cmd: 'slot_from_model', deck: cell[0], layer: cell[1], column: cell[2], model: name, only_empty: true });
    S.armed = null; emit('ui');
    select(cell[1], cell);
    return;
  }
  S.armed = S.armed && S.armed.model && S.armed.id === name ? null : { id: name, name, model: true };
  emit('ui');
}

export function initGenerators() {
  const pane = document.querySelector('#browser .srcpane');
  if (!pane) return;
  list = h('div', { class: 'genlist', role: 'list', 'aria-label': 'Generators' });
  const box = h('div', { class: 'genbox' }, h('div', { class: 'libbar' }, h('b', { class: 'grow', text: 'Generators' }),
    h('span', { class: 'dim', text: 'made live, no file' })), list);
  pane.insertBefore(box, pane.firstChild);
  const fill = () => { list.replaceChildren(...rows()); paintArmed(); };
  fill();
  on('meta', fill);
  on('ui', paintArmed);
  const rowOf = (e) => (e.target.closest ? e.target.closest('.genrow') : null);
  list.addEventListener('click', (e) => { const r = rowOf(e); if (r) place(r.dataset.gen, r.dataset.label); });
  list.addEventListener('keydown', (e) => { const r = rowOf(e); if (r && e.key === 'Enter' && e.target === r) place(r.dataset.gen, r.dataset.label); });
  list.addEventListener('dragstart', (e) => { const r = rowOf(e); if (!r) return; e.dataTransfer.setData('text/x-stage-gen', r.dataset.gen); e.dataTransfer.effectAllowed = 'copy'; });

  models.list = h('div', { class: 'modellist', role: 'list', 'aria-label': '3D models' });
  models.note = h('p', { class: 'dim hint', text: '' });
  const mbox = h('div', { class: 'genbox modelbox', 'data-ui': 'sources.models' },
    h('div', { class: 'libbar' }, h('b', { class: 'grow', text: '3D models' }),
      btn('Refresh', () => loadModels(), '', { title: 'List the .glb files in the library\'s models folder again.' })),
    models.list, models.note);
  box.after(mbox);
  const mrow = (e) => (e.target.closest ? e.target.closest('.modelrow') : null);
  models.list.addEventListener('click', (e) => { const r = mrow(e); if (r) placeModel(r.dataset.model); });
  models.list.addEventListener('keydown', (e) => { const r = mrow(e); if (r && e.key === 'Enter' && e.target === r) placeModel(r.dataset.model); });
  models.list.addEventListener('dragstart', (e) => { const r = mrow(e); if (!r) return; e.dataTransfer.setData('text/x-stage-model', r.dataset.model); e.dataTransfer.effectAllowed = 'copy'; });
  on('browsertab', (name) => { if (name === 'src') loadModels(); });
  mbox.after(isfBox());
  on('structure', paintSkins); on('adjust', paintSkins);
  on('structure', paintScenes); on('adjust', paintScenes);
  on('structure', paintMorphs); on('adjust', paintMorphs);
  on('live', (live) => { liveMapping = live && live.mapping ? live.mapping : null; paintProjNotes(); });
  on('structure', paintProjNotes);
  loadModels();
}

// A 3D model's skin: any library loop wrapped onto its surface (slot_skin). Drag a loop from the Library onto this row,
// or tap a loop in the Library and then press "Use the tapped loop". Clear takes it off.
function skinRow(s, deck, layer, column) {
  const send = (clipId) => cmd({ cmd: 'slot_skin', deck, layer, column, clip_id: clipId });
  const armedLoop = () => (S.armed && !S.armed.gen && !S.armed.model && !S.armed.source ? S.armed : null);
  const name = s.skin ? (s.skin.name || s.skin.id) : 'none';
  const use = btn('Use the tapped loop', () => {
    const a = armedLoop();
    if (!a) { pushNotice('Tap a loop in the Library first, then press this.'); return; }
    send(a.id);
    S.armed = null; emit('ui');
  }, '', { title: 'Wrap the loop you tapped in the Library onto this model.' });
  const clear = btn('Clear', () => send(null), '', { title: 'Take the skin off: the model goes back to its colour.' });
  clear.disabled = !s.skin;
  const row = h('div', { class: 'skinrow', 'data-ui': 'clippanel.skin', 'data-d': deck, 'data-l': layer, 'data-c': column, title: 'Skin: a loop from the Library wrapped onto the model. Drag a loop here, or tap one in the Library and press Use the tapped loop.' },
    h('span', { class: 'clabel', text: 'Skin' }), h('b', { class: 'grow skinname', text: name }), use, clear);
  row.addEventListener('dragover', (e) => { if (e.dataTransfer && [...e.dataTransfer.types].includes('text/x-stage-clip')) { e.preventDefault(); row.classList.add('over'); } });
  row.addEventListener('dragleave', () => row.classList.remove('over'));
  row.addEventListener('drop', (e) => {
    row.classList.remove('over');
    const id = e.dataTransfer && e.dataTransfer.getData('text/x-stage-clip');
    if (!id) return;
    e.preventDefault();
    e.stopPropagation();
    send(id);
  });
  return row;
}
function paintSkins() {             // the Clip panel is not rebuilt for a new skin: each skin row reads its cell again
  for (const row of document.querySelectorAll('.skinrow')) {
    const s = slotView(Number(row.dataset.d), Number(row.dataset.l), Number(row.dataset.c));
    const sk = s && s.skin;
    const nm = row.querySelector('.skinname');
    if (nm) nm.textContent = sk ? (sk.name || sk.id) : 'none';
    const clear = [...row.querySelectorAll('.btn')].find((b) => b.textContent === 'Clear');
    if (clear) clear.disabled = !sk;
  }
}

// A 3D scene: up to three more models share this model's 3D space (slot_scene), passing through each other (the
// default) or bouncing. Tap a model in the 3D models list (the cell is filled, so it waits) and press "Add the tapped model", or drag
// one onto this row; the x on a member takes it out, Clear takes them all off. The scene_* controls below say how they move.
const SCENE_MAX = 3;
const sceneNames = (s) => (Array.isArray(s && s.scene) ? s.scene.map((id) => String(id).replace(/^model:/, '')) : []);
function sceneRow(s, deck, layer, column) {
  const send = (names) => cmd({ cmd: 'slot_scene', deck, layer, column, models: names });
  const current = () => sceneNames(slotView(deck, layer, column) || s);
  const add = (name) => {
    const now = current();
    if (now.length >= SCENE_MAX) { pushNotice('A scene is this model and at most ' + SCENE_MAX + ' more.'); return; }
    send([...now, name]);
  };
  const use = btn('Add the tapped model', () => {
    const a = S.armed && S.armed.model ? S.armed : null;
    if (!a) { pushNotice('Tap a model in the 3D models list first, then press this.'); return; }
    add(a.id);
    S.armed = null; emit('ui');
  }, '', { title: 'Put the model you tapped in the 3D models list into this model\'s space.' });
  const clear = btn('Clear', () => send([]), '', { title: 'Take the other models out: this model is alone again.' });
  const chips = h('span', { class: 'grow scenechips' });
  const row = h('div', { class: 'scenerow', 'data-ui': 'clippanel.scene', 'data-d': deck, 'data-l': layer, 'data-c': column,
    title: 'Scene: up to ' + SCENE_MAX + ' more 3D models in this model\'s space. They pass through each other and bounce off the frame; kicks push them. Raise scene bounce to make some of them bounce off each other.' },
  h('span', { class: 'clabel', text: 'Scene' }), chips, use, clear);
  paintScene(row, sceneNames(s));
  row.addEventListener('dragover', (e) => { if (e.dataTransfer && [...e.dataTransfer.types].includes('text/x-stage-model')) { e.preventDefault(); row.classList.add('over'); } });
  row.addEventListener('dragleave', () => row.classList.remove('over'));
  row.addEventListener('drop', (e) => {
    row.classList.remove('over');
    const name = e.dataTransfer && e.dataTransfer.getData('text/x-stage-model');
    if (!name) return;
    e.preventDefault();
    e.stopPropagation();
    add(name);
  });
  return row;
}
function paintScene(row, names) {
  const chips = row.querySelector('.scenechips');
  const d = Number(row.dataset.d), l = Number(row.dataset.l), c = Number(row.dataset.c);
  if (chips) {
    chips.replaceChildren(...(names.length ? names.map((n, i) => h('span', { class: 'scenechip', title: n },
      h('b', { text: n }), btn('x', () => cmd({ cmd: 'slot_scene', deck: d, layer: l, column: c, models: names.filter((_, j) => j !== i) }),
        '', { title: 'Take ' + n + ' out of the scene.', 'aria-label': 'Take ' + n + ' out of the scene' })))
      : [h('span', { class: 'dim', text: 'alone (no other models)' })]));
  }
  const clear = [...row.querySelectorAll(':scope > .btn')].find((b) => b.textContent === 'Clear');
  if (clear) clear.disabled = !names.length;
  const use = [...row.querySelectorAll(':scope > .btn')].find((b) => b.textContent === 'Add the tapped model');
  if (use) use.disabled = names.length >= SCENE_MAX;
}
function paintScenes() {            // as paintSkins: each scene row reads its cell again
  for (const row of document.querySelectorAll('.scenerow')) {
    const s = slotView(Number(row.dataset.d), Number(row.dataset.l), Number(row.dataset.c));
    paintScene(row, sceneNames(s));
  }
}

// A morph chain: up to four more models this model re-forms into, in turn (slot_morph). Same handling as the Scene row:
// tap a model in the 3D models list and press "Add the tapped model", or drag one onto the row; x takes one out.
const MORPH_MAX = 4;
const morphNames = (s) => (Array.isArray(s && s.morph) ? s.morph.map((id) => String(id).replace(/^model:/, '')) : []);
function morphRow(s, deck, layer, column) {
  const send = (names) => cmd({ cmd: 'slot_morph', deck, layer, column, models: names });
  const current = () => morphNames(slotView(deck, layer, column) || s);
  const add = (name) => {
    const now = current();
    if (now.length >= MORPH_MAX) { pushNotice('A morph chain is this model and at most ' + MORPH_MAX + ' more.'); return; }
    send([...now, name]);
  };
  const use = btn('Add the tapped model', () => {
    const a = S.armed && S.armed.model ? S.armed : null;
    if (!a) { pushNotice('Tap a model in the 3D models list first, then press this.'); return; }
    add(a.id);
    S.armed = null; emit('ui');
  }, '', { title: 'Add the model you tapped in the 3D models list to the end of the chain.' });
  const clear = btn('Clear', () => send([]), '', { title: 'Take the chain off: this model keeps its own form.' });
  const own = String(((slotView(deck, layer, column) || s || {}).clip || {}).id || '').replace(/^model:/, '');
  const anchors = btn('Anchors', () => openAnchors(own, current(), anchors), '', { 'data-ui': 'clippanel.anchors',
    title: 'Anchors: three points on a model (two eyes and a mouth) that a morph lines up with the next model\'s, so faces meet eye to eye. Opens the sheet to place or check them, for this model and the ones in its chain.' });
  const chips = h('span', { class: 'grow scenechips' });
  const row = h('div', { class: 'morphrow', 'data-ui': 'clippanel.morph', 'data-d': deck, 'data-l': layer, 'data-c': column,
    title: 'Morph: up to ' + MORPH_MAX + ' more 3D models this model re-forms into, one after the other and back to itself. Turn Morph (or put an LFO or the sound on it) to move along the chain, or raise Morph speed to let it travel by itself. Morph mode picks how: re-form, melt, unfold or evert.' },
  h('span', { class: 'clabel', text: 'Morph' }), chips, use, clear, anchors);
  paintMorph(row, morphNames(s));
  row.addEventListener('dragover', (e) => { if (e.dataTransfer && [...e.dataTransfer.types].includes('text/x-stage-model')) { e.preventDefault(); row.classList.add('over'); } });
  row.addEventListener('dragleave', () => row.classList.remove('over'));
  row.addEventListener('drop', (e) => {
    row.classList.remove('over');
    const name = e.dataTransfer && e.dataTransfer.getData('text/x-stage-model');
    if (!name) return;
    e.preventDefault();
    e.stopPropagation();
    add(name);
  });
  return row;
}
function paintMorph(row, names) {
  const chips = row.querySelector('.scenechips');
  const d = Number(row.dataset.d), l = Number(row.dataset.l), c = Number(row.dataset.c);
  if (chips) {
    chips.replaceChildren(...(names.length ? names.map((n, i) => h('span', { class: 'scenechip', title: n },
      h('b', { text: n }), btn('x', () => cmd({ cmd: 'slot_morph', deck: d, layer: l, column: c, models: names.filter((_, j) => j !== i) }),
        '', { title: 'Take ' + n + ' out of the chain.', 'aria-label': 'Take ' + n + ' out of the morph chain' })))
      : [h('span', { class: 'dim', text: 'no chain (its own form only)' })]));
  }
  const clear = [...row.querySelectorAll(':scope > .btn')].find((b) => b.textContent === 'Clear');
  if (clear) clear.disabled = !names.length;
  const use = [...row.querySelectorAll(':scope > .btn')].find((b) => b.textContent === 'Add the tapped model');
  if (use) use.disabled = names.length >= MORPH_MAX;
}
function paintMorphs() {
  for (const row of document.querySelectorAll('.morphrow')) {
    const s = slotView(Number(row.dataset.d), Number(row.dataset.l), Number(row.dataset.c));
    paintMorph(row, morphNames(s));
  }
}

// What the close-flight controls of a 3D model do (tooltips; the bank is stage.effects.MODEL).
export const MODEL_TIPS = {
  close: 'Brings the camera from its usual place down to just above the model\'s surface (one model, not a Scene).',
  aim_x: 'The spot the camera flies to and looks at, across the model (left to right).',
  aim_y: 'The spot the camera flies to and looks at, up the model (bottom to top).',
  graze: 'Lays the view over so the camera looks along the surface instead of straight down at it.',
  glide: 'How long the camera takes to follow Close, Aim, Graze and Orbit: 0 at once, 1 about three seconds. It eases in and out and banks into turns.',
  orbit: 'Carries the camera round the spot it is aimed at (half a turn each way), so you circle a hand or a face instead of the model\'s middle.',
  cruise: 'Flies on by itself over the model, once round in 32 beats at 1 (negative flies backwards). Back at 0 the model comes upright again.',
  morph: 'Where along the morph chain the form is: 0 this model, then each model of the Morph row in turn, and at 1 this model again. Needs a chain in the Morph row. Put an LFO or the sound on it.',
  morph_speed: 'Travels along the morph chain by itself: forms per 4 beats (negative goes the other way).',
  morph_mode: 'How one form becomes the next: 0 re-form (every contour bends across), 1 melt (it sags and flows from the top, then sets), 2 unfold (the change opens round the upright axis), 3 evert (the middle opens and the next form grows inside). 4 to 7 play on how the picture is read: 4 hollow flip (the relief turns inside out, then is the next model\'s front), 5 flatten (it sinks into a sheet of contour lines and rises as the next), 6 pivot (one solid, the first model from the front and the next from the side, a quarter turn), 7 nested (it is made of small copies of the next; the view goes into one). Two fluid ones: 8 smoke (it comes apart into wisps carried on air currents, which draw the same wisps into the next form), 9 mercury (liquid metal: it draws in, necks stretch and pinch, drops split off and join, it settles). Also used by a 3D morph transition into this clip.',
  morph_snap: 'The timing of each change: 0 even; 1 holds a form, rushes through the change, runs a little past and locks on the new form.',
  morph_flow: 'How liquid the form is on the way: it sways, bulges and drips more.',
  morph_lines: 'Glowing lines that run over the surface where it is changing. Raise Glow to make them bloom.',
  morph_color: 'How far the colour drifts, like oil on water, while it changes. On a form the colour is its own.',
  morph_dive: 'How far the view moves in towards the form at the middle of each change.',
  morph_wave: 'Slow large waves through the form, as strong as the bass.',
  morph_shiver: 'A fine tremble of the surface, as strong as the highs.',
  morph_fluid: 'How fluid the smoke and mercury morphs are. Smoke: how far the air currents carry the wisps. Mercury: how wide the liquid joins and how big the drops.',
  morph_anchor: 'On: during a change the next model is lined up with this one by their three anchors (two eyes and a mouth), so faces meet eye to eye. It needs anchors on both models (Anchors, in the 3D model\'s card). Off: each model keeps its own pose.',
  morph_chrome: 'A bright mirror finish over the colour or the skin while it is a morph (re-form, melt, unfold, evert, mercury). 0: none.',
  projector: 'Draws the model from where the projector stands, so its picture lands on the real object it was calibrated for (Mapping, Object). Speed, tilt, size, the flight and the clip\'s own position then do nothing.',
};
const MODEL_LABELS = { projector: 'Stand at the projector' };

// Effects that move the picture: with one of them on, a model that stands at the projector no longer lands on its object.
const MOVERS = new Set(['mirror', 'kaleidoscope', 'kaleido_polar', 'zoom', 'displace', 'trails', 'infinite_zoom', 'wave', 'tile', 'pixelate',
  'fly_into', 'fly_plane', 'fly_sphere', 'fly_torus', 'fly_tunnel', 'blur', 'blur_dir', 'blur_radial', 'rgb_split']);
let liveMapping = null;
function paintProjNotes() {
  for (const note of document.querySelectorAll('.projnote')) {
    const ob = liveMapping && liveMapping.objects;
    const pose = ob && Array.isArray(ob.poses) ? ob.poses.find((p) => p.model === note.dataset.model) : null;
    const s = slotView(Number(note.dataset.d), Number(note.dataset.l), Number(note.dataset.c));
    const layer = S.comp && S.comp.layers && S.comp.layers[Number(note.dataset.l)];
    const fx = [...((s && s.effects) || []), ...((layer && layer.effects) || [])].map((e) => e && e.type).filter((t) => MOVERS.has(t));
    let text, warn = false;
    if (!pose) text = 'Stand at the projector needs a calibrated object: Mapping, Object.';
    else {
      text = 'This model is calibrated for this room (' + pose.fit + ' fit' + (typeof pose.loo === 'number' ? ', ' + pose.loo.toFixed(1) + ' px' : '') + '): with Stand at the projector on, its picture lands on the real object.';
      if (pose.exact === false) { warn = true; text += ' Not exact now: ' + (ob.why || 'the picture is moved after it is drawn') + '.'; }
      if (pose.changed) { warn = true; text += ' The model file changed since it was calibrated: calibrate it again.'; }
      if (fx.length) { warn = true; text += ' An effect that moves the picture (' + [...new Set(fx)].map(pretty).join(', ') + ') takes it off the object.'; }
    }
    if (note.textContent !== text) note.textContent = text;
    note.classList.toggle('warn', warn);
  }
}

// The Clip panel's GENERATOR section for a generator slot (null for a clip).
export function genSection(target, s) {
  const model = isModelId(s.clip.id);
  if (!isGenId(s.clip.id) && !model) return null;
  const name = model ? s.clip.id.slice(6) : s.clip.id.slice(4);
  const def = model ? S.meta && S.meta.model : S.meta && S.meta.generators && S.meta.generators[name];
  if (!def) return null;
  const parts = target.split('/');
  const deck = Number(parts[1]), layer = Number(parts[2]), column = Number(parts[3]);
  const hasCell = Number.isInteger(deck) && Number.isInteger(layer) && Number.isInteger(column);

  const actions = hasCell ? h('div', { class: 'gen-actions' },
    btn(model ? 'Randomize look' : s.clip.id === TEXT_ID ? 'Randomize glow' : 'Randomize scene', () => {
      cmd({ cmd: 'slot_randomize_gen', deck, layer, column });
    }, '', { title: model ? 'Randomize how this model turns and looks (undoable).' : 'Randomize this scene\'s parameters musically (undoable). On a text: only its glow and shadow colours and place.' }),
    btn('Save preset', () => {
      textDialog({
        title: 'Save scene preset', label: 'Name', value: (def.label || name) + ' preset', ok: 'Save', maxlength: 60,
        onOk: (pname) => {                                 // never window.prompt: it blocks the page and the show
          if (!pname || !pname.trim()) return;
          cmd({ cmd: 'look_save', name: pname.trim(), kind: 'clip', from: target });
          pushNotice('Saved preset "' + pname.trim() + '" to Looks');
        },
      });
    }, '', { title: 'Save this scene\'s current parameters and drivers as a reusable preset in Looks.' })) : null;

  const presets = hasCell && Array.isArray(def.presets) && def.presets.length
    ? h('div', { class: 'gen-presets', role: 'group', 'aria-label': 'Scene presets' },
      def.presets.map((pr) => btn(pr.label || pr.id, () => {
        cmd({ cmd: 'slot_gen_preset', deck, layer, column, preset: pr.id });
      }, 'gen-pre', { title: 'Load factory preset: ' + (pr.label || pr.id) })))
    : null;

  const skin = model && hasCell ? skinRow(s, deck, layer, column) : null;
  const scene = model && hasCell ? sceneRow(s, deck, layer, column) : null;
  const morphs = model && hasCell ? morphRow(s, deck, layer, column) : null;
  const words = s.clip.id === TEXT_ID && hasCell ? textSection(target, s, deck, layer, column) : null;
  return h('div', { class: 'genbank' },
    skin,
    scene,
    morphs,
    h('div', { class: 'sub', 'data-ui': 'clippanel.generator', text: (model ? '3D MODEL · ' + name : 'GENERATOR · ' + (def.label || name)).toUpperCase() }),
    words,
    actions,
    presets,
    h('div', { class: 'ctlgrid' }, (words ? textControls(def.params) : def.params).map((p) => makeControl({ path: target + '/gen/' + p.name, label: (model && MODEL_LABELS[p.name]) || pretty(p.name), p, tip: model ? MODEL_TIPS[p.name] : words ? TEXT_TIPS[p.name] : undefined }).el)),
    model && hasCell ? projNote(s.clip.id, deck, layer, column) : null);
}
function projNote(id, d, l, c) {
  const note = h('p', { class: 'dim hint projnote', role: 'note', 'data-model': id, 'data-d': d, 'data-l': l, 'data-c': c, text: '' });
  setTimeout(paintProjNotes, 0);                     // once it is in the page
  return note;
}
