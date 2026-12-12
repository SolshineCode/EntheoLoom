// Generators: pictures made live with no file (GET /api/meta `generators`). Listed at the top of the browser's Sources tab;
// drag one onto a cell, or tap it and then a cell, to send slot_from_generator. The Clip panel shows a generator slot's own
// controls (clip/<d>/<l>/<c>/gen/<ctl>) under GENERATOR, each with its Sound button like any control, plus factory presets,
// Randomize scene, and Save preset.
import { h, btn } from './ui.js';
import { cmd } from './api.js';
import { S, selectedSlot, select, on, emit, refuseFill, pushNotice } from './state.js';
import { makeControl } from './control.js';
import { pretty } from './fxlist.js';
import { textDialog } from './dialog.js';

const GEN_TIPS = {
  solid: 'One colour that fills the frame.', gradient: 'A straight blend between two colours, which can turn and slide.',
  radial: 'A round blend from a centre outward.', noise: 'Soft moving clouds of noise.', tunnel_lines: 'Lines that rush down a tunnel.',
  rings: 'Rings that grow from a centre.', grid: 'A grid of lines that can scroll.', stripes: 'Stripes or a checkerboard that move.',
  starfield: 'Stars flying towards you.', spectrum: 'The sound as moving bars or a line.',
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

let list = null;
function rows() {
  const gens = (S.meta && S.meta.generators) || {};
  return Object.entries(gens).map(([name, g]) => h('div', { class: 'genrow', role: 'button', tabindex: 0, draggable: 'true', 'data-gen': name, 'data-label': g.label || name,
    title: (g.label || name) + ': ' + (GEN_TIPS[name] || 'A picture made live.') + ' Drag it onto a grid cell, or tap it and then tap a cell.' },
  h('span', { class: 'gen-swatch g-' + name, 'aria-hidden': 'true' }), h('b', { text: g.label || name })));
}

function place(name, label) {
  const cell = S.sel.cell;
  if (cell && !selectedSlot()) {             // an empty cell is the target: fill it
    if (refuseFill(cell[0], cell[1], cell[2])) return;
    cmd({ cmd: 'slot_from_generator', deck: cell[0], layer: cell[1], column: cell[2], generator: name });
    S.armed = null; emit('ui');
    select(cell[1], cell);
    return;
  }
  S.armed = S.armed && S.armed.gen && S.armed.id === name ? null : { id: name, name: label, gen: true };
  emit('ui');
}
function paintArmed() {
  if (!list) return;
  for (const el of list.querySelectorAll('.genrow')) el.classList.toggle('armed', !!S.armed && !!S.armed.gen && S.armed.id === el.dataset.gen);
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
}

// The Clip panel's GENERATOR section for a generator slot (null for a clip).
export function genSection(target, s) {
  if (!isGenId(s.clip.id)) return null;
  const name = s.clip.id.slice(4);
  const def = S.meta && S.meta.generators && S.meta.generators[name];
  if (!def) return null;
  const parts = target.split('/');
  const deck = Number(parts[1]), layer = Number(parts[2]), column = Number(parts[3]);
  const hasCell = Number.isInteger(deck) && Number.isInteger(layer) && Number.isInteger(column);

  const actions = hasCell ? h('div', { class: 'gen-actions' },
    btn('Randomize scene', () => {
      cmd({ cmd: 'slot_randomize_gen', deck, layer, column });
    }, '', { title: 'Randomize this scene\'s parameters musically (undoable).' }),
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

  return h('div', { class: 'genbank' },
    h('div', { class: 'sub', 'data-ui': 'clippanel.generator', text: 'GENERATOR · ' + (def.label || name).toUpperCase() }),
    actions,
    presets,
    h('div', { class: 'ctlgrid' }, def.params.map((p) => makeControl({ path: target + '/gen/' + p.name, label: pretty(p.name), p }).el)));
}
