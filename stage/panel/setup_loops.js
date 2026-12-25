// The Setup sheet's "Sets of loops" card: one tap puts a set into an empty column with its mix and its reactions (command `loopset`,
// stage/loopsets.py), and a captured scene can be harvested into the library (command `bake`, op `harvest`, stage/bake/job.py).
import { h, btn, makeSelect } from './ui.js';
import { cmd, getJson } from './api.js';
import { S } from './state.js';
import { addSetupCard, closeSetup } from './setup.js';

let C = null;
const sizes = [['small', '852 x 480, for Lean Mode, with a layer that listens'], ['hd', '1280 x 720, 30 a second'], ['full', '1920 x 1080, 60 a second (large files)']];

async function load() {
  try { C.data = await getJson('/api/loopsets', 8000); } catch { C.data = { sets: [], scenes: [] }; }
  if (!C) return;
  C.list.replaceChildren(...(C.data.sets.length ? C.data.sets.map((d) => h('div', { class: 'setup-line' },
    btn(d.name, () => { cmd({ cmd: 'loopset', id: d.id }); closeSetup(); }, 'primary', { disabled: !!d.missing, title: d.missing ? 'Some of its clips are not in the library.' : 'Puts its clips into the first empty column, on their layers, and starts them.' }),
    h('span', { class: 'dim', text: d.bpm + ' BPM, ' + d.beats + ' beats, ' + d.layers.length + ' layers' + (d.missing ? ', clips are missing' : '') }))) : [h('p', { class: 'dim', text: 'No sets yet. Harvest a scene below, or get them with the starter loops.' })]));
  const prev = C.scene;
  C.pick.replaceChildren(h('option', { value: 'look', text: 'The Room look as it is set now (blocks or neon)' }), ...C.data.scenes.map((s) => h('option', { value: s.id, text: s.title + ' (' + s.beats + ' beats)' })));
  C.pick.value = prev || (C.data.scenes[0] || { id: 'look' }).id;
}

addSetupCard({
  order: 6,
  build() {
    C = { data: null, list: h('div', {}), pick: h('select', { class: 'sel', 'aria-label': 'Scene' }), size: 'small', scene: '', was: false };
    C.pick.addEventListener('change', () => { C.scene = C.pick.value; });
    const size = makeSelect(sizes, 'small', (v) => { C.size = v; });
    size.el.setAttribute('aria-label', 'Size');
    C.bpm = h('input', { type: 'number', class: 'num', min: 60, max: 200, step: 1, value: 120, 'aria-label': 'Tempo in beats a minute' });
    C.go = btn('Harvest it', () => cmd({ cmd: 'bake', op: 'harvest', scene: C.pick.value, size: C.size, bpm: Math.min(200, Math.max(60, Number(C.bpm.value) || 120)) }), '', { 'data-ui': 'loops.harvest' });
    C.stop = btn('Stop', () => cmd({ cmd: 'bake', op: 'cancel' }), 'danger', { hidden: true });
    C.words = h('p', { class: 'dim', role: 'status', text: '' });
    load();
    return h('section', { class: 'setup-card wide', 'aria-label': 'Sets of loops' }, h('h3', { text: 'Sets of loops' }),
      h('p', { class: 'dim', text: 'Two or three clips that lie on each other. Their movement was drawn to a beat and follows the tempo; a layer of light listens to the music.' }), C.list,
      h('h3', { text: 'Harvest a scene' }), h('p', { class: 'dim', text: 'Draws a scene as a loop into your library. It takes minutes and shares the graphics card with the show, so do it before or after one.' }),
      h('div', { class: 'setup-line' }, C.pick, size.el, h('label', {}, C.bpm, ' BPM'), C.go, C.stop), C.words);
  },
  paint(live) {
    const b = live && live.bake;
    if (!C || !b) return;
    const lean = !!(S.live && S.live.lean && S.live.lean.active);
    C.go.disabled = !!b.active || lean;
    C.stop.hidden = !b.active;
    C.words.textContent = b.words || (lean ? 'Not in Lean Mode: harvest on a stronger computer and copy the clips.' : '');
    if (C.was && !b.active) load();
    C.was = !!b.active;
  },
  closed() { C = null; },
});
