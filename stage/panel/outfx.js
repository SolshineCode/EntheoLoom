// Output effects: the composition's own effect chain (target "comp", paths comp/fx/<i>/<ctl>), run on the finished picture
// before the master. A strip over the bottom of the grid, opened from the button under GO, using the same effect list as the
// Layer and Clip panels. The chain is always LIVE (the back end ignores NEXT for it).
import { h, btn, livePanel } from './ui.js';
import { S, on } from './state.js';
import { effectList, effectsSig } from './fxlist.js';

let strip = null, toggle = null, body = null, update = null;

export function showRow() {
  let row = document.querySelector('#monitors .showrow');
  if (!row) {
    row = h('div', { class: 'showrow' });
    document.getElementById('monitors').appendChild(row);
  }
  return row;
}

function paintToggle() {
  if (!toggle) return;
  const n = (S.comp && Array.isArray(S.comp.effects)) ? S.comp.effects.filter((e) => e.enabled).length : 0;
  const t = 'Output effects' + (n ? ' ' + n : '');
  if (toggle.textContent !== t) toggle.textContent = t;
  toggle.classList.toggle('lit', n > 0);
  const open = !!strip && !strip.hidden;
  toggle.classList.toggle('on', open);
  toggle.setAttribute('aria-pressed', String(open));
}

export function setOutFx(open) {
  strip.hidden = !open;
  if (open && S.comp) update(S.comp);
  paintToggle();
}

export function initOutFx() {
  toggle = h('button', { type: 'button', class: 'btn outfx-btn', 'aria-pressed': 'false', 'data-ui': 'outfx.toggle',
    title: 'Output effects: effects on the whole finished picture, after every layer and before the master. Tap to show or hide them.' }, 'Output effects');
  toggle.addEventListener('click', () => setOutFx(strip.hidden));
  showRow().appendChild(toggle);
  body = h('div', { class: 'outfx-body' });
  strip = h('section', { class: 'outfx', hidden: true, 'aria-label': 'Output effects' },
    h('div', { class: 'outfx-head' }, h('strong', { class: 'sub', text: 'OUTPUT EFFECTS' }),
      h('span', { class: 'dim', text: 'On the whole picture, before the master. Always live.' }),
      btn('Close', () => setOutFx(false), 'small', { title: 'Hide the output effects (they keep running).' })),
    body);
  document.getElementById('grid').appendChild(strip);
  update = livePanel(body, (comp) => (strip.hidden ? 'hidden' : effectsSig(comp.effects || []) + '|' + (S.meta ? 1 : 0)), (el, comp) => {
    el.appendChild(effectList('comp', comp.effects || []));
  });
  const go = () => { if (S.comp && S.meta) { update(S.comp); paintToggle(); } };
  on('structure', go); on('meta', go);
}
