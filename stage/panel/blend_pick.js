// The blend picker: the layer's blend list grouped (normal, lighten, darken, contrast, key), and a swatch button that opens
// every blend as a small picture of what it does. The plain list stays for the keyboard; both send the same layer_set.
import { h, bind, popover, closePopover } from './ui.js';
import { S, layerView } from './state.js';

// One table: group, label, one line of meaning, and the CSS mix-blend-mode the swatch uses to hint at it (subtract and linear
// burn have no CSS mode, so their swatch uses the nearest one; the luma keys draw a fade to see-through instead).
export const BLEND_GROUPS = [
  ['Normal', [['alpha', 'Normal', 'Covers what is below, through its own see-through parts.', 'normal']]],
  ['Lighten', [['add', 'Add', 'Adds its light to what is below: bright on bright glows.', 'plus-lighter'],
    ['screen', 'Screen', 'Lightens like two projectors on one wall, never harsher than Add.', 'screen'],
    ['lighten', 'Lighten', 'Keeps whichever is brighter, layer or below.', 'lighten'],
    ['color_dodge', 'Colour dodge', 'Brightens what is below a lot where the layer is bright.', 'color-dodge']]],
  ['Darken', [['multiply', 'Multiply', 'Darkens like stacked slides: black stays black, white leaves it alone.', 'multiply'],
    ['darken', 'Darken', 'Keeps whichever is darker, layer or below.', 'darken'],
    ['color_burn', 'Colour burn', 'Darkens what is below a lot where the layer is dark.', 'color-burn'],
    ['linear_burn', 'Linear burn', 'Darkens by adding both and taking white away: deep shadows.', 'multiply'],
    ['subtract', 'Subtract', 'Takes the layer\'s light away from what is below.', 'difference']]],
  ['Contrast', [['overlay', 'Overlay', 'More contrast: lights get lighter and darks darker, by what is below.', 'overlay'],
    ['soft_light', 'Soft light', 'A gentle Overlay, like a soft spotlight.', 'soft-light'],
    ['hard_light', 'Hard light', 'A strong Overlay led by the layer itself.', 'hard-light'],
    ['difference', 'Difference', 'The gap between the two: matching parts go black, the rest shifts colour.', 'difference'],
    ['exclusion', 'Exclusion', 'Like Difference but softer and greyer.', 'exclusion']]],
  ['Key', [['luma_key', 'Luma key (dark parts see-through)', 'The layer\'s dark parts turn see-through. Key level and Key softness set where.', 'key'],
    ['luma_key_inv', 'Luma key (bright parts see-through)', 'The layer\'s bright parts turn see-through. Key level and Key softness set where.', 'key-inv']]],
];
const INFO = new Map(BLEND_GROUPS.flatMap(([g, rows]) => rows.map((r) => [r[0], { group: g, label: r[1], tip: r[2], mode: r[3] }])));
export const blendLabel = (b) => (INFO.get(b) ? INFO.get(b).label : b);

export function swatch(blend) {
  const info = INFO.get(blend);
  const mode = info ? info.mode : 'normal';
  const top = h('i', { class: 'bs-top' });
  if (mode.startsWith('key')) top.classList.add(mode === 'key' ? 'key-dark' : 'key-bright');
  else top.style.mixBlendMode = mode;
  return h('span', { class: 'bswatch', 'data-blend': blend, 'aria-hidden': 'true' }, h('i', { class: 'bs-base' }), top);
}

// sel: the Blend <select> of the Layer panel (its change event is what sends layer_set). Returns the picker row.
export function blendPicker(sel, i) {
  const known = new Set((S.meta && S.meta.blends) || []);
  const cur = sel.value;
  const groups = BLEND_GROUPS.map(([g, rows]) => {
    const og = h('optgroup', { label: g });
    for (const [v, label] of rows) if (!known.size || known.has(v)) og.appendChild(h('option', { value: v, text: label }));
    return og;
  }).filter((og) => og.children.length);
  const extra = [...known].filter((b) => !INFO.has(b)).map((b) => h('option', { value: b, text: b }));        // a blend the table does not know yet
  sel.replaceChildren(...groups, ...extra);
  sel.value = cur;
  sel.title = 'Blend: how this layer mixes with the layers below it. The button beside it shows each blend as a picture.';
  const pickBtn = h('button', { type: 'button', class: 'btn bpick', 'aria-label': 'Pick a blend', title: 'Pick a blend from pictures, grouped by what they do.' }, swatch(cur));
  const choose = (v) => { closePopover(); if (sel.value !== v) { sel.value = v; sel.dispatchEvent(new Event('change', { bubbles: true })); } paint(v); };
  const paint = (v) => { const s = pickBtn.firstChild; if (!s || s.dataset.blend !== v) pickBtn.replaceChildren(swatch(v)); };
  pickBtn.addEventListener('click', () => {
    const now = sel.value;
    popover(pickBtn, h('div', { class: 'menu blendpick', role: 'listbox', 'aria-label': 'Blends' },
      BLEND_GROUPS.map(([g, rows]) => h('div', { class: 'bp-group' }, h('span', { class: 'clabel', text: g }),
        h('div', { class: 'bp-items' }, rows.filter(([v]) => !known.size || known.has(v)).map(([v, label, tip]) =>
          h('button', { type: 'button', class: 'btn bp-item' + (v === now ? ' on' : ''), role: 'option', 'aria-selected': String(v === now), 'data-blend': v, title: label + ': ' + tip,
            onclick: () => choose(v) }, swatch(v), h('span', { text: label }))))))));
  });
  sel.addEventListener('change', () => paint(sel.value));
  bind(pickBtn, () => { const L = layerView(i); if (L && document.activeElement !== sel) paint(L.blend); });
  return h('div', { class: 'blendrow' }, pickBtn, sel);
}
