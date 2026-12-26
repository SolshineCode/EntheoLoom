// The "Add effect" sheet: every effect the back end lists, in groups, searchable, each with its one-line meaning. Shared by
// the Layer panel, the Clip panel and the Output effects strip (target layer/<i>, clip/<d>/<l>/<c> or comp).
import { h, btn, popover, closePopover } from './ui.js';
import { cmd } from './api.js';
import { S } from './state.js';
import { isfWords } from './isf_list.js';

export const FX_GROUPS = ['Colour', 'Blur', 'Distort', 'Geometry', 'Flight', 'Time', 'Keying', 'Stylise'];
// One table: effect type -> [group, what it does in one line]. The label comes from GET /api/meta; a type this table does not
// know yet lands in "More" with no meaning line.
export const FX_TABLE = {
  hue: ['Colour', 'Turns every colour round the colour wheel; can also wash colour out or boost it.'],
  levels: ['Colour', 'Brightness, contrast and gamma of the picture.'],
  tint: ['Colour', 'Recolours the picture with two hues, dark to bright.'],
  color: ['Colour', 'Hue, saturation, brightness and contrast in one.'],
  duotone: ['Colour', 'Two colours only: one for the darks, one for the lights.'],
  palette: ['Colour', 'Maps brightness onto up to five colours; Shift cycles them.'],
  invert: ['Colour', 'Turns the picture into its negative.'],
  blur: ['Blur', 'Softens the whole picture.'],
  blur_dir: ['Blur', 'Smears the picture in one direction, like fast motion.'],
  blur_radial: ['Blur', 'Zoom blur: streaks away from a centre point.'],
  glow: ['Blur', 'Bright parts bloom and glow around their edges.'],
  displace: ['Distort', 'Wobbles the picture with moving noise.'],
  wave: ['Distort', 'Bends the picture in waves across and up.'],
  ripples: ['Distort', 'Water over the picture: every hit throws a drop whose rings bend what lies under it.'],
  apart: ['Distort', 'Hits break the picture into splinters (or melt it, with Pieces at 0); it gathers again exactly as it was.'],
  rgb_split: ['Distort', 'Pulls red, green and blue apart for a glitchy edge.'],
  camera: ['Distort', 'Camera: zoom, roll and shift the whole picture; edges mirror. Drive it to move on the beat.'],
  zoom: ['Distort', 'Zoom pulse: pushes the picture in or out from a point.'],
  kaleidoscope: ['Geometry', 'Mirrors a slice of the picture round a centre, like a kaleidoscope.'],
  kaleido_polar: ['Geometry', 'Rings and mirrored slices round the centre.'],
  mirror: ['Geometry', 'Mirrors one half of the picture onto the other.'],
  tile: ['Geometry', 'Repeats the picture in a grid of tiles, mirrored or not.'],
  fly_tunnel: ['Flight', 'Flies down a tunnel lined with the picture.'],
  fly_plane: ['Flight', 'Flies low over a floor made of the picture.'],
  fly_sphere: ['Flight', 'Looks around from inside a sphere of the picture.'],
  fly_into: ['Flight', 'Dives into the picture again and again, forever.'],
  fly_torus: ['Flight', 'Flies round the inside of a ring-shaped tube lined with the picture; the way ahead curves off to one side.'],
  trails: ['Time', 'Leaves fading trails of earlier frames behind.'],
  strobe: ['Time', 'Flashes the layer on and off with the beat.'],
  infinite_zoom: ['Time', 'Feeds the last frame back in, shrinking, for an endless tunnel.'],
  chroma_key: ['Keying', 'Makes one colour see-through, like a green screen.'],
  threshold: ['Keying', 'Hard black and white: everything above a level turns white.'],
  edges: ['Stylise', 'Draws only the outlines of shapes.'],
  pixelate: ['Stylise', 'Big square pixels.'],
  posterize: ['Stylise', 'Fewer colour steps, like a screen print.'],
  solarize: ['Stylise', 'Bright parts fold back to dark, like an old photo trick.'],
  vignette: ['Stylise', 'Darkens the edges of the picture.'],
};
const isIsf = (type) => !!(S.meta && S.meta.effects && S.meta.effects[type] && S.meta.effects[type].isf);
const fxGroup = (type) => (FX_TABLE[type] ? FX_TABLE[type][0] : isIsf(type) ? 'ISF shaders' : 'More');
const fxMeaning = (type) => (FX_TABLE[type] ? FX_TABLE[type][1] : isIsf(type) ? isfWords(S.meta.effects[type]) : '');

// `mix` first: every effect has it (the back end appended it last, or kept it where it was), and it is the one to reach for.
export function mixFirst(params) {
  const m = params.filter((p) => p.name === 'mix');
  return m.concat(params.filter((p) => p.name !== 'mix'));
}

function ownerWords(target) {
  if (target === 'comp') return 'the output';
  if (target.startsWith('layer/')) return 'layer ' + (Number(target.split('/')[1]) + 1);
  return 'this clip';
}

// Opens the sheet next to `anchor`; tapping an effect adds it to `target`.
export function openFxSheet(anchor, target) {
  const reg = (S.meta && S.meta.effects) || {};
  const types = Object.keys(reg);
  const groups = [...FX_GROUPS, 'ISF shaders', 'More'].map((g) => [g, types.filter((t) => fxGroup(t) === g)]).filter(([, ts]) => ts.length);
  const rows = [];
  const body = h('div', { class: 'fxs-body' }, groups.map(([g, ts]) => h('div', { class: 'fxs-group', 'data-group': g }, h('span', { class: 'clabel', text: g }),
    ts.map((t) => {
      const label = (reg[t] && reg[t].label) || t;
      const mean = fxMeaning(t);
      const r = h('button', { type: 'button', class: 'fxs-row', 'data-type': t, title: label + (mean ? ': ' + mean : '') + ' Tap to add it to ' + ownerWords(target) + '.',
        onclick: () => { closePopover(); cmd({ cmd: 'fx_add', target, type: t }); } },
      h('b', { class: 'fxs-name', text: label }), h('span', { class: 'fxs-mean', text: mean || 'An effect.' }));
      rows.push({ el: r, text: (label + ' ' + t.replace(/_/g, ' ') + ' ' + g).toLowerCase() });
      return r;
    }))));
  const none = h('p', { class: 'dim', hidden: true, text: 'No effect matches. Try a shorter word.' });
  const search = h('input', { type: 'search', class: 'txt', placeholder: 'Search effects', 'aria-label': 'Search effects', title: 'Type part of a name or a group, such as blur or colour.' });
  const filter = () => {
    const words = search.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    let n = 0;
    for (const r of rows) { const ok = words.every((w) => r.text.includes(w)); r.el.hidden = !ok; if (ok) n += 1; }
    for (const g of body.children) g.hidden = ![...g.querySelectorAll('.fxs-row')].some((x) => !x.hidden);
    none.hidden = n > 0;
  };
  search.addEventListener('input', filter);
  search.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closePopover(); }
    else if (e.key === 'Enter') { const first = rows.find((r) => !r.el.hidden); if (first) { e.preventDefault(); first.el.click(); } }
  });
  const pop = popover(anchor, h('div', { class: 'fxsheet', role: 'dialog', 'aria-label': 'Add effect' },
    h('div', { class: 'fxs-head' }, h('strong', { text: 'Add an effect to ' + ownerWords(target) }), btn('Close', closePopover, 'small', { title: 'Close without adding an effect.' })),
    search, none, body));
  pop.classList.add('fxs-pop');
  search.focus();
  return pop;
}
