// Text layers. The Text button under GO: type a name, pick a style, press Put it on, and it comes up over everything on the
// launch unit (text_show); Take it off fades it away (text_hide). The Clip panel's section for a text cell: its words, font,
// alignment, animation and colours (slot_text and the ordinary gen/ controls). The words stay on this computer.
import { h, btn, makeSelect, bind, popover, closePopover, clone } from './ui.js';
import { cmd, getJson, newGesture, sender } from './api.js';
import { S, on, slotView, baseOf } from './state.js';
import { showRow } from './outfx.js';

export const TEXT_ID = 'gen:text';
const MAX = 500;
const ALIGN = [[0, 'Left'], [1, 'Centre'], [2, 'Right']];
const ANIM = [[0, 'None'], [1, 'Ticker (runs across)'], [2, 'Scroll up (credits)'], [3, 'Typewriter'], [4, 'Words on the beat'],
  [5, 'One word at a time'], [6, 'Gentle fade']];
export const TEXT_TIPS = { size: 'How high the letters are, as a share of the picture.', spacing: 'Space between the letters.', line: 'Space between the lines.',
  fill: 'At 0 the letters are open: only the outline shows.', outline: 'A line around the letters.', glow: 'Light around the letters.',
  shadow: 'A soft dark shadow, so the words read on a bright picture.', speed: 'How fast the animation runs: at 1 a word comes on every beat and a ticker crosses in 16 beats.',
  repeat: 'On: the animation starts again when it is done. Off: it ends with the whole text showing.', opacity: 'How solid the text is.' };
const HIDDEN = new Set(['align', 'anim', 'r', 'g', 'b', 'outline_r', 'outline_g', 'outline_b', 'glow_r', 'glow_g', 'glow_b']);
export const textControls = (params) => params.filter((p) => !HIDDEN.has(p.name));

// the first line, for the grid cell
export function textLabel(slot) {
  if (!slot || !slot.clip || slot.clip.id !== TEXT_ID || !slot.text || slot.name !== slot.clip.name) return null;
  if (slot.text.lyrics) return 'Lyrics';
  const line = (slot.text.text || '').split('\n').find((x) => x.trim());
  return line ? '“' + line.trim().slice(0, 40) + '”' : null;
}

// ---------------------------------------------------------------- fonts: asked for once, when something first needs them
const fonts = { list: null, own: [], def: '', asked: false };
const waiting = new Set();
async function loadFonts() {
  if (fonts.asked) return;
  fonts.asked = true;
  try {
    const r = await getJson('/api/fonts', 20000);          // the first time the fonts of this computer are read
    fonts.list = Array.isArray(r.fonts) ? r.fonts : [];
    fonts.own = r.bundled || [];
    fonts.def = r.default || '';
  } catch { fonts.asked = false; }
  for (const f of [...waiting]) f();
}
function fontSelect(value, onChange) {
  const el = h('select', { class: 'sel', 'aria-label': 'Font', title: 'The fonts of this computer. The ones marked ★ come with EntheoLoom, so a show looks the same everywhere.' });
  const note = h('p', { class: 'dim hint', hidden: true });
  let cur = value || '';
  const fill = () => {
    if (!el.isConnected && el.dataset.shown) { waiting.delete(fill); return; }
    const list = fonts.list || [], missing = !!cur && !!fonts.list && !list.some((n) => n.toLowerCase() === cur.toLowerCase());
    const opt = (v, t) => h('option', { value: v, text: t });
    el.replaceChildren(opt('', fonts.def ? '★ ' + fonts.def + ' (standard)' : 'Standard'),
      ...(cur && !list.includes(cur) ? [opt(cur, cur + (missing ? ' (not on this computer)' : ''))] : []),
      ...list.filter((n) => n !== fonts.def).map((n) => opt(n, (fonts.own.includes(n) ? '★ ' : '') + n)));
    el.value = cur;
    note.hidden = !missing;
    note.textContent = missing ? 'The font "' + cur + '" is not on this computer, so the standard one is shown.' : '';
  };
  waiting.add(fill);
  fill();
  setTimeout(() => { el.dataset.shown = '1'; }, 0);
  el.addEventListener('change', () => { cur = el.value; fill(); onChange(cur); });
  loadFonts();
  return { el, note, get value() { return cur; }, set(v) { if (document.activeElement !== el && (v || '') !== cur) { cur = v || ''; fill(); } } };
}

// ---------------------------------------------------------------- the quick action
const last = { text: '', font: '', preset: 'text_title' };
const isTextPlaying = () => {
  const p = S.live && S.live.transport && S.live.transport.playing;
  return !!p && Object.entries(p).some(([l, v]) => {
    const s = v && v.cell && slotView(v.cell[0], Number(l), v.cell[1]);
    return !!s && s.clip.id === TEXT_ID;
  });
};
function openQuick(anchor) {
  const styles = ((S.meta && S.meta.generators && S.meta.generators.text && S.meta.generators.text.presets) || []).map((p) => [p.id, p.label]);
  const area = h('textarea', { class: 'txt textarea', rows: 3, maxlength: MAX, 'aria-label': 'Text to show', placeholder: 'Type a name or a title', spellcheck: 'false' });
  area.value = last.text;
  const style = makeSelect(styles, last.preset, (v) => { last.preset = v; });
  style.el.setAttribute('aria-label', 'Style');
  const font = fontSelect(last.font, (v) => { last.font = v; });
  const go = btn('Put it on', () => {
    if (!area.value.trim()) { area.focus(); return; }
    last.text = area.value;
    cmd({ cmd: 'text_show', text: area.value, preset: style.el.value, ...(font.value ? { font: font.value } : {}) });
    closePopover();
  }, 'primary', { 'data-ui': 'text.go', title: 'Show this text over everything, on the launch unit (Ctrl+Enter).' });
  const off = btn('Take it off', () => { cmd({ cmd: 'text_hide' }); closePopover(); }, '', { 'data-ui': 'text.off', title: 'Fade the text away now.' });
  off.disabled = !isTextPlaying();
  const ready = () => { go.disabled = !area.value.trim(); };
  area.addEventListener('input', ready);
  ready();
  const box = h('div', { class: 'textquick', role: 'dialog', 'aria-label': 'Text' },
    h('strong', { class: 'sub', text: 'TEXT' }), area,
    h('div', { class: 'two' }, h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Style' }), style.el),
      h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Font' }), font.el)), font.note,
    h('div', { class: 'row-inline' }, go, off),
    h('p', { class: 'dim hint', text: 'It gets a layer of its own, "Text", on top. Tap its cell for size, place, colour and more.' }));
  box.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closePopover(); anchor.focus(); }
    else if (e.key === 'Enter' && e.ctrlKey) { e.preventDefault(); e.stopPropagation(); go.click(); }
  });
  popover(anchor, box);
  area.focus();
  area.select();
}

export function initText() {
  const b = h('button', { type: 'button', class: 'btn text-btn', 'data-ui': 'text.open', title: 'Text: type a name or a title and put it over the picture.', text: 'Text' });
  b.addEventListener('click', () => openQuick(b));
  showRow().appendChild(b);
  on('live', () => { const lit = isTextPlaying(); if (b.classList.contains('lit') !== lit) b.classList.toggle('lit', lit); });
}

// ---------------------------------------------------------------- the Clip panel's section
const hex = (r, g, b) => '#' + [r, g, b].map((v) => Math.round(Math.min(1, Math.max(0, v || 0)) * 255).toString(16).padStart(2, '0')).join('');
function colour(target, label, prefix) {
  const names = ['r', 'g', 'b'].map((c) => target + '/gen/' + prefix + c);
  const input = h('input', { type: 'color', class: 'colour', 'aria-label': label, title: label + ': pick a colour.' });
  let g = null, at = -1e9;
  input.addEventListener('input', () => {
    if (performance.now() - at > 1000) g = newGesture();
    at = performance.now();
    names.forEach((path, i) => {
      sender.sendCoalesced('set:' + path, { cmd: 'set', path, value: Math.round(parseInt(input.value.slice(1 + 2 * i, 3 + 2 * i), 16) / 255 * 1000) / 1000, g });
    });
  });
  const paint = () => { if (performance.now() - at > 600) { const v = hex(...names.map(baseOf)); if (input.value !== v) input.value = v; } };
  bind(input, paint);
  return h('label', { class: 'fld small' }, h('span', { class: 'clabel', text: label }), input);
}

export function textSection(target, s, deck, layer, column) {
  const at = { deck, layer, column };
  const now = () => { const x = slotView(deck, layer, column); return x && x.clip.id === TEXT_ID ? x : null; };
  const opt = () => { const x = now(); return (x && x.text) || { text: '', font: '', lyrics: false }; };
  const send = (extra) => cmd(Object.assign({ cmd: 'slot_text' }, at, extra));
  const area = h('textarea', { class: 'txt textarea', rows: 3, maxlength: MAX, 'aria-label': 'Text', placeholder: 'Type here. Nothing shows until you do.', spellcheck: 'false', 'data-ui': 'clippanel.text' });
  let g = null, timer = null, typedAt = -1e9;
  const flush = () => { clearTimeout(timer); timer = null; send({ text: area.value, g }); };
  area.addEventListener('input', () => {
    if (g === null || performance.now() - typedAt > 2000) g = newGesture();       // a burst of typing is one undo step
    typedAt = performance.now();
    clearTimeout(timer);
    timer = setTimeout(flush, 250);
  });
  area.addEventListener('blur', () => { if (timer !== null) flush(); });
  bind(area, () => { if (timer === null && performance.now() - typedAt > 1000 && area.value !== opt().text) area.value = opt().text; });
  const font = fontSelect(opt().font, (v) => send({ font: v }));
  bind(font.el, () => font.set(opt().font));
  const pick = (name, list, label) => {
    const path = target + '/gen/' + name;
    const sel = makeSelect(list, Math.round(baseOf(path) || 0), (v) => cmd({ cmd: 'set', path, value: Number(v), g: newGesture() }));
    sel.el.setAttribute('aria-label', label);
    bind(sel.el, () => sel.set(Math.round(baseOf(path) || 0)));
    return h('label', { class: 'fld' }, h('span', { class: 'clabel', text: label }), sel.el);
  };
  const lyr = h('button', { type: 'button', class: 'btn toggle', 'aria-label': 'Show heard lyrics', title: 'Show the last sung line instead of the typed text. Experimental; needs Lyrics switched on in Setup. Off by default.' });
  lyr.addEventListener('click', () => send({ lyrics: !opt().lyrics }));
  bind(lyr, () => { const v = !!opt().lyrics; lyr.textContent = v ? 'On' : 'Off'; lyr.classList.toggle('on', v); lyr.setAttribute('aria-pressed', String(v)); area.disabled = v; });
  return h('div', { class: 'textsec' }, area,
    h('div', { class: 'two' }, h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Font' }), font.el), pick('align', ALIGN, 'Lines')), font.note,
    h('div', { class: 'two' }, pick('anim', ANIM, 'Animation'), h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Heard lyrics' }), lyr)),
    h('div', { class: 'row-inline colours' }, colour(target, 'Letters', ''), colour(target, 'Outline', 'outline_'), colour(target, 'Glow', 'glow_')));
}

// Copying a text cell: its words and its own controls (clipboard.js replays the rest).
export function textCopy(at, snap) {
  return snap.clip && snap.clip.id === TEXT_ID && snap.text ? [Object.assign({ cmd: 'slot_text' }, at, clone(snap.text))] : [];
}
