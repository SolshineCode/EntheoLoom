// THEME SHOW: a sheet opened from the Full show's popover. You say a theme ("Human Evolution"); Stage makes a storyboard
// of chapters out of what your library and your 3D models hold, you change it if you like, and Start puts the chapters
// into empty cells of the grid and lets the Full show play them in order. Record makes a video of a fixed length with
// a credits file beside it. Everything here is the `theme` command; what is shown comes from the live packet's `theme`
// (DESIGN.md "Theme show").
import { h, btn, makeSelect, closePopover } from './ui.js';
import { cmd, getJson } from './api.js';
import { S, on } from './state.js';

const STYLES = [['calm', 'Calm'], ['flow', 'Flow'], ['peak', 'Peak']];
const BARS = [8, 16, 32, 64].map((n) => [n, n + ' bars']);
const CHAPTERS = [3, 4, 5, 6, 7, 8].map((n) => [n, n + ' chapters']);
const ADVANCE = [['bars', 'after its bars'], ['energy', "with the music's drops"]];

let overlay = null, openBtn = null, el = {};
let edit = null, editRev = -1, dirty = false;      // the storyboard as it is being changed here, and the plan it came from
let things = { models: [], clips: [] };            // what a chapter can show: every 3D model, and the library's clips (by name)

export const themeOpen = () => !!overlay;
const pk = () => (S.live && S.live.theme && typeof S.live.theme === 'object' ? S.live.theme : {});

export function statusText(t) {
  if (!t) return '';
  if (t.busy) return 'Making the storyboard...';
  if (t.error) return 'No storyboard: ' + t.error;
  const r = t.run;
  if (r) {
    const at = typeof r.chapter === 'number' ? r.chapter + 1 : 1;
    return (r.recording ? 'Recording "' : 'Playing "') + r.theme + '": chapter ' + at + ' of ' + r.of + (r.title ? ' (' + r.title + ')' : '') +
      (r.hold ? ', held' : r.done ? ', the last chapter stays on' : typeof r.bars_left === 'number' ? ', ' + r.bars_left + (r.bars_left === 1 ? ' bar left' : ' bars left') : '') + '.';
  }
  if (!t.plan) return 'Say a theme and press Make storyboard.';
  const p = t.plan;
  return 'Storyboard for "' + p.theme + '": ' + p.chapters.length + ' chapters, ' + p.matched + ' things on the theme' +
    (p.fillers ? ', ' + p.fillers + ' fillers (they do not fit the theme)' : '') + '. Made ' +
    ({ rules: 'by rule', model: 'with the local model', agent: 'by an agent', hand: 'by hand', unknown: 'by another program' }[p.planner] || '') + '.';
}

function copyPlan(p) {
  return { theme: p.theme, advance: p.advance, seed: p.seed, words: p.words, notes: p.notes,
    chapters: p.chapters.map((c) => ({ title: c.title, style: c.style, bars: c.bars, tags: c.tags.slice(), items: c.items.map((i) => Object.assign({}, i)) })) };
}

function sendPlan() {
  if (!edit) return;
  cmd({ cmd: 'theme', op: 'set', plan: { theme: edit.theme, advance: edit.advance, seed: edit.seed, words: edit.words,
    chapters: edit.chapters.map((c) => ({ title: c.title, style: c.style, bars: c.bars, tags: c.tags, items: c.items.map((i) => (i.filler ? { id: i.id, filler: true } : { id: i.id })) })) } });
  dirty = false;
  paint();
}

function move(list, i, by) {
  const j = i + by;
  if (j < 0 || j >= list.length) return false;
  const x = list[i]; list[i] = list[j]; list[j] = x;
  return true;
}

// The chapters of the storyboard, to change: title, style, length, order, remove.
function planRows() {
  return edit.chapters.map((c, i) => {
    const title = h('input', { type: 'text', class: 'theme-title', value: c.title, maxlength: 48, 'aria-label': 'Title of chapter ' + (i + 1), 'data-ui': 'theme.chapter_title' });
    title.addEventListener('input', () => { c.title = title.value; dirty = true; paintButtons(); });
    const style = makeSelect(STYLES, c.style, (v) => { c.style = v; dirty = true; paintButtons(); });
    style.el.setAttribute('aria-label', 'Style of chapter ' + (i + 1));
    const bars = makeSelect(BARS, c.bars, (v) => { c.bars = Number(v); dirty = true; paintButtons(); });
    bars.el.setAttribute('aria-label', 'Length of chapter ' + (i + 1));
    // what the chapter shows, to change by hand: any 3D model and any clip, whatever their tags say
    const cur = (kind) => c.items.find((it) => it.kind === kind);
    const pick = (kind, list, label) => {
      const now = cur(kind);
      const opts = [['', kind === 'model' ? 'no 3D model' : 'no clip'], ...list.map((x) => [x.id, x.title])];
      if (now && !list.some((x) => x.id === now.id)) opts.push([now.id, (now.title || now.id)]);
      const sel = makeSelect(opts.map(([v, l]) => [v, l + (now && now.id === v && now.filler ? ' (filler)' : '')]), now ? now.id : '', (v) => {
        const other = c.items.filter((it) => it.kind !== kind);
        const x = list.find((y) => y.id === v);
        c.items = (v ? [{ id: v, kind, title: x ? x.title : v }] : []).concat(other).sort((a, b) => (a.kind === 'model' ? 0 : 1) - (b.kind === 'model' ? 0 : 1));
        dirty = true; paintButtons();
      }, 'theme-pick');
      sel.el.setAttribute('aria-label', label + ' of chapter ' + (i + 1));
      sel.el.dataset.ui = 'theme.chapter_' + kind;
      sel.el.title = 'A filler does not carry a word of the theme: it is there because nothing else was. Choose anything you like instead.';
      return sel.el;
    };
    return h('li', { class: 'theme-row', 'data-chapter': String(i) },
      h('span', { class: 'theme-n', text: String(i + 1) }), title, style.el, bars.el,
      pick('model', things.models, '3D model'), pick('clip', things.clips, 'Clip'),
      btn('Up', () => { if (move(edit.chapters, i, -1)) { dirty = true; paint(true); } }, 'small', { 'aria-label': 'Move chapter ' + (i + 1) + ' up', disabled: i === 0 }),
      btn('Down', () => { if (move(edit.chapters, i, 1)) { dirty = true; paint(true); } }, 'small', { 'aria-label': 'Move chapter ' + (i + 1) + ' down', disabled: i === edit.chapters.length - 1 }),
      btn('Remove', () => { if (edit.chapters.length > 1) { edit.chapters.splice(i, 1); dirty = true; paint(true); } }, 'small',
        { 'aria-label': 'Remove chapter ' + (i + 1), disabled: edit.chapters.length < 2 }));
  });
}

// While a theme show plays: its chapters in the order they are played. Up and Down change that order at once.
function runRows(r) {
  return r.order.map((k, i) => h('li', { class: 'theme-row' + (k === r.chapter ? ' on' : ''), 'data-chapter': String(k), 'aria-current': k === r.chapter ? 'true' : 'false' },
    h('span', { class: 'theme-n', text: String(i + 1) }),
    h('span', { class: 'theme-title', text: (r.titles && r.titles[k]) || 'Chapter ' + (k + 1) }),
    h('span', { class: 'theme-items dim', text: ((r.bars && r.bars[k]) || '') + ' bars' + (r.columns && r.columns[k] !== null && r.columns[k] !== undefined ? ', column ' + (r.columns[k] + 1) : '') }),
    btn('Up', () => { const o = r.order.slice(); if (move(o, i, -1)) cmd({ cmd: 'theme', op: 'reorder', order: o }); }, 'small', { 'aria-label': 'Play chapter ' + (i + 1) + ' earlier', disabled: i === 0 }),
    btn('Down', () => { const o = r.order.slice(); if (move(o, i, 1)) cmd({ cmd: 'theme', op: 'reorder', order: o }); }, 'small', { 'aria-label': 'Play chapter ' + (i + 1) + ' later', disabled: i === r.order.length - 1 })));
}

function paintButtons() {
  const t = pk(), r = t.run;
  const empty = !!edit && edit.chapters.some((c) => !c.items.length);
  el.save.hidden = !dirty || !!r;
  el.save.disabled = empty;
  el.save.title = empty ? 'Every chapter must show something: choose a 3D model or a clip for it.' : 'Keep the storyboard as you changed it. It is checked again: every chapter must show something that is in your library or your models.';
  el.add.hidden = !edit || !!r || edit.chapters.length >= 8;
  el.make.disabled = !!t.busy || !el.theme.value.trim();
  el.start.disabled = !t.plan || !!t.busy || dirty;
  el.record.disabled = !t.plan || !!t.busy || dirty || !(Number(el.secs.value) >= 10);
  el.start.textContent = r ? 'Start again' : 'Start';
  for (const b of [el.stop, el.prev, el.next, el.hold]) b.disabled = !r;
  el.hold.textContent = r && r.hold ? 'Release' : 'Hold';
  el.hold.setAttribute('aria-pressed', String(!!(r && r.hold)));
  el.planner.el.hidden = !t.model;
}

let listKey = '';
function paint(force) {
  if (!overlay) return;
  const t = pk(), r = t.run;
  if (t.plan && (t.rev !== editRev) && !dirty) { edit = copyPlan(t.plan); editRev = t.rev; force = true; }
  const key = r ? 'run:' + JSON.stringify([r.order, r.chapter, r.titles]) : 'plan:' + editRev;
  if (force || key !== listKey) {
    listKey = key;
    el.list.replaceChildren(...(r ? runRows(r) : edit ? planRows() : []));
  }
  const st = statusText(t);
  if (el.status.textContent !== st) el.status.textContent = st;
  const notes = [...((t.plan && t.plan.notes) || []), ...(t.notes || [])].join(' ');
  if (el.notes.textContent !== notes) el.notes.textContent = notes;
  el.notes.hidden = !notes;
  el.listHead.textContent = r ? 'Playing now (Up and Down change the order at once)' : edit ? 'Storyboard (change it, then Save changes)' : '';
  paintButtons();
}

function onKey(e) {
  if (e.key === 'Escape' && overlay) { e.preventDefault(); e.stopPropagation(); closeTheme(); }
}

export function closeTheme() {
  if (!overlay) return;
  document.removeEventListener('keydown', onKey, true);
  overlay.remove();
  overlay = null;
  if (openBtn && openBtn.isConnected) openBtn.focus();
}

export function openTheme(opener) {
  if (overlay) closeTheme();
  closePopover();
  openBtn = opener || null;
  const t = pk();
  dirty = false; editRev = -1; edit = null; listKey = '';
  el.theme = h('input', { type: 'text', class: 'theme-name', maxlength: 80, placeholder: 'Human Evolution', value: (t.plan && t.plan.theme) || '', 'aria-label': 'Theme', 'data-ui': 'theme.name',
    title: 'The theme in a few words. The storyboard is made only of clips in your library and 3D models in your models folder whose tags or names fit it.' });
  el.theme.addEventListener('input', paintButtons);
  el.theme.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !el.make.disabled) el.make.click(); });
  el.chapters = makeSelect(CHAPTERS, 5, () => {});
  el.chapters.el.setAttribute('aria-label', 'How many chapters');
  el.bars = makeSelect(BARS, 16, () => {});
  el.bars.el.setAttribute('aria-label', 'Length of a chapter');
  el.advance = makeSelect(ADVANCE, 'bars', () => {});
  el.advance.el.setAttribute('aria-label', 'A chapter ends');
  el.planner = makeSelect([['rules', 'By rule'], ['model', 'Ask the local model']], 'rules', () => {});
  el.planner.el.setAttribute('aria-label', 'Who picks the words of the theme');
  el.planner.el.title = 'By rule: from the theme words Stage knows, the same every time. Ask the local model: it picks, from a list of your library\'s own words, the ones that fit the theme and their order; it can pick nothing else, and when it picks nothing the rule is used.';
  el.make = btn('Make storyboard', () => {
    cmd({ cmd: 'theme', op: 'plan', theme: el.theme.value.trim(), chapters: Number(el.chapters.el.value), chapter_bars: Number(el.bars.el.value),
      advance: el.advance.el.value, planner: el.planner.el.hidden ? 'rules' : el.planner.el.value });
    dirty = false;
  }, 'primary', { 'data-ui': 'theme.make', title: 'Make a storyboard for this theme. Nothing on the output changes.' });
  el.status = h('p', { class: 'theme-status', role: 'status', 'aria-live': 'polite' });
  el.notes = h('p', { class: 'dim theme-notes', hidden: true });
  el.listHead = h('h3', { class: 'theme-h' });
  el.list = h('ol', { class: 'theme-list', 'data-ui': 'theme.chapters' });
  el.save = btn('Save changes', sendPlan, 'primary', { 'data-ui': 'theme.save', hidden: true, title: 'Keep the storyboard as you changed it. It is checked again: every chapter must show something that is in your library or your models.' });
  el.add = btn('Add a chapter', () => {
    edit.chapters.push({ title: (edit.chapters.length + 1) + '. New chapter', style: 'flow', bars: Number(el.bars.el.value), tags: [], items: [] });
    dirty = true; paint(true);
  }, '', { 'data-ui': 'theme.add', hidden: true, title: 'Add a chapter at the end, then choose what it shows.' });
  el.loop = h('input', { type: 'checkbox', 'aria-label': 'Begin again after the last chapter' });
  el.start = btn('Start', () => cmd({ cmd: 'theme', op: 'start', loop: el.loop.checked }), 'primary', { 'data-ui': 'theme.start',
    title: 'Put the chapters into empty cells of the grid (your own cells are left alone) and switch the Full show on: it plays them in order, and a 3D model re-forms into the next chapter\'s.' });
  el.stop = btn('Stop', () => cmd({ cmd: 'theme', op: 'stop' }), '', { 'data-ui': 'theme.stop', title: 'End the theme show. The Full show goes on with the whole grid: stop it with its own button.' });
  el.prev = btn('Previous', () => cmd({ cmd: 'theme', op: 'skip', by: -1 }), '', { 'data-ui': 'theme.prev', title: 'Back to the chapter before, on the next bar line.' });
  el.next = btn('Next', () => cmd({ cmd: 'theme', op: 'skip', by: 1 }), '', { 'data-ui': 'theme.next', title: 'On to the next chapter, on the next bar line.' });
  el.hold = btn('Hold', () => { const r = pk().run; cmd({ cmd: 'theme', op: 'hold', on: !(r && r.hold) }); }, 'toggle', { 'data-ui': 'theme.hold', 'aria-pressed': 'false', title: 'Stay on this chapter until you release it.' });
  el.secs = h('input', { type: 'number', class: 'theme-secs', min: 10, max: 1800, step: 1, value: 120, 'aria-label': 'Length of the video in seconds', 'data-ui': 'theme.seconds' });
  el.secs.addEventListener('input', paintButtons);
  el.music = h('input', { type: 'text', class: 'theme-music', maxlength: 200, placeholder: 'Music credit and its licence (optional)', 'aria-label': 'Music credit', 'data-ui': 'theme.music' });
  el.record = btn('Record a video', () => {
    const c = { cmd: 'theme', op: 'record', seconds: Number(el.secs.value) };
    if (el.music.value.trim()) c.music = el.music.value.trim();
    cmd(c);
  }, '', { 'data-ui': 'theme.record', title: 'Play the story once from the start, fitted to this length, and record the output. The recording stops by itself. The credits (what is shown, each licence, and a plain note when something is non-commercial) are saved beside the video as a text file.' });
  const done = btn('Done', closeTheme, 'primary', { 'aria-label': 'Done' });
  const sheet = h('div', { class: 'setup-sheet theme-sheet', role: 'dialog', 'aria-modal': 'true', 'aria-label': 'Theme show', tabindex: -1, 'data-ui': 'theme.sheet' },
    h('div', { class: 'setup-head' }, h('h2', { text: 'Theme show' }), done),
    h('div', { class: 'theme-body' },
      h('p', { class: 'dim', text: 'Say a theme. Stage makes a storyboard of chapters from your own clips and 3D models, and the Full show plays it. A plan changes nothing on the output until you press Start.' }),
      h('div', { class: 'theme-brief' }, el.theme, el.chapters.el, el.bars.el, el.advance.el, el.planner.el, el.make),
      el.status, el.notes, el.listHead, el.list, h('div', { class: 'theme-actions' }, el.add, el.save),
      h('div', { class: 'theme-actions', role: 'group', 'aria-label': 'Play the theme show' }, el.start, h('label', { class: 'fld inline' }, el.loop, h('span', { text: 'Loop' })), el.stop, el.prev, el.next, el.hold),
      h('div', { class: 'theme-actions', role: 'group', 'aria-label': 'Record a themed video' }, h('label', { class: 'fld inline' }, h('span', { class: 'clabel', text: 'Seconds' }), el.secs), el.music, el.record)));
  overlay = h('div', { class: 'setup-overlay' }, sheet);
  overlay.addEventListener('pointerdown', (e) => { if (e.target === overlay) closeTheme(); });
  document.addEventListener('keydown', onKey, true);
  document.body.appendChild(overlay);
  sheet.focus();
  paint(true);
  loadThings();
}

// Every 3D model and the library's clips (the first 200 by name), for the chapters' pickers.
async function loadThings() {
  const mine = overlay;
  try {
    const [m, l] = await Promise.all([getJson('/api/models'), getJson('/api/library?limit=200&order=name')]);
    if (overlay !== mine) return;
    things = { models: (Array.isArray(m.models) ? m.models : []).filter((x) => x && typeof x.name === 'string').map((x) => ({ id: 'model:' + x.name, title: x.name.replace(/_/g, ' ') })),
      clips: (Array.isArray(l.clips) ? l.clips : []).filter((x) => x && typeof x.id === 'string').map((x) => ({ id: x.id, title: String(x.slug || x.id).replace(/-/g, ' ') })) };
    if (!dirty) paint(true);
  } catch { /* the storyboard still shows what it has */ }
}

on('live', () => paint(false));
