// The browser: Library, Effects and Sources tabs.
import { h, btn, debounce, plural, popover, closePopover } from './ui.js';
import { cmd, getJson, postJson, TOKEN } from './api.js';
import { confirmDialog } from './dialog.js';
import { S, selectedSlot, select, pushError, on, emit, refuseFill } from './state.js';
import { thumbInto, tint, forgetMissingThumbs } from './thumbs.js';
import { pretty } from './fxlist.js';
import { createImporter, attachDrop } from './importer.js';
import { createVisionStatus, openClipVision } from './vision.js';
import { looksPane } from './looks.js';
import { roomScenesPane } from './room_scenes.js';

const q = { text: '', tags: new Set(), beats: '', order: 'recent' };
const ORDER_LABEL = { recent: 'Newest', name: 'Name', stars: 'Stars' };
let orderSel = null;
let results, tagBox, searchIn, filtersBtn, filterBeats, rescanStatus, armedNote, seq = 0;
const cards = new Map();   // clip id -> {el, c}

export function initBrowser(root) {
  const panes = {};
  const tabs = {};
  const show = (name) => { for (const k of Object.keys(panes)) { panes[k].hidden = k !== name; tabs[k].classList.toggle('on', k === name); tabs[k].setAttribute('aria-selected', String(k === name)); } emit('browsertab', name); };
  const bar = h('div', { class: 'tabs3', role: 'tablist' });
  for (const [k, label] of [['lib', 'Library'], ['fx', 'Effects'], ['src', 'Sources'], ['looks', 'Looks'], ['scenes', 'Room scenes']]) {
    tabs[k] = h('button', { type: 'button', role: 'tab', class: 'btn tab', text: label, onclick: () => show(k) });
    bar.appendChild(tabs[k]);
  }
  tabs.lib.setAttribute('data-ui', 'browser.library');
  tabs.fx.setAttribute('data-ui', 'browser.effects');
  panes.lib = libraryPane();
  attachDrop(root, () => !panes.lib.hidden);
  panes.fx = effectsPane();
  panes.src = sourcesPane();
  panes.looks = looksPane();                 // saved looks (looks.js)
  panes.scenes = roomScenesPane();           // what was on the wall, for any other room (room_scenes.js)
  root.append(bar, panes.lib, panes.fx, panes.src, panes.looks, panes.scenes);
  show('lib');
  loadTags();
  search();
  on('ui', paintArmed);
  on('live', paintFallback);
  on('tab', (name) => { if (panes[name]) show(name); });
  on('meta', () => { fillOrders(); panes.fx.replaceChildren(...effectsPane().childNodes); });
}

// ---------------------------------------------------------------- library
function fillOrders() {
  const list = (S.meta && Array.isArray(S.meta.orders) && S.meta.orders.length) ? S.meta.orders : ['recent', 'name', 'stars'];
  orderSel.replaceChildren(...list.map((o) => h('option', { value: o, text: ORDER_LABEL[o] || o })));
  orderSel.value = list.includes(q.order) ? q.order : list[0];
}
function libraryPane() {
  const box = h('div', { class: 'pane' });
  const imp = createImporter({ onDone: onImported, arm: armBySlug });
  const input = h('input', { type: 'search', class: 'txt', placeholder: 'Search loops', 'aria-label': 'Search loops', 'data-ui': 'browser.search' });
  searchIn = input;
  const go = debounce(() => { q.text = input.value.trim(); search(); }, 250);
  input.addEventListener('input', go);
  filtersBtn = btn('Filters', () => openFilters(), 'filters', { 'aria-label': 'Filters: length and sort order', title: 'Filters: show only loops of one length, and choose the order of the loops.' });
  const beats = h('select', { class: 'sel', 'aria-label': 'Length in beats' }, [['', 'Any length'], ...[1, 2, 4, 8, 16, 32].map((b) => [String(b), b + ' beats'])].map(([v, l]) => h('option', { value: v, text: l })));
  filterBeats = beats;
  beats.addEventListener('change', () => { q.beats = beats.value; search(); });
  orderSel = h('select', { class: 'sel', 'aria-label': 'Sort loops' });
  fillOrders();
  orderSel.addEventListener('change', () => { q.order = orderSel.value; search(); });
  rescanStatus = h('span', { class: 'dim', text: '' });
  visionStatus = createVisionStatus();
  tagBox = h('div', { class: 'chips' });
  results = h('div', { class: 'lib-grid' });
  delegateCards(results);
  armedNote = h('div', { class: 'armed-note', hidden: true });
  box.append(
    // one row: search, Filters (length and sort live in its popover), rescan, add video or image
    h('div', { class: 'libbar' }, h('label', { class: 'fld grow' }, input), filtersBtn, btn('↻', rescan, 'sq', { 'aria-label': 'Rescan the library', title: 'Rescan: look again for loops in the library folder.' }), imp.button, imp.input),
    imp.statusEl, imp.listBox, starterStrip(), rescanStatus, visionStatus.el, tagBox, armedNote, results,
    h('p', { class: 'dim hint', text: 'Drag a loop onto a grid cell, or tap a loop and then tap a cell.' }));
  return box;
}

// The length and sort pickers: kept out of the row so the library keeps its height.
function openFilters() {
  popover(filtersBtn, h('div', { class: 'menu libfilters' },
    h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Length' }), filterBeats),
    h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Sort' }), orderSel),
    starterButton('')));
}

// A first load that failed is tried again by itself every few seconds until it works (nothing else triggers it).
let tagsOk = false, searchOk = false, retryT = null;
function retryLater() {
  if (retryT) return;
  retryT = setTimeout(() => { retryT = null; if (!tagsOk) loadTags(); if (!searchOk) search(); }, 3000);
}

async function loadTags() {
  try {
    const tags = await getJson('/api/tags');
    const top = Object.entries(tags).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).slice(0, 30);
    tagsOk = true;
    tagBox.replaceChildren(...top.map(([t, n]) => {
      const b = h('button', { type: 'button', class: 'chip' + (q.tags.has(t) ? ' on' : ''), text: t + ' ' + n, 'aria-pressed': String(q.tags.has(t)) });
      b.addEventListener('click', () => { if (q.tags.has(t)) q.tags.delete(t); else q.tags.add(t); b.classList.toggle('on', q.tags.has(t)); b.setAttribute('aria-pressed', String(q.tags.has(t))); search(); });
      return b;
    }));
  } catch { tagsOk = false; retryLater(); }
}

async function search() {
  const mine = ++seq;
  const p = new URLSearchParams();
  if (q.text) p.set('text', q.text);
  if (q.tags.size) p.set('tags', [...q.tags].join(','));
  if (q.beats) p.set('beats', q.beats);
  p.set('limit', '120');
  p.set('order', q.order);
  try {
    const r = await getJson('/api/library?' + p.toString());
    if (mine !== seq) return;
    searchOk = true;
    searchIn.placeholder = 'Search ' + plural(r.total, 'loop');
    filtersBtn.classList.toggle('on', !!q.beats || q.order !== 'recent');          // a dot of colour when a filter is set
    cards.clear();
    results.replaceChildren(...r.clips.map(card));
    if (!r.clips.length) {
      const filtered = !!(q.text || q.tags.size || q.beats);
      results.appendChild(filtered ? h('p', { class: 'dim empty-note', text: 'No loops match. Clear the search or the tags to see more.' })
        : h('div', { class: 'dim empty-note starter-empty' },
          h('span', { text: 'No clips in the library yet: press Get starter loops for a free set of ready-made loops, Add video or image to bring a video or a picture in, or Rescan if you put loops in the library folder.' }),
          starterButton('primary')));
    }
    paintArmed();
    paintNew();
  } catch { if (mine === seq) { searchOk = false; retryLater(); } }
}

// One set of listeners on the results box, however often the cards are rebuilt.
function delegateCards(box) {
  const clipOf = (e) => { const el = e.target.closest ? e.target.closest('.lcard') : null; const rec = el && cards.get(el.dataset.id); return rec ? rec : null; };
  box.addEventListener('click', async (e) => {
    const rec = clipOf(e);
    if (!rec) return;
    const { c } = rec;
    if (e.target.closest('.lmenu')) { openClipMenu(e.target.closest('.lmenu'), c); return; }
    const stars = e.target.closest('.stars');
    if (!stars) { place(c); return; }
    const top = (S.meta && S.meta.limits && S.meta.limits.stars) || 5;
    const next = ((c.stars || 0) + 1) % (top + 1);
    try { await postJson('/api/library/user', { clip_id: c.id, stars: next }); c.stars = next; stars.textContent = '★ ' + next; stars.setAttribute('aria-label', 'Rating ' + next + ' of ' + top + ', tap to change'); }
    catch (err) { pushError('library', String(err.message)); }
  });
  box.addEventListener('keydown', (e) => {
    const rec = clipOf(e);
    if (rec && e.key === 'Enter' && e.target === rec.el) place(rec.c);
  });
  box.addEventListener('dragstart', (e) => {
    const rec = clipOf(e);
    if (!rec) return;
    e.dataTransfer.setData('text/x-stage-clip', rec.c.id);
    e.dataTransfer.effectAllowed = 'copy';
  });
}

function card(c) {
  const img = h('img', { class: 'lthumb', alt: '', draggable: 'false' });
  thumbInto(img, c.id);
  const stars = h('button', { type: 'button', class: 'stars', 'aria-label': 'Rating ' + (c.stars || 0) + ' of 5, tap to change', text: '★ ' + (c.stars || 0) });
  const el = h('div', { class: 'lcard', role: 'button', tabindex: 0, draggable: 'true', 'aria-label': c.slug, 'data-id': c.id,
    title: 'Loop "' + c.slug + '", ' + c.beats + ' beats. Drag it onto a grid cell, or tap it and then tap a cell.' },
    img, h('div', { class: 'lmeta' }, h('b', { text: c.slug }), h('small', { text: c.beats + ' beats · ' + (c.source || '') })), stars,
    h('button', { type: 'button', class: 'lmenu', text: '⋮', 'aria-label': 'Options for the loop ' + c.slug, title: 'Options for this loop, such as using it as the fallback when a clip fails.' }));
  el.style.background = tint(c.id);
  cards.set(c.id, { el, c });
  return el;
}

// The fallback clip: shown on the grid in place of a clip that cannot be played (the engine's `settings` command, kept between runs).
const fallbackId = () => (S.live && S.live.settings && S.live.settings.fallback_clip) || null;
function openClipMenu(anchor, c) {
  const on_ = fallbackId() === c.id;
  popover(anchor, h('div', { class: 'menu' },
    btn('Key moments...', () => openClipVision(anchor, c, visionStatus), '', { 'data-ui': 'browser.keymoments', title: 'Have a vision model label this loop\'s key moments (local, Gemini via agy, or both) so one can be put on the beat. Opt-in.' }),
    on_ ? btn('Stop using as fallback', () => { closePopover(); cmd({ cmd: 'settings', fallback_clip: null }); }, '', { title: 'Go back to showing nothing when a clip fails.' })
      : btn('Use as fallback when a clip fails', () => { closePopover(); cmd({ cmd: 'settings', fallback_clip: c.id }); }, '', { title: 'If a playing clip cannot be shown (its file is missing or it will not load), this loop plays on that layer instead.' })));
}
let visionStatus;
let lastFallback;
function paintFallback() {
  const id = fallbackId();
  if (id === lastFallback && !results.querySelector('.lcard:not([data-fb-seen])')) return;
  lastFallback = id;
  for (const [cid, rec] of cards) {
    rec.el.dataset.fbSeen = '1';
    const mark = rec.el.querySelector('.fbmark');
    if (cid === id && !mark) rec.el.appendChild(h('span', { class: 'fbmark', text: 'FALLBACK', title: 'This loop plays when a clip cannot be shown.' }));
    else if (cid !== id && mark) mark.remove();
  }
}

function place(c) {
  const cell = S.sel.cell;
  if (cell && !selectedSlot()) {            // an empty cell is the drop target: fill it
    if (refuseFill(cell[0], cell[1], cell[2])) return;
    cmd({ cmd: 'slot_from_library', deck: cell[0], layer: cell[1], column: cell[2], clip_id: c.id, only_empty: true });
    S.armed = null; emit('ui');
    select(cell[1], cell);
    return;
  }
  S.armed = S.armed && S.armed.id === c.id ? null : { id: c.id, name: c.slug };
  emit('ui');
}

// ---------------------------------------------------------------- freshly imported clips
const fresh = new Map();            // slug -> when its "new" badge ends
const NEW_MS = 45000;
function onImported(slugs) {
  const until = performance.now() + NEW_MS;
  for (const s of slugs) fresh.set(s, until);
  forgetMissingThumbs();
  loadTags(); search();
  setTimeout(paintNew, NEW_MS + 100);
}
function paintNew() {
  const now = performance.now();
  for (const [slug, t] of [...fresh]) if (t < now) fresh.delete(slug);
  for (const { el, c } of cards.values()) {
    const badge = el.querySelector('.newbadge');
    if (fresh.has(c.slug) && !badge) el.appendChild(h('span', { class: 'newbadge', text: 'new' }));
    else if (!fresh.has(c.slug) && badge) badge.remove();
  }
}
// "Put on grid": arm a clip by its slug, so the next cell tap places it.
async function armBySlug(slug) {
  let rec = [...cards.values()].find((r) => r.c.slug === slug);
  let clip = rec && rec.c;
  if (!clip) {
    try { const r = await getJson('/api/library?text=' + encodeURIComponent(slug) + '&limit=20'); clip = r.clips.find((c) => c.slug === slug); } catch { /* nothing to arm */ }
  }
  if (!clip) { pushError('library', 'That clip is not in the library yet. Try again in a moment.'); return; }
  S.armed = { id: clip.id, name: clip.slug };
  emit('ui');
}

function paintArmed() {
  for (const [id, rec] of cards) rec.el.classList.toggle('armed', !!S.armed && S.armed.id === id);
  if (!armedNote) return;
  armedNote.hidden = !S.armed;
  armedNote.replaceChildren();
  if (S.armed) armedNote.append(h('span', { text: 'Tap a cell to place "' + S.armed.name + '".' }), btn('Cancel', () => { S.armed = null; emit('ui'); }));
}

let scanTimer = null;
async function rescan() {
  try { await postJson('/api/library/rescan', {}); } catch (err) { pushError('rescan', String(err.message)); return; }
  rescanStatus.textContent = 'Scanning...';
  clearTimeout(scanTimer);
  const poll = async () => {
    try {
      const s = await getJson('/api/library/status');
      if (s.running || s.state === 'running') { scanTimer = setTimeout(poll, 1000); return; }
      const r = s.result || s.last || s;
      rescanStatus.textContent = s.error ? 'Scan failed: ' + s.error : 'Scan done: ' + (r.added ?? 0) + ' new, ' + (r.updated ?? 0) + ' changed, ' + (r.missing ?? 0) + ' missing.';
      forgetMissingThumbs(); loadTags(); search();
    } catch { rescanStatus.textContent = 'Could not read the scan status.'; }
  };
  scanTimer = setTimeout(poll, 600);
}

// ---------------------------------------------------------------- starter loops
// "Get starter loops": the server downloads the free starter pack (entheoloom.starter) into the library and rescans it. The
// confirm sheet shows the size and licence from the pack's manifest; the strip under the imports shows the progress. The state
// is polled only while a download runs.
const STARTER_OFFLINE = 'Could not reach the starter pack. Check the internet connection, or run `entheoloom starter` in a terminal on this computer.';
const st = { box: null, timer: null, watching: false, last: null, asking: false };

function starterButton(cls) {
  return btn('Get starter loops', () => { closePopover(); getStarter(); }, cls, { 'aria-label': 'Get starter loops', 'data-ui': 'browser.starter' });
}

function starterStrip() {
  st.box = h('div', { class: 'starter', role: 'status', 'aria-label': 'Starter loops', hidden: true });
  st.box.addEventListener('click', (e) => { if (e.target.closest('[data-act="starter-dismiss"]')) { st.watching = false; paintStarter(null); } });
  pollStarter();                                    // once: a download started earlier (another tab, a reload) shows its progress
  return st.box;
}

export const sizeText = (mb) => (mb >= 1000 ? (mb / 1024).toFixed(1) + ' GB' : Math.max(1, Math.round(mb)) + ' MB');

export async function starterManifest() {
  let r, d = {};
  try {
    r = await fetch('/api/library/starter?manifest=1', { cache: 'no-store', headers: { 'X-Token': TOKEN }, signal: AbortSignal.timeout(30000) });
    d = await r.json().catch(() => ({}));
  } catch { throw Object.assign(new Error('Stage did not answer.'), { offline: false }); }
  if (!r.ok) throw Object.assign(new Error(d.error || ('code ' + r.status)), { offline: d.offline !== false });
  return d;
}

// For the first steps screen (welcome.js), which shows the same download: its state, and the two buttons.
export const starterState = () => st.last;
// `what`: {groups: [ids], base: false to leave the pack itself out}; nothing: the pack itself.
export async function startStarter(what) {
  try { await postJson('/api/library/starter/start', what && Array.isArray(what.groups) ? what : {}); }
  catch (err) { if (err.status !== 409) { pushError('starter', 'Could not start the download: ' + err.message); return false; } }
  st.watching = true;
  st.last = Object.assign({}, st.last, { state: 'running', mb: null, got_mb: 0, ready: 0, installed: [], skipped: [], failed: [], reason: null, offline: false });
  emit('starter', st.last);
  pollStarter();
  return true;
}
export function cancelStarter() { postJson('/api/library/starter/cancel', {}).catch(() => {}); }

async function getStarter() {
  if (st.asking || (st.last && st.last.state === 'running')) return;
  st.asking = true;
  paintStarter({ state: 'checking' });
  let m;
  try { m = await starterManifest(); }
  catch (err) { st.watching = true; paintStarter({ state: 'failed', offline: err.offline, error: err.message }); return; }
  finally { st.asking = false; }
  paintStarter(st.last);
  confirmDialog({
    title: 'Get the starter loops',
    lines: [plural(m.clips, 'loop') + ', about ' + sizeText(m.mb) + ' to download.',
      'Licence: ' + (m.licence || 'see the release page') + '.' + (/BY-SA/.test(m.licence || '') ? ' You may use, share and change them if you credit the pack and share changes under the same licence.' : ''),
      'Clips you already have are skipped.'],
    ok: 'Download', danger: false,
    onOk: startStarter,
  });
}

async function pollStarter() {
  clearTimeout(st.timer); st.timer = null;
  let s;
  try { s = await getJson('/api/library/starter'); }
  catch { if (st.watching) st.timer = setTimeout(pollStarter, 2000); return; }
  const was = st.last && st.last.state, ready = st.last && st.last.ready;
  st.last = s;
  if (s.state === 'running') st.watching = true;
  if (was === 'running' && s.state !== 'running' && (s.installed || []).length) onImported(s.installed);
  else if (s.state === 'running' && s.ready && !ready) onImported([]);        // the first loops are there: list them
  paintStarter(st.watching ? s : null);
  emit('starter', s);
  if (s.state === 'running') st.timer = setTimeout(pollStarter, 1000);
}

function starterText(s) {
  if (s.state === 'checking') return 'Looking up the starter pack...';
  if (s.state === 'running') {
    if (s.current) return 'Downloading ' + Math.min(s.done + 1, s.total) + ' / ' + s.total + ': ' + s.current;
    return (s.installed || []).length ? 'Adding the loops to the library...' : 'Getting the list of starter loops...';
  }
  if (s.state === 'cancelled') return 'Download stopped: ' + (s.installed || []).length + ' loops arrived. Press Get starter loops to go on.';
  if (s.state === 'failed') return s.reason === 'disk' ? 'Not enough free space on the disk for the starter loops.' : s.offline ? STARTER_OFFLINE : 'The starter loops could not be downloaded: ' + (s.error || 'something went wrong') + '.';
  const parts = [(s.installed || []).length + ' added'];
  if ((s.skipped || []).length) parts.push(s.skipped.length + ' already there');
  if ((s.failed || []).length) parts.push(s.failed.length + ' failed');
  return 'Starter loops: ' + parts.join(', ') + '.' + (s.licence ? ' Licence ' + s.licence + ': see STARTER-PACK.txt in the library folder.' : '');
}

function paintStarter(s) {
  if (!st.box) return;
  st.box.hidden = !s || s.state === 'idle';
  if (st.box.hidden) { st.box.replaceChildren(); return; }
  const pct = s.state === 'running' && s.total ? Math.round((s.done / s.total) * 100) : 0;
  st.box.replaceChildren(h('div', { class: 'imp-row starter-row ' + s.state },
    h('span', { class: 'imp-state' + (s.state === 'failed' ? ' bad' : ''), text: starterText(s) }),
    s.state === 'running' ? h('span', { class: 'imp-bar', role: 'progressbar', 'aria-valuemin': 0, 'aria-valuemax': 100, 'aria-valuenow': pct, 'aria-label': 'Starter loops downloaded' }, h('i', { style: 'width:' + pct + '%' })) : null,
    s.state === 'running' ? btn('Cancel', cancelStarter, 'sq wide', { title: 'Stop the download. What has arrived is kept.' }) : null,
    ['done', 'failed', 'cancelled'].includes(s.state) ? btn('Dismiss', null, 'sq wide', { 'data-act': 'starter-dismiss' }) : null));
}

// ---------------------------------------------------------------- effects
function effectsPane() {
  const reg = (S.meta && S.meta.effects) || {};
  const box = h('div', { class: 'pane' });
  const items = Object.entries(reg).map(([type, def]) => {
    const el = h('div', { class: 'fxitem', draggable: 'true' },
      h('span', { class: 'fxitem-name', text: def.label || pretty(type) }),
      btn('+ Layer', () => addTo('layer', type)),
      btn('+ Clip', () => addTo('clip', type)));
    el.addEventListener('dragstart', (e) => { e.dataTransfer.setData('text/x-stage-fx', type); e.dataTransfer.effectAllowed = 'copy'; });
    return el;
  });
  box.append(h('div', { class: 'fxitems' }, items.length ? items : h('p', { class: 'dim', text: 'Waiting for the effect list.' })),
    h('p', { class: 'dim hint', text: 'Tap + Layer or + Clip to add to the selected layer or clip, or drag onto the Layer or Clip panel.' }));
  return box;
}

function addTo(where, type) {
  if (where === 'layer') { cmd({ cmd: 'fx_add', target: 'layer/' + S.sel.layer, type }); return; }
  const c = S.sel.cell;
  if (!c || !selectedSlot()) { pushError('fx_add', 'Select a clip in the grid first.'); return; }
  cmd({ cmd: 'fx_add', target: 'clip/' + c.join('/'), type });
}

// ---------------------------------------------------------------- sources
// Live inputs: Spout senders (the generative engine's picture, other programs) and, only when asked, cameras. A source sits in a
// grid cell like a clip. The list is read again every few seconds while the tab is open; cameras are looked for on request only,
// because opening each one takes seconds and lights its LED, and the rows found stay until the next request.
const SRC_EVERY_MS = 3000;
const src = { rows: [], cams: [], sig: '', ok: true, timer: null, gen: 0, busy: false, list: null, armedBox: null, note: null, pane: null, camBtn: null };
const KIND_WORD = { spout: 'Spout', camera: 'Camera' };

function sourcesPane() {
  const pane = h('div', { class: 'pane srcpane' });
  src.pane = pane;
  src.camBtn = btn('Look for cameras', () => loadSources(true), '', { title: 'Look for cameras connected to this computer. Opening a camera takes a few seconds and its light may blink.' });
  src.note = h('p', { class: 'dim hint src-note', text: 'Senders are listed by themselves. Looking for cameras opens each one for a moment, so the camera light may blink.' });
  src.armedBox = h('div', { class: 'src-armed', hidden: true, title: 'A live input is waiting: tap a cell to place it.' });
  src.list = h('div', { class: 'sources srclist' });
  delegateSources(src.list);
  pane.append(h('div', { class: 'libbar' }, h('b', { class: 'grow', text: 'Live inputs' }), src.camBtn), src.armedBox, src.list, src.note);
  paintSources();
  on('ui', paintSourceArmed);
  on('browsertab', (name) => { if (name === 'src') startSources(); else stopSources(); });
  document.addEventListener('visibilitychange', () => { if (!document.hidden && src.timer === null && !pane.hidden) startSources(); });
  return pane;
}

function startSources() {
  stopSources();
  const mine = src.gen;
  const tick = async () => {
    src.timer = null;
    if (mine !== src.gen || src.pane.hidden || document.hidden) return;
    await loadSources(false);
    if (mine === src.gen && !src.pane.hidden && !document.hidden && src.timer === null) src.timer = setTimeout(tick, SRC_EVERY_MS);
  };
  tick();
}
function stopSources() { src.gen += 1; clearTimeout(src.timer); src.timer = null; }

async function loadSources(cameras) {
  if (src.busy) return;
  src.busy = true;
  if (cameras) { src.camBtn.disabled = true; src.camBtn.textContent = 'Looking...'; }
  try {
    const r = await getJson('/api/sources' + (cameras ? '?cameras=1' : ''), cameras ? 15000 : undefined);
    const all = Array.isArray(r.sources) ? r.sources : [];
    src.rows = all.filter((x) => x && x.kind !== 'camera');
    if (cameras) src.cams = all.filter((x) => x && x.kind === 'camera');
    src.ok = true;
  } catch { src.ok = false; }
  finally {
    src.busy = false;
    src.camBtn.disabled = false;
    src.camBtn.textContent = 'Look for cameras';
  }
  paintSources();
}

const sizeWords = (z) => (Array.isArray(z) && z[0] > 0 && z[1] > 0 ? z[0] + ' x ' + z[1] : 'size not known yet');

function sourceRow(r) {
  const usable = !!r.ok && typeof r.id === 'string' && r.id !== '';
  const state = usable ? 'Ready' : 'Not ready' + (r.reason ? ': ' + r.reason : '');
  const el = h('div', { class: 'srow' + (usable ? '' : ' bad'), role: 'button', tabindex: 0, draggable: usable ? 'true' : null, 'aria-disabled': usable ? null : 'true',
    'data-id': usable ? r.id : null, 'data-name': r.name || '',
    title: usable ? 'Live input "' + r.name + '". Drag it onto a grid cell, or tap it and then tap a cell.' : 'Live input "' + (r.name || '') + '" is not ready: ' + (r.reason || 'no picture yet') + '.' },
    h('b', { class: 'srow-name', text: r.name || '(no name)' }),
    h('small', { class: 'srow-info', text: (KIND_WORD[r.kind] || 'Source') + ' · ' + sizeWords(r.size) + ' · ' + state }));
  return el;
}

function paintSources() {
  const rows = [...src.rows, ...src.cams];
  const sig = JSON.stringify([src.ok, rows]);
  if (sig === src.sig) return;
  src.sig = sig;
  const kids = rows.map(sourceRow);
  if (!rows.length) {
    kids.push(h('p', { class: 'dim empty-note src-empty', text: src.ok
      ? 'No live inputs found. To send the generative engine\'s picture here, start it with --spout: it then shows up in this list as a Spout sender. Other programs that send Spout appear too.'
      : 'Could not read the list of live inputs. Trying again.' }));
  } else if (!src.ok) kids.push(h('p', { class: 'dim empty-note', text: 'Could not refresh the list. Showing the last one.' }));
  src.list.replaceChildren(...kids);
  paintSourceArmed();
}

function paintSourceArmed() {
  if (!src.armedBox) return;
  const a = S.armed && S.armed.source ? S.armed : null;
  src.armedBox.hidden = !a;
  src.armedBox.replaceChildren();
  if (a) src.armedBox.append(h('span', { text: 'Tap a cell to place "' + a.name + '".' }), btn('Cancel', () => { S.armed = null; emit('ui'); }));
  for (const el of src.list.querySelectorAll('.srow[data-id]')) el.classList.toggle('armed', !!a && a.id === el.dataset.id);
}

function delegateSources(box) {
  const rowOf = (e) => (e.target.closest ? e.target.closest('.srow[data-id]') : null);
  const tapRow = (el) => {
    const id = el.dataset.id, name = el.dataset.name;
    const cell = S.sel.cell;
    if (cell && !selectedSlot()) {            // an empty cell is the drop target: fill it
      if (refuseFill(cell[0], cell[1], cell[2])) return;
      cmd({ cmd: 'slot_from_source', deck: cell[0], layer: cell[1], column: cell[2], source_id: id, only_empty: true });
      S.armed = null; emit('ui');
      select(cell[1], cell);
      return;
    }
    S.armed = S.armed && S.armed.id === id ? null : { id, name, source: true };
    emit('ui');
  };
  box.addEventListener('click', (e) => { const el = rowOf(e); if (el) tapRow(el); });
  box.addEventListener('keydown', (e) => { const el = rowOf(e); if (el && e.key === 'Enter' && e.target === el) tapRow(el); });
  box.addEventListener('dragstart', (e) => {
    const el = rowOf(e);
    if (!el) return;
    e.dataTransfer.setData('text/x-stage-source', el.dataset.id);
    e.dataTransfer.effectAllowed = 'copy';
  });
}
