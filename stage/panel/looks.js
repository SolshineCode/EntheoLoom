// Sound presets and looks. Nothing here applies by itself: a preset or a look is sent only when the performer taps it, and what it
// adds is ordinary (the same drivers and effects they could make by hand, undone by one Undo).
//   * the Presets picker (Clip panel, Layer panel and the Sound sheet),
//   * Save look (Clip panel, Layer panel, each effect),
//   * the Looks tab of the browser, with drag onto a grid cell or a layer strip,
//   * the notice from the live packet (`looks.notice`) as a toast and in the picker.
import { h, btn, popover, closePopover, makeSelect, clamp } from './ui.js';
import { cmd, getJson } from './api.js';
import { S, on, pushNotice, viewCell, slotAt } from './state.js';
import { confirmDialog, textDialog } from './dialog.js';
import { onSoundSheet } from './sheet_hooks.js';

const store = { looks: [], presets: [], loaded: false };
const details = new Map();                    // id -> the whole look (with summary_lines), or 'loading'
const state = { replacePreset: false, lookMode: 'replace', kind: '', text: '', selected: null };
let picker = null;                            // {pop, owner, box, seq0, render}
let looksPaneEl = null, renderLooks = () => {};
let lastSeq = null;
const seenErrors = new Set();                 // ids of rejected commands already looked at

const adjustWord = () => (S.adjust.next ? 'next' : 'live');

// ---------------------------------------------------------------- data
let loading = false, again = false;
export async function loadLooks() {
  if (loading) { again = true; return; }
  loading = true;
  try {
    const r = await getJson('/api/looks');
    store.looks = Array.isArray(r.looks) ? r.looks : [];
    store.presets = Array.isArray(r.presets) ? r.presets : [];
    store.loaded = true;
  } catch { /* the next notice or the next time the tab opens tries again */ }
  loading = false;
  if (again) { again = false; loadLooks(); return; }
  for (const id of [...details.keys()]) if (!store.looks.some((l) => l.id === id) && !store.presets.some((p) => p.id === id)) details.delete(id);
  renderLooks();
  if (picker) picker.render();
}

async function detail(id) {
  if (details.has(id)) return details.get(id);
  details.set(id, 'loading');
  try { details.set(id, await getJson('/api/looks/' + encodeURIComponent(id))); } catch { details.delete(id); return null; }
  renderLooks();
  if (picker) picker.render();
  return details.get(id);
}

// ---------------------------------------------------------------- owners
// A control path or an owner path -> {kind: clip | layer | effect, to: the path a preset or look is applied to}.
export function ownerOf(path) {
  const m = /^(layer\/\d+|clip\/\d+\/\d+\/\d+)(?:\/fx\/(\d+))?(?:\/|$)/.exec(typeof path === 'string' ? path : '');
  if (!m) return null;
  if (m[2] !== undefined) return { kind: 'effect', to: m[1] + '/fx/' + m[2] };
  return { kind: m[1].startsWith('layer') ? 'layer' : 'clip', to: m[1] };
}
const clipOwner = () => { const c = viewCell(); return c && slotAt(c[0], c[1], c[2]) ? { kind: 'clip', to: 'clip/' + c.join('/') } : null; };
const layerOwner = () => (S.sel.layer !== null && S.comp && S.comp.layers[S.sel.layer] ? { kind: 'layer', to: 'layer/' + S.sel.layer } : null);
const KIND_WORD = { clip: 'clip', layer: 'layer', effect: 'effect' };

// ---------------------------------------------------------------- the Presets picker
function usesOf(p) {
  const d = details.get(p.id);
  const seen = new Set();
  if (d && d !== 'loading' && d.data && Array.isArray(d.data.steps)) {
    const take = (list) => { for (const x of list || []) if (x && (x.source === 'kick' || x.source === 'snare')) seen.add(x.source); };
    for (const s of d.data.steps) { take(s.drivers); for (const v of Object.values(s.by_kind || {})) take(v); }
  } else {
    const words = (p.label + ' ' + (p.description || '')).toLowerCase();
    if (/\bkick\b/.test(words)) seen.add('kick');
    if (/\bsnare\b/.test(words)) seen.add('snare');
  }
  if (!seen.size) return '';
  return 'uses ' + [...seen].join(' and ') + ' detection';
}

function noticeLines(n) {
  const out = h('div', { class: 'lk-notice' + (n.level === 'warn' ? ' warn' : ''), role: 'status' });
  out.append(h('b', { text: n.what === 'applied' ? 'Done: ' + n.name : n.what === 'nothing' ? 'Nothing changed: ' + n.name : n.name }));
  const notes = Array.isArray(n.notes) ? n.notes : [];
  if (notes.length) out.append(h('ul', {}, notes.map((t) => h('li', { text: t }))));
  return out;
}

export function openPicker(anchor, owner) {
  closePopover();
  if (!owner) { pushNotice('Pick a clip or a layer first.', true); return; }
  const list = h('div', { class: 'lk-list' });
  const notice = h('div', { class: 'lk-notice-box' });
  const replace = h('input', { type: 'checkbox', 'aria-label': 'Replace existing', checked: state.replacePreset });
  replace.addEventListener('change', () => { state.replacePreset = replace.checked; });
  const box = h('div', { class: 'lk-picker', role: 'dialog', 'aria-label': 'Sound presets for this ' + KIND_WORD[owner.kind] },
    h('div', { class: 'lk-picker-head' },
      h('strong', { text: 'Sound presets for this ' + KIND_WORD[owner.kind] }),
      h('label', { class: 'fld inline', title: 'Off: the preset adds its sound drivers next to the ones already there. On: it first removes the drivers on the controls it drives.' },
        replace, h('span', { class: 'clabel', text: 'Replace existing' })),
      btn('Undo', () => cmd({ cmd: 'undo' }), '', { 'aria-label': 'Undo', title: 'Undo the last change, such as the preset you just applied.' })),
    h('p', { class: 'dim', text: 'Tap one to add it. Nothing is applied until you tap, and you can change or remove everything it adds.' }),
    list, notice);
  const r0 = anchor.getBoundingClientRect();
  const pop = popover(anchor, box);
  pop.classList.add('lk-popover');
  pop.style.zIndex = '90';
  // the list fills in after the popover is placed, so it is placed again whenever it changes size and always stays on the screen
  const place = () => {
    pop.style.left = clamp(r0.left, 8, Math.max(8, window.innerWidth - pop.offsetWidth - 8)) + 'px';
    pop.style.top = clamp(r0.bottom + 4, 8, Math.max(8, window.innerHeight - pop.offsetHeight - 8)) + 'px';
  };
  for (const e of (S.live && S.live.errors) || []) seenErrors.add(e.id);
  picker = { pop, owner, box, seq0: lastSeq === null ? 0 : lastSeq, render: () => {}, fail: null };
  const render = () => {
    if (!pop.isConnected) { picker = null; return; }
    const mine = store.presets.filter((p) => Array.isArray(p.applies_to) && p.applies_to.includes(owner.kind));
    list.replaceChildren(...(!store.loaded ? [h('p', { class: 'dim', text: 'Loading the presets...' })]
      : mine.length ? mine.map((p) => {
        const uses = usesOf(p);
        return h('button', { type: 'button', class: 'lk-preset', 'data-id': p.id, title: (p.description || p.label) + (uses ? ' (' + uses + ')' : '') },
          h('b', { text: p.label }), h('span', { class: 'lk-desc', text: p.description || '' }),
          uses ? h('small', { class: 'lk-uses', text: uses }) : null);
      }) : [h('p', { class: 'dim', text: 'No preset applies to a ' + KIND_WORD[owner.kind] + '.' })]));
    const n = S.live && S.live.looks && S.live.looks.notice;
    const bits = [];
    if (n && n.seq > picker.seq0) bits.push(noticeLines(n));
    if (picker.fail) bits.push(h('div', { class: 'lk-notice warn', role: 'status' }, h('b', { text: 'Nothing was applied' }), h('p', { text: picker.fail })));
    notice.replaceChildren(...bits);
    place();
  };
  picker.render = render;
  list.addEventListener('click', (e) => {
    const b = e.target.closest('.lk-preset');
    if (!b) return;
    picker.fail = null;
    picker.seq0 = lastSeq === null ? 0 : lastSeq;
    cmd({ cmd: 'preset_apply', id: b.dataset.id, to: owner.to, mode: state.replacePreset ? 'replace' : 'add', adjust: adjustWord() });
  });
  render();
  loadLooks();
  for (const p of store.presets) if (p.applies_to && p.applies_to.includes(owner.kind)) detail(p.id);
}
const pickerOpen = () => !!(picker && picker.pop.isConnected);

// ---------------------------------------------------------------- Save look
let saveOverlay = null, saveBack = null;
export const lookDialogOpen = () => !!saveOverlay;
export function closeLookDialog() {
  if (!saveOverlay) return;
  saveOverlay.remove();
  saveOverlay = null;
  if (saveBack && saveBack.isConnected) { try { saveBack.focus(); } catch { /* gone */ } }
  saveBack = null;
}
const parseTags = (text) => [...new Set(String(text).split(/[,\n]+/).map((t) => t.trim().toLowerCase()).filter(Boolean))].slice(0, 12);

export function askSaveLook(kind, from) {
  closeLookDialog();
  saveBack = document.activeElement;
  const err = h('p', { class: 'dlg-err', role: 'alert', hidden: true });
  const name = h('input', { type: 'text', class: 'txt', maxlength: 48, 'aria-label': 'Look name', placeholder: 'For example: Slow neon' });
  const tags = h('input', { type: 'text', class: 'txt', maxlength: 80, 'aria-label': 'Tags', placeholder: 'warm, slow (optional)' });
  const asPreset = h('input', { type: 'checkbox', 'aria-label': 'Save as a sound preset (drivers only)' });
  const go = () => {
    const nm = name.value.trim();
    if (!nm) { err.textContent = 'Type a name first.'; err.hidden = false; name.focus(); return; }
    const c = { cmd: 'look_save', name: nm, kind, from, tags: parseTags(tags.value) };
    if (asPreset.checked) c.as = 'preset';
    closeLookDialog();
    cmd(c);
  };
  const ok = btn('Save', go, 'primary', { 'data-ok': '1' });
  const cancel = btn('Cancel', closeLookDialog, '', { 'data-cancel': '1' });
  for (const i of [name, tags]) i.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); go(); } });
  const body = h('div', { class: 'dlg lk-save', role: 'dialog', 'aria-modal': 'true', 'aria-label': 'Save this ' + KIND_WORD[kind] + ' as a look' },
    h('h2', { text: 'Save this ' + KIND_WORD[kind] + ' as a look' }),
    h('p', { class: 'dlg-line', text: 'A look keeps the settings and sound of this ' + KIND_WORD[kind] + ' so you can put them on another one later.' }),
    h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Look name' }), name),
    h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Tags' }), tags),
    h('label', { class: 'fld inline' }, asPreset, h('span', { class: 'clabel', text: 'Save as a sound preset (drivers only)' })),
    err,
    h('div', { class: 'row-inline dlg-btns' }, cancel, ok));
  saveOverlay = h('div', { class: 'dlg-overlay' }, body);
  saveOverlay.addEventListener('pointerdown', (e) => { if (e.target === saveOverlay) closeLookDialog(); });
  saveOverlay.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closeLookDialog(); return; }
    if (e.key !== 'Tab') return;
    const items = [...body.querySelectorAll('button:not([disabled]), input:not([disabled])')];
    const first = items[0], last = items[items.length - 1];
    if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
  });
  document.body.appendChild(saveOverlay);
  name.focus();
}

// ---------------------------------------------------------------- buttons added to the panels
const $ = (id) => document.getElementById(id);

function makeBar(ownerFn, kind) {
  const bar = h('div', { class: 'lk-bar row-inline' });
  bar.append(
    btn('Presets', (e) => openPicker(e.currentTarget, ownerFn()), '', { 'aria-label': 'Presets', 'data-ui': 'looks.presets', title: 'Sound presets: one-tap recipes that make this ' + kind + ' follow the music. Nothing is applied until you tap one.' }),
    btn('Save look', () => { const o = ownerFn(); if (o) askSaveLook(kind, o.to); }, '', { 'aria-label': 'Save look', 'data-ui': 'looks.save', title: 'Save this ' + kind + ' (its settings, effects and sound) as a look you can apply to another one later.' }));
  return bar;
}

function ensureBars() {
  const clip = $('clippanel'), layer = $('layerpanel');
  for (const [root, cls, ownerFn, kind] of [[clip, '.ph.clip', clipOwner, 'clip'], [layer, '.ph.layer', layerOwner, 'layer']]) {
    if (!root) continue;
    const ph = root.querySelector(':scope > ' + cls);
    if (ph && !(ph.nextElementSibling && ph.nextElementSibling.classList.contains('lk-bar'))) ph.after(makeBar(ownerFn, kind));
    // each effect's header: Save look
    for (const list of root.querySelectorAll('.fxlist')) {
      [...list.children].forEach((fx, j) => {
        const head = fx.querySelector(':scope > .fx-head');
        if (!head || head.querySelector('.lk-fxsave')) return;
        const b = btn('Save look', null, 'lk-fxsave', { 'aria-label': 'Save effect as a look', title: 'Save this one effect (its settings, selection and sound) as a look.' });
        b.dataset.fx = String(j);
        head.insertBefore(b, head.querySelector('.btn.danger') || null);
      });
    }
  }
}
// One delegated listener for the effect buttons: the effect is found by its place in the list when it is tapped.
document.addEventListener('click', (e) => {
  const b = e.target.closest ? e.target.closest('.lk-fxsave') : null;
  if (!b) return;
  const fx = b.closest('.fx'), list = fx && fx.parentElement;
  const root = b.closest('#clippanel, #layerpanel');
  if (!fx || !list || !root) return;
  const base = root.id === 'clippanel' ? clipOwner() : layerOwner();
  if (!base) return;
  askSaveLook('effect', base.to + '/fx/' + [...list.children].indexOf(fx));
});

let barsQueued = false;
function queueBars() {
  if (barsQueued) return;
  barsQueued = true;
  requestAnimationFrame(() => { barsQueued = false; ensureBars(); });
}

// ---------------------------------------------------------------- the Sound sheet
onSoundSheet((overlay, path) => {
  const owner = ownerOf(path);
  const head = overlay.querySelector('.drv-head');
  if (!head || !owner) return;
  const done = head.lastElementChild;
  head.insertBefore(btn('Presets', (e) => openPicker(e.currentTarget, owner), '', { 'aria-label': 'Presets', 'data-ui': 'looks.sheet_presets', title: 'Sound presets for this ' + KIND_WORD[owner.kind] + ': one-tap recipes. Nothing is applied until you tap one.' }), done);
});

// ---------------------------------------------------------------- the notice from the live packet
function onLive(live) {
  for (const e of (live && live.errors) || []) {
    if (seenErrors.has(e.id)) continue;
    seenErrors.add(e.id);
    if (picker && (e.cmd === 'preset_apply' || e.cmd === 'look_apply')) { picker.fail = String(e.error || ''); picker.render(); }
  }
  while (seenErrors.size > 64) seenErrors.delete(seenErrors.values().next().value);
  const n = live && live.looks && live.looks.notice;
  if (!n || typeof n.seq !== 'number') { if (lastSeq === null) lastSeq = 0; return; }
  if (lastSeq === null) { lastSeq = n.seq; return; }                // what happened before this page opened is not news
  if (n.seq === lastSeq) return;
  lastSeq = n.seq;
  pushNotice((Array.isArray(n.notes) && n.notes.length ? n.notes.join(' ') : n.name), true);
  if (['saved', 'deleted', 'renamed'].includes(n.what)) loadLooks();
  if (picker) picker.render();
}

// ---------------------------------------------------------------- the Looks tab
const KIND_LABEL = { '': 'All kinds', clip: 'Clips', layer: 'Layers', effect: 'Effects' };

function targetFor(kind) {
  if (kind === 'clip') return clipOwner();
  if (kind === 'layer') return layerOwner();
  return null;
}

function applyLook(look, to) {
  cmd({ cmd: 'look_apply', id: look.id, to, mode: state.lookMode, adjust: adjustWord() });
}

function askRename(look) {
  textDialog({ title: 'Rename "' + look.name + '"', label: 'Look name', value: look.name, ok: 'Rename', maxlength: 48,
    onOk: (name) => cmd({ cmd: 'look_rename', id: look.id, name }) });
}
function askDelete(look) {
  confirmDialog({ title: 'Delete "' + look.name + '"?', lines: ['The saved look is removed from this computer. Things you already applied it to stay as they are.'], ok: 'Delete look',
    onOk: () => cmd({ cmd: 'look_delete', id: look.id }) });
}

function card(l) {
  return h('div', { class: 'lk-card' + (state.selected === l.id ? ' on' : ''), role: 'button', tabindex: 0, draggable: 'true', 'data-id': l.id,
    title: 'The look "' + l.name + '". Tap it to see what it does. Drag it onto a clip or a layer to apply it there.' },
  h('div', { class: 'lk-card-top' }, h('b', { text: l.name }), h('span', { class: 'lk-kind', text: l.kind })),
  l.tags && l.tags.length ? h('div', { class: 'lk-tags' }, l.tags.map((t) => h('span', { class: 'lk-tag', text: t }))) : null,
  l.summary ? h('small', { class: 'dim', text: l.summary }) : null);
}

function detailBox(look) {
  const box = h('div', { class: 'lk-detail' });
  const d = details.get(look.id);
  const lines = d && d !== 'loading' && Array.isArray(d.summary_lines) ? d.summary_lines : null;
  const mode = makeSelect([['replace', 'Replace what is there'], ['add', 'Add to what is there']], state.lookMode, (v) => { state.lookMode = v; });
  mode.el.setAttribute('aria-label', 'How to apply');
  const buttons = [];
  const apply = (label, kind, tip) => {
    const t = targetFor(kind);
    buttons.push(btn(label, () => { const o = targetFor(kind); if (o) applyLook(look, o.to); else pushNotice('Pick a ' + kind + ' first.', true); }, 'primary',
      { disabled: !t, title: tip + (t ? '' : ' Select a ' + kind + ' first.') }));
  };
  if (look.kind === 'effect') {
    apply('Add to layer', 'layer', 'Add this effect to the selected layer.');
    apply('Add to clip', 'clip', 'Add this effect to the selected clip.');
  } else apply('Apply to ' + look.kind, look.kind, 'Apply this look to the selected ' + look.kind + (S.adjust.next ? ' (NEXT: only the preview changes until GO).' : '.'));
  box.append(h('div', { class: 'lk-detail-head' }, h('strong', { text: look.name }), h('span', { class: 'lk-kind', text: look.kind })),
    h('ul', { class: 'lk-lines' }, lines ? (lines.length ? lines.map((t) => h('li', { text: t })) : [h('li', { class: 'dim', text: 'Nothing is set in this look.' })]) : [h('li', { class: 'dim', text: 'Loading...' })]),
    h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'How to apply' }), mode.el),
    h('div', { class: 'row-inline' }, buttons,
      btn('Rename', () => askRename(look), '', { title: 'Give this look another name.' }),
      btn('Delete', () => askDelete(look), 'danger', { title: 'Delete this look. Asks first.' })));
  return box;
}

export function looksPane() {
  const pane = h('div', { class: 'pane lk-pane' });
  looksPaneEl = pane;
  const kind = makeSelect(Object.entries(KIND_LABEL), state.kind, (v) => { state.kind = v; renderLooks(); });
  kind.el.setAttribute('aria-label', 'Show kind');
  const text = h('input', { type: 'search', class: 'txt', placeholder: 'Search looks', 'aria-label': 'Search looks' });
  text.addEventListener('input', () => { state.text = text.value.trim().toLowerCase(); renderLooks(); });
  const list = h('div', { class: 'lk-cards' });
  const detailHost = h('div', { class: 'lk-detail-host' });
  const mine = h('div', { class: 'lk-mine' });
  pane.append(h('div', { class: 'libbar' }, h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Show' }), kind.el), h('label', { class: 'fld grow' }, h('span', { class: 'clabel', text: 'Search' }), text)),
    list, detailHost, mine,
    h('p', { class: 'dim hint', text: 'Save a look from the Clip panel, the Layer panel or an effect. Drag a look onto a grid cell or a layer to apply it there.' }));
  renderLooks = () => {
    const shown = store.looks.filter((l) => (!state.kind || l.kind === state.kind)
      && (!state.text || (l.name + ' ' + (l.tags || []).join(' ') + ' ' + (l.summary || '')).toLowerCase().includes(state.text)));
    list.replaceChildren(...(shown.length ? shown.map(card)
      : [h('p', { class: 'dim empty-note', text: store.looks.length ? 'No look matches. Clear the filter to see them all.' : 'No saved looks yet. Press Save look in the Clip or Layer panel.' })]));
    const sel = store.looks.find((l) => l.id === state.selected) || null;
    if (!sel) state.selected = null;
    detailHost.replaceChildren(...(sel ? [detailBox(sel)] : []));
    const presets = store.presets.filter((p) => !p.builtin);
    mine.replaceChildren(...(presets.length ? [h('div', { class: 'sub', text: 'YOUR SOUND PRESETS' }),
      ...presets.map((p) => h('div', { class: 'lk-mine-row' }, h('span', { class: 'grow', text: p.label, title: p.description || p.label }),
        btn('Rename', () => askRename({ id: p.id, name: p.label, role: 'preset' }), '', { 'aria-label': 'Rename preset ' + p.label, title: 'Rename this sound preset.' }),
        btn('Delete', () => askDelete({ id: p.id, name: p.label }), 'danger', { 'aria-label': 'Delete preset ' + p.label, title: 'Delete this sound preset. Asks first.' })))] : []));
  };
  pane.addEventListener('click', (e) => {
    const c = e.target.closest('.lk-card');
    if (!c) return;
    state.selected = c.dataset.id;
    if (state.selected) detail(state.selected);
    renderLooks();
  });
  pane.addEventListener('keydown', (e) => { const c = e.target.closest && e.target.closest('.lk-card'); if (c && e.key === 'Enter' && e.target === c) c.click(); });
  pane.addEventListener('dragstart', (e) => {
    const c = e.target.closest && e.target.closest('.lk-card');
    if (!c || !e.dataTransfer) return;
    e.dataTransfer.setData('text/x-stage-look', c.dataset.id);
    e.dataTransfer.effectAllowed = 'copy';
  });
  renderLooks();
  return pane;
}

// ---------------------------------------------------------------- drop a look on a grid cell or a layer strip
const isLookDrag = (e) => !!(e.dataTransfer && [...e.dataTransfer.types].includes('text/x-stage-look'));
document.addEventListener('dragover', (e) => {
  if (!isLookDrag(e)) return;
  const el = e.target.closest ? e.target.closest('.cell, .strip') : null;
  if (el) { e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; el.classList.add('drop'); }
});
document.addEventListener('drop', (e) => {
  if (!isLookDrag(e)) return;
  document.querySelectorAll('.drop').forEach((x) => x.classList.remove('drop'));
  const el = e.target.closest ? e.target.closest('.cell, .strip') : null;
  if (!el || !S.comp) return;
  e.preventDefault();
  const look = store.looks.find((l) => l.id === e.dataTransfer.getData('text/x-stage-look'));
  if (!look) return;
  const l = Number(el.dataset.l);
  const isCell = el.classList.contains('cell');
  const grid = el.closest('.grid');
  const deck = grid ? Number(grid.dataset.deck) : S.comp.deck;
  const filled = isCell && !!slotAt(deck, l, Number(el.dataset.c));
  let to = null;
  if (look.kind === 'clip') {
    if (!filled) { pushNotice('A clip look goes on a clip cell that has a clip in it, not on a layer or an empty cell.', true); return; }
    to = 'clip/' + deck + '/' + l + '/' + Number(el.dataset.c);
  } else if (look.kind === 'layer') to = 'layer/' + l;
  else to = filled ? 'clip/' + deck + '/' + l + '/' + Number(el.dataset.c) : 'layer/' + l;
  applyLook(look, to);
});
document.addEventListener('dragend', () => document.querySelectorAll('.drop').forEach((x) => x.classList.remove('drop')), true);

// Escape closes the picker first, even over the Sound sheet.
document.addEventListener('keydown', (e) => {
  if (e.key !== 'Escape' || !pickerOpen()) return;
  e.preventDefault();
  e.stopImmediatePropagation();
  closePopover();
  picker = null;
}, true);

export const lookPickerOpen = pickerOpen;

export function initLooks() {
  const roots = [$('clippanel'), $('layerpanel')].filter(Boolean);
  const obs = new MutationObserver(queueBars);
  for (const r of roots) obs.observe(r, { childList: true, subtree: true });
  queueBars();
  on('live', onLive);
  on('browsertab', (name) => { if (name === 'looks') loadLooks(); });
  loadLooks();
}
