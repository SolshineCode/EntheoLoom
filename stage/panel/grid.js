// The clip grid: layer strips on the left, one cell per column, a header row of column numbers.
import { textLabel } from './text_panel.js';
import { h, btn, bind, livePanel, popover, closePopover, justLongPressed } from './ui.js';
import { cmd } from './api.js';
import { S, LISTS, slotKey, select, selectLayer, withTransition, paramInfo, on, emit, isFxLayer, refuseOnNext, refuseFill } from './state.js';
import { liveOnly } from './adjust.js';
import { makeControl } from './control.js';
import { thumbInto, tint } from './thumbs.js';
import { editInput, editKey, beginEdit, wireEdit } from './rename.js';
import { addLayer, askRemoveColumn, moveLayer } from './actions.js';
import * as cb from './clipboard.js';
import { columnUnitGroup, columnRoomGroup } from './layer_opts.js';
import { mutedWhy, whyWords } from './darkness.js';
import { belowWords } from './below.js';

const UNIT_WORDS = { beat: 'beat', bar: 'bar', '4bars': '4 bars', phrase: 'phrase' };
const legend = () => 'Orange: playing. Blue: cued, goes live on GO. Dashed orange: counting down to go live. White: selected. Dimmed row: not showing on the output. Tap a number to cue a column, tap a clip to cue it (tap a cued clip again to un-cue it, Alt-tap to cue only that clip), double-tap launches it '
  + (S.ui.unit === 'now' || !UNIT_WORDS[S.ui.unit] ? 'now.' : 'on the next ' + UNIT_WORDS[S.ui.unit] + '.');
const FX_TEXT = 'FX layer: affects everything below';
let rootEl = null;
let cells = [];        // {el, l, c, st, prog, head, pb}
let heads = [];        // {el, c, st}
let strips = [];       // {el, l, now, text, fx}
const lastTap = new Map();

const sameCell = (a, d, l, c) => !!a && a[0] === d && a[1] === l && a[2] === c;
const matches = (cell, d, c) => !!cell && cell[0] === d && cell[1] === c;

export function initGrid(root) {
  rootEl = root;
  const update = livePanel(root, (comp) => {
    const d = comp.decks[comp.deck];
    const parts = [comp.deck, d.columns, comp.layers.map((l) => l.uid + (l.fx_layer ? 'f' : '')).join(','), editKey()];
    for (const [k, s] of Object.entries(d.slots)) parts.push(k + '=' + s.clip.id + '/' + (textLabel(s) || s.name) + '/' + s.clip.beats);
    return parts.join('|');
  }, build);
  const go = () => { if (S.comp) { update(S.comp); updateGridLive(); } };
  on('structure', go); on('selection', go); on('edit', go);
  on('multi', () => updateGridLive());
  on('ui', () => { updateGridLive(); const c = root.querySelector('.corner'); if (c) c.title = legend(); });
  delegate(root);
  wireEdit(root, (kind, id, text) => {
    if (kind !== 'layer' || !S.comp) return;
    const i = S.comp.layers.findIndex((l) => l.uid === id);
    if (i >= 0) cmd({ cmd: 'layer_set', layer: i, name: text });
  });
}

// One listener per kind of event for the whole grid, so rebuilding the cells leaves nothing attached to the old ones.
// Every element that acts carries data-act, and data-l / data-c (layer, column); the deck is on the .grid element.
function delegate(root) {
  const info = (el) => {
    const g = el.closest('.grid');
    return { deck: g ? Number(g.dataset.deck) : (S.comp ? S.comp.deck : 0), l: Number(el.dataset.l), c: Number(el.dataset.c), key: el.dataset.key };
  };
  const slotOf = (deck, l, c) => (S.comp ? S.comp.decks[deck].slots[slotKey(l, c)] : null);
  const types = (e) => (e.dataTransfer ? [...e.dataTransfer.types] : []);
  root.addEventListener('click', (e) => {
    const el = e.target.closest('[data-act]');
    if (!el || !root.contains(el)) return;
    const { deck, l, c, key } = info(el);
    const act = el.dataset.act;
    if (act === 'layer_add') addLayer(false);
    else if (act === 'fxlayer_add') addLayer(true);
    else if (act === 'column_add') cmd({ cmd: 'column_add', deck });
    else if (act === 'col') { if (!justLongPressed(el)) cmd({ cmd: 'cue_column', deck, column: c }); }
    else if (act === 'flag') cmd({ cmd: 'layer_set', layer: l, [key]: !S.comp.layers[l][key] });
    else if (act === 'stop') cmd({ cmd: 'stop_layer', layer: l, unit: S.ui.unit });
    else if (act === 'side') cmd({ cmd: 'layer_set', layer: l, side: { a: 'b', b: 'both', both: 'a' }[S.comp.layers[l].side] || 'both' });
    else if (act === 'sel_layer') selectLayer(l);
    else if (act === 'cmenu') openMenu(el, deck, l, c);
    else if (act === 'cell') cellClick(el, deck, l, c, slotOf(deck, l, c), e);
  });
  // double-tap on a layer's name renames it in place
  root.addEventListener('dblclick', (e) => {
    const el = e.target.closest('[data-act="sel_layer"]');
    if (!el || !S.comp) return;
    const L = S.comp.layers[Number(el.dataset.l)];
    if (L && !refuseOnNext('rename a layer')) beginEdit('layer', L.uid, L.name);
  });
  root.addEventListener('keydown', (e) => {
    const el = e.target.closest && e.target.closest('.cell');
    if (el && e.key === 'Enter' && e.target === el) el.click();
    if (e.target.classList && e.target.classList.contains('sname') && e.key === 'F2' && S.comp) {
      const L = S.comp.layers[Number(e.target.dataset.l)];
      if (L && !refuseOnNext('rename a layer')) beginEdit('layer', L.uid, L.name);
    }
  });
  // the right button (or the menu key) on a cell or a column number opens its menu
  root.addEventListener('contextmenu', (e) => {
    const hd = e.target.closest('.colhead');
    if (hd) { e.preventDefault(); openColumnMenu(hd, info(hd).deck, info(hd).c); return; }
    const el = e.target.closest('.cell');
    if (el) { e.preventDefault(); const { deck, l, c } = info(el); openMenu(el, deck, l, c); }
  });
  const dropCell = (e) => (e.target.closest ? e.target.closest('.cell') : null);
  const dropStrip = (e) => (e.target.closest ? e.target.closest('.strip') : null);
  root.addEventListener('dragstart', (e) => {
    if (!e.dataTransfer) return;
    const nm = e.target.closest && e.target.closest('.sname');
    if (nm) { e.dataTransfer.setData('text/x-stage-layer', nm.dataset.l); e.dataTransfer.effectAllowed = 'move'; return; }
    const ce = e.target.closest && e.target.closest('.cell:not(.empty)');
    if (ce) {
      const { deck, l, c } = info(ce);
      e.dataTransfer.setData('text/x-stage-cell', deck + ':' + l + ':' + c);
      e.dataTransfer.effectAllowed = 'copyMove';
    }
  });
  root.addEventListener('dragover', (e) => {
    const t = types(e), el = dropCell(e);
    if (el && (t.includes('text/x-stage-clip') || t.includes('text/x-stage-source') || t.includes('text/x-stage-gen'))) { e.preventDefault(); el.classList.add('drop'); }
    else if (el && t.includes('text/x-stage-cell')) { e.preventDefault(); e.dataTransfer.dropEffect = e.ctrlKey ? 'copy' : 'move'; el.classList.add('drop'); }
    else if (t.includes('text/x-stage-layer')) { const s = dropStrip(e); if (s) { e.preventDefault(); s.classList.add('drop'); } }
  });
  const unmark = (e) => { const el = dropCell(e) || dropStrip(e); if (el) el.classList.remove('drop'); };
  root.addEventListener('dragleave', unmark);
  root.addEventListener('dragend', () => root.querySelectorAll('.drop').forEach((x) => x.classList.remove('drop')));
  root.addEventListener('drop', (e) => {
    if (!e.dataTransfer) return;
    root.querySelectorAll('.drop').forEach((x) => x.classList.remove('drop'));
    const strip = dropStrip(e);
    const layer = e.dataTransfer.getData('text/x-stage-layer');
    if (layer !== '' && strip) {
      e.preventDefault();
      const from = Number(layer), to = Number(strip.dataset.l);
      if (Number.isInteger(from) && from !== to) moveLayer(from, to);
      return;
    }
    const el = dropCell(e);
    if (!el) return;
    const { deck, l, c } = info(el);
    const mine = e.dataTransfer.getData('text/x-stage-cell');
    if (mine) {
      e.preventDefault();
      const from = mine.split(':').map(Number), to = [deck, l, c];
      if (e.altKey && slotOf(deck, l, c)) cb.swapCells(from, to);
      else cb.moveCell(from, to, e.ctrlKey);
      return;
    }
    const id = e.dataTransfer.getData('text/x-stage-clip');
    const source = id ? '' : e.dataTransfer.getData('text/x-stage-source');
    const gen = id || source ? '' : e.dataTransfer.getData('text/x-stage-gen');        // a generator from the Sources tab (gen_list.js)
    const model = id || source || gen ? '' : e.dataTransfer.getData('text/x-stage-model');   // a 3D model from the Sources tab
    if (!id && !source && !gen && !model) return;
    e.preventDefault();
    if (refuseFill(deck, l, c)) return;
    cmd(model ? { cmd: 'slot_from_model', deck, layer: l, column: c, model } : gen ? { cmd: 'slot_from_generator', deck, layer: l, column: c, generator: gen } : source ? { cmd: 'slot_from_source', deck, layer: l, column: c, source_id: source } : { cmd: 'slot_from_library', deck, layer: l, column: c, clip_id: id });
    select(l, [deck, l, c]);
  });
  // long press on a cell or a column number opens its menu (touch has no right button)
  let pressT = null, pressEl = null;
  const stop = () => { clearTimeout(pressT); pressT = null; pressEl = null; };
  root.addEventListener('pointerdown', (e) => {
    stop();
    const el = e.target.closest('.cell, .colhead');
    if (!el || e.target.closest('.cmenu') || e.button > 0) return;
    pressEl = el;
    pressT = setTimeout(() => {
      const { deck, l, c } = info(el);
      pressT = null;
      el.dataset.longpress = String(performance.now());
      if (el.classList.contains('colhead')) openColumnMenu(el, deck, c); else openMenu(el, deck, l, c);
    }, 550);
  });
  root.addEventListener('pointerup', stop);
  root.addEventListener('pointercancel', stop);
  root.addEventListener('pointerout', (e) => { if (pressEl && e.target === pressEl && !pressEl.contains(e.relatedTarget)) stop(); });
}

function build(root, comp) {
  const deck = comp.deck, d = comp.decks[deck], n = comp.layers.length;
  cells = []; heads = []; strips = [];
  const grid = h('div', { class: 'grid', 'data-deck': deck });
  grid.style.gridTemplateColumns = 'var(--stripw) repeat(' + d.columns + ', minmax(84px, 1fr)) 52px';
  grid.style.gridTemplateRows = '40px repeat(' + n + ', var(--row))';
  grid.appendChild(h('div', { class: 'corner', title: legend() }, h('span', { text: 'Deck ' + (deck + 1) }),
    liveOnly(btn('+ Layer', null, 'small', { 'aria-label': 'Add a layer', 'data-act': 'layer_add', 'data-ui': 'grid.add_layer' }), 'adding a layer changes the structure'),
    liveOnly(btn('+ FX layer', null, 'small', { 'aria-label': 'Add an effect layer', 'data-act': 'fxlayer_add' }), 'adding a layer changes the structure')));
  for (let c = 0; c < d.columns; c++) {
    const el = h('button', { type: 'button', class: 'colhead', title: 'Column ' + (c + 1) + ': tap to cue every clip in it, then press GO. Right-click or hold for more, such as removing the column.',
      'aria-label': 'Cue column ' + (c + 1), 'data-act': 'col', 'data-c': c, 'data-ui': c === 0 ? 'grid.column_head' : null }, h('b', { text: String(c + 1) }), h('small'));
    heads.push({ el, c, st: '' });
    grid.appendChild(el);
  }
  grid.appendChild(liveOnly(btn('+', null, '', { 'aria-label': 'Add a column', 'data-act': 'column_add', 'data-ui': 'grid.add_column' }), 'adding a column changes the structure'));
  for (let l = n - 1; l >= 0; l--) {
    grid.appendChild(strip(comp, l));
    if (comp.layers[l].fx_layer) {         // an effect layer: its row is one inert band, no cells to tap or drop on
      grid.appendChild(h('div', { class: 'fxband', 'data-l': l, title: 'Effect layer: its effects apply to everything below it. It has no clips to play.' },
        h('span', { text: 'Effects on this layer apply to everything below it' })));
      grid.lastChild.style.gridColumn = '2 / span ' + d.columns;
    } else for (let c = 0; c < d.columns; c++) grid.appendChild(cell(deck, l, c, d.slots[slotKey(l, c)]));
    grid.appendChild(h('div', { class: 'gap' }));
  }
  root.append(h('div', { class: 'gridscroll' }, grid));
}

function strip(comp, l) {
  const L = () => S.comp.layers[l];
  const flag = (label, key, aria) => {
    const b = liveOnly(h('button', { type: 'button', class: 'btn flag', text: label, 'aria-label': aria + ' layer ' + (l + 1), 'aria-pressed': 'false', 'data-act': 'flag', 'data-l': l, 'data-key': key }), 'bypass and solo are always changed on LIVE');
    bind(b, () => { const on_ = !!(L() && L()[key]); b.classList.toggle('on', on_); b.setAttribute('aria-pressed', String(on_)); });
    return b;
  };
  const x = h('button', { type: 'button', class: 'btn flag stop', text: 'X', 'aria-label': 'Stop layer ' + (l + 1), 'data-act': 'stop', 'data-l': l, 'data-ui': l === 0 ? 'grid.stop_layer' : null });
  const sideBtn = liveOnly(h('button', { type: 'button', class: 'btn flag side', 'aria-label': 'Crossfader side of layer ' + (l + 1), 'data-act': 'side', 'data-l': l }), 'the crossfader side is always changed on LIVE');
  bind(sideBtn, () => { const s = L() && L().side; sideBtn.textContent = s === 'a' ? 'A' : s === 'b' ? 'B' : 'A B'; sideBtn.classList.toggle('on', s === 'a' || s === 'b'); });
  const editor = editInput('layer', comp.layers[l].uid, 'Layer name');
  const name = editor || h('button', { type: 'button', class: 'sname', 'data-act': 'sel_layer', 'data-l': l, draggable: 'true' });
  if (!editor) {
    bind(name, () => {
      if (!L()) return;
      name.textContent = (l + 1) + ' ' + L().name;
      name.title = 'Layer ' + (l + 1) + ', "' + L().name + '". Tap to select it, double-tap to rename it, drag it onto another layer to reorder.';
    });
  }
  const now = h('div', { class: 'snow' });
  const el = h('div', { class: 'strip', 'data-l': l }, name, now,
    h('div', { class: 'strip-row' }, flag('B', 'bypass', 'Bypass'), flag('S', 'solo', 'Solo'), x, sideBtn,
      makeControl({ path: 'layer/' + l + '/opacity', label: 'Opacity of layer ' + (l + 1), p: paramInfo('layer', 'opacity'), bare: true }).el));
  strips.push({ el, l, now, text: null, fx: false });
  return el;
}

function cell(deck, l, c, slot) {
  const el = h('div', { class: 'cell' + (slot ? '' : ' empty'), role: 'button', tabindex: 0, 'data-act': 'cell', 'data-l': l, 'data-c': c,
    'data-clip': slot ? slot.clip.id : null, draggable: slot ? 'true' : null,
    title: slot ? cellTitle(slot) : 'Empty cell, layer ' + (l + 1) + ', column ' + (c + 1) + '. Tap to select it, then tap a loop in the Library to fill it. Right-click or hold to paste.',
    'aria-label': slot ? slot.name : 'Empty cell, layer ' + (l + 1) + ', column ' + (c + 1) });
  const prog = h('i');
  const rec = { el, l, c, st: '', prog, head: null, pb: null };
  if (slot) {
    // a live input has no thumbnail to fetch: it shows a LIVE tag, so the cell is not mistaken for a loop
    const live = slot.clip.id.startsWith('live:');
    const gen = slot.clip.id.startsWith('gen:');           // a generator has no file and no thumbnail: a GEN tag and its name
    const model = slot.clip.id.startsWith('model:');       // a 3D model is drawn live too: a 3D tag
    const img = live ? h('span', { class: 'livetag', text: 'LIVE', title: 'A live input: it shows what is being sent to Stage right now.' })
      : gen ? h('span', { class: 'livetag gentag', text: 'GEN', title: 'A generator: a picture made live, with no file. Its controls are in the Clip panel.' })
        : model ? h('span', { class: 'livetag gentag', text: '3D', title: 'A 3D model, drawn live. How it turns and looks is in the Clip panel.' })
          : h('img', { class: 'cthumb', alt: '', draggable: 'false' });
    el.style.background = tint(slot.clip.id);
    if (!live && !gen && !model) thumbInto(img, slot.clip.id);
    const menu = h('button', { type: 'button', class: 'cmenu', 'aria-label': 'Cell options', title: 'Options for this clip: copy, paste, clear, sync, direction', text: '⋮', 'data-act': 'cmenu', 'data-l': l, 'data-c': c });
    rec.head = h('i', { class: 'phead' });
    rec.pb = h('span', { class: 'pbadge', hidden: true, title: 'Counting down: this clip goes live when the countdown ends.' });
    el.append(img, h('span', { class: 'cname', text: textLabel(slot) || slot.name }), h('span', { class: 'cbeats', text: slot.clip.beats + ' beats' }), h('div', { class: 'prog' }, prog), rec.head, rec.pb, menu);
  }
  cells.push(rec);
  return el;
}

const cellTitle = (slot) => slot.name + (slot.clip.name && slot.clip.name !== slot.name ? ' (library name: ' + slot.clip.name + ')' : '')
  + ', ' + slot.clip.beats + ' beats. Tap to cue it at once (tap again to un-cue), Alt-tap to cue only this clip, double-tap to launch it, Shift-tap to pick several, drag to move it (Ctrl copies, Alt swaps), right-click or hold for more.';

// True when this cell is what layer l has cued (the live packet's transport.cued).
function isCuedCell(deck, l, c) {
  const q = S.live && S.live.transport && S.live.transport.cued && S.live.transport.cued[l];
  return !!q && q[0] === deck && q[1] === c;
}

function cellClick(el, deck, l, c, slot, e) {
  if (justLongPressed(el)) return;
  closePopover();
  if (e && e.shiftKey) { cb.toggleMulti(deck, l, c); return; }
  cb.clearMulti();
  if (S.armed) {
    if (refuseFill(deck, l, c)) return;
    cmd(S.armed.model ? { cmd: 'slot_from_model', deck, layer: l, column: c, model: S.armed.id } : S.armed.gen ? { cmd: 'slot_from_generator', deck, layer: l, column: c, generator: S.armed.id } : S.armed.source ? { cmd: 'slot_from_source', deck, layer: l, column: c, source_id: S.armed.id } : { cmd: 'slot_from_library', deck, layer: l, column: c, clip_id: S.armed.id });
    S.armed = null; emit('ui');
    select(l, [deck, l, c]);
    return;
  }
  if (!slot) { select(l, [deck, l, c]); return; }
  const key = l + ':' + c, now = performance.now();
  select(l, [deck, l, c]);
  if (e && e.altKey) {                                            // Alt-tap: this clip is the whole next scene, every other layer stops on GO
    lastTap.delete(key);
    cmd({ cmd: 'cue_only', deck, layer: l, column: c });
    return;
  }
  if (lastTap.has(key) && now - lastTap.get(key) < 350) {
    // the second tap: the cell launches on its own launch step if it has one, else the column's, else the middle bar's (the
    // engine's launch_unit setting, so no unit is named here). The first tap has already cued it (cueing is only a preview),
    // and that cue is simply what the launch replaces.
    lastTap.delete(key);
    cmd(withTransition({ cmd: 'launch_cell', deck, layer: l, column: c }));
  } else if (isCuedCell(deck, l, c)) {
    lastTap.set(key, now);                                        // a quick second tap still launches it
    cmd({ cmd: 'uncue', layer: l });                              // a later tap on a cued clip takes it out of the cue again
  } else {
    lastTap.set(key, now);
    cmd({ cmd: 'cue_cell', deck, layer: l, column: c });          // at once: no waiting to see whether a second tap follows
  }
}

function openMenu(anchor, deck, l, c) {
  if (!S.comp) return;
  const slot = S.comp.decks[deck].slots[slotKey(l, c)];
  const key = cb.cellKey(deck, l, c);
  const many = S.multi.size > 1 && S.multi.has(key);
  const targets = many ? [...S.multi].map((k) => k.split(':').map(Number)) : [[deck, l, c]];
  const sel = S.sel.cell;
  const canSwap = !!slot && !!sel && !sameCell(sel, deck, l, c) && !!S.comp.decks[sel[0]].slots[slotKey(sel[1], sel[2])];
  const done = (fn) => () => { closePopover(); fn(); };
  const o = (extra) => Object.assign({ cmd: 'slot_opts', deck, layer: l, column: c }, extra);
  const group = (title, opts, cur, k) => h('div', { class: 'menu-group' }, h('span', { class: 'clabel', text: title }),
    h('div', { class: 'row-inline' }, opts.map(([v, lab]) => btn(lab, () => { cmd(o({ [k]: v })); closePopover(); }, v === cur ? 'on' : ''))));
  popover(anchor, h('div', { class: 'menu' },
    slot ? btn('Cue only this clip', done(() => cmd({ cmd: 'cue_only', deck, layer: l, column: c })), '', { title: 'Make this clip the whole next scene: every other layer stops on GO (Alt-tap does the same)' }) : null,
    isCuedCell(deck, l, c) ? btn('Take out of the cue', done(() => cmd({ cmd: 'uncue', layer: l })), '', { title: 'GO leaves this layer as it is' }) : null,
    slot ? btn('Copy', done(() => cb.copyCell(deck, l, c, true)), '', { title: 'Copy this clip with its name, controls, effects and sound settings' }) : null,
    slot ? btn('Copy clip only', done(() => cb.copyCell(deck, l, c, false)), '', { title: 'Copy just the clip, without its settings' }) : null,
    btn(many ? 'Paste into ' + targets.length + ' cells' : 'Paste', done(() => cb.pasteInto(targets)), '', { disabled: !S.cellClip, title: 'Paste the copied clip here' }),
    canSwap ? btn('Swap with selected cell', done(() => cb.swapCells(sel, [deck, l, c])), '', { title: 'Exchange this clip and the selected one, settings included' }) : null,
    slot || many ? btn(many ? 'Clear ' + targets.length + ' selected cells' : 'Clear', done(() => cb.clearCells(targets)), 'danger', { title: 'Empty the cell. Ctrl+Z brings it back' }) : null,
    many ? btn('Select none', done(() => cb.clearMulti())) : null,
    slot ? group('Sync', LISTS.syncs, slot.sync, 'sync') : null,
    slot ? group('Direction', LISTS.directions, slot.direction, 'direction') : null));
}

function openColumnMenu(anchor, deck, c) {
  if (!S.comp) return;
  const done = (fn) => () => { closePopover(); fn(); };
  popover(anchor, h('div', { class: 'menu' },
    btn('Cue this column', done(() => cmd({ cmd: 'cue_column', deck, column: c })), '', { title: 'Cue every clip in this column, then press GO' }),
    btn('Add a column', done(() => cmd({ cmd: 'column_add', deck })), '', { title: 'Add an empty column at the right end' }),
    btn('Remove column', done(() => askRemoveColumn(deck, c)), 'danger', { title: 'Delete this column and its clips. Asks first, Ctrl+Z brings it back' }),
    columnUnitGroup(deck, c), columnRoomGroup(deck, c)));
}

// Called on every live packet: classes and progress bars only, no rebuild.
export function updateGridLive() {
  if (!S.comp || !S.live || !cells.length) return;
  const t = S.live.transport || {};
  const deck = S.comp.deck;
  const playing = t.playing || {}, cued = t.cued || {}, pend = {}, left = {};
  for (const p of (t.pending_all || (t.pending ? [t.pending] : []))) for (const [l, c] of Object.entries(p.cells || {})) if (c && !(l in pend)) { pend[l] = c; left[l] = p.unit === 'now' ? 0 : Number(p.beats_left) || 0; }     // every pending launch, earliest first
  const anySolo = S.comp.layers.some((x) => x.solo);
  const why = S.comp.layers.map((_, l) => mutedWhy(l, anySolo));
  const colState = new Map(), under = belowWords(S.live.mapping);
  for (const r of cells) {
    const p = playing[r.l], isPlay = !!p && matches(p.cell, deck, r.c);
    const isPend = matches(pend[r.l], deck, r.c);
    const isCue = matches(cued[r.l], deck, r.c) && !isPend;           // a launch that is counting down is its own state, not a cue
    const isSel = sameCell(S.sel.cell, deck, r.l, r.c);
    const isMulti = S.multi.size > 0 && S.multi.has(cb.cellKey(deck, r.l, r.c));
    const isMute = !!why[r.l];
    if (isCue || isPend) colState.set(r.c, true);
    const lies = isPlay && !isMute ? under[r.l] || '' : '';
    const st = lies + (isPlay ? 'p' : '') + (isCue ? 'c' : '') + (isPend ? 'w' : '') + (isSel ? 's' : '') + (isMulti ? 'm' : '') + (isMute ? 'x' : '');
    if (st !== r.st) {
      r.st = st;
      r.el.classList.toggle('playing', isPlay);
      r.el.classList.toggle('cued', isCue);
      r.el.classList.toggle('pending', isPend);
      r.el.classList.toggle('selected', isSel);
      r.el.classList.toggle('multi', isMulti);
      r.el.classList.toggle('row-muted', isMute);
      r.el.classList.toggle('cue-hidden', isCue && isMute);         // cued onto a layer that will not show: say so on the cell
      r.el.classList.toggle('lies-below', !!lies);                  // the grid shows it above a room look, the wall below it: say so on the cell
      if (isCue && isMute) r.el.dataset.warn = 'This layer ' + whyWords(why[r.l]) + ': the clip will not show after GO';
      else if (lies) r.el.dataset.warn = lies;
      else delete r.el.dataset.warn;
    }
    if (r.pb) {
      const txt = isPend ? (left[r.l] > 0 ? Math.ceil(left[r.l]) + 'b' : 'now') : '';
      if (r.pb.hidden !== !isPend) r.pb.hidden = !isPend;
      if (r.pb.textContent !== txt) r.pb.textContent = txt;
    }
    if (isPlay) {
      const pos = ((Number(p.position) || 0) * 100).toFixed(1) + '%';
      r.prog.style.width = pos;
      if (r.head) { r.head.style.left = pos; r.head.style.display = 'block'; }
    } else {
      if (r.prog.style.width) r.prog.style.width = '0%';
      if (r.head && r.head.style.display !== 'none') r.head.style.display = 'none';
    }
  }
  const live = t.live_column;
  for (const hd of heads) {
    const isLive = matches(live, deck, hd.c), isCued = !!colState.get(hd.c);
    const st = (isLive ? 'l' : '') + (isCued ? 'c' : '');
    if (st !== hd.st) {
      hd.st = st;
      hd.el.classList.toggle('live', isLive);
      hd.el.classList.toggle('cued', isCued);
      hd.el.lastChild.textContent = isLive ? 'LIVE' : isCued ? 'CUED' : '';
    }
  }
  for (const s of strips) {
    s.el.classList.toggle('selected', S.sel.layer === s.l);
    const fx = isFxLayer(s.l);
    let text;
    if (fx) text = under[s.l] ? 'FX layer: only the films below it. ' + under[s.l] : FX_TEXT;
    else if (playing[s.l] && playing[s.l].name) text = 'Playing: ' + playing[s.l].name;
    else if (cued[s.l] && S.comp.decks[cued[s.l][0]] && S.comp.decks[cued[s.l][0]].slots[slotKey(s.l, cued[s.l][1])]) text = 'Cued: ' + S.comp.decks[cued[s.l][0]].slots[slotKey(s.l, cued[s.l][1])].name;
    else text = 'Nothing playing';
    if (!fx && under[s.l]) text = under[s.l] + ' · ' + text;             // first, or a long name would push it out of sight
    if (!fx && (t.cued_stops || []).includes(s.l) && playing[s.l]) text += ' · stops on GO';
    const muted = why[s.l] || '';
    if (muted) text = muted + ' · ' + text;
    if (text !== s.text) {
      s.text = text;
      s.now.textContent = text;
      s.now.title = under[s.l] ? under[s.l] : fx ? 'An effect layer: its effects change everything below it.' : muted ? 'This layer is not showing on the output (' + muted.toLowerCase() + '), even if a clip is playing.' : 'What this layer is playing, or what is cued on it.';
      s.now.classList.toggle('fxlabel', fx);
      s.now.classList.toggle('playing', !fx && !muted && text.includes('Playing'));
      s.now.classList.toggle('muted', !!muted);
    }
    s.el.classList.toggle('row-muted', !!muted);
    if (fx !== s.fx) { s.fx = fx; s.el.classList.toggle('fxlayer', fx); }
  }
}
