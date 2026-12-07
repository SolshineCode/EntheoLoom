// Actions that need a question first or touch more than one place: remove a layer, move a layer, remove a column,
// the show files. Destructive ones ask in an in-page dialog and say what will be lost. Used by the grid, the Layer
// panel and the middle bar.
import { cmd } from './api.js';
import { S, select, selectLayer, pushNotice, limit, emit, refuseOnNext } from './state.js';
import { plural } from './ui.js';
import { confirmDialog, textDialog } from './dialog.js';

const some = (names, n = 4) => names.slice(0, n).join(', ') + (names.length > n ? ' and ' + (names.length - n) + ' more' : '');

export function addLayer(withEffects) {
  const n = S.comp.layers.length;
  if (n >= limit('layers', 16)) { pushNotice('At most ' + limit('layers', 16) + ' layers.'); return; }
  if (refuseOnNext('add a layer')) return;
  if (withEffects) cmd({ cmd: 'layer_add', fx_layer: true }); else cmd({ cmd: 'layer_add' });
  selectLayer(n);
  if (withEffects) emit('tab', 'fx');
}

// Where a layer index goes when layer `i` is moved to `to`.
const movedTo = (l, i, to) => (l === i ? to : i < to && l > i && l <= to ? l - 1 : i > to && l >= to && l < i ? l + 1 : l);

export function moveLayer(i, to) {
  if (refuseOnNext('move a layer')) return;
  const n = S.comp.layers.length;
  if (i === to || to < 0 || to >= n) return;
  cmd({ cmd: 'layer_move', layer: i, to });
  const cell = S.sel.cell ? [S.sel.cell[0], movedTo(S.sel.cell[1], i, to), S.sel.cell[2]] : null;
  select(S.sel.layer === null ? to : movedTo(S.sel.layer, i, to), cell);
}

export function askRemoveLayer(i) {
  if (refuseOnNext('remove a layer')) return;
  const comp = S.comp, L = comp && comp.layers[i];
  if (!L) return;
  if (comp.layers.length <= 1) { pushNotice('The last layer cannot be removed.'); return; }
  const names = [];
  let decks = 0;
  for (const d of comp.decks) {
    let here = 0;
    for (const [k, s] of Object.entries(d.slots)) if (Number(k.split(':')[0]) === i) { names.push(s.name); here += 1; }
    if (here) decks += 1;
  }
  const playing = !!(S.live && S.live.transport && S.live.transport.playing && S.live.transport.playing[i]);
  const lines = [
    names.length ? 'This deletes ' + plural(names.length, 'clip') + (decks > 1 ? ' in ' + plural(decks, 'deck') : '') + ': ' + some(names) + '.' : 'The layer has no clips.',
    L.effects.length ? 'Its ' + plural(L.effects.length, 'effect') + (L.effects.length === 1 ? ' goes' : ' go') + ' too.' : '',
    playing ? 'It is playing now and goes dark at once.' : '',
    'Layers above it move down one place. Ctrl+Z brings it back.',
  ].filter(Boolean);
  confirmDialog({
    title: 'Remove layer ' + (i + 1) + ', "' + L.name + '"?', lines, ok: 'Remove layer',
    onOk: () => {
      if (!S.comp || !S.comp.layers[i]) return;
      const n = S.comp.layers.length, sel = S.sel.layer, cell = S.sel.cell;
      cmd({ cmd: 'layer_remove', layer: i });
      const layer = sel === i || sel === null ? Math.min(i, n - 2) : sel > i ? sel - 1 : sel;
      const keep = cell && cell[1] !== i ? [cell[0], cell[1] > i ? cell[1] - 1 : cell[1], cell[2]] : null;
      select(Math.max(0, layer), keep);
    },
  });
}

export function askRemoveColumn(deck, col) {
  if (refuseOnNext('remove a column')) return;
  const comp = S.comp, d = comp && comp.decks[deck];
  if (!d) return;
  if (d.columns <= 1) { pushNotice('The last column cannot be removed.'); return; }
  const names = [];
  for (const [k, s] of Object.entries(d.slots)) if (Number(k.split(':')[1]) === col) names.push(s.name);
  const lines = [
    names.length ? 'This deletes ' + plural(names.length, 'clip') + ' from deck "' + d.name + '": ' + some(names) + '.' : 'The column has no clips.',
    'Columns to its right move left by one. Other decks are not changed. Ctrl+Z brings it back.',
  ];
  confirmDialog({
    title: 'Remove column ' + (col + 1) + '?', lines, ok: 'Remove column',
    onOk: () => {
      if (!S.comp || !S.comp.decks[deck] || col >= S.comp.decks[deck].columns) return;
      const cell = S.sel.cell;
      cmd({ cmd: 'column_remove', deck, column: col });
      S.multi.clear(); emit('multi');
      if (cell && cell[0] === deck) select(S.sel.layer === null ? 0 : S.sel.layer, cell[2] === col ? null : [deck, cell[1], cell[2] > col ? cell[2] - 1 : cell[2]]);
    },
  });
}

// ---------------------------------------------------------------- show files
const shows = () => S.shows || [];
const dirty = () => !!(S.live && S.live.show && S.live.show.dirty);
const openName = () => (S.live && S.live.show && S.live.show.name) || null;
const lostLine = () => (dirty()
  ? 'The show open now' + (openName() ? ' ("' + openName() + '")' : '') + ' has unsaved changes. They will be lost, and Ctrl+Z cannot bring them back.'
  : 'The show open now has no unsaved changes, so nothing is lost.');

export function askSaveShow() {
  textDialog({
    title: 'Save the show', label: 'Show name', value: openName() || '', ok: 'Save', maxlength: 48,
    lines: shows().length ? ['Saved shows: ' + some(shows(), 6) + '. A name that is already used replaces that show.'] : ['The show is saved on this computer.'],
    onOk: (name) => cmd({ cmd: 'show_save', name }),
  });
}

// Ctrl+S: a show that already has a name is saved under it at once (and the person is told); an untitled one asks for a name.
export function saveShow() {
  const name = openName();
  if (!name) { askSaveShow(); return; }
  cmd({ cmd: 'show_save', name });
  // say so only once the live packet confirms it (no star on the name); a refusal comes back as its own error toast
  const t0 = performance.now();
  const wait = setInterval(() => {
    if (S.live && S.live.show && S.live.show.name === name && !S.live.show.dirty) { clearInterval(wait); pushNotice('Saved the show "' + name + '".', true); }
    else if (performance.now() - t0 > 4000) clearInterval(wait);
  }, 150);
}

export function askLoadShow(name) {
  confirmDialog({ title: 'Open the show "' + name + '"?', lines: [lostLine()], ok: 'Open show', onOk: () => cmd({ cmd: 'show_load', name }) });
}

export function askNewShow() {
  confirmDialog({ title: 'Start a new show?', lines: [lostLine(), 'The new show starts empty, with no clips on the grid.'], ok: 'New show', onOk: () => cmd({ cmd: 'show_new' }) });
}
