// Room scenes (stage/scenes): what is on the wall, saved so that it fits any other room. The "Room scenes" section of the Library.
//   Save what is on the wall -> a card. Tap a card: how it would look on the shapes that are mapped now, before anything changes. Put it on this room. Back to before.
// The program decides which surface gets the main picture and says so in sentences; another one is one tap away. Nothing here needs an AI.
import { h, btn } from './ui.js';
import { cmd, getJson, getBlob } from './api.js';
import { on } from './state.js';
import { confirmDialog, textDialog } from './dialog.js';

const EMPTY = { scenes: [], on: null, back: 0, before: null, says: [], busy: '', look: null };
let D = EMPTY, rev = '', open = false, loading = false, again = false, el = {}, shownN = -1;
const urls = new Map();                        // query -> the picture, fetched once
function pic(query, alt) {
  const im = h('img', { alt });
  if (urls.has(query)) { im.src = urls.get(query); return im; }
  getBlob('/api/scenes/picture.jpg?' + query).then((b) => {
    if (!b) return;
    if (query.startsWith('n=')) for (const [k, u] of [...urls]) if (k.startsWith('n=')) { URL.revokeObjectURL(u); urls.delete(k); }      // one look at a time
    urls.set(query, URL.createObjectURL(b));
    im.src = urls.get(query);
  }).catch(() => {});
  return im;
}
const send = (op, extra) => cmd(Object.assign({ cmd: 'scene_pack', op }, extra));

async function load() {
  if (loading) { again = true; return; }
  loading = true;
  try {
    const r = await getJson('/api/scenes' + (rev ? '?rev=' + rev : ''));
    if (!r.unchanged) { D = Object.assign({}, EMPTY, r); paint(); }
  } catch { /* the banner says it when the connection is gone */ }
  loading = false;
  if (again) { again = false; load(); }
}

function save() {
  textDialog({ title: 'Save what is on the wall', label: 'Name', value: '', ok: 'Save', maxlength: 40,
    lines: ['The pictures, layers, looks and tempo are kept, not the shapes of this room: so it fits another room too.', 'It is private. Nothing of it leaves this computer.'],
    onOk: (name) => { const n = String(name || '').trim(); if (n) send('save', { name: n }); } });
}

function card(s) {
  const chosen = D.look && D.look.id === s.id;
  return h('div', { class: 'rs-card' + (chosen ? ' on' : '') },
    h('button', { type: 'button', class: 'rs-pick', 'data-id': s.id, 'aria-pressed': String(!!chosen), title: 'Look at "' + s.name + '" on the shapes of this room. Nothing changes yet.', onclick: () => send('look', { id: chosen ? null : s.id }) },
      s.still ? pic('id=' + encodeURIComponent(s.id), '') : h('span', { class: 'rs-none', 'aria-hidden': 'true' }),
      h('b', { text: s.name }),
      h('span', { class: 'dim', text: [D.on === s.id ? 'on this wall' : '', s.layers + (s.layers === 1 ? ' layer' : ' layers'), s.tempo ? Math.round(s.tempo) + ' BPM' : '', s.private ? 'private' : ''].filter(Boolean).join(', ') })),
    h('div', { class: 'rs-more' },
      btn('Rename', () => textDialog({ title: 'Rename this room scene', label: 'Name', value: s.name, ok: 'Rename', maxlength: 40, lines: [], onOk: (n) => { if (String(n || '').trim()) send('rename', { id: s.id, name: String(n).trim() }); } }), '', { 'aria-label': 'Rename ' + s.name, title: 'Give this room scene another name.' }),
      btn('Delete', () => confirmDialog({ title: 'Delete "' + s.name + '"?', lines: ['This cannot be undone. What is on the wall stays.'], ok: 'Delete', onOk: () => send('remove', { id: s.id }) }), 'danger', { 'aria-label': 'Delete ' + s.name, title: 'Delete this room scene. Asks first.' })));
}

function lookBox() {
  const l = D.look, s = l && D.scenes.find((x) => x.id === l.id);
  if (!s) return [];
  return [h('div', { class: 'rs-look' },
    h('div', { class: 'rs-pic' }, l.n ? pic('n=' + l.n, 'How "' + s.name + '" would look in this room') : h('span', { class: 'dim', text: 'Fitting it to this room...' }),
      h('b', { class: 'pv', text: 'PREVIEW' })),
    h('div', { class: 'rs-side' },
      h('ul', { class: 'rs-says' }, l.says.map((t) => h('li', { text: t }))),
      l.choices.length > 1 ? h('div', { class: 'rs-main', role: 'group', 'aria-label': 'Which surface gets the main picture' }, h('span', { class: 'dim', text: 'Main picture on:' }),
        l.choices.map((c) => btn(c.name + ' ' + c.part + ' %', () => send('look', { id: l.id, main: c.id }), 'chip' + (c.id === l.main ? ' on' : ''), { 'aria-pressed': String(c.id === l.main), title: 'Give the main picture to "' + c.name + '": ' + c.part + ' % of what the projector lights.' }))) : null,
      btn('Put it on this room', () => send('put', Object.assign({ id: l.id }, l.chosen === null || l.chosen === undefined ? {} : { main: l.chosen })), 'primary rs-put', { disabled: !!D.busy, title: 'Puts this scene on the wall now. "Back to before" takes all of it back.' }),
      h('p', { class: 'dim', text: 'A still picture. The Room look and figures lie over it on the wall.' })))];
}

function paint() {
  if (!el.pane) return;
  el.back.disabled = !D.back || !!D.busy;
  el.back.title = D.back ? 'Brings back what was there before "' + (D.before || 'the scene') + '": mapping, layers, what played, looks and tempo.' : 'Nothing to go back to: no room scene was put on yet.';
  el.save.disabled = !!D.busy;
  el.says.replaceChildren(...(D.busy ? [h('li', { text: D.busy[0].toUpperCase() + D.busy.slice(1) + '...' })] : D.says.map((t) => h('li', { text: t }))));
  el.says.hidden = !el.says.childElementCount;
  const focus = document.activeElement && el.pane.contains(document.activeElement) ? document.activeElement.getAttribute('data-id') || document.activeElement.title : null;
  el.look.replaceChildren(...lookBox());
  el.list.replaceChildren(...(D.scenes.length ? D.scenes.map(card) : [h('p', { class: 'dim empty-note', text: 'No room scenes yet. When you like what is on the wall, press "Save what is on the wall".' })]));
  if (focus) { const b = [...el.pane.querySelectorAll('button')].find((x) => x.dataset.id === focus || x.title === focus); if (b) b.focus({ preventScroll: true }); }
  if (D.look && shownN < 0) el.look.scrollIntoView({ block: 'nearest' });
  shownN = D.look ? D.look.n : -1;
}

export function roomScenesPane() {
  el.save = btn('Save what is on the wall', save, 'primary', { title: 'Keeps the pictures, layers, looks and tempo that are on the wall now, for any other room.' });
  el.back = btn('Back to before', () => send('back'), '', { disabled: true, title: 'Nothing to go back to yet.' });
  el.says = h('ul', { class: 'rs-says', role: 'status', hidden: true });
  el.look = h('div', { class: 'rs-lookhost' });
  el.list = h('div', { class: 'rs-cards' });
  el.pane = h('div', { class: 'pane rs-pane', 'data-ui': 'browser.scenes' }, h('div', { class: 'libbar' }, el.save, el.back), el.says, el.look, el.list,
    h('p', { class: 'dim hint', text: 'A room scene is kept by role: main surface, walls, cloths, things, plants. On another mapping it looks for the same roles.' }));
  on('live', (live) => {
    const s = live && live.scenes;
    if (s && s.rev !== rev) { rev = s.rev; if (open) { rev = ''; load(); rev = s.rev; } }
  });
  on('browsertab', (name) => { const was = open; open = name === 'scenes'; if (open && !was) { rev = ''; load(); } });
  return el.pane;
}
