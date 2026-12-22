// The Setup sheet's Lights card: DMX fixtures over Art-Net or sACN (stage/lights). The output switch, the lights master and their
// blackout; where to send; the patch, with an on-screen preview that needs no hardware; and a lighting desk's Art-Net input.
// GET /api/lights (the patch, asked again when the live packet's lights.rev moves), GET /api/lights/preview (what every fixture
// shows, about 12 times a second while the sheet is open), and the `lights` command. DESIGN.md "Lights".
import { h, btn, makeSelect, isDirty, tapOnce } from './ui.js';
import { getJson, sender, cmd } from './api.js';
import { S } from './state.js';
import { addSetupCard } from './setup.js';
import { plainSlider } from './control.js';

const PREVIEW_MS = 80;
const AREAS = [['0,0,1,1', 'The whole picture'], ['0,0,0.3333,1', 'Left third'], ['0.3333,0,0.6667,1', 'Middle third'], ['0.6667,0,1,1', 'Right third'],
  ['0,0,0.5,1', 'Left half'], ['0.5,0,1,1', 'Right half'], ['0,0,1,0.5', 'Top half'], ['0,0.5,1,1', 'Bottom half'], ['0.35,0.35,0.65,0.65', 'The centre']];
const LINES = [['0,0.5,1,0.5', 'Across the middle'], ['0,0.1,1,0.1', 'Along the top'], ['0,0.9,1,0.9', 'Along the bottom'], ['0.1,0,0.1,1', 'Down the left'],
  ['0.9,0,0.9,1', 'Down the right'], ['0,0,1,1', 'Corner to corner']];
// What a fixture's level can follow, with gentle attack and release times. Any other driver can be set with the `lights` command.
const audio = (source, attack_ms, release_ms) => ({ kind: 'audio', source, attack_ms, release_ms });
const beat = (rate_beats) => ({ kind: 'lfo', shape: 'sine', sync: 'beat', rate_beats });
const MOVES = [['', 'Nothing (steady)', null], ['level', 'Loudness', audio('level', 80, 500)], ['bass', 'Bass', audio('low', 40, 400)], ['mid', 'Mids', audio('mid', 60, 400)],
  ['high', 'Highs', audio('high', 40, 300)], ['kick', 'Kick', { kind: 'trigger', source: 'kick', decay_beats: 1 }], ['snare', 'Snare', { kind: 'trigger', source: 'snare', decay_beats: 1 }],
  ['beat', 'Every beat', { kind: 'trigger', source: 'beat', decay_beats: 1 }], ['bar', 'Every bar', { kind: 'trigger', source: 'bar', decay_beats: 3 }],
  ['energy', 'Energy of the music', audio('rx.energy', 200, 1000)], ['lfo4', 'Slow wave, 1 bar', beat(4)], ['lfo16', 'Slow wave, 4 bars', beat(16)],
  ...Array.from({ length: 8 }, (_, i) => ['macro' + i, 'Dial ' + (i + 1), { kind: 'macro', index: i }])];
const INPUTS = [['comp/master', 'Master'], ['comp/crossfade', 'Crossfader'], ...Array.from({ length: 8 }, (_, i) => ['comp/macro' + i, 'Dial ' + (i + 1)]),
  ...Array.from({ length: 6 }, (_, i) => ['layer/' + i + '/opacity', 'Layer ' + (i + 1) + ' fader']), ['go', 'GO'], ['tap', 'Tap tempo'], ['resync', 'Beat 1 now'],
  ['blackout', 'Blackout'], ['freeze', 'Freeze'], ['lights_master', 'Lights master'], ['lights_blackout', 'Lights blackout']];

let L = null;

const lights = (op, more) => cmd(Object.assign({ cmd: 'lights', op }, more));
const lab = (t, el) => h('label', { class: 'fld inline' }, h('span', { class: 'clabel', text: t }), el);
const setText = (el, t) => { if (el.textContent !== t) el.textContent = t; };
const keep = (el, v) => { if (document.activeElement !== el && !isDirty(el) && el.value !== String(v)) el.value = String(v); };

function field(label, title, attrs, onCommit) {
  const el = h('input', Object.assign({ class: attrs.type === 'number' ? 'num' : 'txt', 'aria-label': label, title }, attrs));
  el.addEventListener('change', () => {
    if (attrs.type !== 'number') { onCommit(el.value.trim()); return; }
    const n = Number(el.value), ok = el.value.trim() !== '' && n >= Number(attrs.min) && n <= Number(attrs.max) && (attrs.step !== 1 || Number.isInteger(n));
    el.classList.toggle('bad', !ok);
    if (ok) onCommit(n);
  });
  el.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); el.blur(); } });
  return el;
}
function choice(label, title, options, value, onChange) {
  const s = makeSelect(options, value, onChange);
  s.el.setAttribute('aria-label', label);
  s.el.title = title;
  return s;
}
function toggle(label, title, onClick, ui) {
  return h('button', { type: 'button', class: 'btn toggle setup-switch', 'aria-label': label, 'aria-pressed': 'false', title, 'data-ui': ui, onclick: onClick });
}
const pressed = (b) => b.getAttribute('aria-pressed') === 'true';
function press(b, v, on = 'On', off = 'Off') { b.setAttribute('aria-pressed', String(!!v)); b.classList.toggle('on', !!v); setText(b, v ? on : off); }

// ---------------------------------------------------------------- the patch
function load() {
  if (!L || L.loading) return;
  L.loading = true;
  const card = L;
  getJson('/api/lights').then((d) => { if (L === card) { L.data = d; L.rev = d.rev; drawPatch(); } })
    .catch(() => { if (L === card) L.rev = -1; }).finally(() => { card.loading = false; });
}

const where = (f) => f.spans.map(([u, a, n]) => u + '.' + a + (n > 1 ? '-' + (a + n - 1) : '')).join(', ');

function drawPatch() {
  const { data } = L, c = data.config;
  L.protocol.set(c.protocol);
  const modes = c.protocol === 'sacn' ? [['unicast', 'One address'], ['multicast', 'Everyone (multicast)']] : [['unicast', 'One address'], ['broadcast', 'Everyone (broadcast)']];
  L.mode.el.replaceChildren(...modes.map(([v, t]) => h('option', { value: v, text: t })));
  L.mode.el.value = c.mode;
  keep(L.host, c.mode === 'broadcast' ? c.broadcast : c.host);
  L.hostLab.hidden = c.mode === 'multicast';
  L.bind.el.replaceChildren(h('option', { value: '', text: 'Chosen by the system' }), ...[...new Set([...data.interfaces, ...(c.bind ? [c.bind] : [])])].map((a) => h('option', { value: a, text: a === '127.0.0.1' ? a + ' (this computer only)' : a })));
  L.bind.el.value = c.bind;
  keep(L.rate, c.rate);
  L.response.set(c.response);
  L.warn.hidden = c.mode === 'unicast';
  setText(L.warn, c.mode === 'broadcast' ? 'Broadcast reaches every device on that network, and Art-Net 4 no longer allows it: use it only for old fixtures that need it.'
    : 'Multicast reaches every sACN receiver on that network that listens to these universes.');
  L.undo.disabled = !data.undo; L.redo.disabled = !data.redo;
  if (!data.fixtures.some((f) => f.id === L.sel)) L.sel = data.fixtures.length ? data.fixtures[0].id : null;
  L.tiles = new Map();
  L.list.replaceChildren(...data.fixtures.map((f) => {
    const wide = f.type === 'strip' || f.type === 'matrix';
    const face = wide ? h('canvas', { class: 'lt-pixels', width: f.type === 'strip' ? f.pixels : f.width, height: f.type === 'strip' ? 1 : f.height }) : h('i', { class: 'lt-lamp' });
    const dmx = h('span', { class: 'lt-dmx' });
    const t = h('button', { type: 'button', class: 'lt-tile' + (wide ? ' wide' : '') + (f.id === L.sel ? ' sel' : ''), 'aria-pressed': String(f.id === L.sel), title: f.name + ': tap to change it.', 'data-fixture': f.id,
      onclick: () => { L.sel = f.id; drawPatch(); } }, face, h('b', { text: f.name }), h('span', { class: 'lt-where', text: where(f) }), dmx);
    L.tiles.set(f.id, { f, face, dmx });
    return t;
  }));
  L.empty.hidden = data.fixtures.length > 0;
  // the editor is rebuilt after a change, but never under a finger on a slider or half-typed text: that waits for the release
  const f = data.fixtures.find((x) => x.id === L.sel) || null, key = JSON.stringify(f);
  const at = document.activeElement, mine = L.edit.contains(at);
  if (key !== L.editKey && !(mine && (isDirty(at) || at.matches(':active')))) {
    L.editKey = key;
    L.edit.replaceChildren(...(f ? editor(f) : []).flat(9).filter(Boolean));
    const same = mine && [...L.edit.querySelectorAll('[aria-label]')].find((x) => x.getAttribute('aria-label') === at.getAttribute('aria-label'));
    if (same) same.focus();                    // the hand stays where it was (Tab, arrow keys on a slider)
  }
  drawInput();
}

function editor(f) {
  const edit = (more) => lights('edit', Object.assign({ id: f.id }, more));
  const slide = (label, key, lo, hi, format, tip) => { const s = plainSlider({ label, lo, hi, step: 0.01, value: f[key], format, onInput: (v) => { clearTimeout(L.slideT); L.slideT = setTimeout(() => edit({ [key]: v }), 120); } }); s.input.title = tip; return s.el; };
  const pct = (v) => Math.round(v * 100) + '%';
  const pixels = f.type === 'strip' || f.type === 'matrix', strip = f.type === 'strip';
  const spots = strip ? LINES : AREAS, now = f.area.join(',');
  const known = spots.some(([v]) => v === now);
  const spot = choice(strip ? 'Line' : 'Area', strip ? 'The line in the picture this strip lies on.' : 'The part of the picture this fixture follows.', [...spots, ['own', 'My own place']], known ? now : 'own',
    (v) => { if (v !== 'own') edit({ area: v.split(',').map(Number) }); });
  const corner = ['Left', 'Top', 'Right', 'Bottom'], ends = ['Start across', 'Start down', 'End across', 'End down'];
  const edges = f.area.map((v, i) => lab((strip ? ends : corner)[i], field((strip ? ends : corner)[i] + ' (%)', 'In percent of the picture, from its left and top edge.', { type: 'number', min: 0, max: 100, step: 'any', value: +(v * 100).toFixed(1) },
    (n) => edit({ area: f.area.map((o, k) => (k === i ? n / 100 : o)) }))));
  const same = (a, b) => !!a && !!b && a.kind === b.kind && ['source', 'index', 'rate_beats'].every((k) => b[k] === undefined || a[k] === b[k]);
  const move = f.by ? (MOVES.find((m) => same(f.by, m[2])) || ['own'])[0] : '';
  const depth = f.by ? f.by.depth : 0.5;
  const moves = choice('Brightness moves with', 'What makes this fixture brighter and darker, on top of its colour.', [...MOVES.map(([v, t]) => [v, t]), ...(move === 'own' ? [['own', 'Its own setting']] : [])], move,
    (v) => { const m = MOVES.find((x) => x[0] === v); if (m) edit({ by: m[2] ? Object.assign({ mode: 'scale', depth: 0.5 }, m[2]) : null }); });
  const strobes = f.type === 'par' || (f.channels || []).some((c) => c.startsWith('strobe'));
  const num = (label, key, lo, hi, tip) => lab(label, field(label, tip, { type: 'number', min: lo, max: hi, step: 1, value: f[key] }, (n) => edit({ [key]: n })));
  return [
    h('div', { class: 'setup-line' }, lab('Name', field('Fixture name', 'What you call this fixture.', { type: 'text', maxlength: 40, value: f.name }, (v) => { if (v) edit({ name: v }); })),
      num('Universe', 'universe', 0, 63999, 'The universe this fixture listens to. Art-Net counts 0 to 32767 (0 is not advised), sACN 1 to 63999.'),
      num('Channel', 'address', 1, 512, 'The first DMX channel, as set on the fixture (1 to 512).'),
      strip ? num('Pixels', 'pixels', 1, 2048, 'How many pixels the strip has. A long strip runs on into the next universe.') : null,
      f.type === 'matrix' ? [num('Across', 'width', 1, 256, 'Pixels across.'), num('Down', 'height', 1, 256, 'Pixels down.')] : null,
      pixels ? lab('Order', choice('Colour order', 'The order the pixels take their colours in.', [['rgb', 'RGB'], ['grb', 'GRB'], ['rgbw', 'RGBW']], f.order, (v) => edit({ order: v })).el) : null,
      f.type === 'matrix' ? lab('Wiring', choice('Wiring', 'How the rows are wired.', [['false', 'Every row left to right'], ['true', 'Back and forth']], String(f.serpentine), (v) => edit({ serpentine: v === 'true' })).el) : null,
      btn('Remove', tapOnce(() => lights('remove', { id: f.id })), 'danger', { title: 'Take this fixture out of the patch (Undo brings it back).' })),
    f.type === 'custom' ? h('div', { class: 'setup-line' }, lab('Channels', field('Channels', 'In order, with commas: dimmer, red, green, blue, white, strobe; add 16 for a coarse and fine pair (dimmer16); fixed:255 for a value that never changes.',
      { type: 'text', class: 'txt lt-channels', value: f.channels.join(', ') }, (v) => edit({ channels: v.split(',').map((x) => x.trim()).filter(Boolean) })))) : null,
    h('div', { class: 'setup-line' },
      lab('Colour from', choice('Colour from', 'What gives this fixture its colour.', [['average', 'The picture: average'], ['dominant', 'The picture: strongest colour'], ['colour', 'One colour']], f.follow === 'colour' ? 'colour' : f.pick,
        (v) => edit(v === 'colour' ? { follow: 'colour' } : { follow: 'picture', pick: v })).el),
      f.follow === 'colour' ? lab('Colour', field('Colour', 'The colour this fixture shows.', { type: 'color', class: 'lt-colour', value: f.colour }, (v) => edit({ colour: v }))) : [lab(strip ? 'Line' : 'Area', spot.el), known ? null : edges]),
    h('div', { class: 'lt-sliders' }, slide('Level', 'level', 0, 1, pct, 'Level: this fixture\'s own fader.'),
      f.follow === 'picture' ? slide('Boost', 'gain', 0.1, 8, (v) => v.toFixed(1) + 'x', 'Boost: makes the colours taken from a dark picture brighter.') : null,
      f.follow === 'picture' ? slide('Vivid', 'vivid', 0, 1, pct, 'Vivid: stronger colours than the picture has. 0: as they are.') : null,
      (() => { const s = plainSlider({ label: 'Smoothing', lo: 0, hi: 5, step: 0.05, value: f.smooth_ms / 1000, format: (v) => v.toFixed(2) + ' s', onInput: (v) => { clearTimeout(L.slideT); L.slideT = setTimeout(() => edit({ smooth_ms: Math.round(v * 1000) }), 120); } }); s.input.title = 'Smoothing: how long a colour change takes. Longer is calmer.'; return s.el; })()),
    h('div', { class: 'setup-line' }, lab('Brightness moves with', moves.el),
      f.by && f.by.mode === 'scale' ? lab('How much (%)', field('How much', '0: not at all. 100: dark when the sound is silent.', { type: 'number', min: 0, max: 100, step: 1, value: Math.round(depth * 100) }, (n) => edit({ by: Object.assign({}, f.by, { depth: n / 100 }) }))) : null,
      strobes ? lab('Strobe (%)', field('Strobe', 'The strobe channel\'s value. 0 (as it starts): no strobe. It also stays at 0 while the flash limiter is on.', { type: 'number', min: 0, max: 100, step: 1, value: Math.round(f.strobe * 100) }, (n) => edit({ strobe: n / 100 }))) : null),
  ];
}

// ---------------------------------------------------------------- a desk's input
function drawInput() {
  const i = L.data.input;
  L.inHost.el.replaceChildren(...[...new Set(['127.0.0.1', ...L.data.interfaces, '0.0.0.0', i.host])].map((a) => h('option', { value: a, text: a === '127.0.0.1' ? 'This computer only' : a === '0.0.0.0' ? 'Every network' : a })));
  L.inHost.el.value = i.host;
  keep(L.inUni, i.universe);
  L.inWarn.hidden = i.host === '127.0.0.1';
  const key = JSON.stringify(i.maps);
  if (key === L.mapKey) return;
  L.mapKey = key;
  const put = (k, more) => lights('input', { maps: i.maps.map((m, j) => (j === k ? Object.assign({}, m, more) : m)) });
  L.maps.replaceChildren(...i.maps.map((m, k) => h('div', { class: 'setup-line' },
    lab('Channel', field('Desk channel ' + (k + 1), 'The desk\'s channel (1 to 512).', { type: 'number', min: 1, max: 512, step: 1, value: m.channel }, (n) => put(k, { channel: n }))),
    lab('moves', choice('Desk target ' + (k + 1), 'What it moves. Buttons act when the channel passes half way.', INPUTS.some(([v]) => v === m.to) ? INPUTS : [...INPUTS, [m.to, m.to]], m.to, (v) => put(k, { to: v })).el),
    btn('Remove', tapOnce(() => lights('input', { maps: i.maps.filter((_, j) => j !== k) })), '', { 'aria-label': 'Remove desk channel ' + (k + 1), title: 'Forget this channel.' }))));
}

// ---------------------------------------------------------------- the preview
function drawPreview(p) {
  for (const s of p.fixtures) {
    const t = L.tiles && L.tiles.get(s.id);
    if (!t) continue;
    if (t.face.tagName === 'CANVAS') {
      const w = t.face.width, n = w * t.face.height;
      if (s.rgb.length !== n * 6) continue;
      const img = new ImageData(w, t.face.height), snake = t.f.serpentine;
      for (let i = 0; i < n; i++) {
        const y = Math.floor(i / w), x = i % w, at = 4 * (y * w + (snake && y % 2 ? w - 1 - x : x)), v = parseInt(s.rgb.substr(i * 6, 6), 16);
        img.data[at] = v >> 16; img.data[at + 1] = (v >> 8) & 255; img.data[at + 2] = v & 255; img.data[at + 3] = 255;
      }
      t.face.getContext('2d').putImageData(img, 0, 0);
    } else {
      t.face.style.setProperty('--lamp', '#' + s.rgb);
      setText(t.dmx, s.dmx.join(' '));
    }
  }
}
function tick(card) {
  if (L !== card) return;
  const again = () => setTimeout(() => tick(card), PREVIEW_MS);
  if (document.hidden) { again(); return; }
  getJson('/api/lights/preview').then((p) => { if (L === card) drawPreview(p); }).catch(() => {}).finally(again);
}

addSetupCard({
  order: 2.5,
  build() {
    L = { data: null, rev: null, sel: null, tiles: new Map(), masterAt: -1e9 };
    L.on = toggle('Send to the lights', 'Send to the lights: off until you switch it on. Switching it off, and closing Stage, sends a blackout first.', () => lights('set', { enabled: !pressed(L.on) }), 'lights.on');
    L.dark = h('button', { type: 'button', class: 'btn danger lt-dark', 'aria-label': 'Lights blackout', 'aria-pressed': 'false', title: 'Lights blackout: every fixture dark at once; the picture goes on. BLACKOUT darkens both.', 'data-ui': 'lights.blackout', onclick: () => lights('blackout', { on: !pressed(L.dark) }) });
    L.master = plainSlider({ label: 'Lights master', lo: 0, hi: 1, step: 0.01, value: 1, format: (v) => Math.round(v * 100) + '%', onInput: (v) => sender.sendCoalesced('lights:master', { cmd: 'lights', op: 'set', master: v }) });
    L.protocol = choice('Protocol', 'What your lights or your DMX interface understand.', [['artnet', 'Art-Net'], ['sacn', 'sACN (E1.31)']], 'artnet', (v) => lights('set', { protocol: v }));
    L.mode = choice('Send to', 'One address is the right choice for nearly every set-up.', [['unicast', 'One address']], 'unicast', (v) => lights('set', { mode: v }));
    L.host = field('Light address', 'The address of your light, node or DMX interface, such as 192.168.1.50.', { type: 'text', maxlength: 15 }, (v) => { if (v && L.data) lights('set', { [L.data.config.mode === 'broadcast' ? 'broadcast' : 'host']: v }); });
    L.hostLab = lab('Address', L.host);
    L.bind = choice('Network', 'Which of this computer\'s networks the lights are on.', [['', 'Chosen by the system']], '', (v) => lights('set', { bind: v }));
    L.rate = field('Times a second', 'How often the lights are worked out and sent, 1 to 40 times a second.', { type: 'number', min: 1, max: 40, step: 1 }, (n) => lights('set', { rate: n }));
    L.response = choice('Fixture dimming', 'If dark colours look too bright, or fades jump at the bottom, try the other one.', [['linear', 'Linear (LED strips, most pars)'], ['curved', 'The fixture has its own curve']], 'linear', (v) => lights('set', { response: v }));
    L.warn = h('p', { class: 'osc-warn', role: 'alert', hidden: true });
    L.status = h('p', { class: 'dim', role: 'status', 'data-ui': 'lights.status' });
    L.type = choice('Fixture type', 'What kind of light to add.', [['rgb', 'RGB par'], ['rgbw', 'RGBW par'], ['par', 'RGB par with dimmer and strobe'], ['dimmer', 'Dimmer'], ['strip', 'LED strip'], ['matrix', 'LED matrix'], ['custom', 'My own channels']], 'rgb', () => {});
    L.count = h('input', { type: 'number', class: 'num', min: 1, max: 32, step: 1, value: 1, 'aria-label': 'How many', title: 'How many to add. Several share the picture from left to right.' });
    const add = btn('Add', tapOnce(() => {
      const type = L.type.el.value, n = Math.min(32, Math.max(1, Math.floor(Number(L.count.value)) || 1));
      lights('add', Object.assign({ type }, n > 1 ? { count: n } : {}, type === 'custom' ? { channels: ['dimmer'] } : {}));
      L.count.value = 1;
    }, 400), 'primary', { 'aria-label': 'Add fixture', title: 'Add it at the next free channels.' });
    L.undo = btn('Undo', () => lights('undo'), '', { 'aria-label': 'Undo patch change', title: 'Take back the last change of the patch.' });
    L.redo = btn('Redo', () => lights('redo'), '', { 'aria-label': 'Redo patch change', title: 'Do it again.' });
    L.list = h('div', { class: 'lt-list', 'data-ui': 'lights.preview' });
    L.empty = h('p', { class: 'dim', text: 'No fixtures yet. Add one: the preview below shows what it would do, with no lights connected and nothing sent.' });
    L.edit = h('div', { class: 'lt-edit' });
    for (const ev of ['pointerup', 'focusout']) L.edit.addEventListener(ev, () => setTimeout(() => { if (L && L.data) drawPatch(); }, 300));
    L.inOn = toggle('Art-Net input', 'Art-Net input: let a lighting desk move Stage\'s faders. A channel acts only once it moves.', () => lights('input', { enabled: !pressed(L.inOn) }), 'lights.input');
    L.inHost = choice('Desk network', 'Where the desk may send from.', [['127.0.0.1', 'This computer only']], '127.0.0.1', (v) => lights('input', { host: v }));
    L.inUni = field('Desk universe', 'The Art-Net universe the desk sends (0 to 32767).', { type: 'number', min: 0, max: 32767, step: 1 }, (n) => lights('input', { universe: n }));
    L.inWarn = h('p', { class: 'osc-warn', role: 'alert', hidden: true, text: 'Anyone on that network can then move the channels below.' });
    L.inStats = h('p', { class: 'dim' });
    L.maps = h('div', { class: 'lt-maps' });
    const addMap = btn('Add channel', tapOnce(() => { if (L.data) { const m = L.data.input.maps; lights('input', { maps: [...m, { channel: Math.min(512, m.reduce((a, x) => Math.max(a, x.channel), 0) + 1), to: 'comp/master' }] }); } }, 400), '', { title: 'Let one more channel of the desk move something.' });
    const el = h('section', { class: 'setup-card wide', 'aria-label': 'Lights' }, h('h3', { text: 'Lights (DMX over Art-Net or sACN)' }),
      h('div', { class: 'setup-line' }, L.on, h('strong', { text: 'Send to the lights' }), L.dark, h('div', { class: 'lt-master' }, L.master.el)),
      h('div', { class: 'setup-line' }, lab('Protocol', L.protocol.el), lab('Send to', L.mode.el), L.hostLab, lab('Network', L.bind.el), lab('Times a second', L.rate), lab('Dimming', L.response.el)),
      L.warn, L.status,
      h('div', { class: 'setup-line' }, lab('Add', L.type.el), lab('How many', L.count), add, L.undo, L.redo),
      L.empty, L.list, L.edit,
      h('details', { class: 'lt-input' }, h('summary', { text: 'A lighting desk drives Stage (Art-Net input)', title: 'Show the Art-Net input settings.' }),
        h('div', { class: 'setup-line' }, L.inOn, lab('Listen on', L.inHost.el), lab('Universe', L.inUni), addMap), L.inWarn, L.maps, L.inStats),
      h('p', { class: 'dim', text: 'The preview works with no lights connected. The patch belongs to the venue and is kept for the next start. BLACKOUT, FREEZE and the master act on the lights too.' }));
    tick(L);
    return el;
  },
  paint(live) {
    if (!L) return;
    const p = live.lights && typeof live.lights === 'object' ? live.lights : null;
    for (const b of [L.on, L.dark, L.inOn]) b.disabled = !p;
    if (!p) { press(L.on, false); setText(L.dark, 'BLACKOUT LIGHTS'); setText(L.status, 'This Stage has no lighting output.'); return; }
    press(L.on, p.on); press(L.dark, p.blackout, 'LIGHTS ARE DARK', 'BLACKOUT LIGHTS'); press(L.inOn, p.input.enabled);
    L.master.set(p.master);
    if (p.rev !== L.rev) load();
    setText(L.status, p.error ? 'Problem: ' + p.error + '.' : !p.on ? 'Off: nothing is sent.' : !p.fixtures ? 'On, but no fixture is patched yet: nothing is sent.'
      : 'Sending to ' + (p.mode === 'unicast' ? p.host : 'everyone (' + p.mode + ')') + '. Packets sent: ' + p.sent + '. A light never answers, so check it by eye.');
    const i = p.input;
    setText(L.inStats, !i.enabled ? 'Off.' : i.error ? 'Problem: ' + i.error + '.' : 'Listening. Received ' + i.received + ', dropped ' + i.dropped + (i.source ? '. From ' + i.source : '') + '.');
  },
  closed() { L = null; },
});
