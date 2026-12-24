// Automatic mapping in the Mapping view: a webcam scan in guided steps (stage/mapping/automap.py; the command is `automap`).
// It is an extra. The card in the side column only opens this page; mapping by hand never passes through here. Nothing starts
// until the box about flashing light and the webcam is ticked and a button is pressed, and nothing is applied until "Put into
// the mapping". The engine does the work: this page shows GET /api/automap and sends commands.
import { h, btn, clamp } from './ui.js';
import { cmd, getJson, getBlob } from './api.js';
import { M, round } from './mapping_state.js';
import { photoBlock, photoNote } from './mapping_photo.js';

const SVGNS = 'http://www.w3.org/2000/svg';
const COLOURS = ['#ff40b3', '#1ad9ff', '#ffcc1a', '#59ff59', '#a666ff', '#ff7326', '#338cff', '#d9ff33', '#ff4d4d', '#33ffbf', '#ff8ce6', '#bfbfbf'];
const FILL_WORDS = { straight: 'Straight for the webcam\'s place', face: 'Corner to corner', shape: 'Straight, cut to its outline' };
const CHOICE_WORDS = { keep: 'Keep mine', new: 'Take the new one', both: 'New one, with my changes' };
const TRUST_WORDS = { good: 'Good', fair: 'Fair', poor: 'Poor' };
const STEPS = ['Get ready', 'Scan', 'Choose', 'Done'];
const el = {};
const A = { open: false, data: null, rev: -1, busy: false, agreed: false, camera: null, photo: null, photoOf: '', pics: [], picsOf: '', room: null, roomOf: '', view: 0, pick: 0, drag: null, sig: '', applied: false };
const send = (op, more) => cmd(Object.assign({ cmd: 'automap', op }, more || {}));
const sv = (tag, attrs) => { const e = document.createElementNS(SVGNS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v)); return e; };

// ---------------------------------------------------------------- the card in the side column
export function autoCard() {
  el.open = btn('Open', () => autoOpen(true), '', { title: 'Open the page for automatic mapping. Nothing starts yet.' });
  el.note = h('p', { class: 'dim hint', role: 'status', text: '' });
  return h('section', { class: 'mcard', 'aria-label': 'Automatic mapping' }, h('h3', { class: 'mcard-h', text: 'Automatic mapping' }),
    h('p', { class: 'dim hint', text: 'Optional. A webcam looks at the wall, finds the things on it and suggests a surface for each. You can change them by hand afterwards.' }), el.note, h('div', { class: 'row-inline' }, el.open));
}

export function autoPage() {
  el.page = h('div', { class: 'auto', hidden: true, role: 'region', 'aria-label': 'Automatic mapping, step by step' });
  el.steps = h('ol', { class: 'auto-steps' }, STEPS.map((t, i) => h('li', { text: (i + 1) + ' ' + t })));
  el.main = h('div', { class: 'auto-main' });
  el.page.append(h('div', { class: 'auto-head' }, el.steps, btn('Back to mapping by hand', () => autoOpen(false), '', { title: 'Close this page. A finished scan stays until you throw it away.' })), el.main);
  return el.page;
}

export const autoIsOpen = () => A.open;
export function autoOpen(on) {
  A.open = on;
  A.agreed = false;
  A.applied = false;
  A.sig = '';
  if (on) { fetchAuto(true); if (!A.data || A.data.cameras === null) send('cameras'); } else if (A.data && A.data.preview) send('preview', { on: false });
  el.page.hidden = !on;
  el.page.parentElement.classList.toggle('auto-on', on);
  paint();
}

// ---------------------------------------------------------------- keeping in step with the engine
export function autoLive() {
  const a = M.live && M.live.auto;
  if (!a) return;
  el.note.textContent = a.running ? 'Working...' : a.phase === 'review' ? 'A finished scan is waiting for you.' : '';
  if (a.rev !== A.rev && (A.open || A.rev < 0)) fetchAuto();
}

async function fetchAuto(force) {
  if (A.busy) return;
  A.busy = true;
  try {
    const r = await getJson('/api/automap' + (force || A.rev < 0 ? '' : '?rev=' + A.rev));
    if (!r.unchanged) {
      if (A.data && A.data.phase === 'review' && r.phase === 'idle' && /mapping|kept/.test(r.words)) A.applied = true;
      if (r.running) A.applied = false;
      A.data = r; A.rev = r.rev;
      if (r.scan && r.scan !== A.photoOf && r.photo) loadPhoto(r.scan);
      loadPics(r); loadRoom(r); loadGone(r);
      paint();
    }
  } catch { /* the next live packet asks again */ } finally { A.busy = false; }
}

async function loadPhoto(scan) {
  const b = await getBlob('/api/automap/photo.jpg').catch(() => null);
  if (!b) return;
  if (A.photo) URL.revokeObjectURL(A.photo);
  A.photo = URL.createObjectURL(b); A.photoOf = scan; A.sig = '';
  paint();
}

// The photos from other places, one object URL each.
async function loadPics(d) {
  const want = (d.photos || []).map((p) => p.name).join();
  if (want === A.picsOf) return;
  A.picsOf = want;
  const got = await Promise.all((d.photos || []).map((_, i) => getBlob('/api/automap/photo.jpg?i=' + (i + 1)).catch(() => null)));
  for (const u of A.pics) if (u) URL.revokeObjectURL(u);
  A.pics = got.map((b) => (b ? URL.createObjectURL(b) : null)); A.sig = '';
  paint();
}

// What no scan has seen yet, in red, as the projector sees the room.
async function loadGone(d) {
  const want = d.places ? d.places.id + ':' + d.places.places : '';
  if (want === (A.goneOf || '')) return;
  A.goneOf = want;
  const b = want ? await getBlob('/api/automap/photo.jpg?i=unseen').catch(() => null) : null;
  if (A.goneOf !== want) return;
  if (A.gone) URL.revokeObjectURL(A.gone);
  A.gone = b ? URL.createObjectURL(b) : null; A.sig = '';
  paint();
}

// The whole room as the projector sees it, from several scans (view -1).
async function loadRoom(d) {
  const want = d.room ? JSON.stringify(d.room) + d.scan : '';
  if (want === A.roomOf) return;
  A.roomOf = want;
  const b = want ? await getBlob('/api/automap/photo.jpg?i=room').catch(() => null) : null;
  if (A.room) URL.revokeObjectURL(A.room);
  A.room = b ? URL.createObjectURL(b) : null; A.sig = '';
  paint();
}

// ---------------------------------------------------------------- the pages
function paint() {
  if (!A.open || !A.data) return;
  const d = A.data, phase = d.running && !['set', 'cameras', 'refresh', 'photo'].includes(d.running) ? 'working' : A.applied ? 'done' : d.phase === 'working' ? 'working' : d.phase;
  const step = { idle: 0, checked: 0, failed: 0, drift: 0, working: d.running === 'scan' ? 1 : 0, review: 2, done: 3 }[phase];
  [...el.steps.children].forEach((li, i) => { li.classList.toggle('on', i === step); li.classList.toggle('past', i < step); if (i === step) li.setAttribute('aria-current', 'step'); else li.removeAttribute('aria-current'); });
  if (phase === 'working') { paintWorking(d); return; }
  if (A.drag) return;
  const sig = JSON.stringify([phase, d.rev, A.pick, A.photo, A.pics, A.room, A.gone, A.view, A.agreed, photoNote()]);
  if (sig === A.sig) return;
  A.sig = sig;
  A.working = false;
  const page = { review: pageReview, drift: pageDrift, done: pageDone }[phase] || pageStart;
  el.main.replaceChildren(...page(d).filter(Boolean));
}

function paintWorking(d) {
  if (!A.working) {
    A.working = true;
    A.sig = '';
    el.what = h('h3', { text: '' });
    el.bar = h('progress', { max: 1, value: 0, 'aria-label': 'Progress' });
    el.said = h('p', { class: 'dim hint', role: 'status', text: '' });
    el.main.replaceChildren(h('div', { class: 'auto-wait' }, el.what, el.bar,
      h('p', { text: 'Stay out of the picture and leave the lights as they are. If you walk through, it waits and takes the spoiled photos again.' }), el.said,
      btn('Stop', () => send('cancel'), 'danger', { title: 'Stop now. The show comes back and nothing is changed. BLACKOUT stops it as well.' })));
  }
  el.what.textContent = d.words || 'Working';
  el.bar.value = d.progress;
  el.said.textContent = (d.said || []).slice(-1)[0] || '';
}

const again = () => { A.sig = ''; paint(); };
const para = (text, cls) => h('p', { class: cls || '', text });
// Several webcam positions, one map of the room.
function roomBlock(d) {
  const agree = h('input', { type: 'checkbox', id: 'auto-agree-more' }), r = d.room;
  const more = btn('Scan from here too', () => send('scan', Object.assign({ agree: true, more: true }, A.camera !== null ? { camera: A.camera } : null)), '', { title: 'Keeps the scan you have and adds one from where the webcam stands now.', disabled: true });
  const p = d.places, last = p && p.unsure > 0 ? btn('Did the projector stand still?', () => send('settle', Object.assign({ agree: true }, A.camera !== null ? { camera: A.camera } : null)), '', { title: 'Put the laptop back to about where it stood first. Three still pictures, a few seconds: they show whether the projector was moved between the scans.', disabled: true }) : null;
  agree.addEventListener('change', () => { more.disabled = !agree.checked; if (last) last.disabled = !agree.checked; });
  return h('details', { class: 'auto-more', open: '' }, h('summary', { text: 'The whole room (' + d.scans + ' scan' + (d.scans === 1 ? '' : 's') + ')' }),
    h('p', { text: 'For a room with walls, a ceiling and things in it. Scan, move only the webcam to the other side, scan again. Two or three places are enough. Then put them together: walls end in clean corners, and leaves and other things are found by their shadows.' }),
    p ? h('p', { class: 'auto-say', role: 'status', 'data-ui': 'auto.places', text: p.words }) : null,
    p && p.missing > 0.004 && A.gone ? h('figure', { class: 'auto-gone' }, h('img', { src: A.gone, alt: 'The room as the projector sees it. Red stripes: what no scan has seen yet, ' + (p.missing * 100).toFixed(0) + '% of the picture.' }),
      h('figcaption', { class: 'dim', text: 'Red: not seen yet, ' + (p.missing * 100).toFixed(0) + '%. ' + (p.hint || '') })) : null,
    p && p.missing > 0.004 ? h('div', { class: 'row-inline' }, btn(d.red ? 'Take the red down' : 'Show it on the wall', () => send('unseen', { on: !d.red }), 'toggle' + (d.red ? ' on' : ''), { 'aria-pressed': String(!!d.red), title: 'Still red light on the wall where no scan has seen anything yet. It stands still and replaces the show until you take it down.' })) : null,
    p && p.still ? h('p', { class: p.moved ? 'auto-bad' : p.unsure ? 'auto-fix' : 'auto-say', text: p.still }) : null,
    h('label', { class: 'auto-agree', for: 'auto-agree-more' }, agree, h('span', { text: 'The warning above still holds: no one here is sensitive to flashing light or stripes, and the webcam may take pictures.' })),
    h('div', { class: 'row-inline' }, more, last, btn('Put the room together', () => send('room'), d.scans > 1 && !(p && p.worth) ? 'primary' : '', { title: 'Uses the kept scans; no pattern is shown. It takes a minute or two and changes nothing until you accept.' })),
    r && r.unseen > 0.002 ? h('p', { class: 'auto-fix', text: 'Red in the picture: ' + (r.unseen * 100).toFixed(1) + '% that no scan has seen. It is treated as wall. A scan from the other side of what stands there would settle it.' }) : null);
}
const kinds = { ok: 'OK', warn: 'Look', fail: 'Fix' };

function pageStart(d) {
  const out = [], go = (op) => () => send(op, Object.assign({ agree: true }, A.camera !== null ? { camera: A.camera } : null));
  if (d.words) out.push(para(d.words, d.phase === 'failed' ? 'auto-bad' : 'auto-say'));
  if (d.phase === 'checked') {
    out.push(h('ul', { class: 'auto-findings' }, d.findings.map((f) => h('li', { class: f.state }, h('b', { text: kinds[f.state] + '  ' + f.name + ': ' }), f.seen + (f.fix ? '. ' : ''), f.fix ? h('span', { class: 'auto-fix', text: f.fix }) : null))));
  } else if (d.phase !== 'failed') {
    out.push(h('ol', { class: 'auto-todo' },
      h('li', { text: 'Put the projector where it will stay. In its own menu switch keystone and digital zoom off.' }),
      h('li', { text: 'Put the webcam to the side of it, at least 25 cm for every metre to the wall, so that it sees the whole picture. Fix it so that it cannot move.' }),
      h('li', { text: 'Lights off, curtains closed, and Stage\'s output full screen on the projector.' })));
  }
  if (d.cameras && d.cameras.length > 1) {
    const s = h('select', { class: 'sel', 'aria-label': 'Webcam', title: 'Which camera looks at the wall.' }, h('option', { value: '', text: 'Choose by itself' }), d.cameras.map((n, i) => h('option', { value: String(i), text: n })));
    s.value = A.camera === null ? '' : String(A.camera);
    s.addEventListener('change', () => { A.camera = s.value === '' ? null : Number(s.value); });
    out.push(h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Webcam' }), s));
  } else if (d.cameras && !d.cameras.length) out.push(para('No webcam was found. Plug one in and open this page again. You can map by hand without one.', 'auto-bad'));
  const box = h('input', { type: 'checkbox', id: 'auto-agree' });
  box.checked = A.agreed;
  box.addEventListener('change', () => { A.agreed = box.checked; for (const b of starts) b.disabled = !A.agreed; });
  out.push(h('div', { class: 'auto-warn' },
    para('The projector will show black and white stripes for about a minute instead of your show. They fade slowly, at most two changes a second, but they are strong. Do not start if anyone who is sensitive to flashing light or to stripes can see them.'),
    para('The webcam takes pictures of whatever is in front of it. They stay on this computer. No sound is recorded.'),
    h('label', { class: 'auto-agree', for: 'auto-agree' }, box, h('span', { text: 'Nobody here is sensitive to that, and the webcam may take pictures.' }))));
  const starts = [btn('Check the room', go('check'), '', { title: 'About a minute. Says what to put right before a scan.' }), btn('Scan the wall', go('scan'), 'primary', { title: 'About a minute. Ends with suggestions; nothing is changed yet.' })];
  if (d.have_scan) starts.push(btn('Has anything moved?', go('drift'), '', { title: 'A few seconds. Compares the wall with the last scan.' }));
  for (const b of starts) b.disabled = !A.agreed;
  out.push(h('div', { class: 'row-inline' }, starts), d.scans ? roomBlock(d) : null, photoBlock(d, again));
  return out;
}

function pageDrift(d) {
  const r = d.drift || {};
  return [para(d.words, r.moved ? 'auto-bad' : 'auto-say'),
    h('div', { class: 'row-inline' }, r.turn ? btn('Put the picture back', () => send('put_back'), 'primary', { title: 'Move every surface, also those you made by hand, back onto its place on the wall. Undo mapping takes it back.' }) : null,
      btn(r.moved ? 'Leave it as it is' : 'Good', () => send('discard'), '', { title: 'Change nothing.' }))];
}

function pageDone(d) {
  return [para(d.words, 'auto-say'), para('They are ordinary surfaces now: drag their corners and points, change their pictures, or remove them. A later scan will ask before it touches one you have changed.'),
    h('div', { class: 'row-inline' }, btn('Show the mapping', () => autoOpen(false), 'primary'), btn('Undo mapping', () => { cmd({ cmd: 'surf', op: 'undo' }); autoOpen(false); }, '', { title: 'Take the result back in one step.' }))];
}

// ---------------------------------------------------------------- choosing among the proposals
function pageReview(d) {
  A.pick = clamp(A.pick, 0, d.proposals.length - 1);
  const chosen = d.proposals.filter((p) => p.use && p.choice !== 'keep').length;
  const list = h('div', { class: 'auto-list', role: 'list' }, d.proposals.map((p, i) => row(p, i, d)));
  const photo = h('div', { class: 'auto-photo' });
  const seen = d.proposals[A.pick].view || 0;
  if (A.pickSeen !== A.pick) { A.view = seen; A.pickSeen = A.pick; }          // the photo in which the chosen thing was found
  if (A.view > (d.photos || []).length || (A.view < 0 && !d.room)) A.view = 0;
  if (A.view === 0 && !d.photo && (d.photos || []).length) A.view = 1;
  drawPhoto(photo, d);
  const tabs = d.room || ((d.photos || []).length && (d.photo || d.photos.length > 1)) ? h('div', { class: 'row-inline auto-tabs', role: 'group', 'aria-label': 'Which photo' },
    [d.room ? [-1, 'The room, from the projector'] : null, d.photo ? [0, 'Webcam'] : null, ...d.photos.map((p, i) => [i + 1, p.title])].filter(Boolean).map(([v, t]) => btn(t, () => { A.view = v; again(); }, 'toggle' + (A.view === v ? ' on' : ''), { 'aria-pressed': String(A.view === v) }))) : null;
  return [para(d.words || 'Choose what to keep. Tap a thing in the photo to pick it, and drag the points of its outline.', 'auto-say'),
    tabs, h('div', { class: 'auto-review' }, photo, list),
    para(d.lens, 'dim hint'),
    h('div', { class: 'row-inline' },
      btn(chosen ? 'Put ' + chosen + ' into the mapping' : 'Finish', () => send('apply'), 'primary', { title: 'The chosen ones become ordinary surfaces. One step of Undo mapping takes them back.' }),
      btn(d.preview ? 'Stop showing them' : 'Show them on the wall', () => send('preview', { on: !d.preview }), 'toggle' + (d.preview ? ' on' : ''), { 'aria-pressed': String(!!d.preview), title: 'Draw the chosen ones on the wall instead of the show, in their colours, to see whether they fit.' }),
      btn('Throw away', () => send('discard'), '', { title: 'Forget these suggestions. The mapping stays as it is.' })),
    roomBlock(d), photoBlock(d, again)];
}

const pickBox = (label, words, value, fn, title) => {
  const s = h('select', { class: 'sel', 'aria-label': label, title }, words.map(([v, t]) => h('option', { value: v, text: t })));
  s.value = value;
  s.addEventListener('change', () => fn(s.value));
  return h('label', { class: 'fld' }, h('span', { class: 'clabel', text: label }), s);
};

function row(p, i, d) {
  const on = i === A.pick, name = h('input', { type: 'text', class: 'txt', maxlength: 40, value: p.name, 'aria-label': 'Name of ' + p.name });
  name.addEventListener('change', () => { if (name.value.trim()) send('set', { i, name: name.value.trim() }); });
  const use = btn(p.use ? 'Use' : 'Leave out', () => send('set', { i, use: !p.use }), 'toggle' + (p.use ? ' on' : ''), { 'aria-pressed': String(p.use), 'aria-label': 'Use ' + p.name, title: p.use ? 'This one will be used. Tap to leave it out.' : 'This one is left out. Tap to use it.' });
  const head = h('div', { class: 'auto-row-h' }, h('button', { type: 'button', class: 'auto-pick', 'aria-pressed': String(on), 'data-i': i, title: 'Show its details and the points of its outline.' },
    h('i', { class: 'swatch', style: 'background:' + COLOURS[(p.key - 1) % COLOURS.length] }), h('b', { text: p.name }), h('small', { class: 'auto-trust ' + p.trust, text: TRUST_WORDS[p.trust] })), use);
  head.firstChild.addEventListener('click', () => { A.pick = i; A.sig = ''; paint(); });
  const kids = [head];
  if (p.trust !== 'good') kids.push(para(p.words, 'auto-fix'));
  if (p.maybe) kids.push(h('div', { class: 'row-inline', role: 'group', 'aria-label': 'Is this ' + p.maybe.name + '?' }, h('b', { text: 'Is this "' + p.maybe.name + '"?' }), btn('Yes', () => send('set', { i, same: true }), '', { title: 'It gets the name and the look of the one you have, and its new place.' }), btn('No', () => send('set', { i, same: false }), '', { title: 'It is something new.' })));
  if (p.match !== undefined && p.match !== null) kids.push(pickBox('You have this one already' + (p.edited ? ', changed by hand' : ''), d.choices.map((c) => [c, CHOICE_WORDS[c]]), p.choice, (v) => send('set', { i, choice: v }),
    'Keep mine changes nothing. Take the new one replaces the shape. New one, with my changes puts what you moved on top of the new measurement.'));
  if (on && p.view === -1) {
    kids.push(h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Name' }), name), para('Take it over as it is; its points can be moved in the mapping afterwards.', 'dim hint'));
  } else if (on) {
    const four = p.outline.length === 4, grid = p.cols + 'x' + p.rows;
    const sizes = [['auto', 'Choose by itself'], ['1x1', 'Corners only'], ...[2, 3, 4, 6, 8, 12, 16].map((n) => [n + 'x' + n, n + ' x ' + n])];
    if (!sizes.some((s) => s[0] === grid)) sizes.push([grid, p.cols + ' x ' + p.rows]);
    kids.push(h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Name' }), name),
      pickBox('The picture', d.fills.filter((f) => f !== 'face' || four).map((f) => [f, FILL_WORDS[f]]), p.fill, (v) => send('set', { i, fill: v }), 'How the picture is fitted to this thing.'),
      pickBox('Grid', sizes, grid, (v) => { const n = v === 'auto' ? [null, null] : v.split('x').map(Number); send('set', { i, cols: n[0], rows: n[1] }); }, 'More cells follow a bumpy surface more closely. You can change this later too.'));
  }
  return h('div', { class: 'auto-row' + (on ? ' on' : '') + (p.use ? '' : ' off'), role: 'listitem' }, kids);
}

function drawPhoto(root, d) {
  const v = A.view, pic = v < 0 ? A.room : v ? A.pics[v - 1] : A.photo, here = d.proposals.map((p, i) => [p, i]).filter(([p]) => (p.view || 0) === v);
  const [w, hh] = (v < 0 ? d.room.size : v ? d.photos[v - 1].size : d.photo) || [1280, 720], s = sv('svg', { viewBox: '0 0 ' + w + ' ' + hh, class: 'auto-svg', role: 'img', 'aria-label': 'The webcam\'s photo with the things found' });
  if (pic) s.append(sv('image', { href: pic, width: w, height: hh }));
  const draw = [];
  here.forEach(([p, i]) => {
    const c = COLOURS[(p.key - 1) % COLOURS.length], on = i === A.pick, pts = p.outline.map((q) => q.join(',')).join(' ');
    const g = sv('polygon', { points: pts, fill: c, 'fill-opacity': !p.use ? 0.02 : on ? 0.3 : 0.14, stroke: c, 'stroke-width': on ? 4 : 2, 'stroke-dasharray': p.use ? '' : '8 6', 'data-i': i, 'vector-effect': 'non-scaling-stroke' });
    draw.push([on ? 1 : 0, g]);
    const mid = [0, 1].map((k) => p.outline.reduce((a, q) => a + q[k], 0) / p.outline.length), y = p.kind === 'wall' ? Math.max(...p.outline.map((q) => q[1])) - hh * 0.04 : mid[1];
    const t = sv('text', { x: mid[0], y, 'text-anchor': 'middle', 'font-size': hh / 24, class: 'auto-name' });
    t.textContent = p.name;
    draw.push([2, t]);
  });
  draw.sort((a, b) => a[0] - b[0]).forEach((x) => s.append(x[1]));
  // small things first: a tap on a thing that lies on the wall means the thing
  s.addEventListener('click', (e) => {
    const at = where(s, e, w, hh), hit = here.map(([p, i]) => [area(p.outline), i]).filter(([, i]) => within(at, d.proposals[i].outline)).sort((a, b) => a[0] - b[0])[0];
    if (hit && hit[1] !== A.pick && !A.moved) { A.pick = hit[1]; A.sig = ''; paint(); }
    A.moved = false;
  });
  const p = d.proposals[A.pick];
  if ((p.view || 0) === v && v >= 0) p.outline.forEach((q, k) => {
    const c = sv('circle', { cx: q[0], cy: q[1], r: hh / 55, class: 'auto-dot', 'data-k': k });
    c.addEventListener('pointerdown', (e) => { A.drag = { k, line: p.outline.map((v) => v.slice()), i: A.pick }; c.setPointerCapture(e.pointerId); e.preventDefault(); });
    c.addEventListener('pointermove', (e) => {
      if (!A.drag || A.drag.k !== k) return;
      const at = where(s, e, w, hh);
      A.drag.line[k] = [round(clamp(at[0], 0, w), 1), round(clamp(at[1], 0, hh), 1)];
      A.moved = true;
      c.setAttribute('cx', A.drag.line[k][0]); c.setAttribute('cy', A.drag.line[k][1]);
      s.querySelector('polygon[data-i="' + A.pick + '"]').setAttribute('points', A.drag.line.map((v) => v.join(',')).join(' '));
    });
    const done = () => { const g = A.drag; A.drag = null; if (g && A.moved) send('set', { i: g.i, outline: g.line }); };
    c.addEventListener('pointerup', done);
    c.addEventListener('pointercancel', () => { A.drag = null; A.sig = ''; paint(); });
    s.append(c);
  });
  root.append(s);
}
const where = (s, e, w, hh) => { const r = s.getBoundingClientRect(), k = Math.min(r.width / w, r.height / hh); return [(e.clientX - r.left - (r.width - w * k) / 2) / k, (e.clientY - r.top - (r.height - hh * k) / 2) / k]; };
const area = (q) => Math.abs(q.reduce((a, p, i) => { const n = q[(i + 1) % q.length]; return a + p[0] * n[1] - n[0] * p[1]; }, 0)) / 2;
const within = ([x, y], q) => q.reduce((on, a, i) => { const b = q[(i + 1) % q.length]; return (a[1] > y) !== (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0] ? !on : on; }, false);
