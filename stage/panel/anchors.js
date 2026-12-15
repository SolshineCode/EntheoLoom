// The Anchors sheet: three points on a 3D model (two eyes and a mouth, or a, b, c) that a 3D morph lines up with the
// next model's, so faces meet eye to eye (stage/anchors.py; DESIGN.md "Morph anchors"). Opened from the Anchors button
// on a model clip's Morph row. The picture is drawn by the Stage without the GPU (GET /api/anchor_view); a click in it
// asks the Stage for the point of the surface under it (GET /api/anchor_pick). "Place anchors with an agent" asks the
// Stage's vision agent for this one model, in the background (the shape alone when there is no agent). It is the only
// thing that starts the agent unless Stage runs with --anchor-agent on. Save writes what is marked.
import { h, btn, closePopover } from './ui.js';
import { cmd, getJson, getBlob } from './api.js';
import { S, on, pushNotice } from './state.js';

const SIDES = [['A', 'Front'], ['B', 'Right'], ['C', 'Back'], ['D', 'Left'], ['E', 'Top'], ['F', 'Bottom']];
const KINDS = {
  face: { names: ['eye_l', 'eye_r', 'mouth'], labels: ['1  Eye on the picture\'s left', '2  Eye on the picture\'s right', '3  Mouth'] },
  other: { names: ['a', 'b', 'c'], labels: ['1  Point A', '2  Point B', '3  Point C'] },
};
let overlay = null, openBtn = null;
const A = { model: '', models: [], side: 'A', kind: 'face', pts: [null, null, null], armed: 0, info: null, url: null, seq: 0, dirty: false, clicks: [null, null, null] };
const el = {};
export const anchorsOpen = () => !!overlay;

function onKey(e) {
  if (overlay && e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closeAnchors(); }
}

export function closeAnchors() {
  if (!overlay) return;
  document.removeEventListener('keydown', onKey, true);
  overlay.remove();
  overlay = null;
  if (A.url) { URL.revokeObjectURL(A.url); A.url = null; }
  if (openBtn && openBtn.isConnected) openBtn.focus();
}

const q = (o) => Object.entries(o).map(([k, v]) => k + '=' + encodeURIComponent(v)).join('&');

async function picture() {
  const seq = ++A.seq;
  const m = A.pts.filter(Boolean).length === 3 ? A.pts.map((p) => p.join(',')).join(';') : '';
  let blob = null;
  try { blob = await getBlob('/api/anchor_view?' + q({ model: A.model, side: A.side, marks: m })); } catch (err) { blob = null; }
  if (seq !== A.seq || !overlay) return;
  if (A.url) URL.revokeObjectURL(A.url);
  A.url = blob ? URL.createObjectURL(blob) : null;
  if (A.url) el.img.src = A.url; else el.img.removeAttribute('src');
  el.note.textContent = blob ? '' : 'The picture of this model could not be made.';
  dots();
}

// The marks of a set that is not complete yet are drawn here (the Stage draws the numbered ones once all three are placed).
function dots() {
  el.dots.replaceChildren(...A.clicks.map((c, i) => (c && c.side === A.side && A.pts.filter(Boolean).length < 3
    ? h('span', { class: 'anchor-dot', style: 'left:' + (c.x / 384 * 100) + '%;top:' + (c.y / 384 * 100) + '%', text: String(i + 1) }) : null)).filter(Boolean));
}

function paint() {
  if (!overlay) return;
  const k = KINDS[A.kind];
  el.rows.forEach((r, i) => {
    r.setAttribute('aria-pressed', String(A.armed === i));
    r.textContent = k.labels[i] + (A.pts[i] ? '  (placed)' : '  (click the picture)');
  });
  el.sides.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.side === A.side)));
  el.kinds.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.kind === A.kind)));
  el.save.disabled = A.pts.filter(Boolean).length !== 3 || !A.dirty;
  el.clear.disabled = !(A.info && A.info.anchored);
  const p = A.info && A.info.provenance;
  const st = (S.live && S.live.anchors) || {};
  const busy = st.busy === A.model;
  const used = st.auto_used || 0, limit = st.auto_limit || 0;
  const spent = Boolean(st.agent) && limit > 0 && used >= limit;
  el.find.disabled = busy || spent;
  el.shape.disabled = busy;
  el.more.hidden = !spent || A.sure;
  el.sure.hidden = !spent || !A.sure;
  if (!spent) A.sure = false;
  let line = A.info && A.info.anchored
    ? 'Saved: placed by ' + ({ agent: 'the vision agent', geometry: 'the shape alone', hand: 'hand' }[p && p.method] || 'hand')
      + (p && p.confidence != null ? ', confidence ' + p.confidence : '') + (p && p.date ? ', ' + p.date : '') + '.'
    : 'This model has no anchors yet.';
  if (p && p.confidence != null && p.confidence < 0.6) line += ' Check them by eye.';
  if (p && (p.notes || []).some((n) => String(n).includes('look swapped'))) line += ' The two eyes look swapped: the first point is the eye on the picture\'s left when the face looks at you. Place them again if so.';
  if (busy) line = 'Looking for the anchors of this model now...';
  el.status.textContent = line;
  el.agent.textContent = (st.agent ? 'Place anchors with an agent asks ' + st.agent + ' for this one model (a few calls, on your Claude Code sign-in).'
    : 'No vision agent was found on this machine: the button uses the shape alone, which is often wrong. Check the result.')
    + (st.auto ? ' Models that join a morph chain without anchors are placed by themselves.' : ' Nothing is placed unless you ask.')
    + (st.agent ? ' Placings with the agent this run: ' + used + ' of ' + limit + '.' : '')
    + (spent ? ' That is the limit: allow more below if you want to go on.' : '');
}

async function load() {
  A.info = null; A.pts = [null, null, null]; A.clicks = [null, null, null]; A.armed = 0; A.dirty = false;
  try { A.info = await getJson('/api/anchors?' + q({ model: A.model })); } catch (err) { A.info = null; }
  if (!overlay) return;
  if (A.info && A.info.points) {
    A.kind = 'a' in A.info.points ? 'other' : 'face';
    A.pts = KINDS[A.kind].names.map((n) => A.info.points[n] || null);
  }
  paint();
  picture();
}

async function click(e) {
  const r = el.img.getBoundingClientRect();
  if (!r.width) return;
  const x = (e.clientX - r.left) / r.width * 384, y = (e.clientY - r.top) / r.height * 384;
  let got = null;
  try { got = await getJson('/api/anchor_pick?' + q({ model: A.model, side: A.side, x: x.toFixed(1), y: y.toFixed(1) })); } catch (err) { got = null; }
  if (!overlay) return;
  if (!got || !got.ok) { pushNotice('That place is not on the model: click on the model itself.'); return; }
  A.pts[A.armed] = got.point;
  A.clicks[A.armed] = { side: A.side, x, y };
  A.dirty = true;
  const next = A.pts.findIndex((p) => !p);
  A.armed = next >= 0 ? next : (A.armed + 1) % 3;
  paint();
  picture();
}

function save() {
  const names = KINDS[A.kind].names, points = {};
  names.forEach((n, i) => { points[n] = A.pts[i]; });
  cmd({ cmd: 'anchors', model: A.model, op: 'set', points });
  A.dirty = false;
  paint();
  setTimeout(() => { if (overlay && !A.dirty) load(); }, 600);
}

export function openAnchors(model, models, opener) {
  if (overlay) closeAnchors();
  closePopover();
  openBtn = opener || null;
  A.models = [...new Set([model, ...(models || [])])];
  A.model = model; A.side = 'A'; A.clicks = [null, null, null];
  const done = btn('Done', closeAnchors, 'primary', { 'aria-label': 'Done', title: 'Close. Marks you have not saved are dropped.' });
  el.pick = h('select', { 'aria-label': 'Model', title: 'Which model of this cell\'s morph chain to place anchors on.' },
    A.models.map((m) => h('option', { value: m, text: m })));
  el.pick.addEventListener('change', () => { A.model = el.pick.value; load(); });
  el.img = h('img', { class: 'anchor-img', alt: 'The model, to click anchors on', draggable: 'false' });
  el.img.addEventListener('click', click);
  el.dots = h('div', { class: 'anchor-dots' });
  el.note = h('p', { class: 'dim' });
  el.sides = SIDES.map(([s, name]) => {
    const b = h('button', { type: 'button', class: 'btn toggle', 'data-side': s, 'aria-pressed': 'false', text: name, title: 'Look at the model from this side.' });
    b.addEventListener('click', () => { A.side = s; paint(); picture(); });
    return b;
  });
  el.kinds = [['face', 'Face or skull'], ['other', 'Something else']].map(([k, name]) => {
    const b = h('button', { type: 'button', class: 'btn toggle', 'data-kind': k, 'aria-pressed': 'false', text: name,
      title: k === 'face' ? 'Two eyes and a mouth. Two models line up when both are marked this way.' : 'Three points of your choice (wing tips and feet, the ends of a temple): A, B, C. Mark the matching places on the other model as A, B, C too.' });
    b.addEventListener('click', () => { if (A.kind !== k) { A.kind = k; A.dirty = A.pts.filter(Boolean).length === 3; paint(); } });
    return b;
  });
  el.rows = [0, 1, 2].map((i) => {
    const b = h('button', { type: 'button', class: 'btn toggle anchor-row', 'aria-pressed': 'false', title: 'Press, then click the place in the picture.' });
    b.addEventListener('click', () => { A.armed = i; paint(); });
    return b;
  });
  el.find = btn('Place anchors with an agent', () => { cmd({ cmd: 'anchors', model: A.model, op: 'place' }); pushNotice('Looking for the anchors of ' + A.model + ' in the background.'); }, '',
    { title: 'A vision agent looks at pictures of this model, marks the two eyes and the mouth, and checks its own marks; the Stage saves what it finds. It runs in the background, makes a few calls on your Claude Code sign-in, and only when you press this. Check the result here.' });
  A.sure = false;
  el.more = btn('Allow 15 more agent placings', () => { A.sure = true; paint(); el.sure.focus(); }, '',
    { title: 'The run\'s limit of placings with the vision agent is used up. Each placing makes a few calls on your Claude Code sign-in. Press, then confirm.' });
  el.sure = btn('Yes, spend the credits: allow 15 more', () => { A.sure = false; cmd({ cmd: 'anchors', op: 'more', confirm: true }); pushNotice('15 more placings with the agent are allowed for this run.'); }, 'primary',
    { title: 'Confirm: 15 more placings with the vision agent this run.' });
  el.more.hidden = true; el.sure.hidden = true;
  el.shape = btn('From the shape', () => { cmd({ cmd: 'anchors', model: A.model, op: 'find' }); pushNotice('Looking at the shape of ' + A.model + '.'); }, '',
    { title: 'Find them from the shape alone (the mirror plane, two hollows, a wide hollow below). No agent is asked. Often wrong: check it.' });
  el.save = btn('Save', save, 'primary', { title: 'Save the three marks beside the model\'s file. Morphs use them from the next change on.' });
  el.clear = btn('Remove anchors', () => { cmd({ cmd: 'anchors', model: A.model, op: 'clear' }); setTimeout(() => { if (overlay) load(); }, 600); }, '',
    { title: 'Take this model\'s anchors away: it morphs in its own pose again.' });
  el.status = h('p', { class: 'anchor-status', role: 'status' });
  el.agent = h('p', { class: 'dim' });
  const sheet = h('div', { class: 'setup-sheet anchor-sheet', role: 'dialog', 'aria-modal': 'true', 'aria-label': 'Anchors', tabindex: -1, 'data-ui': 'anchors.sheet' },
    h('div', { class: 'setup-head' }, h('h2', { text: 'Anchors' }), el.pick, done),
    h('div', { class: 'anchor-body' },
      h('div', { class: 'anchor-view' }, h('div', { class: 'anchor-frame' }, el.img, el.dots), h('div', { class: 'anchor-sides' }, el.sides), el.note),
      h('div', { class: 'anchor-side' },
        h('p', { text: 'A morph lines the next model up with this one by three points, so faces meet eye to eye. Press a point, then click its place in the picture. Turn the model with the side buttons if you cannot see it.' }),
        h('div', { class: 'anchor-kinds' }, el.kinds), el.rows, h('div', { class: 'anchor-actions' }, el.save, el.clear),
        h('div', { class: 'anchor-actions' }, el.find, el.shape), h('div', { class: 'anchor-actions' }, el.more, el.sure), el.status, el.agent)));
  overlay = h('div', { class: 'setup-overlay' }, sheet);
  overlay.addEventListener('pointerdown', (e) => { if (e.target === overlay) closeAnchors(); });
  document.addEventListener('keydown', onKey, true);       // (on the document: a button that has just been disabled loses the focus)
  document.body.appendChild(overlay);
  sheet.focus();
  load();
}

// When the Stage has just placed (or failed to place) this model's anchors, show what it found.
let lastSig = '';
on('live', () => {
  if (!overlay) return;
  const st = (S.live && S.live.anchors) || {};
  const mine = (st.recent || []).filter((r) => r.model === A.model);
  const sig = JSON.stringify([st.busy, mine.length ? mine[mine.length - 1] : null, (st.recent || []).length]);
  if (sig === lastSig) return;
  const first = lastSig === '';
  lastSig = sig;
  const last = mine.length ? mine[mine.length - 1] : null;
  if (!first && last && st.busy !== A.model && !A.dirty) {
    if (last.status === 'failed') pushNotice('No anchors were found for ' + A.model + (last.note ? ': ' + last.note : '') + '. Place them by hand.');
    load();
  } else paint();
});
