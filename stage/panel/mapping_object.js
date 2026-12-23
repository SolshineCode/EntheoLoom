// The Mapping view's Object card: calibrating a real object for a 3D model, so the model's picture lands on the object
// itself (stage.mapping.objects; the engine command is `objcal`). The operator picks a point on the model here, a
// crosshair appears on the projector, and the arrow keys walk it onto the same point of the real object. Six points give
// a fit; ten are what the accuracy test was passed with. The engine owns the session: this card sends commands and
// draws what GET /api/mapping (`objcal`) and the live packet (`mapping.objects`) say.
import { h, btn, clamp } from './ui.js';
import { cmd, getJson, getBlob, HttpError, TOKEN } from './api.js';
import { M, out, gestureFor, round } from './mapping_state.js';
import { shapeBlock, faceBlock, matchBlock, paintShape, edgeKey, edgeOverlay } from './mapping_shape.js';

const SVGNS = 'http://www.w3.org/2000/svg';
const CLOUD_W = 320, CLOUD_H = 230;
const PICK_PX = 16;                // a tap takes the nearest dot within this many pixels
const TURN_PX = 5;                 // a pointer that moved further than this was turning the cloud, not tapping
const HINTS = [
  'Before you start: a matte, light object in front of something dark; the room dim, not dark, so you still see the object. '
  + 'In the projector\'s own menu switch keystone, auto keystone and digital zoom off.',
  'Tap a point of the model, then look at the real object, not the screen, and walk the crosshair onto the same point: '
  + 'a tap on the picture for the rough place, arrow keys for one pixel, Shift for ten, Ctrl for a tenth. Tab goes to the next point.',
  'Six points are the least. Ten points were what the accuracy test passed with: on a box the seven corners the projector '
  + 'sees and the centre of each face it sees (mark each face centre with two pencil diagonals first).',
  'Points on one face only work once this projector\'s lens is known from a first object. If the card says a face can be '
  + 'read two ways, add a point on another face.',
  'After Accept do not touch the projector or the object: one centimetre at two metres is about five pixels.',
];

const el = {};
const O = {
  models: [], asked: false,
  pts: null, ptsFor: '', ptsWait: false, ptsNote: '',
  yaw: 0.62, pitch: 0.42,
  turn: null,
  scan: null, scanAsked: false, scanOn: false, scanUrl: null, scanFor: 0,      // a stripe scan to take points from (GET /api/objscan)
  waiting: null,                // the model point tapped while the scan is in use: the next tap in the photo places it
  scanNote: '',
};
let armedBtn = null, armedTimer = null, listSig = '', savedSig = '';

export const send = (op, fields) => cmd(Object.assign({ cmd: 'objcal', op }, fields || {}));

// ---------------------------------------------------------------- what the engine says
// The session in full (every point's model coordinates, the per-point errors) comes with GET /api/mapping; the live
// packet has a small copy that is newer. Null when no calibration is running.
// A chosen point is shown at once (two quick Tabs must go two points on); the engine's answer takes over after a moment.
let localSel = { i: null, at: -1e9 };
function choose(i) { localSel = { i, at: performance.now() }; send('point_select', { i }); }
const withSel = (s) => {
  if (s && localSel.i !== null && performance.now() - localSel.at < 1200 && localSel.i < s.points.length) s.selected = localSel.i;
  return s;
};
export function session() { return withSel(engineSession()); }
function engineSession() {
  const full = M.data && M.data.objcal ? M.data.objcal : null;
  const small = M.live && M.live.objects ? M.live.objects.session : null;
  if (!small) return M.live ? null : full;
  if (full && full.model === small.model && full.points.length === small.points.length) {
    return Object.assign({}, full, { pending: small.pending, accepting: small.accepting, selected: small.selected,
      points: full.points.map((p, i) => [p[0], p[1], p[2], small.points[i][0], small.points[i][1]]) });
  }
  return Object.assign({ partial: true }, small, { points: small.points.map((p) => [null, null, null, p[0], p[1]]) });
}
const poses = () => (M.live && M.live.objects && Array.isArray(M.live.objects.poses) ? M.live.objects.poses : []);
const onThisOutput = (s) => !!s && !!M.data && (s.output === undefined || s.output === M.data.active);

// ---------------------------------------------------------------- the model's points
// For mapping_shape.js: a model's points (with its faces and lines) once they are read, the model chosen in the card, and the list again.
export const pointsOf = (model) => (O.ptsFor === model ? O.pts : null);
export const chosenModel = () => (el.model ? el.model.value : '');
export async function reloadModels(choose) {
  O.asked = false;
  await loadModels();
  if (choose && O.models.some((m) => m.id === choose)) { el.model.value = choose; paintObject(); }
}
async function loadModels() {
  if (O.asked) return;
  O.asked = true;
  try {
    const r = await getJson('/api/models');
    O.models = Array.isArray(r.models) ? r.models.filter((m) => m && typeof m.id === 'string') : [];
  } catch { O.asked = false; }
  paintObject();
}
async function loadPoints(model) {
  if (O.ptsFor === model || O.ptsWait) return;
  O.ptsWait = true; O.ptsNote = 'Reading the model...';
  try {
    const r = await getJson('/api/model_points?model=' + encodeURIComponent(model), 8000);
    O.pts = { points: r.points || [], normals: r.normals || [], landmarks: r.landmarks || 0, faces: r.faces || [], edges: r.edges || [], radius_mm: r.radius_mm };
    O.ptsNote = '';
  } catch (err) {
    O.pts = null;
    O.ptsNote = err instanceof HttpError && err.status === 404 ? 'That model is not in the models folder.' : 'The model could not be read.';
  }
  O.ptsFor = model; O.ptsWait = false;
  paintObject();
}

// The cloud is drawn straight on (no perspective), turned by yaw then pitch. z towards the viewer is positive.
function turned(p) {
  const cy = Math.cos(O.yaw), sy = Math.sin(O.yaw), cp = Math.cos(O.pitch), sp = Math.sin(O.pitch);
  const x = p[0] * cy + p[2] * sy, z0 = -p[0] * sy + p[2] * cy;
  return [x, p[1] * cp - z0 * sp, p[1] * sp + z0 * cp];
}
function paintCloud() {
  const c = el.cloud, g = c.getContext('2d');
  const s = session();
  g.clearRect(0, 0, CLOUD_W, CLOUD_H);
  const dots = [];
  if (O.pts && s && O.ptsFor === s.model) {
    const k = Math.min(CLOUD_W, CLOUD_H) * 0.44;
    const used = s.points.map((p) => p.slice(0, 3));
    const isUsed = (p) => used.findIndex((u) => u[0] !== null && Math.abs(u[0] - p[0]) + Math.abs(u[1] - p[1]) + Math.abs(u[2] - p[2]) < 3e-4);
    O.pts.points.forEach((p, i) => {
      const t = turned(p), n = turned(O.pts.normals[i] || [0, 0, 1]);
      dots.push({ i, x: CLOUD_W / 2 + t[0] * k, y: CLOUD_H / 2 - t[1] * k, z: t[2], front: n[2] > 0.02, mark: i < O.pts.landmarks, n: isUsed(p) });
    });
    for (const d of dots.slice().sort((a, b) => a.z - b.z)) {
      g.globalAlpha = d.front ? 1 : 0.25;
      if (d.n >= 0) {
        g.fillStyle = d.n === s.selected ? '#ffd24a' : '#59d98e';
        g.beginPath(); g.arc(d.x, d.y, 6, 0, 7); g.fill();
        g.fillStyle = '#000'; g.font = 'bold 9px sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle';
        g.fillText(String(d.n + 1), d.x, d.y + 0.5);
      } else if (d.mark) {
        g.strokeStyle = '#fff'; g.lineWidth = 1.5;
        g.beginPath(); g.arc(d.x, d.y, 5, 0, 7); g.stroke();
        g.fillStyle = '#8cc4ff'; g.beginPath(); g.arc(d.x, d.y, 2, 0, 7); g.fill();
      } else {
        g.fillStyle = '#9aa3b2'; g.fillRect(d.x - 1, d.y - 1, 2, 2);
      }
    }
    g.globalAlpha = 1;
  }
  c._dots = dots;                       // also what a tap looks through
}
function wireCloud() {
  const c = el.cloud;
  const at = (e) => { const r = c.getBoundingClientRect(); return [(e.clientX - r.left) * CLOUD_W / r.width, (e.clientY - r.top) * CLOUD_H / r.height]; };
  c.addEventListener('pointerdown', (e) => {
    if (e.button > 0) return;
    O.turn = { pid: e.pointerId, from: at(e), yaw: O.yaw, pitch: O.pitch, moved: false };
    try { c.setPointerCapture(e.pointerId); } catch { /* gone already */ }
    e.preventDefault();
  });
  c.addEventListener('pointermove', (e) => {
    const t = O.turn;
    if (!t || e.pointerId !== t.pid) return;
    const [x, y] = at(e);
    if (!t.moved && Math.hypot(x - t.from[0], y - t.from[1]) < TURN_PX) return;
    t.moved = true;
    O.yaw = t.yaw + (x - t.from[0]) * 0.012;
    O.pitch = clamp(t.pitch + (y - t.from[1]) * 0.012, -1.5, 1.5);
    paintCloud();
  });
  const end = (e) => {
    const t = O.turn;
    if (!t || e.pointerId !== t.pid) return;
    O.turn = null;
    if (t.moved || e.type !== 'pointerup') return;
    const [x, y] = at(e);
    let best = null, bd = PICK_PX;
    for (const d of c._dots || []) {
      if (!d.front || d.n >= 0) continue;
      const dist = Math.hypot(d.x - x, d.y - y) - (d.mark ? 4 : 0);        // a landmark wins over the dust beside it
      if (dist < bd) { bd = dist; best = d; }
    }
    if (!best || !O.pts) return;
    const p = O.pts.points[best.i].map((v) => round(v, 5));
    if (O.scanOn && O.scan) { O.waiting = p; O.scanNote = 'Now tap the same spot in the photo.'; paintObject(); el.photo.scrollIntoView({ block: 'nearest' }); return; }
    send('point_add', { p });
  };
  c.addEventListener('pointerup', end);
  c.addEventListener('pointercancel', end);
}

// ---------------------------------------------------------------- a stripe scan: the place comes from a tap in its photo
async function askScan() {
  if (O.scanAsked) return;
  O.scanAsked = true;
  try { const r = await getJson('/api/objscan'); O.scan = r && r.ok ? r : null; } catch { O.scan = null; }
  if (!O.scan) { O.scanOn = false; O.waiting = null; }
  paintObject();
}
async function showPhoto() {
  if (!O.scan || O.scanFor === O.scan.stamp) return;
  O.scanFor = O.scan.stamp;
  try {
    const blob = await getBlob('/api/objscan/photo.jpg');
    if (!blob) return;
    const old = O.scanUrl;
    O.scanUrl = URL.createObjectURL(blob);
    el.photo.src = O.scanUrl;
    if (old) URL.revokeObjectURL(old);
  } catch { O.scanFor = 0; }
}
async function photoTap(e) {
  if (!O.scan) return;
  if (!O.waiting) { O.scanNote = 'First tap the point on the model above, then the same spot here.'; paintObject(); return; }
  const r = el.photo.getBoundingClientRect();
  const x = (e.clientX - r.left) / r.width * O.scan.photo[0], y = (e.clientY - r.top) / r.height * O.scan.photo[1];
  const p = O.waiting;
  try {
    const res = await fetch('/api/objscan/lookup?x=' + x.toFixed(1) + '&y=' + y.toFixed(1), { headers: { 'X-Token': TOKEN }, cache: 'no-store' });
    const body = await res.json();
    if (!res.ok || !body || body.ok === false) { O.scanNote = 'Not taken: ' + (body && body.error ? body.error : 'the scan has no answer there') + '.'; paintObject(); return; }
    send('point_add', { p, x: round(body.x, 1), y: round(body.y, 1) });
    O.waiting = null;
    O.scanNote = 'Placed from the scan (good to about two pixels). Look at the real object and finish it with the arrow keys.';
  } catch { O.scanNote = 'The scan could not be asked.'; }
  paintObject();
}

// ---------------------------------------------------------------- the card
function armed(button, label, again, fn) {
  button.addEventListener('click', () => {
    if (armedBtn === button) { clearTimeout(armedTimer); armedBtn = null; button.textContent = label; button.classList.remove('armed'); fn(); return; }
    if (armedBtn) { armedBtn.textContent = armedBtn._label; armedBtn.classList.remove('armed'); }
    armedBtn = button; button._label = label; button.textContent = again; button.classList.add('armed');
    clearTimeout(armedTimer);
    armedTimer = setTimeout(() => { if (armedBtn === button) { armedBtn = null; button.textContent = label; button.classList.remove('armed'); } }, 2500);
  });
  return button;
}

export function objectCard() {
  el.model = h('select', { class: 'sel', 'aria-label': 'Object model', title: 'The 3D model of the real object: the .glb files in the library\'s models folder. Its proportions must match the object.' });
  el.start = btn('Start', () => { if (el.model.value) send('begin', { model: el.model.value }); }, '', {
    title: 'Start calibrating the real object for this model. Crosshairs appear on the projector and the show is dimmed behind them. Nothing is saved until Accept.' });
  el.pickRow = h('div', { class: 'row-inline' }, h('label', { class: 'fld obj-model' }, h('span', { class: 'clabel', text: 'Model' }), el.model), el.start);
  el.none = h('p', { class: 'dim hint', text: 'Put a 3D model\'s picture exactly on the real object it was made from: a box, a cast, a print. For a box of measured sides: python tools/make_box_model.py WIDTH HEIGHT DEPTH <library>/models' });
  el.cloud = h('canvas', { class: 'obj-cloud', width: CLOUD_W, height: CLOUD_H, role: 'img', tabindex: 0,
    'aria-label': 'The model\'s points. Tap one to add it; drag to turn the model.',
    title: 'The model\'s points. Ringed dots are the ones easy to find on the real object (corners, face centres). Tap a dot to add it; drag to turn the model. Numbered dots are already in use.' });
  el.cloudNote = h('p', { class: 'dim hint obj-cloudnote', text: '' });
  el.points = h('div', { class: 'obj-points', role: 'list', 'aria-label': 'Calibration points' });
  el.read = h('p', { class: 'mread obj-read', role: 'status', text: '' });
  el.warn = h('p', { class: 'obj-warn', role: 'alert', hidden: true, text: '' });
  el.accept = btn('Accept', () => send('accept'), 'primary', { title: 'Keep this calibration for this room: the model can now stand at the projector (the clip\'s Stand at the projector switch). One step of Undo mapping.' });
  el.cancel = btn('Cancel', () => send('cancel'), '', { title: 'Stop calibrating. Nothing is saved and what was saved before stays.' });
  el.mode = h('select', { class: 'sel', 'aria-label': 'Fit', title: 'Which fit to use. Auto chooses: the saved lens when it still fits, else a new lens, else (keystone seems to be on) a free fit.' },
    [['auto', 'Auto'], ['lens', 'New lens'], ['pose', 'Saved lens'], ['free', 'Free (keystone on)']].map(([v, l]) => h('option', { value: v, text: l })));
  el.mode.addEventListener('change', () => send('solve', { mode: el.mode.value }));
  el.useScan = btn('Use a scan', () => { O.scanOn = !O.scanOn; O.waiting = null; O.scanNote = ''; paintObject(); }, 'toggle', { 'aria-pressed': 'false',
    title: 'Take each point\'s place from a tap in the photo of a stripe scan (tools/room_scan.py capture, then points), in the light and at the laptop. Good to about two pixels: finish with the arrow keys.' });
  el.photo = h('img', { class: 'obj-photo', alt: 'The scan\'s photo of the object. Tap the spot of the point you chose on the model.', draggable: 'false', hidden: true });
  el.photo.addEventListener('click', photoTap);
  el.scanNote = h('p', { class: 'dim hint obj-scannote', role: 'status', text: '' });
  el.scanRow = h('div', { class: 'obj-scan' }, h('div', { class: 'row-inline' }, el.useScan), el.photo, el.scanNote);
  el.running = h('div', { class: 'mbody obj-running' }, el.cloud, el.cloudNote, el.scanRow, el.points, el.read, el.warn,
    h('div', { class: 'row-inline' }, el.accept, el.cancel, h('label', { class: 'fld obj-mode' }, h('span', { class: 'clabel', text: 'Fit' }), el.mode)));
  el.running.append(matchBlock());
  el.model.addEventListener('change', () => paintObject());
  el.saved = h('div', { class: 'obj-saved', role: 'list', 'aria-label': 'Calibrated objects' });
  el.why = h('p', { class: 'obj-warn', role: 'note', hidden: true, text: '' });
  el.forget = armed(btn('Forget this object', null, '', { title: 'Forget the saved calibration of the model chosen above. Tap twice. Undo mapping brings it back.' }),
    'Forget this object', 'Tap again: forget it', () => { if (el.model.value) send('remove', { model: el.model.value }); });
  el.forgetLens = armed(btn('Forget the lens', null, '', { title: 'Forget this projector\'s saved lens (after the zoom ring was moved or the projector was changed). The next object needs six points again. Tap twice.' }),
    'Forget the lens', 'Tap again: forget the lens', () => send('lens_clear'));
  el.lens = h('p', { class: 'dim mread obj-lens', text: '' });
  el.hints = h('details', { class: 'obj-hints' }, h('summary', { text: 'How to get it right' }), HINTS.map((t) => h('p', { class: 'dim hint', text: t })));
  wireCloud();
  el.points.addEventListener('click', (e) => {
    const row = e.target.closest('.obj-point');
    if (!row) return;
    const i = Number(row.dataset.i);
    if (e.target.closest('.obj-del')) { localSel.i = null; send('point_del', { i }); }
    else choose(i);
  });
  return h('section', { class: 'mcard obj-card', 'aria-label': 'Object' }, h('h3', { class: 'mcard-h', text: 'Object' }),
    el.none, el.pickRow, el.running, el.saved, el.why, faceBlock(), shapeBlock(), h('div', { class: 'row-inline' }, el.forget, el.forgetLens), el.lens, el.hints);
}

// "box_300x200x150": the real half diagonal in millimetres, so errors can be said in millimetres too.
function realRadiusMm(model) {
  const p = pointsOf(model);
  if (p && p.radius_mm > 0) return p.radius_mm;
  const m = /^model:box_(\d+(?:p\d+)?)x(\d+(?:p\d+)?)x(\d+(?:p\d+)?)$/.exec(model || '');
  if (!m) return null;
  const v = m.slice(1).map((t) => Number(t.replace('p', '.')));
  return Math.hypot(v[0], v[1], v[2]) / 2;
}
const FIT_WORDS = { lens: 'Lens fit (a new lens)', pose: 'Pose fit (the saved lens)', free: 'Free fit (no lens: keystone or scaling seems to be on)' };

function readout(s) {
  if (!s.fit) return s.note ? s.note.charAt(0).toUpperCase() + s.note.slice(1) + '.' : (s.pending ? 'Solving...' : '');
  const loo = s.loo || {};
  const dist = Array.isArray(s.t) ? Math.hypot(s.t[0], s.t[1], s.t[2]) : null;
  const f = s.lens && s.lens.f;
  const mmPerPx = dist && f ? (dist / f) * (realRadiusMm(s.model) || NaN) : NaN;
  const mm = (px) => (Number.isFinite(mmPerPx) && Number.isFinite(px) ? ' (' + (px * mmPerPx).toFixed(1) + ' mm)' : '');
  let t = (FIT_WORDS[s.fit] || s.fit) + '. ';
  if (loo.median !== null && loo.median !== undefined) t += 'Each point, placed from the others, lands ' + loo.median.toFixed(1) + ' px off' + mm(loo.median) + ', the worst ' + (loo.max || 0).toFixed(1) + ' px' + mm(loo.max) + '. ';
  else t += 'Too few points to check each against the others: fit error ' + (s.rms || 0).toFixed(1) + ' px. ';
  if (dist !== null) {
    const r = realRadiusMm(s.model);
    t += r ? 'The object is ' + (dist * r / 1000).toFixed(2) + ' m from the lens.' : 'The object is ' + dist.toFixed(1) + ' of its own half sizes from the lens.';
  }
  if (s.accepting) t += ' Accepting...';
  else if (s.pending) t += ' Solving again...';
  return t;
}

export function paintObject() {
  if (!el.model) return;
  if (M.shown) loadModels();
  const s = session(), saved = poses(), o = out();
  const sig = JSON.stringify(O.models.map((m) => m.id));
  if (el.model.dataset.sig !== sig) {
    const keep = el.model.value;
    el.model.replaceChildren(...O.models.map((m) => h('option', { value: m.id, text: m.name || m.id.slice(6) })));
    el.model.dataset.sig = sig;
    if (keep && O.models.some((m) => m.id === keep)) el.model.value = keep;
  }
  if (s && document.activeElement !== el.model && O.models.some((m) => m.id === s.model)) el.model.value = s.model;
  el.none.hidden = O.models.length > 0;
  el.none.textContent = O.models.length || !O.asked ? el.none.textContent : 'No 3D models yet. Put the object\'s .glb in the library\'s models folder (for a box: python tools/make_box_model.py WIDTH HEIGHT DEPTH <library>/models).';
  el.pickRow.hidden = !O.models.length;
  el.start.disabled = !!s || !o || M.missing;
  el.start.textContent = s ? 'Calibrating...' : (saved.some((p) => p.model === el.model.value) ? 'Start again' : 'Start');
  el.running.hidden = !s;
  if (s) {
    if (O.ptsFor !== s.model) loadPoints(s.model);
    askScan();
    el.scanRow.hidden = !O.scan;
    el.useScan.classList.toggle('on', O.scanOn); el.useScan.setAttribute('aria-pressed', String(O.scanOn));
    el.photo.hidden = !O.scanOn || !O.scan;
    if (O.scanOn && O.scan) showPhoto();
    el.scanNote.textContent = O.scanOn ? (O.scanNote || 'Tap a point on the model, then the same spot in the photo.') : '';
    el.scanNote.hidden = !el.scanNote.textContent;
    el.cloudNote.textContent = O.ptsNote || (O.pts && !O.pts.landmarks ? 'This model has no sharp corners: choose points you can find on the real object.' : '');
    el.cloudNote.hidden = !el.cloudNote.textContent;
    paintCloud();
    const each = s.loo && Array.isArray(s.loo.each) ? s.loo.each : [], res = Array.isArray(s.residuals) ? s.residuals : [];
    const rows = s.points.map((p, i) => [i, i === s.selected, round(p[3], 1), round(p[4], 1),
      typeof each[i] === 'number' ? each[i].toFixed(1) + ' px' : (typeof res[i] === 'number' && s.fit ? '(' + res[i].toFixed(1) + ' px)' : '')]);
    const lsig = JSON.stringify(rows);
    if (lsig !== listSig) {
      listSig = lsig;
      el.points.replaceChildren(...rows.map(([i, on, x, y, err]) => h('div', { class: 'obj-point' + (on ? ' on' : ''), role: 'listitem', 'data-i': i },
        h('button', { type: 'button', class: 'obj-pick', 'aria-pressed': String(on), title: 'Point ' + (i + 1) + ': choose it, then the arrow keys move its crosshair.' },
          h('b', { text: String(i + 1) }), h('span', { text: Math.round(x) + ', ' + Math.round(y) }), h('small', { class: 'obj-err', text: err })),
        h('button', { type: 'button', class: 'btn obj-del', 'aria-label': 'Delete point ' + (i + 1), text: 'x', title: 'Take point ' + (i + 1) + ' out.' }))));
    }
    el.read.textContent = readout(s);
    const warns = Array.isArray(s.warnings) ? s.warnings : [];
    el.warn.hidden = !warns.length;
    el.warn.textContent = warns.join(' ');
    el.accept.disabled = !s.fit || !!s.accepting;
    if (document.activeElement !== el.mode && s.mode) el.mode.value = s.mode;
  } else {
    if (listSig) { listSig = ''; el.points.replaceChildren(); }
    O.scanAsked = false; O.waiting = null;               // the next calibration asks for the scan again
    if (M.shown && el.model.value) loadPoints(el.model.value);      // its faces
  }
  paintShape();
  const ssig = JSON.stringify(saved);
  if (ssig !== savedSig) {
    savedSig = ssig;
    el.saved.replaceChildren(...saved.map((p) => h('div', { class: 'obj-pose' + (p.exact === false || p.changed ? ' warn' : ''), role: 'listitem' },
      h('b', { text: String(p.model).slice(6) }),
      h('span', { class: 'dim', text: ' ' + p.fit + ' fit' + (typeof p.loo === 'number' ? ', ' + p.loo.toFixed(1) + ' px' : '') + (p.when ? ', ' + p.when : '')
        + (p.changed ? ' · the model file changed since' : '') + (p.exact === false ? ' · not exact now' : '') }))));
  }
  const why = M.live && M.live.objects && M.live.objects.why;
  el.why.hidden = !why || !saved.length;
  el.why.textContent = why ? 'Not exact now: ' + why + '.' : '';
  el.forget.disabled = !saved.some((p) => p.model === el.model.value);
  const lens = o && o.lens;
  el.forgetLens.disabled = !lens;
  el.lens.textContent = lens ? 'This projector\'s lens is known (focal length ' + Math.round(lens.f) + ' px, saved ' + (lens.when || '') + '): a new object needs four points, also on one face.'
    : 'No lens saved for this projector yet: the first object needs six points on more than one face.';
}

// ---------------------------------------------------------------- on the projector's picture
// The crosshairs as the projector shows them, added to the Mapping view's own drawing.
export function objectOverlay(kids, k) {
  const s = session();
  if (!s || !onThisOutput(s)) return;
  const sv = (tag, attrs) => { const e = document.createElementNS(SVGNS, tag); for (const [a, v] of Object.entries(attrs)) e.setAttribute(a, String(v)); return e; };
  edgeOverlay(kids, sv);
  s.points.forEach((p, i) => {
    const on = i === s.selected, x = p[3], y = p[4], r = (on ? 16 : 10) * k, gap = 4 * k;
    const g = sv('g', { class: 'obj-cross' + (on ? ' on' : ''), 'data-i': i, 'pointer-events': 'none' });
    const col = on ? '#ffd24a' : '#59d98e';
    for (const [x1, y1, x2, y2] of [[x - r, y, x - gap, y], [x + gap, y, x + r, y], [x, y - r, x, y - gap], [x, y + gap, x, y + r]]) {
      g.append(sv('line', { x1, y1, x2, y2, stroke: col, 'stroke-width': on ? 2 : 1.5, 'vector-effect': 'non-scaling-stroke' }));
    }
    if (on) g.append(sv('circle', { cx: x, cy: y, r: r * 0.7, fill: 'none', stroke: col, 'stroke-width': 1.5, 'vector-effect': 'non-scaling-stroke' }));
    const t = sv('text', { x: x + r * 0.8, y: y - r * 0.6, 'font-size': 13 * k, fill: col });
    t.textContent = String(i + 1);
    g.append(t);
    kids.push(g);
  });
}

// A tap on the picture while calibrating: the chosen crosshair goes there. True when the tap was taken.
export function objectTap(x, y) {
  const s = session();
  if (!s || !onThisOutput(s)) return false;
  if (s.selected === null || s.selected === undefined || !s.points.length) return true;      // nothing to move, and no surface is dragged by mistake
  send('point_move', { i: s.selected, x: round(x, 1), y: round(y, 1) });
  return true;
}

// The keys while calibrating. True when the key was taken.
const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
export function objectKey(e) {
  const s = session();
  if (!s) return false;
  const t = e.target;
  if (t && (t.tagName === 'SELECT' || (t.tagName === 'INPUT' && t.type !== 'checkbox'))) return false;
  const ek = edgeKey(e, ARROWS[e.key]);
  if (ek !== undefined) return ek;
  if (!s.points.length) return false;
  const n = s.points.length, i = clamp(s.selected === null || s.selected === undefined ? 0 : s.selected, 0, n - 1);
  if (e.key === 'Tab' && !e.ctrlKey && !e.altKey && !e.metaKey) {
    choose((i + (e.shiftKey ? n - 1 : 1)) % n);
    return true;
  }
  const a = ARROWS[e.key];
  if (!a || e.metaKey) return false;
  const step = e.ctrlKey ? 0.1 : e.shiftKey ? 10 : 1;          // (Alt is the browser's own: Alt+Left goes back a page)
  const g = gestureFor('objnudge:' + i + ':' + e.key + step);
  send('point_nudge', { i, dx: a[0] * step, dy: a[1] * step, g });
  return true;
}
