// Vision events (loopkit.vision): a vision model labels a clip's key moments so one can be put on the beat. Opt-in, off by default.
// Shared by the import sheet and the library's per-clip "Key moments" menu: the backend choice (Off / Local / Gemini via agy /
// Both), the consent line for the choices that send frames to an external service (asked again every time, never remembered,
// nothing is stored in the browser), and a status line that polls the server's analysis queue (agy takes 40-100 s a clip).
import { h, btn, popover } from './ui.js';
import { getJson, postJson, getBlob } from './api.js';

export const CHOICES = [['off', 'Off'], ['local', 'Local model (LFM): stays on this computer'],
  ['agy', 'Gemini via agy: the frames leave this computer'], ['both', 'Both: local and Gemini, side by side']];
export const CONSENT = "Gemini (agy) is an external service: this clip's frames are sent to Google to be analysed, this one time. " +
  'Only do it with footage you own or may share.';
export const external = (v) => v === 'agy' || v === 'both';

// The select, and under it (only for agy and both) the consent line and its checkbox. Nothing is persisted: a new picker always starts
// as `initial` and unticked. value() is the choice; ready() is false while an external choice has not been ticked.
export function visionPicker({ initial = 'off', withOff = true, onChange = () => {} } = {}) {
  const sel = h('select', { class: 'sel', 'aria-label': 'Label key moments with a vision model', 'data-ui': 'vision.backend',
    title: 'Optional. A vision model watches the clip and labels its key moments (impact, reveal, peak...) so Stage can put one on the beat. Off unless you choose it, for this one time.' },
  CHOICES.filter(([v]) => withOff || v !== 'off').map(([v, l]) => h('option', { value: v, text: l })));
  sel.value = initial;
  const box = h('input', { type: 'checkbox', 'aria-label': 'I agree the frames are sent to Gemini', 'data-ui': 'vision.consent' });
  const note = h('label', { class: 'vision-consent', hidden: true }, box, ' ', h('span', { text: CONSENT }));
  const sync = () => { note.hidden = !external(sel.value); if (note.hidden) box.checked = false; onChange(); };
  sel.addEventListener('change', sync);
  box.addEventListener('change', () => onChange());
  const keep = h('input', { type: 'checkbox', 'aria-label': 'Keep my BPM', 'data-ui': 'vision.keepbpm' });
  const keepRow = h('label', { class: 'dim vision-keep', title: 'By default the key points the model finds set the clip\'s tempo and replace the BPM you entered (the entered one is kept and can be restored in one click). Tick to keep yours.' }, keep, ' Keep my BPM (do not replace it with the one the key points give)');
  const el = h('div', { class: 'vision-pick' }, sel, note, keepRow);
  const sync2 = () => { keepRow.hidden = sel.value === 'off'; };
  sel.addEventListener('change', sync2); sync2();
  return { el, select: sel, keepBpm: () => keep.checked, value: () => sel.value, consented: () => box.checked,
    ready: () => !external(sel.value) || box.checked };
}

export const stepText = (j) => j.clip + ': ' + ({ queued: 'waiting', running: j.step || 'working', done: j.status === 'ok' ? 'done, ' + j.events + ' key moments' : 'finished: ' + (j.note || j.status), failed: 'failed: ' + (j.note || '') }[j.state] || j.state) +
  (j.state === 'running' || j.state === 'queued' ? ' (' + Math.round(j.seconds) + ' s)' : '');

// A status line that polls GET /api/library/vision every 2 s while something is queued or running (and stops after). It never blocks the panel.
export function createVisionStatus({ onDone = () => {} } = {}) {
  const el = h('div', { class: 'dim vision-status', role: 'status', 'aria-live': 'polite', hidden: true, 'data-ui': 'vision.status' });
  let timer = null, seen = new Map();
  async function poll() {
    timer = null;
    let jobs = [];
    try { jobs = (await getJson('/api/library/vision')).jobs || []; } catch { timer = setTimeout(poll, 4000); return; }
    const live = jobs.filter((j) => j.state === 'queued' || j.state === 'running');
    const latest = live[0] || jobs[0];
    el.hidden = !latest;
    if (latest) el.textContent = 'Key moments: ' + stepText(latest) + (live.length > 1 ? ' (+' + (live.length - 1) + ' waiting)' : '');
    for (const j of jobs) {
      if ((j.state === 'done' || j.state === 'failed') && seen.get(j.id) !== j.state && seen.has(j.id)) onDone(j);
      seen.set(j.id, j.state);
    }
    if (live.length) timer = setTimeout(poll, 2000);
  }
  return { el, start() { if (!timer) { seen = new Map(seen); timer = setTimeout(poll, 300); } }, poll };
}

// "Key moments..." on a library clip (its options menu): choose a backend, consent if it is external, Analyse; Show and Clear what is stored.
export function openClipVision(anchor, clip, status) {
  // The menu grows when the consent line appears or a result is written, so keep it on screen.
  const fit = () => {
    const pop = document.querySelector('.popover .vision-menu')?.closest('.popover');
    if (!pop) return;
    const r = pop.getBoundingClientRect();
    if (r.bottom > window.innerHeight - 8) pop.style.top = Math.max(8, window.innerHeight - 8 - r.height) + 'px';
  };
  const pick = visionPicker({ initial: 'local', withOff: false, onChange: () => { go.disabled = !pick.ready(); fit(); } });
  const out = h('div', { class: 'dim vision-out', role: 'status' });
  const go = btn('Analyse key moments', async () => {
    go.disabled = true;
    try {
      const body = { clip: clip.slug, backend: pick.value() };
      if (external(pick.value())) body.confirm_external = true;
      if (pick.keepBpm()) body.keep_bpm = true;         // only ever sent from the ticked box, for this one request
      await postJson('/api/library/vision/analyse', body);
      out.textContent = 'Started: this runs in the background, the status shows under the search bar.'; fit();
      status.start();
    } catch (e) { out.textContent = String(e.message || e); fit(); go.disabled = !pick.ready(); }
  }, 'primary');
  const bmap = btn('Beat map...', () => openBeatmapEditor(clip.slug, status).catch((e) => { out.textContent = String(e.message || e); fit(); }), '', { 'data-ui': 'vision.beatmap' });
  const show = btn('Show', async () => {
    try {
      const r = await getJson('/api/library/vision?clip=' + encodeURIComponent(clip.slug));
      const s = r.shown;
      out.textContent = !s ? 'Nothing stored for this clip yet.'
        : s.backend + (s.other ? ' + ' + s.other.backend : '') + ': "' + s.title + '", ' + s.events.length + ' key moments' +
          (s.anchor ? ', anchor "' + s.anchor.label + '" at ' + s.anchor.t.toFixed(2) + ' s' : '') +
          (s.agreement ? '; the two agree on ' + s.agreement.within_0_25s + ' of ' + s.agreement.compared + ' within 0.25 s' : '') + '.';
    } catch (e) { out.textContent = String(e.message || e); }
  });
  const clear = btn('Clear', async () => {
    try { const r = await postJson('/api/library/vision/clear', { clip: clip.slug }); out.textContent = r.cleared ? 'Removed.' : 'Nothing was stored.'; }
    catch (e) { out.textContent = String(e.message || e); }
  });
  popover(anchor, h('div', { class: 'menu vision-menu' }, h('b', { text: 'Key moments of ' + clip.slug }), pick.el,
    out, h('div', { class: 'row' }, go, bmap, show, clear)));
  fit();
  return pick;
}


// ---------------------------------------------------------------- the beat map editor
// The clip's frames as a strip, the beat grid of its tempo over it, and the key points snapped to the grid with their residual in ms.
// The tempo field re-snaps live (a preview: nothing changes on the clip until Save). Drag a marker to move a point, click empty
// strip to add one, the x button deletes it. Save sends the edited points and marks the map as checked.
const nearest = (pos, off) => Math.round(pos - off) + off;
export function snapPoints(points, bpm, fps, off) {
  return points.map((p) => {
    const pos = (p.frame / fps) * bpm / 60, snap = nearest(pos, off);
    return Object.assign({}, p, { beat_pos: pos, snap_beat: snap, residual_ms: (pos - snap) * 60000 / bpm });
  });
}
export function bestOffset(points, bpm, fps) {
  let c = 0, s = 0;
  for (const p of points) { const a = 2 * Math.PI * ((p.frame / fps) * bpm / 60); c += (p.strength || 0.6) * Math.cos(a); s += (p.strength || 0.6) * Math.sin(a); }
  return points.length ? ((Math.atan2(s, c) / (2 * Math.PI)) % 1 + 1) % 1 : 0;
}

export async function openBeatmapEditor(slug, status) {
  const r = await getJson('/api/library/vision/beatmap?clip=' + encodeURIComponent(slug));
  const bm = r.beatmap, tempo = r.tempo;
  if (!bm) throw new Error('No key points yet: analyse the clip first.');
  const fps = tempo.fps, frames = tempo.frames, dur = frames / fps;
  let points = bm.points.map((p) => ({ frame: p.frame, label: p.label, kind: p.kind, strength: p.strength }));
  let bpm = bm.bpm, off = bm.offset_beats, W = 720;
  const close = () => overlay.remove();
  const bpmIn = h('input', { type: 'number', class: 'num', min: 20, max: 300, step: 'any', value: String(Math.round(bpm * 100) / 100), 'aria-label': 'Tempo of the beat grid', 'data-ui': 'beatmap.bpm' });
  const badge = h('span', { class: 'dim', 'data-ui': 'beatmap.source' });
  const note = h('p', { class: 'dim', 'data-ui': 'beatmap.note' });
  const err = h('p', { class: 'imp-err', role: 'alert', hidden: true });
  const wrap = h('div', { class: 'bm-strip', style: 'position:relative;width:' + W + 'px;height:96px;background:#111;overflow:hidden' });
  const img = h('img', { alt: 'Frames of ' + slug, style: 'position:absolute;left:0;top:0;width:100%;height:100%;object-fit:fill;opacity:.9' });
  const svgNS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(svgNS, 'svg');
  svg.setAttribute('width', W); svg.setAttribute('height', 96); svg.setAttribute('data-ui', 'beatmap.timeline');
  svg.style.cssText = 'position:absolute;left:0;top:0';
  wrap.append(img, svg);
  const list = h('div', { class: 'bm-list', 'data-ui': 'beatmap.points' });
  getBlob('/api/library/vision/strip?clip=' + encodeURIComponent(slug)).then((b) => { if (b) img.src = URL.createObjectURL(b); }).catch(() => {});
  const X = (t) => (t / dur) * W;
  const el = (name, attrs) => { const e = document.createElementNS(svgNS, name); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); return e; };
  function draw() {
    const snapped = snapPoints(points, bpm, fps, off);
    svg.replaceChildren();
    const beatS = 60 / bpm;
    for (let k = 0, t = off * beatS; t < dur; k++, t = (k + off) * beatS) {
      svg.append(el('line', { x1: X(t), x2: X(t), y1: 0, y2: 96, stroke: k % 4 === 0 ? '#e6b34a' : '#8aa', 'stroke-opacity': k % 4 === 0 ? 0.9 : 0.45, 'stroke-width': 1 }));
    }
    snapped.forEach((p, i) => {
      const x = X(p.frame / fps), sx = X((p.snap_beat * 60) / bpm);
      svg.append(el('line', { x1: x, x2: sx, y1: 70, y2: 70, stroke: '#f55', 'stroke-width': 2 }));
      const m = el('polygon', { points: `${x - 6},96 ${x + 6},96 ${x},76`, fill: '#ff6b6b', stroke: '#fff', 'stroke-width': 1, 'data-ui': 'beatmap.marker', 'data-i': i, style: 'cursor:ew-resize' });
      m.addEventListener('pointerdown', (e) => drag(e, i));
      svg.append(m);
    });
    list.replaceChildren(...snapped.map((p, i) => h('div', { class: 'bm-row', 'data-i': i },
      h('span', { text: `frame ${p.frame}  ${(p.frame / fps).toFixed(2)} s  ` }),
      h('span', { text: `beat ${p.snap_beat.toFixed(2)}  ` }),
      h('b', { class: Math.abs(p.residual_ms) > 40 ? 'bad' : '', text: `${p.residual_ms >= 0 ? '+' : ''}${p.residual_ms.toFixed(0)} ms ` }),
      h('span', { class: 'dim', text: `${p.kind} ${p.label}` }),
      btn('x', () => { points.splice(i, 1); draw(); }, 'sq', { 'aria-label': 'Delete key point at frame ' + p.frame, 'data-ui': 'beatmap.delete' }))));
    const med = snapped.length ? snapped.map((p) => Math.abs(p.residual_ms)).sort((a, b) => a - b)[snapped.length >> 1] : 0;
    note.textContent = snapped.length + ' key points, median distance to the beat ' + med.toFixed(0) + ' ms at ' + bpm.toFixed(2) + ' BPM. ' + (bm.tempo && bm.tempo.reason ? bm.tempo.reason + '.' : '');
    badge.textContent = Math.abs(bpm - tempo.bpm) > 1e-6 ? 'preview, not saved yet' : (tempo.bpm_source === 'key-points' ? 'from key points' : 'as entered');
  }
  function drag(e, i) {
    e.preventDefault();
    const rect = svg.getBoundingClientRect();
    const move = (ev) => { points[i].frame = Math.max(0, Math.min(frames - 1, Math.round(((ev.clientX - rect.left) / rect.width) * dur * fps))); draw(); };
    const up = () => { window.removeEventListener('pointermove', move); window.removeEventListener('pointerup', up); };
    window.addEventListener('pointermove', move); window.addEventListener('pointerup', up);
  }
  svg.addEventListener('click', (e) => {
    if (e.target !== svg) return;
    const rect = svg.getBoundingClientRect();
    const f = Math.max(0, Math.min(frames - 1, Math.round(((e.clientX - rect.left) / rect.width) * dur * fps)));
    if (!points.some((p) => p.frame === f)) { points.push({ frame: f, label: 'key point', kind: 'peak', strength: 0.6 }); points.sort((a, b) => a.frame - b.frame); draw(); }
  });
  bpmIn.addEventListener('input', () => {
    const v = Number(bpmIn.value);
    if (!(v >= 20 && v <= 300)) return;
    bpm = v; off = Math.abs(v - tempo.bpm) < 1e-6 ? bm.offset_beats : bestOffset(points, v, fps); draw();     // live re-snap
  });
  const restore = tempo.bpm_entered ? btn('Restore my BPM (' + (Math.round(tempo.bpm_entered * 100) / 100) + ')', async () => {
    try { await postJson('/api/library/vision/restore', { clip: slug }); status && status.start(); close(); } catch (e) { fail(err, String(e.message || e)); }
  }, '', { 'data-ui': 'beatmap.restore' }) : null;
  const save = btn('Save and confirm', async () => {
    try {
      const body = { clip: slug, points: points.map((p) => ({ frame: p.frame, label: p.label, kind: p.kind, strength: p.strength })), confirm: true };
      if (Math.abs(bpm - tempo.bpm) > 1e-6) body.bpm = bpm;
      await postJson('/api/library/vision/beatmap/edit', body);
      status && status.start(); close();
    } catch (e) { fail(err, String(e.message || e)); }
  }, 'primary', { 'data-ui': 'beatmap.save' });
  const sheet = h('div', { class: 'imp-sheet bm-sheet', role: 'dialog', 'aria-label': 'Key points of ' + slug },
    h('div', { class: 'drv-head' }, h('h2', { text: 'Key points of ' + slug }), btn('Close', close)),
    h('div', { class: 'row-inline' }, h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Tempo (BPM)' }), bpmIn), badge, restore),
    wrap, h('p', { class: 'dim', text: 'Yellow lines are the beats. Drag a red marker to move a key point, click the strip to add one.' }), note, list, err,
    h('div', { class: 'row-inline' }, save, btn('Cancel', close)));
  const overlay = h('div', { class: 'imp-overlay' }, sheet);
  overlay.addEventListener('pointerdown', (e) => { if (e.target === overlay) close(); });
  document.body.appendChild(overlay);
  draw();
  return overlay;
}
function fail(el, text) { el.textContent = text; el.hidden = false; }
