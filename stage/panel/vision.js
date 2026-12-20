// Vision events (loopkit.vision): a vision model labels a clip's key moments so one can be put on the beat. Opt-in, off by default.
// Shared by the import sheet and the library's per-clip "Key moments" menu: the backend choice (Off / Local / Gemini via agy /
// Both), the consent line for the choices that send frames to an external service (asked again every time, never remembered,
// nothing is stored in the browser), and a status line that polls the server's analysis queue (agy takes 40-100 s a clip).
import { h, btn, popover } from './ui.js';
import { getJson, postJson } from './api.js';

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
  const el = h('div', { class: 'vision-pick' }, sel, note);
  return { el, select: sel, value: () => sel.value, consented: () => box.checked,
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
      if (external(pick.value())) body.confirm_external = true;         // only ever sent from the ticked box, for this one request
      await postJson('/api/library/vision/analyse', body);
      out.textContent = 'Started: this runs in the background, the status shows under the search bar.'; fit();
      status.start();
    } catch (e) { out.textContent = String(e.message || e); fit(); go.disabled = !pick.ready(); }
  }, 'primary');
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
    out, h('div', { class: 'row' }, go, show, clear)));
  fit();
  return pick;
}
