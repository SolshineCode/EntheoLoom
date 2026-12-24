// OUTPUT and PREVIEW monitors, the GO button and CANCEL.
import { h, btn, plural, onLongPress, justLongPressed } from './ui.js';
import { cmd, getBlob } from './api.js';
import { S, slotAt, withTransition, on } from './state.js';
import { outputWarning, previewWarning } from './darkness.js';
import { flyButton } from './fly.js';
import { wallLookName } from './room_words.js';

const boxes = {};
let goBtn, goSub, cancelBtn;
let monitorsEnabled = true;
const monitorStarters = [];

// Low-overhead phone mode disables continuous 4 Hz monitor JPEG fetches by default.
export function setMonitorsEnabled(on) {
  monitorsEnabled = !!on;
  if (monitorsEnabled) for (const fn of monitorStarters) fn();
}

// GO names no unit: the engine uses its launch_unit setting (which the Launch on selector sets), so a clip's or a column's own
// launch step is honoured.
export function goNow() { cmd(withTransition({ cmd: 'go' })); }
export function cancelNow() { cmd({ cmd: 'cancel' }); }
// GO NOW: launches at once whatever Launch on says (Shift+Space, the NOW button, or holding GO). The middle bar's unit is left alone.
export function goImmediately() { cmd(withTransition({ cmd: 'go', unit: 'now' })); }

function monitor(name, title, cls) {
  const img = h('img', { alt: title + ' monitor', hidden: true });
  const text = h('div', { class: 'mon-text' });
  // the warning bar: why this monitor is (or will be) dark, with a one-tap fix. Sits over the picture, never recorded.
  const warnText = h('span', { class: 'mw-text' });
  const warnFix = h('button', { type: 'button', class: 'btn mw-fix', hidden: true });
  const warn = h('div', { class: 'mon-warn', role: 'alert', hidden: true, 'data-ui': 'monitors.warn_' + name }, warnText, warnFix);
  const box = h('div', { class: 'monbox ' + cls }, img, text, warn, name === 'preview' ? h('span', { class: 'ideatag', text: 'AI IDEA', hidden: true, title: 'The co-pilot cued this. Take or Skip it in the AI lane; GO takes it too.' }) : flyButton(), h('span', { class: 'monlabel ' + cls, text: title }));
  let url = null, ok = false, timer = null, busy = false;
  const swap = (next) => { const old = url; url = next; if (next) img.src = next; else img.removeAttribute('src'); if (old) URL.revokeObjectURL(old); };
  const loop = async () => {
    timer = null;
    if (busy || !monitorsEnabled) return;
    if (document.hidden) return;                      // resumes from the visibilitychange handler below
    busy = true;
    let delay = 250;
    if (S.comp) {
      try {
        const b = await getBlob('/monitor/' + name + '.jpg');
        if (b) { swap(URL.createObjectURL(b)); ok = true; }       // the previous frame's URL is revoked as it is replaced
        else { ok = false; delay = 1500; }
      } catch { ok = false; delay = 2000; }
      img.hidden = !ok;
      text.hidden = ok;
      if (!ok && url) swap(null);
    }
    busy = false;
    if (monitorsEnabled) timer = setTimeout(loop, delay);
  };
  const resume = () => { if (monitorsEnabled && !document.hidden && timer === null && !busy) loop(); };
  monitorStarters.push(resume);
  document.addEventListener('visibilitychange', resume);
  if (monitorsEnabled) loop();
  boxes[name] = { text, box, warn, warnText, warnFix, sig: '' };
  return h('div', { class: 'mon' }, box);
}

export function initMonitors(root) {
  goSub = h('small', { text: '' });
  goBtn = h('button', { type: 'button', class: 'go', onclick: () => { if (!justLongPressed(goBtn)) goNow(); }, 'aria-label': 'Go', 'data-ui': 'monitors.go' }, h('b', { text: 'GO' }), goSub);
  onLongPress(goBtn, goImmediately, 600);          // hold GO: the same as NOW (the click that follows the release is ignored)
  cancelBtn = btn('CANCEL', cancelNow, 'cancel', { hidden: true });
  const nowBtn = btn('NOW', goImmediately, 'gonow', { 'aria-label': 'Go now', title: 'GO NOW: launch what is cued at once, whatever Launch on says. Shift+Space or holding GO does the same.', 'data-ui': 'monitors.go_now' });
  root.append(
    monitor('output', 'OUTPUT · AUDIENCE', 'out'),
    monitor('preview', 'PREVIEW · ONLY YOU', 'prev'),
    h('div', { class: 'gorow' }, goBtn, cancelBtn, nowBtn));
  on('live', render);
}

// Show or hide a monitor's warning bar; touches the DOM only when the warning changes.
function paintWarn(b, w) {
  const sig = w ? w.kind + '|' + w.text : '';
  if (sig === b.sig) return;
  b.sig = sig;
  b.warn.hidden = !w;
  b.box.classList.toggle('warned', !!w);
  b.box.dataset.warn = w ? w.kind : '';
  b.warnText.textContent = w ? w.text : '';
  b.warnFix.hidden = !(w && w.fix);
  if (w && w.fix) {
    b.warnFix.textContent = w.fix.label;
    b.warnFix.onclick = () => cmd(w.fix.cmd);
  }
}

function render(live) {
  if (boxes.output) paintWarn(boxes.output, outputWarning());
  if (boxes.preview) paintWarn(boxes.preview, previewWarning());
  const tag = boxes.preview && boxes.preview.box.querySelector('.ideatag'), cp = live.copilot;
  if (tag) tag.hidden = !(cp && cp.on && cp.proposal && cp.proposal.state === 'cued');
  const t = live.transport || {};
  const playing = Object.values(t.playing || {}).map((p) => p.name).filter(Boolean);
  const cuedCells = Object.entries(t.cued || {});
  const namesOf = (cells) => cells.map(([l, c]) => { const s = slotAt(c[0], Number(l), c[1]); return s ? s.name : null; }).filter(Boolean);
  const cuedNames = namesOf(cuedCells);
  if (t.cued_look) cuedNames.push('wall look ' + wallLookName(t.cued_look));
  // during the countdown the cue has moved into the pending launches: the preview keeps showing what is about to go live
  const pendCells = [];
  for (const p of (t.pending_all || (t.pending ? [t.pending] : []))) for (const [l, c] of Object.entries(p.cells || {})) if (c) pendCells.push([l, c]);
  const pendNames = namesOf(pendCells);
  boxes.output.text.textContent = playing.length ? 'Playing: ' + playing.join(', ') : 'Nothing playing';
  boxes.preview.text.textContent = cuedNames.length ? 'Cued: ' + cuedNames.join(', ') : pendNames.length ? 'Going live: ' + pendNames.join(', ') : 'Nothing cued';
  const pend = t.pending;
  const cols = [...new Set(cuedCells.map(([, c]) => c[1]))];
  let sub = 'nothing cued';
  if (pend) sub = pend.unit === 'now' || pend.beats_left <= 0 ? 'launching' : 'in ' + plural(Math.ceil(pend.beats_left), 'beat');
  else if (cols.length === 1) sub = 'column ' + (cols[0] + 1);
  else if (cols.length > 1) sub = plural(cuedCells.length, 'clip');
  if (t.cued_look && !pend) sub = cols.length ? sub + ' + ' + wallLookName(t.cued_look) : 'wall: ' + wallLookName(t.cued_look);
  if (goSub.textContent !== sub) goSub.textContent = sub;
  goBtn.classList.toggle('armed', !!pend || cuedCells.length > 0 || !!t.cued_look);
  goBtn.classList.toggle('pending', !!pend);
  cancelBtn.hidden = !(pend || cuedCells.length || t.cued_look);
}
