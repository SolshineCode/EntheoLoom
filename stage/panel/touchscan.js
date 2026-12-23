// "Let the camera look" on the touch mapping page: the optional camera scan (stage/mapping/automap.py, in Lean Mode behind the
// switch of stage/lean/cammap.py). Nothing starts by itself, everything it finds is a suggestion, and mapping by hand never
// needs it. While the camera may be used a notice stays on the screen, on every page of the panel.
import { h, btn } from './ui.js';
import { cmd, getJson, getBlob } from './api.js';
import { S, on } from './state.js';

const LET_GO_S = 10;                       // the tablet's own camera must not shake when the scan starts
const COLOURS = ['#ff40b3', '#1ad9ff', '#ffcc1a', '#59ff59', '#a666ff', '#ff7326', '#338cff', '#d9ff33'];
const A = { data: null, rev: -1, asked: null, busy: false, agreed: false, camera: '', photo: null, photoOf: '', sig: '', count: null };
let box = null, notice = null;
const send = (op, more) => cmd(Object.assign({ cmd: 'automap', op }, more || {}));
const live = () => (S.live && S.live.mapping && S.live.mapping.auto) || null;
const big = (label, fn, cls = '', attrs = {}) => btn(label, fn, 'tm-btn ' + cls, attrs);
const para = (text, cls = '') => h('p', { class: cls, text });
const row = (...kids) => h('div', { class: 'tm-row' }, ...kids);

export function scanCard() {
  box = h('div', {});
  return h('section', { class: 'tm-card', 'aria-label': 'Camera scan', 'data-ui': 'tm.scan' }, h('h3', { text: 'Let the camera look (optional, experimental)' }), box);
}

// Leaving the mapping page: a scan is stopped and the camera is locked again.
export function scanClosed() {
  stopCount();
  const a = live();
  if (a && a.preview) send('preview', { on: false });
  if (a && a.permit && a.permit.on) send('allow', { on: false });
  A.agreed = false; A.sig = '';
}

async function fetchScan() {
  if (A.busy) return;
  A.busy = true;
  try {
    const r = await getJson('/api/automap' + (A.rev < 0 ? '' : '?rev=' + A.rev));
    if (!r.unchanged) {
      A.data = r; A.rev = r.rev;
      if (r.phase === 'review' && r.scan && r.scan !== A.photoOf) {
        const b = await getBlob('/api/automap/photo.jpg').catch(() => null);
        if (b) { if (A.photo) URL.revokeObjectURL(A.photo); A.photo = URL.createObjectURL(b); A.photoOf = r.scan; }
      }
    }
  } catch { /* the next live packet asks again */ } finally { A.busy = false; }
  paintScan();
}

export function paintScan() {
  if (!box || !box.isConnected) return;
  const a = live();
  if (!a) { box.replaceChildren(para('Not available here.', 'tm-dim')); return; }
  if (a.rev !== A.rev && a.rev !== A.asked) { A.asked = a.rev; fetchScan(); }        // once for each live packet that says something is new
  if (!A.data) return;
  const d = A.data, working = a.running && ['scan', 'check', 'drift'].includes(a.running);
  const sig = JSON.stringify([d.rev, a.permit && a.permit.on, A.agreed, A.photo, A.count, a.running, a.preview, a.phase]);
  if (sig === A.sig) return;
  A.sig = sig;
  const kids = A.count !== null ? pageCount() : working ? pageWorking(d) : a.phase === 'review' ? pageReview(d, a) : pageStart(d, a);
  box.replaceChildren(...kids.filter(Boolean));
}

function pageStart(d, a) {
  const locked = !!(a.permit && !a.permit.on), out = [];
  if (d.words) out.push(para(d.words));
  if (a.permit && d.have_scan) out.push(h('div', { class: 'tm-row' }, big('Delete the last scan and its photo', () => send('discard'), 'danger')));
  if (locked) {
    const tick = h('input', { type: 'checkbox', id: 'tm-agree' });
    const allow = big('Allow camera for mapping', () => send('allow', { on: true, agree: true }), 'primary', { 'data-ui': 'tm.allow' });
    tick.checked = A.agreed; allow.disabled = !A.agreed;
    tick.addEventListener('change', () => { A.agreed = tick.checked; allow.disabled = !A.agreed; });
    out.push(para('The camera is locked in Lean Mode. You can allow it for mapping, until the scan is done or for ten minutes. It never stays allowed after a restart.'),
      warnLight(), warnPhotos(), h('label', { class: 'tm-agree', for: 'tm-agree' }, tick, h('span', { text: 'Nobody here is sensitive to changing light, and the camera may take pictures.' })), row(allow));
    return out;
  }
  if (!d.words || d.phase !== 'failed') out.push(para('The camera must see the whole projected picture from a little to the side, and nothing may move. Room as dark as you can. The show stops during the scan, about a minute.'));
  if (!locked && a.permit) out.push(para('With the tablet\'s own camera: stand the tablet up firmly beside the projector. After you press Scan you have ' + LET_GO_S + ' seconds to let go of it.', 'tm-dim'));
  if (d.cameras && d.cameras.length > 1) {
    const s = h('select', { class: 'sel tm-select', 'aria-label': 'Camera' }, h('option', { value: '', text: 'Choose by itself (the rear one)' }), d.cameras.map((n, i) => h('option', { value: String(i), text: n })));
    s.value = A.camera;
    s.addEventListener('change', () => { A.camera = s.value; });
    out.push(h('label', { class: 'tm-amount' }, h('span', { text: 'Camera' }), s));
  }
  if (!a.permit) out.push(warnLight(), warnPhotos());
  out.push(row(big('Scan the wall', startCount, 'primary', { 'data-ui': 'tm.start-scan' }), d.cameras && !d.cameras.length ? big('Look for a camera again', () => send('cameras')) : null,
    a.permit ? big('Lock the camera', () => send('allow', { on: false })) : null));
  return out;
}
const warnLight = () => para('The projector will show black and white stripes. They change slowly, at most twice a second, but they are strong: do not start if anyone who is sensitive to flashing light or stripes can see them.');
const warnPhotos = () => para('The camera takes pictures of whatever is in front of it. They stay on this computer. One photo is kept with the scan until you throw it away.');

let timer = null;
function stopCount() { clearInterval(timer); timer = null; A.count = null; }
function startCount() {
  A.count = LET_GO_S;
  timer = setInterval(() => {
    A.count -= 1;
    if (A.count <= 0) {
      stopCount();
      if (S.live && S.live.showpilot && S.live.showpilot.on) cmd({ cmd: 'showpilot', on: false });      // the show stops for the scan, as the page says
      send('scan', Object.assign({ agree: true }, A.camera === '' ? {} : { camera: Number(A.camera) }));
    }
    paintScan();
  }, 1000);
  paintScan();
}
const pageCount = () => [para('Let go of the tablet. The scan starts in ' + A.count + ' seconds.'), row(big('Stop', () => { stopCount(); paintScan(); }, 'danger'))];

function pageWorking(d) {
  return [para(d.words || 'Working'), h('div', { class: 'tm-bar', role: 'progressbar', 'aria-valuenow': String(Math.round(100 * d.progress)), 'aria-valuemin': '0', 'aria-valuemax': '100' }, h('i', { style: 'width:' + Math.round(100 * d.progress) + '%' })),
    para('Stay out of the picture. If something disturbs it, it waits and goes on. ' + ((d.said || []).slice(-1)[0] || ''), 'tm-dim'), row(big('Stop', () => send('cancel'), 'danger', { 'data-ui': 'tm.stop-scan' }))];
}

function pageReview(d, a) {
  const out = [para(d.words)];
  const colour = (p) => COLOURS[(p.key - 1) % COLOURS.length];
  if (A.photo && d.photo) {
    const ns = 'http://www.w3.org/2000/svg', s = document.createElementNS(ns, 'svg');
    s.setAttribute('viewBox', '0 0 ' + d.photo[0] + ' ' + d.photo[1]);
    s.setAttribute('class', 'tm-photo');
    const img = document.createElementNS(ns, 'image');
    for (const [k, v] of [['href', A.photo], ['width', d.photo[0]], ['height', d.photo[1]]]) img.setAttribute(k, String(v));
    s.append(img);
    for (const p of d.proposals) {
      if (!p.use || !p.outline) continue;
      const g = document.createElementNS(ns, 'polygon');
      g.setAttribute('points', p.outline.map((q) => q.join(',')).join(' '));
      g.setAttribute('style', 'fill:none;stroke-width:' + d.photo[0] / 160 + ';stroke:' + colour(p));
      s.append(g);
    }
    out.push(s);
  }
  out.push(h('div', { class: 'tm-chips' }, ...d.proposals.map((p, i) => big((p.use ? '✓ ' : '') + p.name, () => send('set', { i, use: !p.use }), 'tm-chip' + (p.use ? ' on' : ''), { 'aria-pressed': String(!!p.use), style: 'border-color:' + colour(p) }))));
  const none = !d.proposals.some((p) => p.use);
  const apply = big('Use these', () => send('apply'), 'primary', { 'data-ui': 'tm.apply' });
  apply.disabled = none;
  out.push(row(big(a.preview ? 'Stop showing them' : 'Show them on the wall', () => send('preview', { on: !a.preview })), apply, big('Throw away', () => send('discard'), 'danger')),
    para('Then drag their corners where they do not fit.', 'tm-dim'));
  return out;
}

// The notice, on every page while the camera may be used in Lean Mode.
function paintNotice() {
  const a = live(), p = a && a.permit;
  if (!p || !p.on) { if (notice) { notice.remove(); notice = null; } return; }
  if (!notice) {
    notice = h('div', { class: 'tm-cam', role: 'status', 'data-ui': 'camera-notice' }, h('span', {}), btn('Lock it', () => send('allow', { on: false }), 'tm-btn'));
    document.body.append(notice);
  }
  const words = a.running && a.running !== 'cameras' && a.running !== 'set' ? 'The camera is looking at the wall.' : 'The camera is allowed for mapping, ' + Math.max(1, Math.ceil(p.left_s / 60)) + ' more min.';
  if (notice.firstChild.textContent !== words) notice.firstChild.textContent = words;
}
on('live', paintNotice);
