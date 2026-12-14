// The Setup sheet's Session log card, and what it needs from the server: GET /api/obs (is it on, where is the file, how many
// lines) and POST /api/obs {on} / {thumbs} (the switch). Where the log is kept is shown as text to copy: the panel never
// opens windows on the computer that runs Stage.
// The log is written by Stage (stage/obs.py): who changed what, and what the show looked like. These are routes, not commands:
// the Assistant and AI agents cannot send them. The LOG badge on the OUTPUT monitor is in status.js.
import { h, btn } from './ui.js';
import { getJson, postJson } from './api.js';
import { S, pushNotice } from './state.js';
import { addSetupCard } from './setup.js';

const TIP = 'Session log: Stage writes down every control change and who made it (you, the Assistant, an AI agent, the co-pilot, the Full show), '
  + 'and a small picture of the state now and then, into a text file on this computer. Nothing is sent anywhere. No sound, no lyrics and no camera pictures are kept.';
const THUMB_TIP = 'Pictures: also keep a small picture of the output every 10 seconds, next to the log. Off unless you switch it on. No picture is kept while a camera is open.';
let L = null, asked = -1e9, want = {}, at = {};

function ask() {
  asked = performance.now();
  getJson('/api/obs').then((d) => { if (L) { L.status = d; paint(S.live || {}); } }).catch(() => { if (L) { L.status = null; paint(S.live || {}); } });
}

function send(key, v) {
  want[key] = v; at[key] = performance.now();
  paint(S.live || {});
  postJson('/api/obs', { [key]: v }).then((d) => { if (L) { L.status = d; paint(S.live || {}); } })
    .catch(() => { delete want[key]; pushNotice('The session log could not be switched.', false); ask(); });
}

const size = (n) => (n >= 1048576 ? (n / 1048576).toFixed(1) + ' MB' : Math.max(1, Math.round(n / 1024)) + ' KB');

function paint(live) {
  if (!L) return;
  if (performance.now() - asked > 2000) ask();
  const st = L.status, has = !!(st && st.available);
  const val = (key, real) => (performance.now() - (at[key] || -1e9) < 1500 && key in want ? want[key] : real);
  const liveOn = live.obs && typeof live.obs.on === 'boolean' ? live.obs.on : !!(st && st.on);
  const onv = val('on', liveOn), th = val('thumbs', !!(st && st.thumbs));
  for (const [b, v] of [[L.on, onv], [L.thumbs, th]]) {
    b.setAttribute('aria-pressed', String(!!v));
    b.classList.toggle('on', !!v);
    b.textContent = v ? 'On' : 'Off';
    b.disabled = !has;
  }
  L.copy.disabled = !has;
  let t = 'This Stage keeps no session log.';
  if (has) {
    t = onv ? 'Writing ' + (st.file || 'a new file') + ': ' + (st.events || 0) + ' lines, ' + size(st.bytes || 0) + '.' : 'Off: nothing is written.';
    if (st.dropped > 0) t += ' ' + st.dropped + ' lines were left out because the computer was busy.';
    if (st.error) t += ' Problem: ' + st.error;
    t += ' Folder: ' + st.folder;
  }
  if (L.note.textContent !== t) L.note.textContent = t;
}

addSetupCard({
  order: 6,
  build() {
    L = { status: null };
    L.on = h('button', { type: 'button', class: 'btn toggle setup-switch', 'aria-label': 'Session log', 'aria-pressed': 'false', title: TIP, 'data-ui': 'setup.session_log' });
    L.on.addEventListener('click', () => send('on', L.on.getAttribute('aria-pressed') !== 'true'));
    L.thumbs = h('button', { type: 'button', class: 'btn toggle setup-switch', 'aria-label': 'Session log pictures', 'aria-pressed': 'false', title: THUMB_TIP, 'data-ui': 'setup.session_thumbs' });
    L.thumbs.addEventListener('click', () => send('thumbs', L.thumbs.getAttribute('aria-pressed') !== 'true'));
    L.copy = btn('Copy folder location', () => {
      const where = L.status && L.status.folder;
      if (where && navigator.clipboard) navigator.clipboard.writeText(where).then(() => pushNotice('Copied.', true), () => pushNotice('Copy it from the line below.', false));
      else pushNotice('Copy it from the line below.', false);
    }, '', { 'aria-label': 'Copy the session log folder location', title: 'Copy where the session logs are kept.', 'data-ui': 'setup.session_copy' });
    L.note = h('p', { class: 'dim', role: 'status', 'data-ui': 'setup.session_status' });
    asked = -1e9;
    return h('section', { class: 'setup-card', 'aria-label': 'Session log', title: TIP },
      h('h3', { text: 'Session log' }),
      h('div', { class: 'setup-line' }, L.on, h('span', { text: 'Write down every control change and who made it' })),
      h('div', { class: 'setup-line' }, L.thumbs, h('span', { text: 'Pictures: a small picture of the output every 10 seconds' })),
      h('div', { class: 'setup-line' }, L.copy),
      L.note,
      h('p', { class: 'dim', text: 'For looking at a set afterwards and for teaching small models to play. A text file on this computer: nothing is sent anywhere, and it holds no sound, no lyrics, no camera pictures and no passwords. The Assistant and AI agents cannot switch it off or delete it.' }));
  },
  paint,
  closed() { L = null; want = {}; at = {}; },
});
