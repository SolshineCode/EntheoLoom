// A photo from another place, for automatic mapping: Stage shows a still pattern, a person photographs it with a phone from anywhere,
// and the photo comes in here by the file picker or by dropping it (stage/mapping/automap.py: `still`, POST /api/automap/view). The
// phone page (phone.js) has the same button when Stage was started for phones. Nothing here opens the network.
import { h, btn } from './ui.js';
import { cmd, TOKEN } from './api.js';

const P = { note: '', bad: false, busy: false };
const send = (op, more) => cmd(Object.assign({ cmd: 'automap', op }, more || {}));
const TYPES = 'image/jpeg,image/png,image/webp,image/heic,image/heif,.heic,.heif';

// Send one file. Resolves to '' or what is wrong with it, in words.
export async function sendPhoto(file) {
  if (!file) return 'No file was chosen.';
  if (file.size > 120 * 1024 * 1024) return 'The photo is larger than 120 MB. Send it in the phone\'s normal size.';
  try {
    const r = await fetch('/api/automap/view', { method: 'POST', headers: { 'X-Token': TOKEN, 'X-Stage-Client': 'panel', 'Content-Type': 'application/octet-stream' }, body: file });
    if (r.ok) return '';
    const d = await r.json().catch(() => ({}));
    return d.error || 'The photo was not taken (' + r.status + ').';
  } catch { return 'The photo could not be sent. Is Stage still running?'; }
}

async function take(files, repaint) {
  const list = [...files].filter((f) => f && f.size);
  if (!list.length || P.busy) return;
  P.busy = true; P.bad = false;
  for (const [i, f] of list.entries()) {
    P.note = list.length > 1 ? 'Sending photo ' + (i + 1) + ' of ' + list.length + '...' : 'Sending the photo...';
    repaint();
    let why = await sendPhoto(f);
    for (let k = 0; k < 120 && /still busy/.test(why); k++) { await new Promise((ok) => setTimeout(ok, 500)); why = await sendPhoto(f); }      // the one before is being read
    P.note = why; P.bad = !!why;
    if (why) break;
  }
  P.busy = false;
  repaint();
}

// The block on the automatic mapping page. `d` is GET /api/automap.
export function photoBlock(d, repaint, open) {
  const input = h('input', { type: 'file', accept: TYPES, multiple: '', 'aria-label': 'Photos from another place', hidden: true });
  input.addEventListener('change', () => { take(input.files, repaint); input.value = ''; });
  const reading = d.running === 'photo', on = !!d.still, n = (d.photos || []).length;
  const drop = h('div', { class: 'auto-drop', tabindex: '0', role: 'button', 'aria-label': 'Choose photos, or drop them here' },
    h('b', { text: reading ? 'Reading the photo...' : P.busy ? P.note : 'Drop a photo here, or tap to choose one' }), h('span', { class: 'dim hint', text: 'JPEG, PNG or WebP. Several are welcome.' }));
  drop.addEventListener('click', () => input.click());
  drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); } });
  drop.addEventListener('dragover', (e) => { e.preventDefault(); e.stopPropagation(); drop.classList.add('over'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('over'));
  drop.addEventListener('drop', (e) => { e.preventDefault(); e.stopPropagation(); drop.classList.remove('over'); take(e.dataTransfer.files, repaint); });
  const show = (kind) => () => send('still', d.still === kind ? { on: false } : { on: true, kind });
  const kindBtn = (kind, text, title) => btn(d.still === kind ? 'Take it down' : text, show(kind), 'toggle' + (d.still === kind ? ' on' : ''), { 'aria-pressed': String(d.still === kind), title, disabled: !!d.running && !on });
  return h('details', Object.assign({ class: 'auto-more' }, open || on || n || P.note ? { open: '' } : {}), h('summary', { text: 'A photo from another place' + (n ? ' (' + n + ')' : '') }),
    h('p', { text: 'Optional. A phone sees behind things that hide from the webcam, and checks what was measured. The pattern stands still: nothing flashes.' }),
    h('ol', { class: 'auto-todo' },
      h('li', null, 'Put the pattern on the wall: ', kindBtn('large', 'Show the pattern', 'A still field of small squares, in place of the show, until you take it down.'), ' ',
        kindBtn('small', 'Show the fine one', 'Smaller squares, for leaves and other thin things. It needs a sharp photo from close by.')),
      h('li', { text: 'Photograph it from any other place, wherever you like. Hold still, no flash. If it glares on the phone\'s screen, tap the bright part first.' }),
      h('li', { text: 'Bring the photo here. If this panel is open on the phone itself, you can take it right here.' })),
    drop, input, P.note && !P.busy ? h('p', { class: P.bad ? 'auto-bad' : 'auto-say', role: 'status', text: P.note }) : null,
    d.photo_words ? h('p', { class: 'auto-say', role: 'status', text: d.photo_words }) : null,
    n ? h('ul', { class: 'auto-photos' }, d.photos.map((p, i) => h('li', null, h('b', { text: p.title }), ' ' + p.markers + ' of ' + p.of + ' squares, sees ' + Math.round(p.share * 100) + '% of the picture'
      + (p.check ? p.check.verdict === 'same' ? ', fits the rest' : p.check.verdict === 'unsure' ? ', fits only partly' : ', could not be checked' : '') + '. ',
    btn('Leave out', () => send('forget', { i: i + 1 }), '', { 'aria-label': 'Leave out ' + p.title, title: 'Forget this photo and what was found only in it.' })))) : null,
    d.seen ? h('p', { class: 'dim hint', text: d.seen }) : null);
}
// The phone's own card: there only while the still pattern is on the wall.
export function wallPhotoCard() {
  const note = h('p', { class: 'dim', role: 'status', text: '' });
  const input = h('input', { type: 'file', accept: 'image/*', capture: 'environment', 'aria-label': 'Photo of the wall', hidden: true });
  const go = btn('Photograph the wall', () => input.click(), 'phone-btn primary');
  input.addEventListener('change', async () => {
    const f = input.files[0];
    input.value = '';
    if (!f) return;
    go.disabled = true; note.textContent = 'Sending the photo...';
    const why = await sendPhoto(f);
    note.textContent = why || 'Sent. What it shows appears on the computer. Take another from a different place if you like.';
    go.disabled = false;
  });
  const card = h('section', { class: 'phone-card', 'aria-label': 'Photo of the wall', hidden: true },
    h('p', { text: 'A pattern of small squares is on the wall. Photograph it from any place, without flash, holding still.' }), go, input, note);
  return { card, paint(live) { card.hidden = !(live && live.mapping && live.mapping.auto && live.mapping.auto.still); } };
}
export const photoNote = () => P.note + P.busy;
