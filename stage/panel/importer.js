// "Add video or image": the choose-files sheet, the uploads (XMLHttpRequest, for progress) and the import job list.
// The server cuts a video into loops, or makes a still image one clip; this file only sends it and shows what the server says.
import { h, btn, plural } from './ui.js';
import { TOKEN, getJson, postJson } from './api.js';
import { visionPicker, external, openBeatmapEditor } from './vision.js';

const VIDEOS = ['.mp4', '.mov', '.m4v', '.mkv', '.webm', '.avi'];
const IMAGES = ['.png', '.webp', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.gif'];      // loopkit.stills.IMAGE_EXTS
const ALLOWED = [...VIDEOS, ...IMAGES];
const SUGGEST = ['veo', 'engine', 'phone'];
const LENGTHS = [4, 8, 16];
const NEON = [['', 'As it is'], ['still', 'As neon'], ['run', 'As neon, light runs along the tubes']];
const CLOSURES = [['auto', 'Auto'], ['crossfade', 'Crossfade'], ['pingpong', 'Bounce (ping-pong)'], ['exact', 'None']];
const MAX_TAGS = 8;
// Where the file is from (loopkit.sidecar.ORIGINS): written into the clip so public starter packs only take what may be shared.
const ORIGINS = [['made', 'I made it'], ['owned', 'I own it or have rights'], ['external', 'From somewhere else']];
const DEFAULT_ORIGIN = 'external';                     // the safe default: not shareable until the user says otherwise
const ORIGIN_KEY = 'stage.import.origin';
const MAX_CREDIT = 200;                                // loopkit.sidecar.MAX_CREDIT
const lastOrigin = () => {
  let v = null;
  try { v = localStorage.getItem(ORIGIN_KEY); } catch { /* storage blocked: the default */ }
  return ORIGINS.some(([o]) => o === v) ? v : DEFAULT_ORIGIN;
};
const rememberOrigin = (v) => { try { localStorage.setItem(ORIGIN_KEY, v); } catch { /* storage blocked: not remembered */ } };
const ext = (name) => { const i = name.lastIndexOf('.'); return i < 0 ? '' : name.slice(i).toLowerCase(); };
const stripExt = (name) => { const i = name.lastIndexOf('.'); return i > 0 ? name.slice(0, i) : name; };
const isStill = (f) => IMAGES.includes(ext(f.name));
const isMedia = (f) => ALLOWED.includes(ext(f.name)) || (f.type || '').startsWith('video/');
const hasFiles = (e) => !!e.dataTransfer && [...(e.dataTransfer.types || [])].includes('Files');

let hooks = { onDone() {}, arm() {} };
let listBox = null, statusEl = null;
let uploads = [];             // this page's uploads: {id, file, q, state: waiting | uploading, pct, xhr, error}
let jobs = [];                // the server's list, newest first
let known = null;             // job id -> last seen state (null until the first answer)
let pollT = null, parked = false, upN = 0, lastSig = '', lastFrame = '';
let overlay = null;

export const importSheetOpen = () => !!overlay;
export function closeImportSheet() { if (overlay) { overlay.remove(); overlay = null; } }

const FRIENDLY = {
  413: 'That file is too big. The limit is 2 GB.',
  415: 'Stage cannot read that kind of file. Use a video (.mp4, .mov, .m4v, .mkv, .webm, .avi) or an image or GIF (.png, .webp, .jpg, .tif, .bmp, .gif).',
  429: 'Too many videos are waiting. Try again when some have finished.',
  507: 'The computer has no room left for this file. Free some disk space and add it again.',
};
const friendly = (status) => FRIENDLY[status] || ('The server refused the upload (code ' + status + ').');
const LOST = 'Connection lost. The file was not sent. Add it again when the connection is back.';

// ---------------------------------------------------------------- building the pieces (the library pane places them)
export function createImporter(h2) {
  hooks = h2;
  const input = h('input', { type: 'file', multiple: true, accept: 'video/*,.mkv,.avi,.m4v,.png,.webp,.jpg,.jpeg,.tif,.tiff,.bmp,.gif', class: 'filein', 'aria-label': 'Choose video or image files', hidden: true });
  input.addEventListener('change', () => { const files = [...input.files]; input.value = ''; if (files.length) openSheet(files); });
  const button = btn('Add video or image', () => input.click(), 'primary', { 'aria-label': 'Add a video or image' });
  statusEl = h('div', { class: 'imp-status dim', role: 'status', hidden: true });
  listBox = h('div', { class: 'imports', 'aria-label': 'Imports' });
  listBox.addEventListener('click', onListClick);
  window.addEventListener('dragover', (e) => { if (hasFiles(e)) e.preventDefault(); });      // a file dropped off target must not open in the tab
  window.addEventListener('drop', (e) => { if (hasFiles(e)) e.preventDefault(); });
  document.addEventListener('visibilitychange', () => { if (!document.hidden && parked) { parked = false; poll(); } });
  poll();                                                                                       // once, to show what the server already has
  return { button, input, statusEl, listBox };
}

// Dropping video or image files from the desktop onto `root` (while `active()`): a highlight, then the sheet. Anything that is not
// a file (a library clip being dragged to the grid) is left alone.
export function attachDrop(root, active) {
  let depth = 0;
  const off = () => { depth = 0; root.classList.remove('dropfiles'); };
  root.addEventListener('dragenter', (e) => { if (hasFiles(e) && active()) { depth += 1; root.classList.add('dropfiles'); } });
  root.addEventListener('dragover', (e) => { if (hasFiles(e) && active()) { e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; } });
  root.addEventListener('dragleave', (e) => { if (hasFiles(e) && --depth <= 0) off(); });
  root.addEventListener('drop', (e) => {
    if (!hasFiles(e) || !active()) return;
    e.preventDefault();
    off();
    const files = [...e.dataTransfer.files];
    const media = files.filter(isMedia);
    if (!media.length) { say('Those are not videos or images. Drop .mp4, .mov, .m4v, .mkv, .webm, .avi, .png, .webp, .jpg, .tif, .bmp or .gif files.'); return; }
    if (media.length < files.length) say('Skipped ' + plural(files.length - media.length, 'file') + ' that ' + (files.length - media.length === 1 ? 'is' : 'are') + ' not a video or image.');
    openSheet(media);
  });
}

function say(text) { statusEl.textContent = text; statusEl.hidden = !text; }

// ---------------------------------------------------------------- the sheet
function openSheet(files) {
  closeImportSheet();
  say('');
  const items = files.map((f) => ({ file: f, still: isStill(f), name: stripExt(f.name), tags: [], lengths: new Set(LENGTHS), bpm: null, closure: 'auto', origin: lastOrigin(), credit: '', neon: '', vision: visionPicker() }));
  const rows = h('div', { class: 'imp-items' }, items.map(itemRow));
  const err = h('p', { class: 'imp-err', role: 'alert', hidden: true });
  const start = () => {
    for (const it of items) {
      if (!it.name.trim()) return fail(err, 'Every file needs a name.');
      if (!it.still && !it.vision.ready()) return fail(err, 'Tick the box to allow the frames of ' + it.file.name + ' to be sent to Gemini, or pick another choice for the key moments.');
      if (it.still) continue;                                   // a still image is one clip: no lengths, tempo or closure to check
      if (!it.lengths.size) return fail(err, 'Pick at least one loop length for ' + it.file.name + '.');
      if (it.bpm !== null && !(it.bpm >= 20 && it.bpm <= 300)) return fail(err, 'The tempo must be between 20 and 300, or left empty to read it from the picture.');
    }
    for (const it of items) {
      const q = new URLSearchParams();
      q.set('name', it.name.trim());
      if (it.tags.length) q.set('tags', it.tags.join(','));
      q.set('origin', it.origin);
      if (!it.still && it.vision.value() !== 'off') {                 // opt-in for this import only, never remembered
        q.set('vision_events', it.vision.value());
        if (external(it.vision.value())) q.set('confirm_external', '1');   // only from the ticked consent box
        if (it.vision.keepBpm()) q.set('keep_bpm', '1');                  // default: the key points set the tempo (restorable)
      }
      if (it.credit.trim()) q.set('credit', it.credit.trim().slice(0, MAX_CREDIT));
      if (it.still) {
        q.set('beats', String(it.neon === 'run' ? 8 : LENGTHS[0]));     // the server makes one clip of the first length
        if (it.neon) q.set('neon', it.neon);
      }
      else {
        q.set('beats', [...it.lengths].sort((a, b) => a - b).join(','));
        if (it.bpm !== null) q.set('bpm', String(it.bpm));   // left empty: the server reads the tempo from the picture's motion
        q.set('closure', it.closure);
      }
      uploads.push({ id: ++upN, file: it.file, q: q.toString(), state: 'waiting', pct: 0, xhr: null, error: null });
    }
    closeImportSheet();
    render();
    pump();
  };
  const sheet = h('div', { class: 'imp-sheet', role: 'dialog', 'aria-label': 'Add video or image' },
    h('div', { class: 'drv-head' }, h('h2', { text: 'Add video or image' }), btn('Cancel', closeImportSheet)),
    items.some((it) => !it.still) ? h('p', { class: 'dim', text: 'Loops are cut to whole beats at this tempo; Stage stretches them to the live tempo.' }) : null,
    rows, err,
    h('div', { class: 'row-inline' }, btn('Start', start, 'primary'), btn('Cancel', closeImportSheet)));
  overlay = h('div', { class: 'imp-overlay' }, sheet);
  overlay.addEventListener('pointerdown', (e) => { if (e.target === overlay) closeImportSheet(); });
  document.body.appendChild(overlay);
}
function fail(el, text) { el.textContent = text; el.hidden = false; }

function itemRow(it) {
  const name = h('input', { type: 'text', class: 'txt', maxlength: 60, 'aria-label': 'Name', value: it.name });
  name.addEventListener('input', () => { it.name = name.value; });
  // tags: chips, a text box (Enter or comma adds), and the suggestions
  const chips = h('div', { class: 'chips wrap' });
  const draw = () => {
    chips.replaceChildren(...it.tags.map((t) => btn(t + ' ×', () => { it.tags = it.tags.filter((x) => x !== t); draw(); }, 'chip on', { 'aria-label': 'Remove tag ' + t })),
      ...SUGGEST.filter((s) => !it.tags.includes(s)).map((s) => btn('+ ' + s, () => add(s), 'chip', { 'aria-label': 'Add tag ' + s })));
  };
  const add = (raw) => {
    const t = String(raw).toLowerCase().replace(/[,\s]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 32);
    if (t && !it.tags.includes(t) && it.tags.length < MAX_TAGS) { it.tags.push(t); draw(); }
  };
  const tagIn = h('input', { type: 'text', class: 'txt', placeholder: 'Add a tag, press Enter', 'aria-label': 'Tags', maxlength: 40 });
  tagIn.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ',') { e.preventDefault(); add(tagIn.value); tagIn.value = ''; } });
  tagIn.addEventListener('blur', () => { if (tagIn.value.trim()) { add(tagIn.value); tagIn.value = ''; } });
  draw();
  const lengths = h('div', { class: 'row-inline' }, LENGTHS.map((b) => {
    const t = h('button', { type: 'button', class: 'btn toggle on', 'aria-pressed': 'true', text: b + ' beats' });
    t.addEventListener('click', () => {
      if (it.lengths.has(b)) it.lengths.delete(b); else it.lengths.add(b);
      const on = it.lengths.has(b);
      t.classList.toggle('on', on); t.setAttribute('aria-pressed', String(on));
    });
    return t;
  }));
  const bpm = h('input', { type: 'number', class: 'num', min: 20, max: 300, step: 1, 'aria-label': 'Tempo to cut at', placeholder: 'auto', title: 'Empty: the tempo is read from the clip\'s own motion. A number you type is used as it is.' });
  bpm.addEventListener('input', () => { it.bpm = bpm.value.trim() === '' ? null : Number(bpm.value); });
  const closure = h('select', { class: 'sel', 'aria-label': 'Loop closure' }, CLOSURES.map(([v, l]) => h('option', { value: v, text: l })));
  closure.addEventListener('change', () => { it.closure = closure.value; });
  const origin = h('select', { class: 'sel', 'aria-label': 'Where is this from?' },
    ORIGINS.map(([v, l]) => h('option', { value: v, text: l })));
  origin.value = it.origin;
  origin.addEventListener('change', () => { it.origin = origin.value; rememberOrigin(origin.value); });
  const credit = h('input', { type: 'text', class: 'txt', maxlength: MAX_CREDIT, 'aria-label': 'Credit / source',
    placeholder: 'Optional: artist name or a link' });
  credit.addEventListener('input', () => { it.credit = credit.value; });
  const head = [h('strong', { class: 'imp-file', text: it.file.name }),
    h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Name' }), name),
    h('div', { class: 'fld' }, h('span', { class: 'clabel', text: 'Tags' }), tagIn, chips),
    h('div', { class: 'two' },
      h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Where is this from?' }), origin),
      h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Credit / source' }), credit))];
  if (it.still) {
    const neon = h('select', { class: 'sel', 'aria-label': 'How to show it' }, NEON.map(([v, l]) => h('option', { value: v, text: l })));
    neon.addEventListener('change', () => { it.neon = neon.value; });
    return h('div', { class: 'imp-item' }, ...head,
      h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'How to show it' }), neon),
      h('p', { class: 'dim', text: 'Neon: black lines become glass tubes in the colours beside them, large black areas become outlines. Best with drawings; a photo gives its edges.' }),
      h('p', { class: 'dim', text: 'A still image becomes one clip that holds its picture. Transparency is kept. An animated GIF becomes a moving loop.' }));
  }
  return h('div', { class: 'imp-item' }, ...head,
    h('div', { class: 'fld' }, h('span', { class: 'clabel', text: 'Loop lengths' }), lengths),
    h('div', { class: 'two' },
      h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Tempo to cut at (BPM, empty = read from the picture)' }), bpm),
      h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Closing the loop' }), closure)),
    h('div', { class: 'fld' }, h('span', { class: 'clabel', text: 'Label key moments (optional)' }), it.vision.el));
}

// ---------------------------------------------------------------- uploading, one after another
function pump() {
  if (uploads.some((u) => u.state === 'uploading')) return;
  const next = uploads.find((u) => u.state === 'waiting');
  if (next) upload(next);
}

function upload(u) {
  u.state = 'uploading';
  const xhr = new XMLHttpRequest();
  u.xhr = xhr;
  xhr.open('POST', '/api/library/import?' + u.q);
  xhr.setRequestHeader('X-Token', TOKEN);
  xhr.setRequestHeader('X-Filename', encodeURIComponent(u.file.name));
  xhr.setRequestHeader('Content-Type', 'application/octet-stream');
  xhr.upload.onprogress = (e) => {
    if (!e.lengthComputable) return;
    const pct = Math.floor((e.loaded / e.total) * 100);
    if (pct !== u.pct) { u.pct = pct; render(); }
  };
  const done = (ok, error) => {
    u.xhr = null;
    if (ok) uploads = uploads.filter((x) => x !== u);
    else { u.state = 'failed'; u.error = error; }
    render();
    pump();
    pollNow();
  };
  xhr.onload = () => (xhr.status >= 200 && xhr.status < 300 ? done(true) : done(false, friendly(xhr.status)));
  xhr.onerror = () => done(false, LOST);
  xhr.onabort = () => { uploads = uploads.filter((x) => x !== u); u.xhr = null; render(); pump(); };
  xhr.send(u.file);
  render();
}

// ---------------------------------------------------------------- the job list from the server
const unfinished = (j) => ['uploading', 'queued', 'running'].includes(j.state);

function pollNow() { clearTimeout(pollT); pollT = null; poll(); }

async function poll() {
  pollT = null;
  if (document.hidden) { parked = true; return; }
  try {
    const r = await getJson('/api/library/imports');
    jobs = Array.isArray(r.jobs) ? r.jobs : [];
    say('');
    if (known !== null) for (const j of jobs) if (j.state === 'done' && known.get(j.id) !== 'done') hooks.onDone(j.clips || []);
    known = new Map(jobs.map((j) => [j.id, j.state]));
  } catch {
    if (jobs.some(unfinished)) say('Connection lost. The list will update when it is back.');
  }
  render();
  if (jobs.some(unfinished)) pollT = setTimeout(poll, 1000);       // not at all when everything is finished
}

const STATE_TEXT = { uploading: 'Receiving...', queued: 'Waiting', running: 'Cutting loops...', cancelled: 'Cancelled' };
function jobText(j) {
  if (j.state === 'done') return 'Done: ' + plural((j.clips || []).length, 'loop');
  if (j.state === 'failed') return 'Failed: ' + (j.error || 'something went wrong');
  return STATE_TEXT[j.state] || j.state;
}

function paintUpload(u) {
  const row = listBox.querySelector('[data-up="' + u.id + '"]'), bar = row && row.querySelector('.imp-bar');
  if (!bar) return;
  row.querySelector('.imp-state').textContent = 'Uploading ' + u.pct + '%';
  bar.setAttribute('aria-valuenow', String(u.pct));
  bar.firstChild.style.width = u.pct + '%';
}

function render() {
  if (!listBox) return;
  const sending = new Set(uploads.filter((u) => u.state === 'uploading').map((u) => u.file.name));
  const shown = jobs.filter((j) => !(j.state === 'uploading' && sending.has(j.filename))).slice(0, 12);
  const sig = JSON.stringify([uploads.map((u) => [u.id, u.state, u.pct, u.error]), shown.map((j) => [j.id, j.state, j.vision, (j.clips || []).length, j.error, (j.lines || []).slice(-1)])]);
  if (sig === lastSig) return;
  // Only how far the uploads are has changed: the rows stay, so that a finger already on its way to Cancel does not miss a button that was drawn anew.
  const frame = JSON.stringify([uploads.map((u) => [u.id, u.state, u.error]), JSON.parse(sig)[1]]);
  lastSig = sig;
  if (frame === lastFrame) { for (const u of uploads) if (u.state === 'uploading') paintUpload(u); return; }
  lastFrame = frame;
  const rows = [];
  for (const u of uploads) {
    const pct = u.state === 'uploading' ? u.pct : 0;
    rows.push(h('div', { class: 'imp-row', 'data-up': u.id },
      h('strong', { class: 'imp-name', text: u.file.name }),
      u.state === 'failed'
        ? h('span', { class: 'imp-state bad', text: u.error })
        : [h('span', { class: 'imp-state', text: u.state === 'waiting' ? 'Waiting to upload' : 'Uploading ' + pct + '%' }),
          h('span', { class: 'imp-bar', role: 'progressbar', 'aria-valuemin': 0, 'aria-valuemax': 100, 'aria-valuenow': pct, 'aria-label': 'Upload of ' + u.file.name }, h('i', { style: 'width:' + pct + '%' }))],
      u.state === 'failed' ? btn('Dismiss', null, 'sq wide', { 'data-act': 'dismiss-up', 'data-up': u.id }) : btn('Cancel', null, 'sq wide', { 'data-act': 'cancel-up', 'data-up': u.id, 'aria-label': 'Cancel the upload of ' + u.file.name })));
  }
  for (const j of shown) {
    const last = (j.lines || []).slice(-1)[0];
    rows.push(h('div', { class: 'imp-row job ' + j.state, 'data-job': j.id },
      h('strong', { class: 'imp-name', text: j.name || j.filename }),
      h('span', { class: 'imp-state' + (j.state === 'failed' ? ' bad' : ''), text: jobText(j) }),
      j.state === 'running' && last ? h('small', { class: 'dim imp-line', text: last }) : null,
      unfinished(j) ? btn('Cancel', null, 'sq wide', { 'data-act': 'cancel-job', 'data-job': j.id, 'aria-label': 'Cancel the import of ' + (j.name || j.filename) }) : null,
      j.state === 'done' && (j.clips || []).length && j.vision && j.vision !== 'off' ? btn('Key points', null, 'sq wide', { 'data-act': 'keypoints', 'data-slug': j.clips[0], title: 'See the key points the model found on the beat grid, the tempo they gave, and edit or confirm them' }) : null,
      j.state === 'done' && (j.clips || []).length ? btn('Put on grid', null, 'sq wide primary', { 'data-act': 'put', 'data-slug': j.clips[0] }) : null));
  }
  listBox.replaceChildren(...rows);
}

function onListClick(e) {
  const b = e.target.closest('[data-act]');
  if (!b) return;
  const act = b.dataset.act;
  if (act === 'cancel-up') {
    const u = uploads.find((x) => x.id === Number(b.dataset.up));
    if (!u) return;
    if (u.xhr) u.xhr.abort();                       // onabort removes it
    else { uploads = uploads.filter((x) => x !== u); render(); }
  } else if (act === 'dismiss-up') { uploads = uploads.filter((x) => x.id !== Number(b.dataset.up)); render(); }
  else if (act === 'cancel-job') postJson('/api/library/imports/cancel', { job: Number(b.dataset.job) }).then(pollNow, () => say('Connection lost. The cancel was not sent.'));
  else if (act === 'put') hooks.arm(b.dataset.slug);
  else if (act === 'keypoints') openBeatmapEditor(b.dataset.slug, null).catch((e) => say(String(e.message || e)));
}

