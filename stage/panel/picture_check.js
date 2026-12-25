// The Picture check (stage/picturecheck.py): seven lights that say whether the projector shows what it should, where it should. The full row is in the Mapping tab; a small light
// with the worst of them stands in the bottom bar of every page. All words come from Stage: nothing is judged here. Never colour alone: each state has a sign and a word.
// The two pictures (the room as the projector sees it; the webcam while aiming) come from /api/check_picture.jpg, which answers only a browser on the computer that runs Stage.
import { h, btn } from './ui.js';
import { cmd, getBlob } from './api.js';
import { S, on } from './state.js';

const SIGN = { good: '\u2713', look: '!', stop: '\u2715', none: '\u2013' };
const WORD = { good: 'Good', look: 'Look', stop: 'Stop', none: 'Not checked' };
const ARROW = { up: '\u2191', down: '\u2193', left: '\u2190', right: '\u2192', back: '\u21a7' };
const ARROW_WORDS = { up: 'Tilt up', down: 'Tilt down', left: 'Turn left', right: 'Turn right', back: 'Move back' };
const packet = () => (S.live && S.live.picture) || null;
const send = (what, more) => cmd(Object.assign({ cmd: 'check_picture', do: what }, more || {}));
const setText = (el, t) => { if (el.textContent !== t) el.textContent = t; };
const show = (el, v) => { if (el.hidden === v) el.hidden = !v; };
export function agoWords(s) { return s === null || s === undefined ? '' : s < 60 ? 'just now' : s < 3600 ? Math.round(s / 60) + ' min ago' : Math.round(s / 3600) + ' h ago'; }
const chip = (state) => h('span', { class: 'pc-sign ' + state, 'aria-hidden': 'true', text: SIGN[state] });

let V = null, sig = '', url = null, seen = '', busyPic = false;

// ---------------------------------------------------------------- the row in the Mapping tab
export function pictureCard() {
  const v = V = {};
  v.run = btn('Check now', () => { const p = packet(); send('run', p && p.busy ? { during_show: true } : {}); }, 'primary', { 'data-ui': 'picture.run' });
  v.aim = btn('Help me aim', () => { const p = packet(); send('aim', p && p.busy ? { during_show: true } : {}); }, '', { 'data-ui': 'picture.aim', title: 'Squares stand still on the wall, and arrows here say which way to turn the laptop until its webcam sees the whole picture.' });
  v.stop = btn('Stop', () => send('stop'), 'danger', { 'data-ui': 'picture.stop' });
  v.fix = btn('Fix it', () => send('fix'), 'primary', { 'data-ui': 'picture.fix', title: 'Moves the whole mapping and what was measured of the room back onto their places. Undo takes it back.' });
  v.scan = btn('Scan and put back...', () => { v.sure.hidden = false; }, 'primary', { 'data-ui': 'picture.rescan', title: 'A scan of about 70 seconds shows exactly how to put the picture back, and then it is done. Undo takes it back.' });
  v.go = btn('Start the scan', () => { const p = packet(); v.sure.hidden = true; send('rescan', p && p.busy ? { agree: true, during_show: true } : { agree: true }); }, 'primary');
  v.sure = h('div', { class: 'pc-offer', role: 'note', hidden: true }, h('span', { text: 'For about 70 seconds the projector shows slowly changing stripes. Nobody who is sensitive to flashing light or stripes should look. Stand still, and do not touch the laptop.' }),
    v.go, btn('Not now', () => { v.sure.hidden = true; }));
  v.undo = btn('Undo', () => send('undo'), '', { 'data-ui': 'picture.undo', title: 'Takes the last Fix it back: the mapping and what was measured of the room.' });
  v.anyway = btn('Play anyway', () => send('anyway', { on: true }), '', { title: 'The pilots start mapping scenes although the check is red. You decide.' });
  v.auto = h('input', { type: 'checkbox', id: 'pc-auto' });
  v.auto.addEventListener('change', () => send('auto', { on: v.auto.checked }));
  v.ai = h('input', { type: 'checkbox', id: 'pc-ai' });
  v.ai.addEventListener('change', () => send('allow', { on: v.ai.checked }));
  v.words = h('p', { class: 'pc-words', role: 'status' });
  v.list = h('ul', { class: 'pc-lights' });
  v.pic = h('img', { class: 'pc-pic', alt: '', draggable: 'false' });
  v.arrows = h('div', { class: 'pc-arrows', 'aria-hidden': 'true' });
  v.cap = h('figcaption', { class: 'dim' });
  v.fig = h('figure', { class: 'pc-fig', hidden: true }, h('div', { class: 'pc-frame' }, v.pic, v.arrows), v.cap);
  v.offerWords = h('span', { text: '' });
  v.offer = h('div', { class: 'pc-offer', role: 'note', hidden: true }, v.offerWords);
  v.yes = btn('Check now', () => send('run'), 'primary');
  v.no = btn('Later', () => send('later'));
  v.allow = btn('Allow for this session', () => send('allow', { on: true }), 'primary');
  v.deny = btn('No', () => send('allow', { on: false }));
  v.offer.append(v.yes, v.no, v.allow, v.deny);
  // One line until it is opened: the mapping's own picture needs the room. The line shows the seven signs and the words.
  v.signs = h('span', { class: 'pc-signs' });
  v.short = h('span', { class: 'pc-short', text: '' });
  v.root = h('details', { class: 'pc', role: 'region', 'aria-label': 'Picture check', 'data-ui': 'mapping.picture' }, h('summary', { class: 'pc-sum' }, h('b', { text: 'Picture check' }), v.signs, v.short), v.offer,
    h('div', { class: 'row-inline' }, v.run, v.aim, v.stop, v.fix, v.scan, v.undo, v.anyway), v.sure, v.words, v.list, v.fig,
    h('label', { class: 'pc-tick' }, v.auto, ' Check by itself when an output opens (off until you choose it)'),
    h('label', { class: 'pc-tick' }, v.ai, ' AI helpers may start the check until Stage closes'),
    h('p', { class: 'dim hint', text: 'A webcam looks at three dim, still pictures. It is on only while it checks. Its pictures stay in this computer\'s memory, are never sent, and are gone at the next check. No AI and no internet are needed.' }));
  sig = '';
  paint();
  return v.root;
}

function lightRow(x) {
  return h('li', { class: 'pc-light ' + x.state, 'data-light': x.name }, chip(x.state), h('b', { text: x.title }), h('span', { class: 'pc-state', text: WORD[x.state] }), h('p', { text: x.words }));
}

async function picture(what) {
  if (busyPic) return;
  busyPic = true;
  try {
    const b = await getBlob('/api/check_picture.jpg?what=' + what);
    if (b && V) { if (url) URL.revokeObjectURL(url); url = URL.createObjectURL(b); V.pic.src = url; }
  } catch { /* another computer, or no picture: the words stay */ } finally { busyPic = false; }
}

function paint() {
  const p = packet(), v = V;
  if (!v || !p) return;
  const aiming = p.running === 'aim', on = !!p.running;
  show(v.run, !on); show(v.aim, !on); show(v.stop, on); show(v.fix, !on && p.can_fix); setText(v.fix, (p.vague || []).length ? 'Put back all the same' : 'Fix it'); show(v.scan, !on && p.can_rescan); if (on || !p.can_rescan) v.sure.hidden = true; show(v.undo, !on && p.can_undo); show(v.anyway, !!p.holds && !p.anyway);
  setText(v.run, p.busy ? 'Interrupt the show and check' : 'Check now');
  v.run.title = (p.busy ? 'Now ' + p.busy + '. ' : '') + 'About ' + p.seconds + ' seconds. The show is off the wall meanwhile and comes back by itself.';
  setText(v.words, (p.running === 'rescan' ? 'Scanning: about 70 seconds. Stand still and out of the light.' : p.running === 'picture' ? 'Checking: about ' + p.seconds + ' seconds. Stand still and out of the light.' : p.words) + (p.lights.length && !on ? ' (' + agoWords(p.ago) + (p.old ? ': check again' : '') + ')' : ''));
  if (v.auto.checked !== p.auto && document.activeElement !== v.auto) v.auto.checked = p.auto;
  if (v.ai.checked !== p.allowed && document.activeElement !== v.ai) v.ai.checked = p.allowed;
  const asks = !!p.asked && !p.allowed;
  show(v.offer, !on && (asks || p.offer));
  setText(v.offerWords, asks ? 'An AI helper asks to check the picture with the webcam.' : 'Does the picture still fit the room? A check takes about ' + p.seconds + ' seconds.');
  show(v.yes, !asks); show(v.no, !asks); show(v.allow, asks); show(v.deny, asks);
  const wants = on || (!on && (asks || p.offer));
  if (wants && !v.wanted) v.root.open = true;                // it is at work, or a question waits: seen once, a person may fold it again
  v.wanted = wants;
  setText(v.short, p.lights.length || on ? v.words.textContent : 'Not checked yet: does the picture still lie where it belongs?');
  const now = JSON.stringify(p.lights);
  if (now !== sig) { sig = now; v.list.replaceChildren(...p.lights.map(lightRow)); v.signs.replaceChildren(...p.lights.map((x) => { const c = chip(x.state); c.title = x.title + ': ' + WORD[x.state]; return c; })); }
  const what = aiming ? 'webcam' : p.images.includes('map') ? 'map' : '';
  show(v.fig, !!what);
  if (what === 'webcam') picture(what); else if (what && seen !== what + sig) { seen = what + sig; picture(what); }
  if (!what) seen = '';
  v.pic.alt = aiming ? 'What the webcam sees now' : 'The room as the projector sees it, with the outlines of the mapping';
  setText(v.cap, aiming ? (p.arrows.length ? p.arrows.map((a) => ARROW_WORDS[a]).join(', ') + '. ' : '') + 'Turn the laptop slowly.' : 'The room as the projector sees it. The coloured lines are your mapping: they should lie on the edges of the things.');
  const a = aiming ? p.arrows.join() : '';
  if (v.arrows.dataset.a !== a) { v.arrows.dataset.a = a; v.arrows.replaceChildren(...(aiming ? p.arrows : []).map((x) => h('span', { class: 'pc-arrow ' + x, text: ARROW[x] }))); }
}

// ---------------------------------------------------------------- the small light on every page
export function initPictureLight(bar, open) {
  const sign = chip('none'), words = h('span', { class: 'pc-mini-words', text: 'Picture' });
  const b = h('button', { type: 'button', class: 'btn pc-mini', hidden: true, 'data-ui': 'picture.light' }, sign, words);
  b.addEventListener('click', open);
  bar.insertBefore(b, bar.children[1] || null);          // after the line of help
  const upd = () => {
    const p = packet();
    show(b, !!p && (p.lights.length > 0 || !!p.running || p.offer || !!p.asked));
    if (!p || b.hidden) return;
    const st = p.running ? 'none' : p.old ? 'none' : p.state;
    sign.className = 'pc-sign ' + st; setText(sign, SIGN[st]);
    const t = p.camera_on ? 'Webcam on: ' + (p.running === 'aim' ? 'aiming' : 'checking') : p.asked ? 'An AI asks to check' : p.lights.length ? 'Picture: ' + WORD[st].toLowerCase() : 'Check the picture?';
    setText(words, t);
    b.classList.toggle('camera', !!p.camera_on);
    b.setAttribute('aria-label', t + (p.lights.length ? ', checked ' + agoWords(p.ago) : '') + '. Opens the Mapping tab.');
    b.title = p.words || 'Opens the Picture check in the Mapping tab.';
  };
  on('live', () => { upd(); paint(); });
}
