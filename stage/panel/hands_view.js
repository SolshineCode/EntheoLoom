// Live hands (stage/livehands): a camera sees your own two hands and the hands drawn on the wall do what yours do. One self-contained view:
// a card in Setup today; where the page has a region #page-hands (the panel with tabs), it is that tab. And a sign that stands on every
// page while the camera is on, or while an AI helper asks for it. The camera picture and the points come from /api/livehands/view and
// /picture, which answer only a browser on the computer that runs Stage; everything else is in the live packet's `livehands`.
import { h, btn, makeSelect, tapOnce } from './ui.js';
import { getJson, getBlob, sender, cmd } from './api.js';
import { S, on } from './state.js';
import { addSetupCard } from './setup.js';
import { plainSlider } from './control.js';

const VIEW_MS = 80, PICTURE_EVERY = 3;
const BONES = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12], [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [0, 17]];
const MODES = [['follow', 'Follow me', 'The drawn hands do what your hands do.'], ['mudra', 'Mudra', 'The drawn hands go where yours go and hold the last mudra you showed, in its clean form.'],
  ['free', 'Free', 'The drawn hands move by themselves. Your gestures still start what you set below.']];
const GESTURES = [['open', 'Open hand'], ['fist', 'Fist'], ['point', 'Pointing finger'], ['two', 'Two fingers'], ['horns', 'Horns'], ['thumb up', 'Thumb up'], ['pinch', 'Pinch'],
  ['gyan', 'Gyan mudra (thumb and index finger)'], ['shuni', 'Shuni mudra (thumb and middle finger)'], ['prithvi', 'Prithvi mudra (thumb and ring finger)'], ['buddhi', 'Buddhi mudra (thumb and little finger)'],
  ['prana', 'Prana mudra (thumb, ring and little finger)'], ['apana', 'Apana mudra (thumb, middle and ring finger)'], ['push', 'A push of the palm']];
const NAME = Object.fromEntries(GESTURES.map(([v, l]) => [v, l.replace(/ \(.*/, '')]));
const DO = [['next', 'Next column'], ['column', 'Column number'], ['look', 'Saved look'], ['cast', 'Cast (light leaves the palms)']];
const WAYS = [['', 'as set for the layer'], ['cut', 'Cut'], ['fade', 'Fade'], ['iris', 'Iris'], ['aperture', 'Aperture'], ['dive', 'Dive'], ['morph', 'Morph'], ['soup', 'Soup']];

const hands = (more) => cmd(Object.assign({ cmd: 'livehands' }, more));
const packet = () => (S.live && S.live.livehands) || null;
const setText = (el, t) => { if (el.textContent !== t) el.textContent = t; };
const lab = (t, el) => h('label', { class: 'fld inline' }, h('span', { class: 'clabel', text: t }), el);
const press = (b, v) => { b.setAttribute('aria-pressed', String(!!v)); b.classList.toggle('on', !!v); };
const say = (w) => (w && w.seen ? (NAME[w.gesture] || 'unsure') : 'not seen');
const SUMS = { open: 'Open hand', fist: 'Fist', touch: 'Thumb and fingertip touch', 'one finger': 'One finger alone' };

let V = null, camera = null;          // V: the view's parts while it is on the page; camera: the number chosen here, or null: as Stage remembers it

function startCamera() { hands(Object.assign({ on: true }, camera === null ? {} : { camera })); }

function build() {
  const v = { sig: '', n: 0, at: null };
  v.power = btn('Switch the camera on', () => (packet() && packet().on ? hands({ on: false }) : startCamera()), 'primary hands-power',
    { 'aria-pressed': 'false', 'data-ui': 'hands.on', title: 'The camera is on only while this is on, and off after every start of Stage. Its picture stays on this computer and is never kept.' });
  v.status = h('p', { class: 'hands-status', role: 'status', 'data-ui': 'hands.status' });
  v.engine = h('p', { class: 'dim', 'data-ui': 'hands.engine' });
  v.cam = makeSelect([['', 'Camera']], '', (x) => { camera = Number(x); if (packet() && packet().on) hands({ camera }); });
  v.cam.el.setAttribute('aria-label', 'Camera for the hands');
  v.cam.el.title = 'Which camera. A phone that Windows offers as a camera is in this list too.';
  const again = btn('Look again', () => cameras(v), '', { title: 'Read the list of cameras again. Opens none of them.' });
  v.canvas = h('canvas', { class: 'hands-canvas', width: 480, height: 360, role: 'img', 'aria-label': 'What the camera sees of your hands' });
  v.pic = h('input', { type: 'checkbox', id: 'hands-pic' });
  v.modes = MODES.map(([m, l, tip]) => btn(l, () => hands({ mode: m }), 'toggle', { 'aria-pressed': 'false', title: tip, 'data-mode': m }));
  v.mirror = btn('Like a mirror', () => hands({ mirror: !(packet() || {}).mirror }), 'toggle', { 'aria-pressed': 'true', title: 'On: your right hand moves the hand on the right as you look at the wall. Off: the other one.' });
  v.follow = makeSelect([['both', 'Both hands'], ['right', 'My right hand only'], ['left', 'My left hand only']], 'both', (x) => hands({ follow: x }));
  v.follow.el.setAttribute('aria-label', 'Which of your hands count');
  v.follow.el.title = 'The other drawn hand stays free.';
  const pct = (x) => Math.round(x * 100) + '%';
  v.smooth = plainSlider({ label: 'Smoothing', lo: 0, hi: 1, step: 0.01, value: 0.35, format: pct, onInput: (x) => sender.sendCoalesced('hands:smoothing', { cmd: 'livehands', smoothing: x }) });
  v.reach = plainSlider({ label: 'How far they follow', lo: 0, hi: 1, step: 0.01, value: 0.8, format: pct, onInput: (x) => sender.sendCoalesced('hands:reach', { cmd: 'livehands', reach: x }) });
  v.push = btn('A push casts', () => hands({ push_casts: !(packet() || {}).push_casts }), 'toggle', { 'aria-pressed': 'true', title: 'A fast push of the open palm at the camera sends the light wave out of the drawn hands.' });
  v.fore = btn('Forecast', () => hands({ forecast: !(packet() || {}).forecast }), 'toggle', { 'aria-pressed': 'true', 'data-ui': 'hands.forecast', title: 'Foretells a moving hand\'s place and turn for a tenth of a second. Not the fingers.' });
  v.foreSays = h('p', { class: 'dim', 'data-ui': 'hands.forecast_says' });
  v.hidden = h('p', { class: 'osc-warn', hidden: true }, 'The drawn hands are not on the wall now. ',
    btn('Show them', () => { for (const [k, x] of [['room_on', 1], ['room_kind', 6], ['room_hands', 2]]) cmd({ cmd: 'set', path: 'comp/' + k, value: x }); }, '', { title: 'Switch on the neon look with a pair of hands (Mapping, Room look).' }));
  v.seen = ['left', 'right'].map((s) => h('p', { class: 'hands-seen', 'data-hand': s }));
  v.ges = makeSelect(GESTURES, 'fist', () => {});
  v.whose = makeSelect([['any', 'either hand'], ['right', 'right hand'], ['left', 'left hand']], 'any', () => {});
  v.do = makeSelect(DO, 'next', () => fields(v));
  v.col = h('input', { type: 'number', class: 'num', min: 1, max: 64, step: 1, value: 1, 'aria-label': 'Column' });
  v.way = makeSelect(WAYS, '', () => {});
  v.look = makeSelect([['', 'Saved looks']], '', () => {});
  v.to = makeSelect([['layer/0', 'Layer 1']], 'layer/0', () => {});
  for (const [el, t] of [[v.ges, 'Gesture'], [v.whose, 'Whose hand'], [v.do, 'What it does'], [v.way, 'How it comes on'], [v.look, 'Look'], [v.to, 'On which layer']]) el.el.setAttribute('aria-label', t);
  v.colLab = lab('Column', v.col); v.wayLab = lab('Transition', v.way.el); v.lookLab = lab('Look', v.look.el); v.toLab = lab('On', v.to.el);
  const add = btn('Set', () => addTrigger(v), 'primary', { title: 'From now on this gesture does that, until you take it away.' });
  v.list = h('ul', { class: 'hands-list', 'data-ui': 'hands.gestures', 'aria-label': 'Gestures that do something' });
  v.recent = h('p', { class: 'dim', role: 'status' });
  v.name = h('input', { type: 'text', class: 'txt', maxlength: 32, placeholder: 'name', 'aria-label': 'Name of the movement' });
  v.rec = btn('Record', () => ((packet() || {}).recording ? hands({ record: false }) : hands({ record: v.name.value.trim() || 'movement ' + (((packet() || {}).moves || []).length + 1) })), '',
    { 'data-ui': 'hands.record', title: 'Keeps what your hands do, as numbers and not as a picture, up to a minute.' });
  v.moves = h('ul', { class: 'hands-list', 'aria-label': 'Recorded movements' });
  v.check = btn('Check my hands', () => hands({ check: 'start' }), '', { 'data-ui': 'hands.check', title: 'A bit under two minutes: Stage says what to show and counts how often it reads it right. Numbers only, no picture is kept.' });
  v.short = btn('Only my reference', () => hands({ check: 'short' }), '', { title: 'Under one minute: an open hand, a fist and the four touches of each hand, to learn what yours look like.' });
  v.use = btn('Use these hands as the reference', () => hands({ reference: 'use' }), 'primary', { 'data-ui': 'hands.use', title: 'From now on fists and touches are judged by what yours looked like in the check.' });
  v.forget = btn('Forget my reference', () => hands({ reference: 'forget' }), '', { title: 'Judge by the built-in hand again.' });
  v.sums = h('table', { class: 'hands-sums', hidden: true, 'data-ui': 'hands.sums' });
  v.refs = h('p', { class: 'dim' });
  v.stopCheck = btn('Stop', () => hands({ check: 'stop' }), '', { 'aria-label': 'Stop the check' });
  v.guide = h('div', { class: 'hands-guide', hidden: true, role: 'status', 'data-ui': 'hands.guide' }, v.guideN = h('span', {}), v.guideSay = h('strong', {}), v.guideNow = h('span', {}), v.stopCheck);
  v.main = h('div', { class: 'hands-grid' },
    h('div', { class: 'hands-col' }, h('div', { class: 'setup-line' }, v.power, lab('Camera', v.cam.el), again), v.status, v.engine, v.guide, v.canvas,
      h('label', { class: 'hands-check' }, v.pic, h('span', { text: 'Show the camera picture behind the points (only in this browser, on this computer)' })), v.seen,
      h('h4', { text: 'How well does it read my hands?' }), h('div', { class: 'setup-line' }, v.check, v.short), v.sums, h('div', { class: 'setup-line' }, v.use, v.forget), v.refs),
    h('div', { class: 'hands-col' },
      h('div', { class: 'row-inline', role: 'group', 'aria-label': 'What the drawn hands do', 'data-ui': 'hands.mode' }, v.modes), v.hidden,
      h('div', { class: 'setup-line' }, v.mirror, lab('Follow', v.follow.el), v.push, v.fore), v.foreSays, v.smooth.el, v.reach.el,
      h('h4', { text: 'When I show a gesture' }),
      h('div', { class: 'setup-line' }, v.ges.el, v.whose.el, v.do.el, v.colLab, v.lookLab, v.toLab, v.wayLab, add), v.list, v.recent,
      h('h4', { text: 'Movements' }), h('div', { class: 'setup-line' }, v.name, v.rec), v.moves));
  v.no = h('p', { class: 'dim', hidden: true, 'data-ui': 'hands.not_here' });
  v.el = h('div', { class: 'hands-view', 'data-ui': 'hands.view' }, v.main, v.no);
  V = v;
  fields(v);
  cameras(v);
  getJson('/api/looks').then((d) => {
    const rows = (Array.isArray(d) ? d : d.looks || []).filter((x) => x && x.id && (x.kind || 'layer') !== 'effect');
    v.look.el.replaceChildren(...(rows.length ? rows.map((x) => h('option', { value: x.id, text: x.name || x.id })) : [h('option', { value: '', text: 'No saved looks yet' })]));
  }).catch(() => {});
  loop(v);
  return v.el;
}

function fields(v) {
  const d = v.do.el.value;
  v.colLab.hidden = d !== 'column'; v.wayLab.hidden = d !== 'column' && d !== 'next'; v.lookLab.hidden = v.toLab.hidden = d !== 'look';
  const n = ((S.comp && S.comp.layers) || []).length || 1;
  if (v.to.el.options.length !== n) v.to.el.replaceChildren(...Array.from({ length: n }, (_, i) => h('option', { value: 'layer/' + i, text: 'Layer ' + (i + 1) })));
}

function addTrigger(v) {
  const t = { gesture: v.ges.el.value, hand: v.whose.el.value, do: v.do.el.value };
  if (t.do === 'column') t.column = Math.max(1, Math.min(64, Math.round(Number(v.col.value)) || 1)) - 1;
  if ((t.do === 'column' || t.do === 'next') && v.way.el.value) t.transition = v.way.el.value;
  if (t.do === 'look') { if (!v.look.el.value) return; t.look = v.look.el.value; t.to = v.to.el.value; }
  hands({ trigger: t });
}

function cameras(v) {
  getJson('/api/livehands/cameras', 12000).then((d) => {
    const want = String(camera === null ? ((packet() || {}).camera || 0) : camera);
    const rows = d.cameras || [];
    v.cam.el.replaceChildren(...(rows.length ? rows.map((c) => h('option', { value: String(c.number), text: c.name })) : [h('option', { value: '0', text: 'No camera found' })]));
    if (rows.some((c) => String(c.number) === want)) v.cam.el.value = want;
    else if (rows.length) { v.cam.el.value = String(rows[0].number); camera = rows[0].number; }
  }).catch((e) => { v.cam.el.replaceChildren(h('option', { value: '0', text: e && e.status === 403 ? 'Choose it on the computer that runs Stage' : 'The first camera' })); });
}

// ---------------------------------------------------------------- the live view
let img = null;
async function loop(v) {
  while (V === v) {
    const p = packet(), seen = p && p.on && v.el.isConnected && v.canvas.offsetParent !== null && !document.hidden;
    if (seen) {
      try {
        const d = await getJson('/api/livehands/view');
        if (v.pic.checked && v.n++ % PICTURE_EVERY === 0) {
          const b = await getBlob('/api/livehands/picture');
          if (b) { const next = await createImageBitmap(b); if (img) img.close(); img = next; }
        }
        if (!v.pic.checked && img) { img.close(); img = null; }
        draw(v.canvas, d, img);
      } catch (e) {
        if (e && e.status === 403) { note(v.canvas, 'The live view is shown only on the computer that runs Stage.'); await new Promise((r) => setTimeout(r, 3000)); }
      }
    } else {
      if (img) { img.close(); img = null; }
      if (v.canvas.width) note(v.canvas, 'The camera is off');
    }
    await new Promise((r) => setTimeout(r, seen ? VIEW_MS : 400));
  }
}

function note(c, text) {
  const g = c.getContext('2d');
  g.fillStyle = '#0e0f12'; g.fillRect(0, 0, c.width, c.height);
  g.fillStyle = '#a3a9b3'; g.font = '16px system-ui, sans-serif'; g.textAlign = 'center';
  g.fillText(text, c.width / 2, c.height / 2);
}

function draw(c, d, picture) {
  const g = c.getContext('2d'), w = c.width, t = c.height;
  g.fillStyle = '#0e0f12'; g.fillRect(0, 0, w, t);
  const X = (x) => (d.mirror ? 1 - x : x) * w;
  if (picture) {
    g.save();
    if (d.mirror) { g.translate(w, 0); g.scale(-1, 1); }
    g.globalAlpha = 0.6; g.drawImage(picture, 0, 0, w, t); g.restore();
  }
  for (const one of d.hands || []) {
    const right = one.side === 'right';
    g.strokeStyle = right ? '#ffb057' : '#8cc4ff'; g.fillStyle = g.strokeStyle; g.lineWidth = 3; g.lineCap = 'round';
    for (const b of BONES) { g.beginPath(); b.forEach((i, k) => { const [x, y] = one.points[i]; if (k) g.lineTo(X(x), y * t); else g.moveTo(X(x), y * t); }); g.stroke(); }
    for (const [x, y] of one.points) { g.beginPath(); g.arc(X(x), y * t, 4, 0, 6.3); g.fill(); }
    const [x, y] = one.points[0];
    g.font = '15px system-ui, sans-serif'; g.textAlign = 'center';
    g.fillText((right ? 'right' : 'left') + (one.gesture ? ': ' + (NAME[one.gesture] || one.gesture).toLowerCase() : ''), X(x), Math.min(y * t + 22, t - 6));
  }
}

// ---------------------------------------------------------------- the packet
function paint() {
  const v = V, p = packet();
  if (!v || !v.el.isConnected) return;
  v.main.hidden = !p || !p.available;
  v.no.hidden = !v.main.hidden;
  if (!v.no.hidden) { setText(v.no, p ? p.status : 'This Stage has no Live hands.'); return; }
  press(v.power, p.on);
  setText(v.power, p.on ? 'Switch the camera off' : 'Switch the camera on');
  setText(v.status, p.status + (p.on && p.readings_per_s ? ' ' + Math.round(p.readings_per_s) + ' readings a second' + (p.delay_ms !== null ? ', ' + p.delay_ms + ' ms behind the camera.' : '.') : '') + (p.shared ? ' The camera is shared with the clip that shows it.' : ''));
  setText(v.engine, p.engine_says || '');
  v.engine.hidden = !p.engine_says;
  v.modes.forEach((b) => press(b, b.dataset.mode === p.mode));
  press(v.mirror, p.mirror); press(v.push, p.push_casts); press(v.fore, p.forecast !== false);
  setText(v.foreSays, p.forecast !== false ? 'Forecast on: a hand that moves calmly trails less, but may go a little too far when it stops suddenly.' : 'Forecast off: the drawn hand trails more, but never goes past the place where yours stops.');
  v.follow.set(p.follow); v.smooth.set(p.smoothing); v.reach.set(p.reach);
  const c = p.check;
  v.guide.hidden = !c;
  if (c) {
    setText(v.guideN, c.step + ' of ' + c.of); setText(v.guideSay, c.say); setText(v.guideNow, c.hold ? 'Hold it' : 'Get ready: ' + Math.ceil(c.ready_in));
    v.guide.classList.toggle('hold', c.hold);
  }
  v.check.disabled = v.short.disabled = !p.on || !!c;
  v.use.hidden = !p.checked;
  const mine = Object.entries(p.reference || {}).filter(([, l]) => l.length);
  v.forget.hidden = !mine.length;
  setText(v.refs, mine.length ? 'Judged by your own hands: ' + mine.map(([s, l]) => s + ' (' + l.join(', ') + ')').join('; ') + '.' : 'Judged by the built-in hand. When a gesture is not clear, Stage says unsure and does nothing.');
  const sums = JSON.stringify(p.checked || null);
  if (sums !== v.sumsSig) {
    v.sumsSig = sums; v.sums.hidden = !p.checked;
    const pc = (y) => (y === null || y === undefined ? '-' : Math.round(y * 100) + '%');
    v.sums.replaceChildren(h('tr', {}, ['Shown', 'Read right', 'Unsure', 'Wrong', 'Hand found'].map((t) => h('th', { text: t }))),
      ...Object.entries(p.checked || {}).map(([k, r]) => { const dim = k.endsWith(' in dim light'), n = dim ? k.slice(0, -13) : k; return h('tr', {}, h('td', { text: (SUMS[n] || n) + (dim ? ', dim light' : '') }), [r.right, r.unsure, r.wrong, r.found].map((y) => h('td', { text: pc(y) }))); }));
  }
  const x = (S.live && S.live.values) || {};
  v.hidden.hidden = x['comp/room_on'] > 0.01 && Math.round(x['comp/room_kind']) === 6 && x['comp/room_hands'] >= 0.5;
  v.seen.forEach((el) => { const s = el.dataset.hand; setText(el, (s === 'left' ? 'Left hand: ' : 'Right hand: ') + (p.on ? say(p.hands[s]) : 'camera off')); });
  const r = (p.recent || [])[p.recent.length - 1];
  setText(v.recent, r ? 'Last: ' + r.hand + ' hand, ' + (NAME[r.gesture] || r.gesture).toLowerCase() + (r.did ? ', ' + r.did : ', nothing set for it') + '.' : '');
  press(v.rec, !!p.recording);
  v.rec.disabled = !p.on && !p.recording;
  setText(v.rec, p.recording ? 'Stop (' + p.recording.seconds.toFixed(0) + ' s)' : 'Record');
  const sig = JSON.stringify([p.triggers, p.moves, p.playing]);
  if (sig === v.sig) return;
  v.sig = sig;
  v.list.replaceChildren(...(p.triggers.length ? p.triggers.map((t) => h('li', {}, h('span', { text: (NAME[t.gesture] || t.gesture) + (t.hand === 'any' ? '' : ' (' + t.hand + ' hand)') + ': ' + t.says + (t.ai ? ' (set by an AI helper)' : '') }),
    btn('Take away', tapOnce(() => hands({ trigger: { gesture: t.gesture, hand: t.hand, do: 'none' } })), '', { 'aria-label': 'Take away ' + (NAME[t.gesture] || t.gesture) }))) : [h('li', { class: 'dim', text: 'No gesture does anything yet.' })]));
  v.moves.replaceChildren(...p.moves.map((m) => h('li', {}, h('span', { text: m }),
    btn(p.playing === m ? 'Stop' : 'Play as a loop', () => hands({ play: p.playing === m ? '' : m }), p.playing === m ? 'on' : '', { 'aria-label': (p.playing === m ? 'Stop ' : 'Play ') + m }),
    btn('Delete', tapOnce(() => hands({ delete: m })), 'danger', { 'aria-label': 'Delete ' + m }))));
}

// ---------------------------------------------------------------- the sign on every page
function sign() {
  const text = h('span', {}), b = btn('', () => { const p = packet(); if (p && p.on) hands({ on: false }); else startCamera(); }, 'primary');
  const no = btn('No', () => hands({ ask: false }), '', { title: 'The camera stays off.' });
  const el = h('div', { class: 'hands-sign', role: 'status', hidden: true, 'data-ui': 'hands.sign' }, h('i', { class: 'hands-lamp', 'aria-hidden': 'true' }), text, b, no);
  document.body.appendChild(el);
  on('live', () => {
    const p = packet(), on_ = !!(p && p.on), ask = p && !p.on ? p.asked : null;
    el.hidden = !on_ && !ask;
    if (el.hidden) return;
    el.classList.toggle('asks', !on_);
    no.hidden = on_;
    setText(text, on_ ? 'Hands camera is on' : 'An AI helper asks to see your hands through the camera');
    setText(b, on_ ? 'Switch off' : 'Switch the camera on');
  });
}

export function initHands(page) {
  sign();
  on('live', paint);
  if (page) { page.replaceChildren(h('h2', { text: 'Hands' }), build()); return; }
  addSetupCard({
    order: 4,
    build() { return h('section', { class: 'setup-card wide', 'aria-label': 'Hands' }, h('h3', { text: 'Hands: your own hands move the drawn ones' }), build()); },
    paint,
    closed() { V = null; },
  });
}
