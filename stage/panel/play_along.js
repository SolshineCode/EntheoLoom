// "Play along": somebody plays an instrument and the picture follows (stage/playalong.py). One card, the same on the phone page, which is
// also the tablet's page, and in the full panel's Setup sheet: choose what is played, see that each hit arrives, tap a ready scene.
// While the microphone may be used a notice stays on the screen, on every page.
import { h, btn, clamp } from './ui.js';
import { cmd, getJson } from './api.js';
import { S, on, setTelemetryConfig } from './state.js';

const SOURCES = [['orba', 'Orba'], ['midi', 'Other MIDI'], ['sound', 'Microphone']];
const FAST_HZ = 12;                        // live packets a second while the card is open and something is chosen: the meter must feel like the instrument
const LOOK_MS = 2500;                      // how often the lists are asked for again while nothing is found yet
const cards = new Set();
const send = (op, more) => cmd(Object.assign({ cmd: 'play', op }, more || {}));
const live = () => (S.live && S.live.play) || null;
const big = (label, fn, cls = '', attrs = {}) => btn(label, fn, 'tm-btn ' + cls, attrs);
const para = (text, cls = '') => h('p', { class: cls, text });

const mapRev = () => (S.live && S.live.mapping ? S.live.mapping.revision : null);      // the wall scenes are there when something is mapped
let info = null, asking = false, askedAt = -1e9, askedMap = null, slowHz = null, notice = null;

async function ask() {
  if (asking) return;
  asking = true; askedAt = performance.now(); askedMap = mapRev();
  try { info = await getJson('/api/play'); } catch { /* the page's own banner says when the connection is gone */ } finally { asking = false; }
  for (const c of cards) c.paint();
}

// Faster live packets while a card is open and an instrument is chosen, and the person's own rate back afterwards.
function pace() {
  const p = live(), want = [...cards].some((c) => c.shown()) && !!p && p.source !== 'none' && S.telemetry.phoneMode;
  if (want && slowHz === null && S.telemetry.rateHz < FAST_HZ) { slowHz = S.telemetry.rateHz; setTelemetryConfig({ rateHz: FAST_HZ }); }
  else if (!want && slowHz !== null) { if (S.telemetry.rateHz === FAST_HZ) setTelemetryConfig({ rateHz: slowHz }); slowHz = null; }
}

export function playCard() {
  let agreed = false, sig = '', hits = null, open = true;
  const lamp = h('div', { class: 'pa-lamp', 'data-ui': 'play.lamp', 'aria-hidden': 'true' });
  const count = h('b', { class: 'pa-count', 'data-ui': 'play.hits', text: '0' });
  const bar = (label) => { const i = h('i'); return { i, el: h('div', { class: 'pa-bar' }, h('span', { text: label }), h('div', { class: 'pa-track' }, i)) }; };
  const hard = bar('How hard'), pitch = bar('Low to high'), loud = bar('Loudness');
  const words = h('p', { class: 'pa-words', role: 'status', 'data-ui': 'play.words' });
  const more = h('p', { class: 'tm-dim' });
  const meter = h('div', { class: 'pa-meter', hidden: true }, h('div', { class: 'pa-hit' }, lamp, count, h('span', { text: 'hits' })), h('div', { class: 'pa-bars' }, hard.el, pitch.el, loud.el));
  const choose = h('div', { class: 'tm-row', role: 'group', 'aria-label': 'What you play' });
  const extra = h('div', {});
  const scenes = h('div', { class: 'pa-scenes', role: 'group', 'aria-label': 'Ready scenes' });
  const el = h('div', { class: 'pa', 'data-ui': 'play.card' }, para('Play an instrument, and the picture follows. Choose what you play:'), choose, extra, words, meter, more,
    h('h4', { text: 'Tap a scene' }), scenes);

  function sound(p) {                      // the microphone: asked for, chosen, switched off
    if (!p.permit.on) {
      const tick = h('input', { type: 'checkbox', id: 'pa-agree' + (cards.size > 1 ? '-2' : '') });
      const yes = big('Allow the microphone', () => { send('allow', { on: true, agree: true }); send('source', { source: 'sound' }); setTimeout(ask, 900); }, 'primary', { 'data-ui': 'play.allow' });
      tick.checked = agreed; yes.disabled = !agreed;
      tick.addEventListener('change', () => { agreed = tick.checked; yes.disabled = !agreed; });
      return [para('The microphone is off. If you allow it, this computer listens for hits, pitch and loudness. Nothing is recorded, kept or sent. '
        + 'It goes off when you say so, after ten minutes without a hit, and at every restart.'),
      h('label', { class: 'tm-agree', for: tick.id }, tick, h('span', { text: 'Everybody here knows that the microphone listens.' })), h('div', { class: 'tm-row' }, yes)];
    }
    const out = [];
    const list = (info && info.inputs) || [];
    if (list.length > 1) {
      const s = h('select', { class: 'sel tm-select', 'aria-label': 'Which microphone' }, list.map((d) => h('option', { value: d.name, text: d.name + (d.instrument ? ' (your instrument)' : d.default ? ' (usual)' : '') })));
      s.value = p.device || '';
      s.addEventListener('change', () => send('source', { source: 'sound', device: s.value }));
      out.push(h('label', { class: 'tm-amount' }, h('span', { text: 'Which one' }), s));
    }
    out.push(h('div', { class: 'tm-row' }, p.source === 'sound' ? null : big('Listen again', () => send('source', { source: 'sound' }), 'primary'),
      big('Switch the microphone off', () => send('allow', { on: false }), 'danger', { 'data-ui': 'play.mic-off' })));
    return out;
  }

  function midi(p) {
    const list = (info && info.ports) || [];
    if (p.source !== 'midi' || list.length < 2) return [];
    const s = h('select', { class: 'sel tm-select', 'aria-label': 'Which instrument' }, h('option', { value: '', text: 'Any that is played' }), list.map((d) => h('option', { value: d.name, text: d.name })));
    s.value = p.port || '';
    s.addEventListener('change', () => send('source', s.value ? { source: 'midi', port: s.value } : { source: 'midi' }));
    return [h('label', { class: 'tm-amount' }, h('span', { text: 'Which one' }), s)];
  }

  const card = {
    el,
    wantSound: false,
    shown: () => open && el.isConnected && !document.hidden,
    opened(yes) { open = yes; if (yes) ask(); pace(); },
    closed() { cards.delete(card); pace(); },
    paint() {
      const p = live();
      if (!open || !el.isConnected) return;
      if (!p) { words.textContent = 'This Stage cannot be played along with.'; return; }
      if (p.source !== 'sound' && p.source !== 'none') card.wantSound = false;
      const now = performance.now(), on_ = p.source !== 'none';
      if (!info ? now - askedAt > LOOK_MS : on_ && !p.hits && now - askedAt > LOOK_MS) ask();
      else if (mapRev() !== askedMap && now - askedAt > LOOK_MS) ask();
      const s = JSON.stringify([p.source, p.port, p.device, p.permit.on, card.wantSound, p.scene, info]);
      if (s !== sig) {
        sig = s;
        const chosen = card.wantSound ? 'sound' : p.source;
        choose.replaceChildren(...SOURCES.map(([k, label]) => big(label, () => {
          card.wantSound = k === 'sound';
          if (k !== 'sound' || p.permit.on) send('source', { source: k });
          sig = ''; card.paint();
        }, chosen === k ? 'on' : '', { 'aria-pressed': String(chosen === k), 'data-source': k })),
        ...(on_ ? [big('Stop listening', () => { card.wantSound = false; send('source', { source: 'none' }); }, '', { 'data-ui': 'play.none' })] : []));
        extra.replaceChildren(...(chosen === 'sound' ? sound(p) : midi(p)).filter(Boolean));
        scenes.replaceChildren(...((info && info.scenes) || []).map((x) => {
          const lit = p.scene === x.id;
          const b = h('button', { type: 'button', class: 'btn pa-scene' + (lit ? ' on' : ''), 'data-scene': x.id, 'aria-pressed': String(lit), onclick: () => send('scene', { id: x.id }) },
            h('b', { text: x.name }), h('small', { text: x.ready ? x.words : x.why }));
          b.disabled = !x.ready;
          return b;
        }), ...(p.scene ? [big('Take the scene off', () => send('stop'), 'pa-off', { 'data-ui': 'play.stop' })] : []));
      }
      const t = card.wantSound && !p.permit.on ? '' : p.words || '';
      if (words.textContent !== t) words.textContent = t;
      meter.hidden = !on_;
      if (!on_) { hits = null; more.textContent = ''; return; }
      count.textContent = String(p.hits);
      if (hits !== null && p.hits > hits) { lamp.classList.remove('lit'); void lamp.offsetWidth; lamp.classList.add('lit'); }
      hits = p.hits;
      const w = (b, v) => { b.i.style.width = Math.round(100 * clamp(Number(v) || 0, 0, 1)) + '%'; };
      w(hard, p.hits ? p.hard : 0); w(pitch, p.hits ? p.pitch : 0); w(loud, p.level);
      const said = [];
      if (p.pads) said.push('Pad ' + p.pad + ' of the ' + p.pads + ' found so far');
      if (p.bends) said.push('pitch bend');
      if (p.presses) said.push('pressing');
      if (p.moves && p.moves.length) said.push('movement on ' + p.moves.join(', '));
      more.textContent = said.length ? said.join(' · ') : '';
    },
  };
  cards.add(card);
  ask();
  setTimeout(() => card.paint(), 0);
  return card;
}

function paintNotice() {
  const p = live(), listens = !!(p && p.permit && p.permit.on);
  if (!listens) { if (notice) { notice.remove(); notice = null; } return; }
  if (!notice) {
    notice = h('div', { class: 'tm-cam pa-mic', role: 'status', 'data-ui': 'mic-notice' }, h('span', {}), btn('Switch it off', () => send('allow', { on: false }), 'tm-btn'));
    document.body.append(notice);
  }
  const t = p.listening ? 'The microphone is listening for Play along.' : 'The microphone is allowed for Play along, ' + Math.max(1, Math.ceil(p.permit.left_s / 60)) + ' more min.';
  if (notice.firstChild.textContent !== t) notice.firstChild.textContent = t;
}

on('live', () => { for (const c of cards) c.paint(); paintNotice(); pace(); });
