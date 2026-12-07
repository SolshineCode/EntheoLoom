// The sound input picker: tap the sound meters. The list comes from GET /api/audio/devices, grouped as what this laptop is
// playing (loopback) and microphones and line inputs; the one in use is ticked, and an error line shows when it is not working.
import { h, btn, popover, closePopover } from './ui.js';
import { cmd, getJson } from './api.js';
import { S, on } from './state.js';

let meters = null;

export function initAudioPick(el) {
  meters = el;
  el.setAttribute('role', 'button');
  el.tabIndex = 0;
  el.setAttribute('aria-label', 'Sound meters. Tap to choose the sound input.');
  el.addEventListener('click', open);
  el.addEventListener('keydown', (e) => { if (e.key === 'Enter') open(); });
  on('live', (live) => {
    const i = live.audio && live.audio.input;
    if (!i) return;
    const t = 'Sound input: ' + (i.name || 'none') + (i.ok === false ? ' (not working' + (i.error ? ': ' + i.error : '') + ')' : '') + '. Tap to change it. Meters: Level, Low, Mid and High, and K, S, H lights for kick, snare and hat.';
    if (el.title !== t) el.title = t;
    el.classList.toggle('inbad', i.ok === false);
  });
}

async function open() {
  const body = h('div', { class: 'menu audiomenu' }, h('p', { class: 'dim', text: 'Looking for sound inputs...' }));
  const pop = popover(meters, body);
  let r = null;
  try { r = await getJson('/api/audio/devices'); } catch { r = null; }
  if (!pop.isConnected) return;
  if (!r || !Array.isArray(r.devices)) { body.replaceChildren(h('p', { class: 'dim', text: 'The list of sound inputs is not available.' })); return; }
  const cur = (S.live && S.live.audio && S.live.audio.input) || r.current || {};
  const same = (d) => cur.name === d.name && cur.kind === d.kind;
  const row = (d) => btn((same(d) ? '✓ ' : '') + d.name + (d.default ? ' (default)' : ''), () => { cmd({ cmd: 'audio_input', device: d.name, kind: d.kind }); closePopover(); },
    same(d) ? 'on' : '', { 'aria-pressed': String(same(d)), title: 'Use "' + d.name + '" as the sound Stage listens to.' });
  const group = (title, kind) => {
    const list = r.devices.filter((d) => d.kind === kind);
    return list.length ? h('div', { class: 'menu-group' }, h('span', { class: 'clabel', text: title }), list.map(row)) : null;
  };
  body.replaceChildren(
    cur.ok === false ? h('p', { class: 'ast-err', role: 'alert', text: 'This input is not working' + (cur.error ? ': ' + cur.error : '.') }) : null,
    group('What this laptop is playing', 'loopback'), group('Microphones and line inputs', 'input'),
    btn((cur.kind === 'none' || cur.name === 'none' ? '✓ ' : '') + 'No sound input', () => { cmd({ cmd: 'audio_input', device: 'none' }); closePopover(); }, '', { title: 'Listen to nothing: no meter moves and nothing reacts.' }));
}
