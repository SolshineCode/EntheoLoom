// The sound input picker: tap the sound meters. The list comes from GET /api/audio/devices, grouped as what this laptop is
// playing (loopback) and microphones and line inputs, plus an optional Sidechain input for Sidechain drivers.
import { h, btn, popover, closePopover } from './ui.js';
import { cmd, getJson } from './api.js';
import { S, on } from './state.js';
import { safeTop } from './safe_top.js';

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
    const sc = live.audio && live.audio.sidechain && live.audio.sidechain.input;   // the packet: sidechain = {input: {name, kind, ok, error}, level}
    const scTxt = sc && sc.name && sc.name !== 'none' ? ' · Sidechain: ' + sc.name : '';
    const t = 'Sound input: ' + (i.name || 'none') + (i.ok === false ? ' (not working' + (i.error ? ': ' + i.error : '') + ')' : '') + scTxt + '. Tap to change it. Meters: Level, Low, Mid and High, and K, S, H lights for kick, snare and hat.';
    if (el.title !== t) el.title = t;
    el.classList.toggle('inbad', i.ok === false);
  });
}

async function open() {
  const body = h('div', { class: 'menu audiomenu' });
  const pop = popover(meters, body);
  if (!await fillInputs(body, closePopover)) return;
  // the list arrives after the popover was placed and is long: move it up so all of it is on the screen, and let it scroll in a short window
  const top = safeTop() + 8;
  body.style.maxHeight = Math.max(120, window.innerHeight - top - 26) + 'px';
  pop.style.top = Math.max(top, Math.min(parseFloat(pop.style.top) || top, window.innerHeight - pop.offsetHeight - 8)) + 'px';
}

// The two lists (main sound, sidechain) into `body`, for the popover and for the Sound & MIDI tab. done() runs after a choice.
// True when the list was drawn.
export async function fillInputs(body, done) {
  if (!body.children.length) body.append(h('p', { class: 'dim', text: 'Looking for sound inputs...' }));
  let r = null;
  try { r = await getJson('/api/audio/devices'); } catch { r = null; }
  if (!body.isConnected) return false;
  if (!r || !Array.isArray(r.devices)) { body.replaceChildren(h('p', { class: 'dim', text: 'The list of sound inputs is not available.' })); return false; }
  const cur = (S.live && S.live.audio && S.live.audio.input) || r.current || {};
  const scCur = (S.live && S.live.audio && S.live.audio.sidechain && S.live.audio.sidechain.input) || r.sidechain || { name: 'none', kind: 'none' };
  const chosen = () => { if (done === closePopover) done(); else setTimeout(done, 400); };         // the page reads it again once the engine has it
  const same = (a, d) => a.name === d.name && a.kind === d.kind;

  const rowFor = (cmdName, active, tipPrefix) => (d) => btn((same(active, d) ? '✓ ' : '') + d.name + (d.default ? ' (default)' : ''),
    () => { cmd({ cmd: cmdName, device: d.name, kind: d.kind }); chosen(); },
    same(active, d) ? 'on' : '', { 'aria-pressed': String(same(active, d)), title: tipPrefix + '"' + d.name + '".' });

  const group = (title, kind, rowFn) => {
    const list = r.devices.filter((d) => d.kind === kind);
    return list.length ? h('div', { class: 'menu-group' }, h('span', { class: 'clabel', text: title }), list.map(rowFn)) : null;
  };

  const mainRow = rowFor('audio_input', cur, 'Use as main sound input: ');
  const scRow = rowFor('sidechain_input', scCur, 'Use as Sidechain input: ');

  body.replaceChildren(...[
    cur.ok === false ? h('p', { class: 'ast-err', role: 'alert', text: 'This input is not working' + (cur.error ? ': ' + cur.error : '.') }) : null,
    group('What this laptop is playing', 'loopback', mainRow),
    group('Microphones and line inputs', 'input', mainRow),
    btn((cur.kind === 'none' || cur.name === 'none' ? '✓ ' : '') + 'No sound input', () => { cmd({ cmd: 'audio_input', device: 'none' }); chosen(); }, '', { title: 'Listen to nothing: no meter moves and nothing reacts.' }),
    h('div', { class: 'menu-sep' }),
    h('span', { class: 'clabel', text: 'Sidechain input (for Sidechain drivers)' }),
    scCur.ok === false ? h('p', { class: 'ast-err', role: 'alert', text: 'Sidechain input not working' + (scCur.error ? ': ' + scCur.error : '.') }) : null,
    group('Sidechain: system playback', 'loopback', scRow),
    group('Sidechain: microphones and line inputs', 'input', scRow),
    btn((!scCur.name || scCur.kind === 'none' || scCur.name === 'none' ? '✓ ' : '') + 'No sidechain input',
      () => { cmd({ cmd: 'sidechain_input', device: 'none' }); chosen(); },
      (!scCur.name || scCur.kind === 'none' || scCur.name === 'none') ? 'on' : '',
      { title: 'Disable external sidechain audio input.' })].filter(Boolean));
  return true;
}
