// The Sound & MIDI tab: what Stage hears (large meters and the list of sound inputs, audio_pick.js), and under it the MIDI screen
// (midi_view.js puts it into #midi-host while the tab is open). The eight dials are shown above both (macros.js).
import { h, btn, clamp } from './ui.js';
import { on } from './state.js';
import { onTab } from './tabs.js';
import { fillInputs } from './audio_pick.js';

const BARS = [['level', 'Level'], ['low', 'Low'], ['mid', 'Mid'], ['high', 'High'], ['kick', 'Kick'], ['snare', 'Snare'], ['hat', 'Hat']];

export function initSound(page) {
  const fills = {};
  const list = h('div', { class: 'menu audiomenu', 'data-ui': 'sound.inputs' });
  const said = h('p', { class: 'soundsaid', role: 'status' });
  const look = () => fillInputs(list, look);
  page.append(h('section', { class: 'panel aicard soundcard', 'aria-label': 'Sound input' },
    h('div', { class: 'aicard-head' }, h('h2', { text: 'What Stage hears' }), btn('Look again', look, 'small', { title: 'Read the list of sound inputs again.' })),
    h('div', { class: 'bigmeters', 'aria-hidden': 'true' }, BARS.map(([k, l]) => h('div', { class: 'bigmeter' }, h('span', { text: l }), h('span', { class: 'mbar' }, (fills[k] = h('i')))))),
    said, list), h('div', { id: 'midi-host', class: 'pagehost' }));
  let open = false;
  onTab('sound', (v) => { open = v; if (v) look(); });
  on('live', (live) => {
    if (!open) return;
    const au = live.audio || {}, i = au.input || {};
    for (const [k] of BARS) { const w = Math.round(clamp(Number(au[k]) || 0, 0, 1) * 100) + '%'; if (fills[k].style.width !== w) fills[k].style.width = w; }
    const none = au.stale >= 0.5 || au.silence >= 0.5;
    const t = (i.name && i.name !== 'none' ? 'Listening to: ' + i.name : 'No sound input is chosen') + (i.ok === false ? '. It is not working' + (i.error ? ': ' + i.error : '') : none ? '. No sound is coming in, so nothing reacts to the music' : '') + '.';
    if (said.textContent !== t) said.textContent = t;
    said.classList.toggle('bad', i.ok === false || none);
  });
}
