// PAUSE / RESUME next to TAP: holds the internal beat (tempo_pause) and carries on from the same beat (tempo_resume). It shows
// the live packet's clock.paused, so a pause from the output window, MIDI or another panel shows here too.
import { h } from './ui.js';
import { cmd } from './api.js';
import { S, on } from './state.js';

let b = null, tempo = null, sentAt = -1e9, want = null;

function paint() {
  const live = !!(S.live && S.live.clock && S.live.clock.paused);
  const paused = performance.now() - sentAt < 1500 && want !== null ? want : live;
  b.classList.toggle('on', paused);
  b.textContent = paused ? '▶' : '❚❚';
  b.setAttribute('aria-label', paused ? 'Resume the beat' : 'Pause the beat');
  b.title = paused ? 'RESUME: the beat carries on from where it was held.' : 'PAUSE: hold the beat. Synced clips, beat sounds and waiting launches wait; free clips keep running. Press again to resume.';
  if (tempo) {
    tempo.classList.toggle('paused', paused);
  }
}

export function initTempoHold() {
  const tap = document.querySelector('[data-ui="midbar.tap"]');
  tempo = document.querySelector('[data-ui="midbar.tempo"]');
  if (!tap) return;
  b = h('button', { type: 'button', class: 'btn sq tempohold', 'data-ui': 'midbar.pause', 'aria-label': 'Pause the beat' });
  b.addEventListener('click', () => {
    const paused = b.classList.contains('on');
    want = !paused; sentAt = performance.now();
    cmd({ cmd: paused ? 'tempo_resume' : 'tempo_pause' });
    paint();
  });
  tap.after(b);
  paint();
  on('live', paint);
}
