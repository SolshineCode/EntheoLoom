// Ableton Link: the LINK button of the middle bar with its sheet, and the same block on the MIDI page and the phone page.
// It shows the live packet's `link` (stage.ableton_link) and sends the command `link`. Off by default: others see that Stage joined.
import { h, btn, popover } from './ui.js';
import { cmd } from './api.js';
import { S, on, pushNotice } from './state.js';
import { confirmDialog } from './dialog.js';

const parts = new Set();
const packet = () => (S.live && S.live.link && typeof S.live.link === 'object' ? S.live.link : null);
const set = (el, t) => { if (el.textContent !== t) el.textContent = t; };
const flip = (label, title, key) => {
  const b = h('button', { type: 'button', class: 'btn toggle setup-switch', 'aria-label': label, 'aria-pressed': 'false', title });
  b.addEventListener('click', () => cmd({ cmd: 'link', [key]: b.getAttribute('aria-pressed') !== 'true' }));
  return b;
};
const show = (b, yes, words) => { b.classList.toggle('on', yes); b.setAttribute('aria-pressed', String(yes)); set(b, words[yes ? 0 : 1]); };

// One block: the switch, what it means for others, how it stands. It is painted until it leaves the page.
export function linkPart() {
  const sw = flip('Ableton Link', 'Share tempo, beat and bar with DJ software and musicians on this network.', 'enabled');
  const ss = flip('Follow start and stop', 'When the others stop, Stage holds its beat; when they start, it goes on. Stage never starts or stops the others.', 'start_stop');
  const state = h('p', { class: 'link-state', role: 'status' });
  const bar1 = btn('Bar 1 now, for everybody', () => confirmDialog({
    title: 'Set bar 1 for everybody?', ok: 'Set bar 1 for everybody',
    lines: ['This moment becomes beat 1 for every program in the session. Their beat jumps, and people hear it.', 'RESYNC starts your own phrase and moves nobody else.'],
    onOk: () => cmd({ cmd: 'link', op: 'bar1' }),
  }), 'small', { title: 'Moves the bar of every program in the session. Asks first.' });
  const more = h('div', {}, h('div', { class: 'setup-line' }, ss, h('span', { text: 'Follow their start and stop' })), h('div', { class: 'setup-line' }, bar1));
  const el = h('div', { class: 'linkpart', role: 'group', 'aria-label': 'Ableton Link settings' },
    h('div', { class: 'setup-line' }, h('strong', { text: 'Ableton Link' }), sw), state,
    h('p', { class: 'dim', text: 'One tempo, beat and bar with DJs and musicians on this network. They can see that Stage joined, and a tempo change here (TAP, BPM, ½, 2×) is a tempo change for everybody. RESYNC, nudge and Pause stay with you.' }),
    more);
  const part = {
    el, was: false,
    paint() {
      const l = packet();
      sw.disabled = !l;
      show(sw, !!(l && l.enabled), ['On', 'Off']);
      show(ss, !!(l && l.start_stop), ['Yes', 'No']);
      set(state, l ? l.text : 'This Stage has no Ableton Link.');
      state.classList.toggle('good', !!(l && l.in_time));
      more.hidden = !(l && l.enabled);
      bar1.disabled = !(l && l.leads === 'link');
    },
  };
  parts.add(part);
  part.paint();
  return part;
}

export function initLink() {
  const after = document.querySelector('[data-ui="midbar.resync"]');
  const b = btn('LINK', () => popover(b, linkPart().el), 'sq linkbtn', { 'data-ui': 'midbar.link', 'aria-label': 'Ableton Link' });
  if (after) after.before(b);
  let seen = null;
  on('live', () => {
    for (const p of parts) { if (p.el.isConnected) { p.was = true; p.paint(); } else if (p.was) parts.delete(p); }
    const l = packet(), n = l && l.notice ? l.notice.n : 0;
    b.classList.toggle('on', !!(l && l.enabled));
    b.classList.toggle('good', !!(l && l.in_time));
    set(b, l && l.enabled && l.peers ? 'LINK ' + l.peers : 'LINK');
    const t = 'Ableton Link: ' + (l ? l.text : 'not in this Stage.');
    if (b.title !== t) b.title = t;
    if (seen !== null && n > seen) pushNotice(l.notice.text, true);
    seen = n;
  });
}
