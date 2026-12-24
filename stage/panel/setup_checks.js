// The Setup tab's Checks card: what to look at before a show, one after the other or all at once (stage/checks.py). Nothing here needs the internet or an AI.
import { h, btn } from './ui.js';
import { cmd } from './api.js';
import { S } from './state.js';
import { addSetupCard } from './setup.js';

const SIGN = { good: '\u2713', look: '!', stop: '\u2715', none: '?' }, WORD = { good: 'Good', look: 'Look', stop: 'Stop', none: 'Not checked' };
const HINT = {
  picture: 'Does the picture arrive, and does it still lie on the things? The webcam looks for about 12 seconds.',
  flicker: 'Does a clip of this show flash more than three times a second?',
  speed: 'Does your map hold 60 pictures a second? About 100 seconds, off the wall.',
  sound: 'Has the newest recording holes in its sound?',
};
const ago = (s) => (s === null || s === undefined ? '' : s < 90 ? 'just now' : s < 5400 ? Math.round(s / 60) + ' minutes ago' : Math.round(s / 3600) + ' hours ago');
const text = (el, t) => { if (el.textContent !== t) el.textContent = t; };
let C = null;

export function report(p, when) {
  return ['EntheoLoom, checks before a show', when, ''].concat(...p.items.map((i) => [WORD[i.state].toUpperCase() + '  ' + i.title + (i.ago === null ? '' : ' (' + ago(i.ago) + ')'), '  ' + i.words, ...(i.more || []).map((m) => '  - ' + m), ''])).join('\r\n');
}

function save() {
  const p = S.live && S.live.checks;
  if (!p) return;
  const d = new Date(), url = URL.createObjectURL(new Blob([report(p, d.toLocaleString())], { type: 'text/plain;charset=utf-8' }));
  const a = h('a', { href: url, download: 'checks-' + d.toISOString().slice(0, 10) + '.txt' });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function row(name) {
  const sign = h('span', { class: 'pc-sign none', 'aria-hidden': 'true', text: '?' }), title = h('b'), state = h('span', { class: 'pc-state' }), words = h('p', { text: '' });
  const go = btn('Check', () => cmd({ cmd: 'checks', do: 'run', what: name }), '', { 'data-ui': 'checks.' + name, title: HINT[name] });
  return { sign, title, state, words, go, el: h('li', { class: 'pc-light', 'data-check': name }, sign, title, state, words, go) };
}

addSetupCard({
  order: 0,
  build() {
    C = { rows: {}, list: h('ul', { class: 'pc-lights' }), doing: h('p', { class: 'pc-words', role: 'status' }) };
    C.all = btn('Run all before a show', () => cmd({ cmd: 'checks', do: 'run', what: 'all' }), 'primary', { 'data-ui': 'checks.all', title: 'Picture, flashing light, speed and sound, one after the other: about three minutes.' });
    C.stop = btn('Stop', () => cmd({ cmd: 'checks', do: 'stop' }), 'danger', { 'data-ui': 'checks.stop' });
    C.rec = btn('Record a minute', () => cmd({ cmd: 'checks', do: 'record' }), '', { 'data-ui': 'checks.record', title: 'Records the show for a minute, then looks for holes in the sound. Let the music play.' });
    C.save = btn('Save the report', save, '', { 'data-ui': 'checks.save', title: 'A small text file with what is written here. It holds no pictures.' });
    return h('section', { class: 'setup-card', 'aria-label': 'Checks' }, h('h3', { text: 'Checks' }), h('div', { class: 'row-inline' }, C.all, C.stop, C.rec, C.save), C.doing, C.list,
      h('p', { class: 'dim', text: 'All of this is worked out on this computer: no internet, no AI, no account. To turn the lens by, use the Focus chart below.' }));
  },
  paint(live) {
    const p = live.checks;
    if (!C || !p) return;
    C.stop.hidden = !p.running; C.all.hidden = p.running; C.rec.disabled = p.running;
    C.save.disabled = !p.items.some((i) => i.ago !== null);
    text(C.doing, p.running ? p.doing + '\u2026' : '');
    for (const i of p.items) {
      let r = C.rows[i.name];
      if (!r) { r = C.rows[i.name] = row(i.name); C.list.append(r.el); }
      r.el.className = 'pc-light ' + i.state; r.sign.className = 'pc-sign ' + i.state;
      text(r.sign, SIGN[i.state]); text(r.title, i.title); text(r.state, WORD[i.state] + (i.ago === null ? '' : ', ' + ago(i.ago)));
      text(r.words, i.ago === null ? HINT[i.name] : i.words); r.go.disabled = p.running;
    }
  },
  closed() { C = null; },
});
