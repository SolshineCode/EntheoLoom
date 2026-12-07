// REC VIDEO: records the output picture and sound to a video file (the engine's `rec` command, stage/recorder.py).
// Not the timeline's REC MOVES button, which writes your moves into an arrangement: this one writes a video.
//   idle (REC VIDEO) -> STARTING (the encoder takes a few seconds) -> recording (time, size, dropped frames) -> SAVING -> idle
// The caret opens the settings and the list of finished recordings. The engine's notice text comes up as a toast, and an
// error stays until it is dismissed. No key: Ctrl+R belongs to the output window.
import { h, btn, popover } from './ui.js';
import { cmd, getJson } from './api.js';
import { S, on, pushNotice } from './state.js';

const CHOICES = [
  ['fps', 'Frame rate', [[30, '30 fps'], [60, '60 fps']], 30],
  ['res', 'Size', [['native', 'As on the output'], ['1080p', '1080p']], 'native'],
  ['quality', 'Quality', [['draft', 'Draft'], ['standard', 'Standard'], ['high', 'High']], 'standard'],
  ['audio', 'Sound', [['input', 'On'], ['off', 'Off']], 'input'],
];

const clock = (secs) => {
  const s = Math.max(0, Math.floor(Number(secs) || 0)), hh = Math.floor(s / 3600), mm = Math.floor((s % 3600) / 60), ss = s % 60;
  return (hh ? hh + ':' + String(mm).padStart(2, '0') : String(mm)) + ':' + String(ss).padStart(2, '0');
};
const size = (mb) => { const v = Number(mb) || 0; return v >= 1024 ? (v / 1024).toFixed(1) + ' GB' : Math.round(v) + ' MB'; };
const plural = (n, w) => n + ' ' + w + (n === 1 ? '' : 's');

let main, label, more, extra = null;       // extra: the open popover's refresher (settings buttons), or null
let lastNotice = null, lastState = '', seenFirst = false, listBox = null, listSig = '', wasSaving = false;

export function recGroup() {
  label = h('span', { class: 'recvid-t', text: 'REC VIDEO' });
  main = h('button', { type: 'button', class: 'btn recvid', 'aria-label': 'Record video', 'data-ui': 'midbar.rec_video',
    title: 'REC VIDEO: record what the audience sees, and the sound, to a video file. Press again to stop and save it. Not the timeline REC MOVES.',
    onclick: () => cmd({ cmd: 'rec', op: 'toggle' }) }, h('i', { class: 'recdot' }), label);
  more = h('button', { type: 'button', class: 'btn recvid-more', text: '▾', 'aria-label': 'Recording settings and recordings', 'data-ui': 'midbar.rec_more',
    title: 'Video settings (frame rate, size, quality, sound) and the list of recordings.', onclick: () => openMore() });
  on('live', render);
  return h('div', { class: 'grp recgrp', 'data-ui': 'midbar.rec' }, main, more);
}

function render(live) {
  const r = live.rec;
  if (!r || typeof r !== 'object') { main.disabled = true; return; }
  const dropped = Number(r.dropped) || 0;
  let t = 'REC VIDEO', st = 'idle', tip = '';
  if (r.saving && !r.active) { t = 'SAVING...'; st = 'saving'; tip = 'Saving the video file. It takes a few seconds.'; }
  else if (r.active && r.starting) { t = 'STARTING...'; st = 'starting'; tip = 'Starting the encoder. Recording begins in a few seconds. Press to cancel.'; }
  else if (r.active) {
    t = 'REC ' + clock(r.elapsed) + ' · ' + size(r.mb) + (dropped > 0 ? ' · ' + plural(dropped, 'drop') : '');
    st = dropped > 0 ? 'recording drops' : 'recording';
    tip = 'Recording' + (r.file ? ' ' + r.file : '') + (dropped > 0 ? '. ' + plural(dropped, 'frame') + ' dropped: the computer could not keep up. Draft quality or 30 fps helps.' : '') + ' Press to stop and save.';
  }
  if (label.textContent !== t) label.textContent = t;
  if (lastState !== st) {
    lastState = st;
    main.className = 'btn recvid ' + st;
    main.setAttribute('aria-pressed', String(r.active === true));
  }
  main.disabled = st === 'saving';
  main.title = tip ? 'REC VIDEO: ' + tip : 'REC VIDEO: record what the audience sees, and the sound, to a video file. Press again to stop and save it. Not the timeline REC MOVES.';
  notice(r.notice);
  if (extra) extra(r);
  if (wasSaving && !r.saving && listBox && listBox.isConnected) loadList();          // a recording just finished: it is in the list now
  wasSaving = !!r.saving;
}

// The engine's notice text, once each. An error stays until dismissed; the first packet's old notice is not shown again.
function notice(n) {
  if (!n || typeof n !== 'object' || typeof n.msg !== 'string' || n.t === lastNotice) { seenFirst = true; return; }
  const fresh = Date.now() / 1000 - Number(n.t) < 20;
  lastNotice = n.t;
  if (!seenFirst && !fresh) { seenFirst = true; return; }
  seenFirst = true;
  const level = n.level === 'error' ? 'error' : n.level === 'warn' ? 'warn' : 'info';
  pushNotice((level === 'info' ? '' : level === 'warn' ? 'Recording: ' : 'Recording failed: ') + n.msg, level === 'info', level === 'error');
}

// ---------------------------------------------------------------- settings and recordings
function openMore() {
  const have = () => !!(S.live && S.live.rec && S.live.rec.settings);
  const groups = CHOICES.map(([key, title, opts]) => {
    const row = h('div', { class: 'row-inline' }, opts.map(([v, lab]) => {
      const b = btn(lab, () => { if (have()) cmd({ cmd: 'rec', op: 'set', [key]: v }); }, 'recopt', { 'data-key': key, 'data-v': String(v), 'aria-pressed': 'false' });
      return b;
    }));
    return h('div', { class: 'menu-group' }, h('span', { class: 'clabel', text: title }), row);
  });
  const note = h('p', { class: 'dim recnote', hidden: true, text: 'Recording is not available in this Stage session, so these settings do nothing.' });
  listBox = h('div', { class: 'reclist', 'aria-label': 'Recordings' });
  const pop = popover(more, h('div', { class: 'menu recmenu' },
    h('div', { class: 'sub', text: 'VIDEO SETTINGS' }), note, groups,
    h('p', { class: 'dim hint', text: 'New settings apply to the next recording.' }),
    h('div', { class: 'sub', text: 'RECORDINGS' }), listBox,
    btn('Open folder', () => cmd({ cmd: 'rec', op: 'open_folder' }), '', { 'data-ui': 'midbar.rec_folder', title: 'Open the folder that holds the recordings, on this computer.' })));
  extra = (r) => {
    if (!pop.isConnected) { extra = null; return; }
    const s = r.settings || {};
    note.hidden = have();
    for (const b of pop.querySelectorAll('.recopt')) {
      const key = b.dataset.key, cur = s[key] !== undefined ? s[key] : CHOICES.find((c) => c[0] === key)[3];
      const on_ = String(cur) === b.dataset.v;
      b.classList.toggle('on', on_);
      b.setAttribute('aria-pressed', String(on_));
      b.disabled = !have();
    }
  };
  if (S.live && S.live.rec) extra(S.live.rec);
  loadList();
}

async function loadList() {
  const box = listBox;
  if (!box) return;
  let rows = null;
  try { const r = await getJson('/api/recordings'); rows = Array.isArray(r.recordings) ? r.recordings : []; } catch { rows = null; }
  if (!box.isConnected) return;
  const sig = JSON.stringify(rows);
  if (sig === listSig && box.children.length) return;
  listSig = sig;
  if (rows === null) { box.replaceChildren(h('p', { class: 'dim', text: 'The list of recordings is not available.' })); return; }
  if (!rows.length) { box.replaceChildren(h('p', { class: 'dim', text: 'No recordings yet.' })); return; }
  box.replaceChildren(...rows.map((x) => h('div', { class: 'recrow', title: String(x.name) },
    h('span', { class: 'recname', text: String(x.name) }),
    h('span', { class: 'reclen', text: typeof x.secs === 'number' ? clock(x.secs) : '--:--' }),
    h('span', { class: 'recsize', text: size(x.mb) }))));
}
