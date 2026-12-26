// MIDI in the panel: the MIDI button in the footer, the MIDI screen of the Sound & MIDI tab (ports, touch to assign, the bindings table,
// actions to learn, settings, the generic default), "Learn MIDI" from any control or button, the learn banner, and the warning
// next to ADJUST when the controller's LIVE / NEXT is not the panel's.
import { h, btn, makeSelect, popover, closePopover, isDirty } from './ui.js';
import { cmd, getJson } from './api.js';
import { S, on, pushNotice } from './state.js';
import { WALL_LOOKS } from './room_words.js';
import { confirmDialog } from './dialog.js';
import { onSoundSheet } from './sheet_hooks.js';
import { setTab, backTab, onTab } from './tabs.js';
import { linkPart } from './link.js';
import { sourceWords, targetWords, targetKind, modeChoices, modeWords, CURVE_WORDS, parseLast, lastMatches, portKey, ACTION_LIST } from './midi_text.js';

const M = { live: null, api: null, apiErr: '', port: null, noticeId: null, filter: '', sheet: null };
let button = null, dotEl = null, lastEl = null, banner = null, bannerText = null, warn = null;
let suppressUntil = 0;
const $ = (id) => document.getElementById(id);
const live = () => M.live;

export const midiSheetOpen = () => !!M.sheet;

// ---------------------------------------------------------------- commands
// A MIDI command, then a look at the bindings again a moment later (the command is applied on the next frame).
function sendMidi(c) {
  cmd(c);
  setTimeout(fetchApi, 350);
  setTimeout(fetchApi, 1100);
}
let apiBusy = false;
async function fetchApi() {
  if (apiBusy) return;
  apiBusy = true;
  try { M.api = await getJson('/api/midi'); M.apiErr = ''; } catch (err) { M.apiErr = String(err && err.status === 404 ? 'MIDI is not available on this server.' : 'Could not read the MIDI settings.'); }
  apiBusy = false;
  if (M.sheet) renderSheet();
}

// ---------------------------------------------------------------- learn
export function learn(target) { cmd({ cmd: 'midi_learn', target }); }
const cancelLearn = () => cmd({ cmd: 'midi_learn', target: null });

// Elements that act, so they can be learned by right-click or a long press, and pulse while learning.
const STAMPS = [['button.go', 'go'], ['.gorow .cancel', 'cancel'], ['[data-ui="midbar.tap"]', 'tap'], ['[data-ui="midbar.resync"]', 'resync'],
  ['[data-ui="mapping.drop"] .btn', 'drop'], ['.btn.black', 'blackout'], ['#adjust .adj-mode', 'adjust_toggle']];
function stamp() {
  for (const [sel, target] of STAMPS) for (const el of document.querySelectorAll(sel)) if (el.dataset.midi !== target) el.dataset.midi = target;
  const ug = document.querySelectorAll('[data-ui="midbar.undo"] .btn');
  if (ug[0]) ug[0].dataset.midi = 'undo';
  if (ug[1]) ug[1].dataset.midi = 'redo';
  for (const el of document.querySelectorAll('.colhead[data-c]')) el.dataset.midi = 'cue_column:' + el.dataset.c;
}
function pulse(target) {
  for (const el of document.querySelectorAll('.midi-learning')) el.classList.remove('midi-learning');
  if (!target) return;
  const path = target.startsWith('macro:') ? 'comp/macro' + target.slice(6) : target;
  for (const el of document.querySelectorAll('[data-midi], .ctl[data-path]')) {
    if (el.dataset.midi === target || (el.dataset.path && el.dataset.path === path)) el.classList.add('midi-learning');
  }
}

function labelOfTarget(target, el) {
  const c = el && el.closest ? el.closest('.ctl[data-path]') : null;
  const lab = c && c.querySelector('.clabel');
  return lab && lab.textContent.trim() ? lab.textContent.trim() : targetWords(target);
}

function openLearnMenu(anchor, target) {
  const word = labelOfTarget(target, anchor);
  popover(anchor, h('div', { class: 'menu midi-menu' },
    h('strong', { text: 'MIDI for ' + word }),
    btn('Learn MIDI', () => { closePopover(); learn(target); }, 'primary', { 'aria-label': 'Learn MIDI', title: 'Then move a knob or press a pad on your controller: it will control "' + word + '".' }),
    btn('Show MIDI settings', () => { closePopover(); openMidi(); }, '', { title: 'Open the MIDI screen: controllers, bindings and settings.' })));
}

function wireContext() {
  document.addEventListener('contextmenu', (e) => {
    const t = e.target && e.target.closest ? e.target : null;
    if (!t) return;
    const a = t.closest('[data-midi]:not(.colhead)');
    const c = t.closest('.ctl[data-path]');
    const el = a || c;
    const target = a ? a.dataset.midi : c ? c.dataset.path : null;
    if (!target) return;
    e.preventDefault();
    if (a && a.dataset.hold && e.pointerType && e.pointerType !== 'mouse') return;       // a finger held on GO is GO NOW, nothing else (right-click learns it)
    openLearnMenu(el, target);
  });
  // a long press on a button (touch screens have no right button); the release that follows must not press it
  let timer = null, startEl = null;
  const stop = () => { clearTimeout(timer); timer = null; };
  document.addEventListener('pointerdown', (e) => {
    stop();
    const a = e.target && e.target.closest ? e.target.closest('[data-midi]:not(.colhead)') : null;
    if (!a || e.pointerType === 'mouse' || a.dataset.hold) return;       // GO has a hold of its own (GO NOW): one gesture, one action
    startEl = a;
    timer = setTimeout(() => { timer = null; suppressUntil = performance.now() + 900; openLearnMenu(startEl, startEl.dataset.midi); }, 600);
  }, true);
  for (const ev of ['pointerup', 'pointercancel']) document.addEventListener(ev, stop, true);
  document.addEventListener('pointermove', (e) => { if (timer && startEl && !startEl.contains(e.target)) stop(); }, true);
  document.addEventListener('click', (e) => {
    if (performance.now() < suppressUntil && e.target.closest && e.target.closest('[data-midi]')) { e.stopPropagation(); e.preventDefault(); suppressUntil = 0; }
  }, true);
}

// ---------------------------------------------------------------- the button, the banner, the warning
function buildButton(host) {
  dotEl = h('span', { class: 'midi-dot', 'aria-hidden': 'true' });
  lastEl = h('span', { class: 'midi-last', hidden: true, 'aria-hidden': 'true' });
  button = h('button', { type: 'button', class: 'btn midi-btn', 'aria-label': 'MIDI', 'data-ui': 'midbar.midi',
    title: 'MIDI controllers: see what is connected, set up knobs and pads, and learn controls. The dot is lit when a controller is connected.' }, dotEl, 'MIDI', lastEl);
  button.addEventListener('click', () => (midiSheetOpen() ? closeMidi() : openMidi()));
  host.prepend(button);
}

function buildBanner() {
  bannerText = h('span', { class: 'midi-banner-text' });
  banner = h('div', { class: 'midi-banner', role: 'status', hidden: true },
    bannerText, btn('Cancel', cancelLearn, '', { 'aria-label': 'Cancel', title: 'Stop waiting for the controller.' }));
  document.body.appendChild(banner);
}

let lastLearn = null;
function paintBanner(m) {
  const t = m.learning || null;
  banner.hidden = !t;
  if (t !== lastLearn) {
    lastLearn = t;
    bannerText.textContent = t ? 'Move a knob or press a pad on your controller: it will control "' + targetWords(t) + '".' : '';
  }
  pulse(t);
}

function paintButton(m) {
  const connected = !!m.available && (m.ports || []).some((p) => p.connected);
  button.classList.toggle('connected', connected);
  button.classList.toggle('missing', !m.available);
  const l = m.last;
  const fresh = !!l && typeof l.age === 'number' && l.age < 1.5;
  lastEl.hidden = !fresh;
  if (fresh && lastEl.textContent !== l.text) lastEl.textContent = l.text;
}

function paintWarn(m) {
  const adj = $('adjust');
  if (!adj) return;
  if (!warn || !warn.isConnected) {
    warn = h('span', { class: 'midi-adj-warn', hidden: true, role: 'status', title: 'The controller has its own LIVE / NEXT state. It is changed by a pad that is set to flip it, and it does not follow the ADJUST switch here.' });
    adj.appendChild(warn);
  }
  const there = (m.ports || []).some((p) => p.connected);
  const panel = S.adjust.next ? 'next' : 'live';
  const differ = !!m.available && there && (m.adjust === 'next' || m.adjust === 'live') && m.adjust !== panel;
  warn.hidden = !differ;
  const t = 'Controller edits go to ' + String(m.adjust).toUpperCase();
  if (differ && warn.textContent !== t) warn.textContent = t;
}

function onNotice(m) {
  const n = m.notice;
  if (!n || typeof n.id !== 'number') { if (M.noticeId === null) M.noticeId = 0; return; }
  if (M.noticeId === null) { M.noticeId = n.id; return; }          // news from before this page opened is not news
  if (n.id === M.noticeId) return;
  M.noticeId = n.id;
  pushNotice(String(n.text || ''), true);
  if (M.sheet) { fetchApi(); setTimeout(fetchApi, 700); }
}

function onLive(lv) {
  const m = lv && lv.midi;
  if (!m || typeof m !== 'object') return;
  M.live = m;
  stamp();
  paintButton(m);
  paintBanner(m);
  paintWarn(m);
  onNotice(m);
  if (M.sheet) paintSheetLive();
}

// ---------------------------------------------------------------- the Sound sheet: a MIDI button next to the path
onSoundSheet((overlay, path) => {
  const head = overlay.querySelector('.drv-head');
  if (!head || !path) return;
  const row = h('div', { class: 'midi-pathrow row-inline' },
    h('span', { class: 'clabel', text: 'Control' }), h('code', { class: 'midi-path', text: path }),
    btn('MIDI', () => learn(path), '', { 'aria-label': 'Learn MIDI for this control', title: 'Learn MIDI: then move a knob or press a pad on your controller to control this.' }));
  head.after(row);
});

// ---------------------------------------------------------------- the sheet
let zones = null, rowRefs = [], tableSig = '', portSig = '', setupSig = '', selLive = [];
const sel = () => {
  const ports = (M.api && M.api.ports) || [];
  return ports.find((p) => p.key === M.port) || ports[0] || null;
};
const liveConnected = (p) => {
  const lp = (M.live && M.live.ports || []).find((x) => x.key === p.key);
  return lp ? !!lp.connected : !!p.connected;
};

export const openMidi = () => setTab('sound');
export const closeMidi = () => { if (M.sheet) { backTab(); if (button && button.isConnected) button.focus(); } };

function mount() {
  if (M.sheet) return;
  const done = btn('Done', closeMidi, 'primary', { 'aria-label': 'Done', title: 'Go back to the page you came from. Everything is already saved.' });
  zones = {
    adj: h('p', { class: 'midi-adj dim' }),
    missing: h('div', { class: 'midi-missing', hidden: true, role: 'alert' }),
    ports: h('div', { class: 'midi-ports' }),
    setup: h('div', { class: 'midi-setup-host' }),
    bindings: h('div', { class: 'midi-bindings' }),
    actions: h('div', { class: 'midi-actions' }),
    settings: h('div', { class: 'midi-settings' }),
    generic: h('div', { class: 'midi-generic' }),
  };
  const sheet = h('div', { class: 'midi-sheet', role: 'region', 'aria-label': 'MIDI controllers' },
    h('div', { class: 'midi-head' }, h('h2', { text: 'MIDI controllers' }), done),
    h('div', { class: 'midi-body' }, zones.adj, zones.missing, zones.ports, zones.setup, zones.bindings, zones.actions, zones.settings, zones.generic));
  const overlay = h('div', { class: 'midi-overlay' }, sheet);
  overlay.addEventListener('keydown', (e) => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closeMidi(); } });
  M.sheet = overlay;
  portSig = tableSig = setupSig = '';
  host.appendChild(overlay);
  sheet.tabIndex = -1;
  sheet.focus({ preventScroll: true });                              // not on a button: a stray Space must not press Done
  renderSheet();
  fetchApi();
  M.poll = setInterval(fetchApi, 2000);
}

function unmount() {
  if (!M.sheet) return;
  clearInterval(M.poll);
  M.sheet.remove();
  M.sheet = null;
  zones = null; rowRefs = [];
}

function installText() {
  const api = M.api || {};
  const m = M.live || {};
  const err = String(m.error || api.error || '').trim();
  const hint = String(api.install_hint || 'pip install mido python-rtmidi');
  const parts = ['MIDI is not available.'];
  if (err && err !== 'MIDI is not available' && err !== 'MIDI is not available.') parts.push(err.replace(/[.]?$/, '.'));
  if (!err.includes(hint)) parts.push('To use MIDI controllers, install: ' + hint + ' (then restart Stage).');
  return parts.join(' ');
}

function renderSheet() {
  if (!M.sheet || !zones) return;
  const m = M.live || {};
  const available = M.live ? !!m.available : !(M.api && M.api.available === false);
  zones.missing.hidden = available;
  if (!available) zones.missing.textContent = installText();
  renderPorts(available);
  renderSetup();
  renderBindings();
  renderActions();
  renderSettings();
  renderGeneric();
  paintSheetLive();
}

function renderPorts(available) {
  const api = M.api;
  const ports = api && available ? api.ports || [] : [];
  const sig = JSON.stringify([available, M.port, ports.map((p) => [p.key, p.name, p.label, p.confidence, liveConnected(p), p.setup, p.cleared]), M.apiErr]);
  if (sig === portSig) return;
  portSig = sig;
  zones.ports.replaceChildren();
  if (!available) return;
  if (!api) { zones.ports.append(h('p', { class: 'dim', text: M.apiErr || 'Looking for controllers...' })); return; }
  if (!ports.length) { zones.ports.append(h('p', { class: 'dim empty-note', text: 'No controller found. Plug one in: it shows up here within a few seconds.' })); return; }
  const cur = sel();
  for (const p of ports) {
    const conn = liveConnected(p);
    const card = h('div', { class: 'midi-port' + (cur && cur.key === p.key ? ' sel' : ''), 'data-key': p.key },
      h('div', { class: 'midi-port-head' },
        h('button', { type: 'button', class: 'midi-port-pick', 'data-key': p.key, 'aria-label': 'Show bindings of ' + p.label, title: 'Show the bindings of this controller below.' },
          h('b', { text: p.label }), h('small', { class: 'dim', text: ' ' + p.name })),
        h('span', { class: 'midi-conn' + (conn ? ' on' : ''), text: conn ? 'Connected' : 'Not connected' })),
      p.confidence === 'unverified' ? h('p', { class: 'midi-note', text: 'This profile is not verified against the device. Its pads and knobs come from memory and community references, so check them, and use Set up by touching to fix any that are wrong.' })
        : p.confidence === 'generic' ? h('p', { class: 'midi-note', text: 'No profile for this controller, so the generic default applies (see the card at the bottom).' }) : null,
      h('div', { class: 'row-inline' },
        btn('Set up by touching', () => sendMidi({ cmd: 'midi_setup', port: p.name }), 'primary', { disabled: !conn, 'aria-label': 'Set up by touching', title: conn ? 'Touch the knobs and pads in turn and Stage assigns them in order.' : 'Plug the controller in first.' }),
        btn('Reset to defaults', () => confirmDialog({ title: 'Reset ' + p.label + ' to its defaults?', lines: ['The bindings you made for this controller are forgotten and its profile applies again.'], ok: 'Reset',
          onOk: () => sendMidi({ cmd: 'midi_reset', port: p.name }) }), '', { 'aria-label': 'Reset to defaults', title: 'Forget your changes for this controller and go back to its profile.' }),
        btn('Clear', () => confirmDialog({ title: 'Clear every binding of ' + p.label + '?', lines: ['The controller then does nothing until you set it up again or reset it.'], ok: 'Clear',
          onOk: () => sendMidi({ cmd: 'midi_clear', port: p.name }) }), 'danger', { 'aria-label': 'Clear', title: 'Remove every binding of this controller, including its profile. Set up or reset brings them back.' })));
    zones.ports.append(card);
  }
}
const pickPort = (e) => {
  const b = e.target.closest('.midi-port-pick');
  if (!b) return;
  M.port = b.dataset.key;
  portSig = tableSig = '';
  renderSheet();
};

// ---- touch to assign
function renderSetup() {
  const s = M.live && M.live.setup;
  const sig = s ? JSON.stringify([s.port, s.next, s.assigned]) : '';
  if (sig === setupSig) return;
  setupSig = sig;
  zones.setup.replaceChildren();
  if (!s) return;
  const c = s.next && s.next.continuous, b = s.next && s.next.button;
  const main = c || b;
  const box = h('div', { class: 'midi-setup', role: 'group', 'aria-label': 'Set up by touching' },
    h('h3', { text: 'Setting up ' + s.port }),
    h('p', { class: 'midi-want', text: main ? 'Touch the control you want for: ' + String(main.label).toUpperCase() : 'Everything has a control. Press Done to keep it.' }),
    c && b ? h('p', { class: 'midi-want2 dim', text: 'A pad or button goes to: ' + String(b.label).toUpperCase() }) : null,
    h('div', { class: 'row-inline' },
      btn('Skip', () => sendMidi({ cmd: 'midi_setup_skip', kind: c ? 'continuous' : 'button' }), '', { disabled: !main, 'aria-label': 'Skip', title: 'Leave this one out and go on to the next.' }),
      c && b ? btn('Skip pad', () => sendMidi({ cmd: 'midi_setup_skip', kind: 'button' }), '', { 'aria-label': 'Skip pad', title: 'Leave the pad or button one out.' }) : null,
      btn('Back', () => sendMidi({ cmd: 'midi_setup_back' }), '', { disabled: !s.assigned.length, 'aria-label': 'Back', title: 'Undo the last assignment and touch it again.' }),
      btn('Done', () => sendMidi({ cmd: 'midi_setup_done' }), 'primary', { 'aria-label': 'Done setting up', title: 'Keep what is assigned so far and stop.' })),
    s.assigned.length ? h('ul', { class: 'midi-assigned' }, s.assigned.map((a) => {
      const p = parseLast(a.source);
      return h('li', { text: (p ? sourceWords({ type: p.type, ch: p.ch === null ? 'any' : p.ch, num: p.num }) : a.source) + ' is ' + a.label });
    })) : h('p', { class: 'dim', text: 'Nothing assigned yet.' }),
    h('p', { class: 'midi-idle dim' }));
  zones.setup.append(box);
}

// ---- the bindings table
function renderBindings() {
  const p = sel();
  const sig = JSON.stringify([p && p.key, p && p.bindings, M.filter]);
  if (sig === tableSig) return;
  const ae = document.activeElement;
  if (zones.bindings.contains(ae) && ae.dataset.filter === undefined && isDirty(ae)) return;       // a number is half typed in a row: look again later
  tableSig = sig;
  rowRefs = [];
  zones.bindings.replaceChildren();
  if (!p) return;
  const filter = h('input', { type: 'search', class: 'txt', 'aria-label': 'Filter bindings', placeholder: 'Filter bindings', value: M.filter, 'data-filter': '1' });
  filter.addEventListener('input', () => { M.filter = filter.value.trim().toLowerCase(); tableSig = ''; const pos = filter.selectionStart; renderBindings(); const f = zones.bindings.querySelector('[data-filter]'); if (f) { f.focus(); try { f.setSelectionRange(pos, pos); } catch { /* no caret */ } } });
  zones.bindings.append(h('div', { class: 'midi-bind-head' }, h('h3', { text: 'Bindings: ' + p.label }), filter));
  const rows = (p.bindings || []).filter((b) => !M.filter || (sourceWords(b) + ' ' + targetWords(b.target)).toLowerCase().includes(M.filter));
  if (!rows.length) { zones.bindings.append(h('p', { class: 'dim empty-note', text: (p.bindings || []).length ? 'No binding matches.' : 'No bindings yet. Use Set up by touching, or Learn MIDI on a control.' })); return; }
  const table = h('div', { class: 'midi-table', role: 'table' },
    h('div', { class: 'midi-row midi-th', role: 'row' }, ['', 'From the controller', 'Controls', 'Mode', 'Pickup', 'Curve', 'Range', ''].map((t) => h('span', { role: 'columnheader', text: t }))));
  for (const b of rows) table.append(bindingRow(b));
  zones.bindings.append(table);
}

function bindingRow(b) {
  const kind = targetKind(b.target);
  const continuous = kind === 'continuous';
  const edit = (patch) => sendMidi(Object.assign({ cmd: 'midi_edit', id: b.id }, patch));
  const ind = h('span', { class: 'midi-ind', 'aria-hidden': 'true' });
  const mode = makeSelect(modeChoices(b, kind).map((v) => [v, modeWords(v)]), b.mode, (v) => edit({ mode: v }));
  mode.el.setAttribute('aria-label', 'Mode');
  const absKnob = continuous && b.mode === 'abs';
  const pick = absKnob ? h('input', { type: 'checkbox', 'aria-label': 'Pickup', checked: !!b.pickup, title: 'Pickup: the knob does nothing until it passes the control\'s current value, so the control never jumps.' }) : null;
  if (pick) pick.addEventListener('change', () => edit({ pickup: pick.checked }));
  const curve = absKnob ? makeSelect(Object.entries(CURVE_WORDS), b.curve, (v) => edit({ curve: v })) : null;
  if (curve) curve.el.setAttribute('aria-label', 'Curve');
  const num = (key, label) => {
    const i = h('input', { type: 'number', class: 'num', min: 0, max: 1, step: 0.05, 'aria-label': label, value: String(Math.round(b[key] * 100) / 100), title: label + ' (0 to 1)' });
    i.addEventListener('change', () => { const v = Number(i.value); if (i.value.trim() !== '' && Number.isFinite(v)) edit({ [key]: Math.min(1, Math.max(0, v)) }); });
    return i;
  };
  const row = h('div', { class: 'midi-row midi-bind' + (b.origin === 'default' ? ' dflt' : ''), role: 'row', 'data-id': b.id },
    ind,
    h('span', { class: 'midi-src', text: sourceWords(b) }),
    h('span', { class: 'midi-tgt' }, h('b', { text: targetWords(b.target) }), b.origin === 'default' ? h('small', { class: 'dim', text: ' profile' }) : null),
    mode.el,
    pick ? h('label', { class: 'midi-cell' }, pick) : h('span', { class: 'dim', text: '-' }),
    curve ? curve.el : h('span', { class: 'dim', text: '-' }),
    continuous ? h('span', { class: 'midi-range' }, num('lo', 'Range low'), num('hi', 'Range high')) : h('span', { class: 'dim', text: '-' }),
    btn('Remove', () => sendMidi({ cmd: 'midi_unbind', id: b.id }), 'danger', { 'aria-label': 'Remove', title: 'Remove this binding. A profile binding comes back with Reset to defaults.' }));
  rowRefs.push({ b, ind });
  return row;
}

// ---- actions to learn
function learnRow(target, text) {
  return h('div', { class: 'midi-act' }, h('span', { text: text || targetWords(target) }),
    btn('Learn', () => learn(target), '', { 'aria-label': 'Learn ' + (text || targetWords(target)), title: 'Then press a pad or button (or move a knob) on your controller.' }));
}
function renderActions() {
  const cols = S.comp && S.comp.decks[S.comp.deck] ? S.comp.decks[S.comp.deck].columns : 8;
  const sig = String(cols);
  if (zones.actions.dataset.sig === sig) return;
  zones.actions.dataset.sig = sig;
  zones.actions.replaceChildren(
    h('h3', { text: 'Actions' }),
    h('p', { class: 'dim', text: 'Press Learn, then press a pad or button on your controller. You can also right-click (or hold) GO, CANCEL, TAP and the other buttons in the panel.' }),
    h('div', { class: 'midi-act-grid' }, ACTION_LIST.map((t) => learnRow(t))),
    h('div', { class: 'sub', text: 'COLUMN CUES' }),
    h('div', { class: 'midi-act-grid' }, Array.from({ length: cols }, (_, i) => learnRow('cue_column:' + i))),
    h('div', { class: 'sub', text: 'WALL LOOKS' }),
    h('div', { class: 'midi-act-grid' }, WALL_LOOKS.map(([name]) => learnRow('wall_look:' + name))),
    h('div', { class: 'sub', text: 'FADERS AND DIALS' }),
    h('div', { class: 'midi-act-grid' }, ['comp/master', 'comp/crossfade', ...Array.from({ length: 8 }, (_, i) => 'macro:' + i)].map((t) => learnRow(t))));
}

// ---- settings
let followSel = null, unitSel = null;
function renderSettings() {
  if (zones.settings.firstChild) return;
  followSel = makeSelect([['auto', 'Follow it when a controller sends it (auto)'], ['never', 'Never follow it']], 'auto', (v) => sendMidi({ cmd: 'midi_settings', follow_clock: v }));
  followSel.el.setAttribute('aria-label', 'Follow MIDI clock');
  const units = [['now', 'Right away'], ['beat', 'Next beat'], ['bar', 'Next bar'], ['4bars', 'Next 4 bars'], ['phrase', 'Next phrase'], ['panel', 'Follow the panel']];
  unitSel = makeSelect(units, 'bar', (v) => sendMidi({ cmd: 'midi_settings', launch_unit: v }));
  unitSel.el.setAttribute('aria-label', 'Launch unit for pads');
  unitSel.el.title = 'When a pad launches a clip. Follow the panel: pads use whatever Launch on says in the panel, so they stay in step with the Space key of the output window.';
  zones.settings.append(h('h3', { text: 'Settings' }),
    h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Follow MIDI clock' }), followSel.el),
    h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Launch unit for pads' }), unitSel.el),
    h('p', { class: 'dim', text: 'MIDI clock leads while it is followed. Then comes Ableton Link, then Stage\'s own tempo.' }), linkPart().el);
}

// ---- the generic default
function renderGeneric() {
  const plan = M.api && M.api.generic_plan;
  const sig = plan ? JSON.stringify(plan.continuous) + JSON.stringify(plan.button && plan.button.slice(0, 6)) : '';
  if (zones.generic.dataset.sig === sig && zones.generic.firstChild) return;
  zones.generic.dataset.sig = sig;
  const order = plan && Array.isArray(plan.continuous)
    ? plan.continuous.slice(0, 12).map(targetWords).join(', ') + (plan.continuous.length > 12 ? ', and more' : '') : '';
  const pads = plan && Array.isArray(plan.button) ? plan.button.filter((t) => !t.startsWith('launch_cell')).map(targetWords).join(', ') : '';
  zones.generic.replaceChildren(
    h('h3', { text: 'A controller Stage does not know' }),
    h('p', { text: 'With no setup: knobs 1 to 8 are layer opacities, knob 7 is master, pads launch clips row by row.' }),
    order ? h('p', { class: 'dim', text: 'Set up by touching goes in this order. Knobs and faders: ' + order + '. Pads and buttons: ' + pads + (pads ? ', then' : '') + ' the clips row by row.' }) : '');
}

// ---- what changes on every packet
function paintSheetLive() {
  const m = M.live || {};
  if (zones) {
    zones.adj.textContent = 'Controller edits go to ' + String(m.adjust || 'live').toUpperCase() + '. The controller has its own LIVE / NEXT, separate from the ADJUST switch in the panel.'
      + (m.clock ? ' It is also sending MIDI clock.' : '');
    if (followSel && document.activeElement !== followSel.el && m.follow_clock) followSel.el.value = m.follow_clock;
    if (unitSel && document.activeElement !== unitSel.el && m.launch_unit) unitSel.el.value = m.launch_unit;
    const s = m.setup;
    const idle = zones.setup.querySelector('.midi-idle');
    if (idle && s) idle.textContent = 'This ends by itself after ' + Math.ceil(Number(s.idle_left) || 0) + ' seconds without a touch.';
    renderPorts(!!m.available);
    renderSetup();
    renderBindings();
  }
  const p = sel();
  const last = parseLast(m.last && m.last.text);
  const fresh = !!m.last && Number(m.last.age) < 0.7 && !!p && portKey(m.last.port) === portKey(p.name);
  for (const r of rowRefs) r.ind.classList.toggle('lit', fresh && lastMatches(r.b, last));
}

// ---------------------------------------------------------------- start
// buttonHost: where the MIDI button (a lamp and the way to the page) goes; page: where the screen is shown while its tab is open.
let host = null;
export function initMidi(buttonHost, page) {
  host = page;
  buildButton(buttonHost);
  onTab('sound', (v) => (v ? mount() : unmount()));
  buildBanner();
  wireContext();
  on('live', onLive);
  document.addEventListener('click', (e) => { if (M.sheet && M.sheet.contains(e.target)) pickPort(e); });
}
