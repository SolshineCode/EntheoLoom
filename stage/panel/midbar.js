// The bar under the grid (decks, beat, phrase strip, launch settings, crossfader, sound meters), what every tab shows at the top right
// (tempo, TAP, master, FREEZE, BLACKOUT), and the footer's undo, show files and recording.
import { h, btn, makeSelect, livePanel, clamp, popover, closePopover } from './ui.js';
import { cmd, sender } from './api.js';
import { S, LISTS, TRANSITION_LABEL, paramInfo, on, emit, pushNotice } from './state.js';
import { masterDark } from './darkness.js';
import { paintDark } from './dark_note.js';
import { makeControl } from './control.js';
import { editInput, editKey, beginEdit, wireEdit } from './rename.js';
import { askSaveShow, askLoadShow, askNewShow } from './actions.js';
import { liveOnly } from './adjust.js';
import { recGroup } from './rec.js';

const NUDGE_RATE = 0.08;       // the clock clamps a nudge to +-0.5 (a share of the tempo)

// A tap carries the browser's own clock (milliseconds) so the server can remove network jitter, and goes out alone, at once.
export const tap = () => sender.sendNow({ cmd: 'tap', t: performance.now() });
export const resync = () => cmd({ cmd: 'resync' });

let bpmEl, bpmIn, phraseCells = [], meterFills = {}, dots = {}, noSound, showEl, blackBtn, freezeBtn, masterEl;

function holdButton(label, aria, rate) {
  const b = h('button', { type: 'button', class: 'btn sq', text: label, 'aria-label': aria, 'data-ui': 'midbar.nudge' });
  let held = false;
  const stop = () => { if (held) { held = false; cmd({ cmd: 'nudge', rate: 0 }); } };
  b.addEventListener('pointerdown', (e) => { e.preventDefault(); held = true; b.setPointerCapture(e.pointerId); cmd({ cmd: 'nudge', rate }); });
  for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture', 'blur']) b.addEventListener(ev, stop);
  return b;
}

function meter(key, label) {
  const fill = h('i');
  meterFills[key] = fill;
  return h('div', { class: 'meter', title: label }, h('span', { class: 'mlabel', text: label }), h('span', { class: 'mbar' }, fill));
}
function dot(key, label) {
  const d = h('span', { class: 'dot', text: label });
  dots[key] = d;
  return d;
}

// root: the bar under the grid. vital: the part of the top bar that every tab shows. files: the footer.
export function initMidbar(root, vital, files) {
  const decks = h('div', { class: 'decks', role: 'tablist', 'data-ui': 'midbar.decks' });
  const updDecks = livePanel(decks, (c) => c.deck + '|' + c.decks.map((d) => d.name).join('') + '|' + editKey(), (el, comp) => {
    comp.decks.forEach((d, i) => {
      const ed = editInput('deck', i, 'Deck name');
      el.appendChild(ed || h('button', { type: 'button', role: 'tab', class: 'btn tab' + (i === comp.deck ? ' on' : ''), text: (i + 1) + ' ' + d.name, 'data-deck': i, 'aria-selected': String(i === comp.deck),
        title: 'Deck ' + (i + 1) + ', "' + d.name + '": tap to show it, double-tap or hold to rename it.' }));
    });
    el.appendChild(btn('Edit', null, 'sq wide', { 'aria-label': 'Rename this deck', 'data-act': 'rename_deck' }));
    el.appendChild(liveOnly(btn('+', null, 'sq', { 'aria-label': 'Add a deck', 'data-act': 'deck_add' }), 'adding a deck changes the structure'));
  });
  on('structure', (c) => { updDecks(c); });
  on('edit', () => { if (S.comp) updDecks(S.comp); });
  // one set of listeners for the tabs: tap, double-tap, hold
  decks.addEventListener('click', (e) => {
    const t = e.target.closest('button');
    if (!t || !S.comp) return;
    if (t.dataset.act === 'deck_add') cmd({ cmd: 'deck_add' });
    else if (t.dataset.act === 'rename_deck') renameDeck(S.comp.deck);
    else if (t.dataset.deck !== undefined && !t.dataset.held) cmd({ cmd: 'deck_select', deck: Number(t.dataset.deck) });
    if (t.dataset.held) delete t.dataset.held;
  });
  decks.addEventListener('dblclick', (e) => { const t = e.target.closest('button[data-deck]'); if (t) renameDeck(Number(t.dataset.deck)); });
  let held = null;
  const drop = () => { clearTimeout(held); held = null; };
  decks.addEventListener('pointerdown', (e) => {
    drop();
    const t = e.target.closest('button[data-deck]');
    if (t) held = setTimeout(() => { held = null; t.dataset.held = '1'; renameDeck(Number(t.dataset.deck)); }, 700);
  });
  for (const ev of ['pointerup', 'pointercancel', 'pointerleave']) decks.addEventListener(ev, drop);
  wireEdit(decks, (kind, id, text) => { if (kind === 'deck' && S.comp && S.comp.decks[id]) cmd({ cmd: 'deck_rename', deck: id, name: text }); });

  bpmEl = h('button', { type: 'button', class: 'bpm', text: '--', 'aria-label': 'Tempo, tap to type a value', title: 'Tap to type a tempo' });
  bpmIn = h('input', { type: 'number', class: 'num bpmedit', min: 20, max: 300, step: 0.1, 'aria-label': 'Type a tempo, 20 to 300', hidden: true });
  const closeBpm = () => { if (bpmIn.hidden) return; bpmIn.hidden = true; bpmEl.hidden = false; };
  bpmEl.addEventListener('click', () => {
    bpmIn.value = bpmEl.textContent === '--' ? '' : bpmEl.textContent;
    bpmEl.hidden = true; bpmIn.hidden = false; bpmIn.focus(); bpmIn.select();
  });
  bpmIn.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      const v = Number(bpmIn.value);
      if (bpmIn.value.trim() !== '' && Number.isFinite(v)) cmd({ cmd: 'bpm', value: clamp(v, 20, 300) });
      closeBpm();
    } else if (e.key === 'Escape') { e.preventDefault(); closeBpm(); }
  });
  bpmIn.addEventListener('blur', closeBpm);
  const phrase = h('div', { class: 'phrase', role: 'img', 'aria-label': 'Position in the 16 beat phrase' });
  for (let i = 0; i < 16; i++) { const s = h('span'); phraseCells.push(s); phrase.appendChild(s); }

  // The selector is the engine's `launch_unit` setting too, so the output window's Space key and a MIDI controller that
  // follows the panel launch on the same unit. A packet that was already on its way when it changed must not flip it back.
  let unitSetAt = -1e9;
  const unit = makeSelect(LISTS.units, S.ui.unit, (v) => { S.ui.unit = v; unitSetAt = performance.now(); emit('ui'); cmd({ cmd: 'settings', launch_unit: v }); });
  on('live', (live) => {
    const u = live.settings && live.settings.launch_unit;
    if (!u || u === S.ui.unit || performance.now() - unitSetAt < 1500 || document.activeElement === unit.el) return;
    if (!LISTS.units.some(([v]) => v === u)) return;
    S.ui.unit = u;
    unit.set(u);
    emit('ui');
  });
  const trOpts = () => [['layer', 'Layer default'], ...LISTS.transitions.map((k) => [k, TRANSITION_LABEL[k] || k])];
  const tr = makeSelect(trOpts(), S.ui.trKind, (v) => { S.ui.trKind = v; if (v === 'blocks' && S.ui.trBeats < 4) { S.ui.trBeats = 8; trb.set(8); } trbLabel(); emit('ui'); });
  const fillOptions = (el, pairs) => { const v = el.value; el.replaceChildren(...pairs.map(([val, lab]) => h('option', { value: String(val), text: lab }))); el.value = v; };
  on('meta', () => { fillOptions(unit.el, LISTS.units); fillOptions(tr.el, trOpts()); });
  const trbWrap = h('label', { class: 'fld inline' }, h('span', { class: 'clabel', text: 'For' }));
  const trbLabel = () => { trbWrap.hidden = S.ui.trKind === 'layer' || S.ui.trKind === 'cut'; };
  unit.el.title = 'When a launch happens after you press GO or double-tap a clip: now, or on the next beat, bar, 4 bars or phrase.';
  tr.el.title = 'How the picture changes when a clip is launched. Layer default uses the setting of each layer.';
  const trb = makeSelect([0.5, 1, 2, 4, 8, 16].map((b) => [b, b + (b === 1 ? ' beat' : ' beats')]), S.ui.trBeats, (v) => { S.ui.trBeats = Number(v); emit('ui'); });

  trb.el.title = 'How many beats the transition takes.';
  trbWrap.appendChild(trb.el);
  trbLabel();
  noSound = h('span', { class: 'nosound', text: 'NO SOUND', hidden: true });
  const meters = h('div', { class: 'meters', 'aria-label': 'Sound meters', 'data-ui': 'midbar.meters' },
    meter('level', 'Level'), meter('low', 'Low'), meter('mid', 'Mid'), meter('high', 'High'),
    h('div', { class: 'dots' }, dot('kick', 'K'), dot('snare', 'S'), dot('hat', 'H')), noSound);

  blackBtn = btn('BLACKOUT', blackout, 'black', { 'data-ui': 'midbar.blackout' });
  freezeBtn = btn('FREEZE', freeze, 'freeze', { 'aria-pressed': 'false', 'data-ui': 'midbar.freeze', title: 'FREEZE: hold the output picture still while everything else keeps running. Press again to let it go. Any BLACKOUT lets it go too.' });
  showEl = h('span', { class: 'showname', text: 'Untitled' });

  vital.append(
    h('div', { class: 'tempo', 'data-ui': 'midbar.tempo' }, bpmEl, bpmIn, h('small', { text: 'BPM' })),
    btn('TAP', tap, 'wide', { 'data-ui': 'midbar.tap' }),
    h('div', { class: 'faders' }, (masterEl = makeControl({ path: 'comp/master', label: 'Master', p: paramInfo('comp', 'master'), compact: true, 'data-ui': 'midbar.master' }).el)),
    freezeBtn, blackBtn);
  root.append(
    decks,
    h('div', { class: 'grp tapgrp' }, btn('RESYNC', resync, 'wide', { 'data-ui': 'midbar.resync' }),
      holdButton('−', 'Nudge earlier', -NUDGE_RATE), holdButton('+', 'Nudge later', NUDGE_RATE),
      btn('½', () => cmd({ cmd: 'half' }), 'sq', { 'aria-label': 'Half tempo', 'data-ui': 'midbar.half_double' }), btn('2×', () => cmd({ cmd: 'double' }), 'sq', { 'aria-label': 'Double tempo' })),
    phrase,
    h('label', { class: 'fld inline', 'data-ui': 'midbar.launch_on' }, h('span', { class: 'clabel', text: 'Launch on' }), unit.el),
    h('label', { class: 'fld inline', 'data-ui': 'midbar.transition' }, h('span', { class: 'clabel', text: 'Transition' }), tr.el),
    trbWrap,
    h('div', { class: 'faders' }, makeControl({ path: 'comp/crossfade', label: 'A / B', p: paramInfo('comp', 'crossfade'), compact: true, 'data-ui': 'midbar.crossfader' }).el),
    h('div', { class: 'brk' }),
    meters);
  files.append(
    h('div', { class: 'grp', 'data-ui': 'midbar.undo' }, btn('Undo', () => cmd({ cmd: 'undo' }), 'wide'), btn('Redo', () => cmd({ cmd: 'redo' }), 'wide')),
    h('div', { class: 'grp show', 'data-ui': 'midbar.show' }, showEl, btn('Save', askSaveShow), btn('Load', (e) => loadShow(e.currentTarget)), btn('New', askNewShow),
      btn('?', () => emit('help'), 'sq', { 'aria-label': 'Quick start', 'data-help': 'help' })),
    recGroup());
  on('live', render);
}

function renameDeck(i) {
  const d = S.comp && S.comp.decks[i];
  if (d) beginEdit('deck', i, d.name);
}
function loadShow(anchor) {
  const shows = S.shows || [];
  popover(anchor, h('div', { class: 'menu' },
    shows.length ? shows.map((n) => btn(n, () => { closePopover(); askLoadShow(n); }, '', { title: 'Open the saved show "' + n + '". Asks first.' }))
      : h('p', { class: 'dim', text: 'No saved shows yet. Press Save to keep this one.' })));
}

// BLACKOUT and FREEZE are one shared state in the engine (the keys of the output window and MIDI use it too): the panel only
// sends the command and shows `live.safety`. The button reads RESTORE only while safety.blackout is true.
function blackout() {
  const dark = !!(S.live && S.live.safety && S.live.safety.blackout);
  cmd({ cmd: 'blackout', op: dark ? 'off' : 'on' });       // what the button shows, never a toggle: a second quick tap or a re-sent command cannot undo it
}
const freeze = () => cmd({ cmd: 'freeze', op: 'toggle' });
export const toggleBlackout = blackout;
function paintSafety(live) {
  const sf = live.safety && typeof live.safety === 'object' ? live.safety : {};
  paintDark(live);
  const dark = sf.blackout === true, frozen = sf.frozen === true;
  blackBtn.classList.toggle('on', dark);
  const t = dark ? 'RESTORE' : 'BLACKOUT';
  if (blackBtn.textContent !== t) blackBtn.textContent = t;
  freezeBtn.classList.toggle('on', frozen);
  freezeBtn.setAttribute('aria-pressed', String(frozen));
}

function render(live) {
  paintSafety(live);
  if (masterEl) {                                     // red while the master is down: the most common reason for a dark show
    const down = masterDark();
    if (masterEl.classList.contains('master-down') !== down) {
      masterEl.classList.toggle('master-down', down);
      masterEl.title = down ? 'Master is at 0: the audience sees nothing. Drag it up.' : '';
    }
  }
  const ck = live.clock || {}, au = live.audio || {};
  if (typeof ck.bpm === 'number') { const t = ck.bpm.toFixed(1); if (bpmEl.textContent !== t) bpmEl.textContent = t; }
  const idx = clamp(Math.floor((ck.phrase_phase || 0) * 16), 0, 15);
  phraseCells.forEach((s, i) => { s.className = i < idx ? 'on' : i === idx ? 'now' : ''; });
  for (const k of ['level', 'low', 'mid', 'high']) meterFills[k].style.width = (clamp(Number(au[k]) || 0, 0, 1) * 100).toFixed(0) + '%';
  for (const k of ['kick', 'snare', 'hat']) dots[k].classList.toggle('lit', (Number(au[k]) || 0) > 0.3);
  const none = au.stale >= 0.5 || au.silence >= 0.5;
  noSound.hidden = !none;
  
  const sh = live.show || {};
  const t = (sh.name || 'Untitled') + (sh.dirty ? ' *' : '');
  if (showEl.textContent !== t) showEl.textContent = t;
}
