// Wires the modules together: panels, toasts, the connection banner and the keyboard.
import { anchorsOpen } from './anchors.js';
import { themeOpen } from './theme.js';
import { h, btn } from './ui.js';
import { runBinders, isTyping, popoverOpen, closePopover } from './ui.js';
import { cmd } from './api.js';
import { S, on, emit, startPolling } from './state.js';
import { refreshControls, liveControls } from './control.js';
import { initGrid, updateGridLive } from './grid.js';
import { initMonitors, goNow, goImmediately, cancelNow } from './monitors.js';
import { initMidbar, tap, resync, toggleBlackout } from './midbar.js';
import { initLayerPanel } from './layer_panel.js';
import { initClipPanel } from './clip_panel.js';
import { initBrowser } from './browser.js';
import { driversOpen, closeDrivers } from './drivers.js';
import { importSheetOpen, closeImportSheet } from './importer.js';
import { dialogOpen, closeDialog } from './dialog.js';
import { initTabs, startTabs, setTab, tabKey, currentTab, backTab, pageTab } from './tabs.js';
import { initAi } from './ai_view.js';
import { initFigures, figuresKey, figuresSays } from './figures.js';
import { initSound } from './sound_page.js';
import { initHelp, helpOpen, helpKey } from './help.js';
import { initAdjust, flipAdjust } from './adjust.js';
import { saveShow } from './actions.js';
import { copyCell, pasteInto, clearCells, selectedCells } from './clipboard.js';
import { mountTimeline, timelineKey } from './timeline_view.js';
import { mappingKey } from './mapping_view.js';
import { initMacros } from './macros.js';
import { initStatus } from './status.js';
import { initAudioPick } from './audio_pick.js';
import { initLooks, lookDialogOpen, closeLookDialog } from './looks.js';
import { initMidi } from './midi_view.js';
import { initPlayback } from './clip_opts.js';
import { initLayerOpts } from './layer_opts.js';
import { copilotKey } from './copilot.js';
import { flyKey, flyPopOpen } from './fly.js';
import { initOutFx } from './outfx.js';
import { initGenerators } from './gen_list.js';
import { initText } from './text_panel.js';
import { initTempoHold } from './tempo_hold.js';
import { initLink } from './link.js';
import { initSetup } from './setup.js';
import './setup_lights.js';                  // the Setup sheet's Lights card
import './setup_outputs.js';                 // the Setup sheet's Outputs and OSC cards
import { initFocusNote } from './focus_chart.js';                 // the Focus chart's note on every tab
import './setup_checks.js';                  // the Setup tab's Checks card
import './setup_focus.js';                   // the Setup tab's Focus chart card
import { initSafeTop } from './safe_top.js';
import { initPictureLight } from './picture_check.js';
import { initPhone } from './phone.js';
import { initHands } from './hands_view.js';
import { initWelcome, welcomeOpen, closeWelcome } from './welcome.js';
import './setup_loops.js';                   // the Setup sheet's card for sets of loops and harvesting
import './setup_log.js';                     // the Setup sheet's Session log card

const $ = (id) => document.getElementById(id);
const sheetOpen = () => driversOpen() || importSheetOpen() || dialogOpen() || helpOpen() || lookDialogOpen() || anchorsOpen() || themeOpen() || welcomeOpen();
const modalOpen = () => sheetOpen() || popoverOpen();

// Detect phone mode before starting monitors, thumbs, or telemetry so phone sessions stay low-overhead from frame 1.
initPhone($('phone-root'));

initTabs($('tabs'));
initPictureLight($('footbar'), () => setTab('mapping'));
initMonitors($('monitors'));
initGrid(mountTimeline($('grid')));         // the grid draws into a pane inside its region; the timeline is the other pane
initMidbar($('midbar'), $('vital'), $('filebar'));
initAdjust($('midbar'));
initMacros($('midbar'));
initStatus();
initAudioPick(document.querySelector('#midbar .meters'));
initLayerPanel($('layerpanel'));
initClipPanel($('clippanel'));
initBrowser($('browser'));
initAi({ chipHost: $('who'), laneHost: $('ailane'), page: $('page-ai') });       // who plays, the AI lane, the AI tab (ai_view.js)
initFigures($('page-figures'));             // the Figures tab (figures.js)
initSound($('page-sound'));                 // the Sound & MIDI tab
initMidi($('filebar'), $('midi-host'));     // the MIDI lamp in the footer and the MIDI screen (midi_view.js)
initLooks();                                // sound presets, Save look, the Looks tab (looks.js)
initHelp();
initPlayback();                             // the Clip panel's PLAYBACK group and hold-to-play cells (clip_opts.js)
initLayerOpts();
initOutFx();                                // the Output effects strip and its button under GO (outfx.js)
initGenerators();                           // generators at the top of the Sources tab (gen_list.js)
initText();                                 // the Text button under GO (text_panel.js)
initLink();                                 // Ableton Link, beside RESYNC (link.js)
initTempoHold();                            // PAUSE / RESUME next to TAP (tempo_hold.js)
initHands($('page-hands'));                 // Live hands: the Hands tab where there is one, else a card in Setup, and the sign on every page (hands_view.js)
initWelcome();                              // the first steps on a new installation (welcome.js)
initSetup($('page-setup'));                 // the Setup tab (setup.js)
initFocusNote(document.body);
// after the panels have rebuilt themselves, refresh what stays in place
on('structure', (comp) => { runBinders(comp); refreshControls(); });
on('live', (live) => { liveControls(live); updateGridLive(); toastErrors(live.errors || []); });
on('errors', () => toastErrors(S.localErrors));

// The banner: a lost connection is tried again by itself. A 403 is not a lost connection: Stage was restarted and gave out a
// new link, so no retry from this page can work; say so, and offer Reload (which works when Stage kept its link).
const banner = $('banner');
const LOST = banner.textContent;
const RESTARTED = 'Stage was restarted and this page can no longer reach it. Open the new link Stage gave when it started, or press Reload.';
const bannerText = h('span', { text: LOST });
let reloadFailed = false;
const reloadBtn = btn('Reload', async () => {
  let ok = false;
  try { ok = (await fetch('/', { cache: 'no-store' })).ok; } catch { ok = false; }
  if (ok) { location.reload(); return; }
  reloadFailed = true;                       // reloading would only replace the panel with an error page
  bannerText.textContent = 'Reloading did not work. Open the new link Stage gave when it started.';
}, '', { hidden: true, title: 'Load this page again' });
banner.replaceChildren(bannerText, reloadBtn);
on('conn', () => {
  banner.hidden = S.conn.ok;
  if (S.conn.ok || !S.conn.denied) reloadFailed = false;
  reloadBtn.hidden = !S.conn.denied;
  if (!reloadFailed) bannerText.textContent = S.conn.denied ? RESTARTED : LOST;
});

// ---------------------------------------------------------------- toasts
const seen = new Set();          // the ids of the last 64 toasts shown (the server only ever lists its last 8)
function toastErrors(errors) {
  const box = $('toasts');
  for (const e of errors) {
    if (seen.has(e.id)) continue;
    seen.add(e.id);
    if (figuresSays(e)) continue;                      // said beside the sentence that was typed
    const t = h('div', { class: 'toast' + (e.info ? ' info' : '') + (e.sticky ? ' sticky' : ''), role: e.info ? 'status' : 'alert' },
      h('span', { class: 'toast-text' }, e.text ? String(e.text) : [h('b', { text: String(e.cmd) + ': ' }), String(e.error)]),
      h('button', { type: 'button', class: 'btn sq', text: 'Dismiss', 'aria-label': 'Dismiss', onclick: () => t.remove() }));
    box.appendChild(t);
    while (box.children.length > 4) { const old = [...box.children].find((x) => !x.classList.contains('sticky')) || box.firstChild; old.remove(); }
    if (!e.sticky) setTimeout(() => t.remove(), 12000);          // a sticky one (a recording that failed) waits for Dismiss
  }
  while (seen.size > 64) seen.delete(seen.values().next().value);
}

// ---------------------------------------------------------------- keyboard
const textSelected = () => { const g = window.getSelection && window.getSelection(); return !!g && String(g).length > 0; };
const selCell = () => (S.sel.cell && S.comp ? S.sel.cell : null);

// Shift+B only: a plain b must never darken the show by accident. By the Shift key itself: with Caps Lock on a plain b arrives as 'B' (and Shift+B as 'b'), so the letter's case says nothing
const blackoutKey = (e) => e.shiftKey && !e.ctrlKey && (e.key === 'B' || e.key === 'b');
// The keys of the show itself: GO, BLACKOUT, TAP, RESYNC and the co-pilot's N / X. They keep their meaning while a menu is open.
const showKey = (e) => !e.ctrlKey && (e.key === ' ' || blackoutKey(e) || /^[tTrRnNxX]$/.test(e.key));

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && dialogOpen()) { e.preventDefault(); closeDialog(); return; }       // also while a dialog's text field has the focus
  // Shift+B is BLACKOUT whatever lies over the page: a sheet, a question, the quick start. Only while typing it is a letter.
  if (blackoutKey(e) && !e.repeat && !e.altKey && !e.metaKey && !(isTyping(e) && e.target.tagName !== 'SELECT')) {
    e.preventDefault();
    toggleBlackout();
    return;
  }
  if (!modalOpen() && tabKey(e)) { e.preventDefault(); return; }          // Alt+1 to Alt+8: the tabs, also from a text field
  if (e.altKey || e.metaKey) return;
  if (helpOpen()) { if (helpKey(e)) e.preventDefault(); return; }
  // a focused dropdown takes its own keys (letters pick an entry), but never Space or Shift+B: those stay GO and BLACKOUT
  const onSelect = !!e.target && e.target.tagName === 'SELECT';
  if (isTyping(e) && !(onSelect && !e.ctrlKey && (e.key === ' ' || blackoutKey(e)))) return;
  const k = e.key;
  if (!modalOpen() && !e.repeat && figuresKey(e)) { e.preventDefault(); return; }       // the Figures tab: its own undo, the digits its rules wait for, Escape
  if (mappingKey(e, modalOpen())) { e.preventDefault(); return; }       // the Mapping view's arrow keys repeat when held, and its Ctrl+Z is its own
  // FLY (fly.js): V switches it; while it is on W A S D Q E, the arrows, J L K I, Z, C, Space and R fly (held keys are its own business)
  // Behind another menu the letters and arrows are the menu's own; Space and R keep their FLY meaning (see flyKey).
  if (!dialogOpen() && !sheetOpen() && flyKey(e, popoverOpen() && !flyPopOpen())) { e.preventDefault(); const a = document.activeElement; if (a && a.tagName === 'BUTTON') a.blur(); return; }
  if (e.repeat) { if (k === ' ' && !sheetOpen()) e.preventDefault(); return; }       // holding a key must not tap, GO or undo again
  if (dialogOpen()) return;                           // a dialog's own buttons and keys
  if (modalOpen()) {                                  // behind a Sound sheet or a menu only Escape works; the rest is the dialog's own
    if (k === 'Escape') { if (lookDialogOpen()) closeLookDialog(); else if (driversOpen()) closeDrivers(); else if (importSheetOpen()) closeImportSheet(); else if (popoverOpen()) closePopover(); else if (welcomeOpen()) closeWelcome(); return; }
    if (sheetOpen() || !showKey(e)) return;           // a menu is not a sheet: the show keys go on (Space must never press the menu's focused button)
  }
  const stop = () => { e.preventDefault(); const a = document.activeElement; if (a && (a.tagName === 'BUTTON' || a.tagName === 'SELECT')) a.blur(); };
  if (timelineKey(e)) { e.preventDefault(); return; }        // G switches the view; in the timeline P, Delete, Ctrl+Z and others are its own
  // on a page without the grid (AI, Sound & MIDI, Setup) the keys that act on cells and columns do nothing: what they change is out of sight
  if (k === 'Tab' && currentTab() === 'mapping') return;
  if (pageTab() && (k === 'Tab' || k === 'Delete' || /^[1-9]$/.test(k) || (e.ctrlKey && /^[cxvCXV]$/.test(k)))) return;
  if (e.ctrlKey) {
    if (k === 'z' || k === 'Z') { e.preventDefault(); if (e.shiftKey) cmd({ cmd: 'redo' }); else cmd({ cmd: 'undo' }); }
    else if (k === 'y' || k === 'Y') { e.preventDefault(); cmd({ cmd: 'redo' }); }
    else if ((k === 'c' || k === 'C' || k === 'x' || k === 'X') && !textSelected()) {
      const c = selCell();
      if (!c) return;
      e.preventDefault();
      const cut = k === 'x' || k === 'X';
      copyCell(c[0], c[1], c[2], true).then((ok) => { if (ok && cut) clearCells([c]); });
    }
    else if ((k === 'v' || k === 'V') && !textSelected()) { e.preventDefault(); pasteInto(selectedCells()); }
    else if ((k === 's' || k === 'S') && !e.shiftKey) { e.preventDefault(); saveShow(); }       // Ctrl+S: save under the open name, else ask for one
    return;
  }
  if (k === 'Tab' && !e.shiftKey) { e.preventDefault(); flipAdjust(); }       // ADJUST: LIVE | NEXT
  else if (k === ' ') { stop(); if (e.shiftKey) goImmediately(); else goNow(); }       // Shift+Space: GO NOW, whatever Launch on says
  else if (k === 'Escape') {
    // a Sound sheet or a menu closes first; the cue is cancelled only when nothing is open
    if (driversOpen()) closeDrivers();
    else if (popoverOpen()) closePopover();
    else if (pageTab()) backTab();                      // from AI, Sound & MIDI and Setup back to where you were
    else cancelNow();
  }
  else if (copilotKey(k)) e.preventDefault();          // N next idea, X skip: only while a co-pilot idea is shown
  else if (k === 't' || k === 'T') tap();
  else if (k === 'r' || k === 'R') resync();
  else if (k === '?') { e.preventDefault(); emit('help'); }
  else if (k === 'Delete') {                         // only Delete: a stray Backspace must never wipe a clip
    if (!selectedCells().length) return;
    e.preventDefault();
    clearCells(selectedCells());
  }
  else if (/^[1-9]$/.test(k) && S.comp) {
    const col = Number(k) - 1, d = S.comp.decks[S.comp.deck];
    if (col < d.columns) cmd({ cmd: 'cue_column', deck: S.comp.deck, column: col });
  }
});

startTabs();
initSafeTop();
startPolling();
