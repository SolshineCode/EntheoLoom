// Wires the modules together: panels, toasts, the connection banner and the keyboard.
import { h } from './ui.js';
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
import { initMidi, midiSheetOpen, closeMidi } from './midi_view.js';
import { initPlayback } from './clip_opts.js';
import { initLayerOpts, autopilotButton } from './layer_opts.js';
import { showpilotButton } from './showpilot.js';
import { initOutFx } from './outfx.js';
import { initGenerators } from './gen_list.js';
import { initTempoHold } from './tempo_hold.js';
import { initSetup, setupOpen, closeSetup } from './setup.js';
import './setup_outputs.js';                 // the Setup sheet's Outputs and OSC cards

const $ = (id) => document.getElementById(id);
const modalOpen = () => driversOpen() || popoverOpen() || importSheetOpen() || dialogOpen() || helpOpen() || lookDialogOpen() || midiSheetOpen() || setupOpen();

initMonitors($('monitors'));
initGrid(mountTimeline($('grid')));         // the grid draws into a pane inside its region; the timeline is the other pane
initMidbar($('midbar'));
initAdjust($('midbar'));
initMacros($('midbar'));
initStatus();
initAudioPick(document.querySelector('#midbar .meters'));
initLayerPanel($('layerpanel'));
initClipPanel($('clippanel'));
initBrowser($('browser'));
initMidi($('midbar'));                      // the MIDI button and sheet (midi_view.js)
initLooks();                                // sound presets, Save look, the Looks tab (looks.js)
initHelp();
initPlayback();                             // the Clip panel's PLAYBACK group and hold-to-play cells (clip_opts.js)
initLayerOpts();
initOutFx();                                // the Output effects strip and its button under GO (outfx.js)
initGenerators();                           // generators at the top of the Sources tab (gen_list.js)
initTempoHold();                            // PAUSE / RESUME next to TAP (tempo_hold.js)
initSetup();                                // the Setup sheet and its button under GO (setup.js)
// AUTOPILOT (per layer, layer_opts.js) and FULL SHOW (the whole set, showpilot.js), stacked at the end of the first row
document.querySelector('#midbar .brk').before(h('div', { class: 'apstack', role: 'group', 'aria-label': 'Autopilot modes' }, autopilotButton(), showpilotButton()));

// after the panels have rebuilt themselves, refresh what stays in place
on('structure', (comp) => { runBinders(comp); refreshControls(); });
on('live', (live) => { liveControls(live); updateGridLive(); toastErrors(live.errors || []); });
on('errors', () => toastErrors(S.localErrors));

const banner = $('banner');
on('conn', () => { banner.hidden = S.conn.ok; });

// ---------------------------------------------------------------- toasts
const seen = new Set();          // the ids of the last 64 toasts shown (the server only ever lists its last 8)
function toastErrors(errors) {
  const box = $('toasts');
  for (const e of errors) {
    if (seen.has(e.id)) continue;
    seen.add(e.id);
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

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && dialogOpen()) { e.preventDefault(); closeDialog(); return; }       // also while a dialog's text field has the focus
  if (e.altKey || e.metaKey) return;
  if (helpOpen()) { if (helpKey(e)) e.preventDefault(); return; }
  if (isTyping(e)) return;
  const k = e.key;
  if (mappingKey(e, modalOpen())) { e.preventDefault(); return; }       // the Mapping view's arrow keys repeat when held, and its Ctrl+Z is its own
  if (e.repeat) { if (k === ' ' && !modalOpen()) e.preventDefault(); return; }       // holding a key must not tap, GO or undo again
  if (dialogOpen()) return;                           // a dialog's own buttons and keys
  if (modalOpen()) {                                  // behind a Sound sheet or a menu only Escape works; the rest is the dialog's own
    if (k === 'Escape') { if (lookDialogOpen()) closeLookDialog(); else if (driversOpen()) closeDrivers(); else if (importSheetOpen()) closeImportSheet(); else if (midiSheetOpen()) closeMidi(); else if (popoverOpen()) closePopover(); else if (setupOpen()) closeSetup(); }
    return;
  }
  const stop = () => { e.preventDefault(); if (document.activeElement && document.activeElement.tagName === 'BUTTON') document.activeElement.blur(); };
  if (timelineKey(e)) { e.preventDefault(); return; }        // G switches the view; in the timeline P, Delete, Ctrl+Z and others are its own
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
    else cancelNow();
  }
  else if (k === 'B') toggleBlackout();                // Shift+B only: a plain b must never darken the show by accident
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

startPolling();
