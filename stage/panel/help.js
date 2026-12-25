// Help for a first-time user: a plain-words tooltip (title) on every control and region, a hint bar at the bottom of the
// screen that shows the tooltip of whatever is under the pointer or has the keyboard focus, and a quick-start overlay.
//
// Tooltips are filled in by one table (RULES, then TIPS by label) so every panel gets them, including ones built later: a
// MutationObserver visits each added node. An element that already has its own title keeps it.
import { h, btn } from './ui.js';
import { S, on, emit } from './state.js';
import { TL_RULES, TL_TIPS } from './timeline_tips.js';
import { getJson } from './api.js';
import { currentTab, setTab } from './tabs.js';

// ---------------------------------------------------------------- the tooltip table
// [selector, text, hotkey (text, or a function of the element), label]. `label` (optional) must equal the element's label.
const RULES = [
  ['#monitors', 'Monitors: OUTPUT is what the audience sees, PREVIEW is what is cued. GO sends the cue to the output.'],
  ['#grid', 'Clip grid: each row is a layer, each column is a scene. Tap a clip to cue it (tap it again to un-cue it), Alt-tap a clip to cue only that clip (every other layer stops on GO), tap a number to cue a whole column, then press GO.'],
  ['#midbar', 'Deck and launch bar: decks, the beat, when launches happen, ADJUST, the A / B crossfader and the sound meters.'],
  ['#ailane', 'The AI lane: the three autopilot modes, what the AI is doing now, what comes next, and who made the last change.'],
  ['#page-ai', 'AI: the Assistant, the ways to share the show with an AI, and who changed what.'],
  ['#page-sound', 'Sound & MIDI: what Stage hears, the eight dials and the controllers.'],
  ['#page-setup', 'Setup: outputs, lights, OSC, phone, the flash limiter, the senses and the session log.'],
  ['#topbar', 'The tabs, who is playing, tempo, master, FREEZE and BLACKOUT. The same on every tab.'],
  ['#layerpanel', 'Layer panel: the settings and effects of the selected layer.'],
  ['#clippanel', 'Clip panel: the controls, onset actions and effects of the selected clip.'],
  ['#browser', 'Browser: your loops (Library), effects you can add (Effects) and live sources (Sources).'],
  ['#hint', 'Hint bar: shows what the control under the pointer does.'],
  ['.monbox.out', 'OUTPUT: what the audience sees right now.'],
  ['.monbox.prev', 'PREVIEW: what is cued and will go live when you press GO. Only you see it.'],
  ['button.go', 'GO: launch everything that is cued, on the beat chosen in Launch on.', 'Space'],
  ['.gorow .cancel', 'CANCEL: drop the cue. It also discards any pending NEXT changes. Nothing changes on the output.', 'Esc'],
  ['.gridscroll', 'The clip grid. Scroll here when there are more columns than fit.'],
  ['.corner', 'The legend: orange is playing, blue is cued, white is selected.'],
  ['[data-act="layer_add"]', 'Add an empty layer on top of the others.'],
  ['[data-act="fxlayer_add"]', 'Add a layer that holds effects only. Its effects change everything below it.'],
  ['[data-act="column_add"]', 'Add a column (a new scene) to this deck.'],
  ['.colhead', 'Cue every clip in this column, then press GO. Right-click or hold for more.', (el) => (Number(el.dataset.c) < 9 ? String(Number(el.dataset.c) + 1) : null)],
  ['.strip', 'A layer: its name, bypass, solo, stop, crossfader side and opacity. Drag the name onto another layer to reorder.'],
  ['.snow', 'What this layer is playing, or what is cued on it.'],
  ['.btn.flag[data-key="bypass"]', 'Bypass: hide this layer without losing its clips or settings.'],
  ['.btn.flag[data-key="solo"]', 'Solo: show only this layer (and other soloed layers).'],
  ['.btn.flag[data-act="stop"]', 'Stop: take the clip off this layer. It happens on the Launch on timing.'],
  ['.btn.flag.side', 'Crossfader side: A, B or both. The A / B fader in the middle bar blends side A against side B.'],
  ['.cmenu', 'Options for this clip: copy, paste, clear, sync and direction.'],
  ['.decks', 'Decks: separate clip grids, like pages. Tap a tab to show it.'],
  ['.tempo', 'The tempo in beats per minute. Tap the number to type a tempo.'],
  ['.bpm', 'Tap to type a tempo.'],
  ['.phrase', 'Where you are in the 16 beat phrase: orange is past, white is now.'],
  ['.meters', 'Sound meters: Level, Low, Mid and High, and K, S, H lights for kick, snare and hat. No sound means nothing reacts.'],
  ['.nosound', 'No sound is reaching Stage, so nothing will react to the music.'],
  ['.faders', 'The A / B crossfader and the master fader.'],
  ['.btn.black', 'BLACKOUT: the picture goes dark at once. Press again (RESTORE) to bring it back to the level it had.'],
  ['.showname', 'The name of the show that is open. A star means unsaved changes.'],
  ['.show', 'Show files: Save keeps this show, Load opens a saved one, New starts an empty one.'],
  ['.midbar .btn, .vital .btn, .filebar .btn', 'TAP: tap along with the music to set the tempo. Four or more taps work best.', 'T', 'TAP'],
  ['.midbar .btn, .vital .btn, .filebar .btn', 'RESYNC: make this moment beat 1 of the phrase, without changing the tempo.', 'R', 'RESYNC'],
  ['.midbar .btn, .vital .btn, .filebar .btn', 'Nudge earlier: hold to shift the beat a little earlier.', null, 'Nudge earlier'],
  ['.midbar .btn, .vital .btn, .filebar .btn', 'Nudge later: hold to shift the beat a little later.', null, 'Nudge later'],
  ['.midbar .btn, .vital .btn, .filebar .btn', 'Half the tempo.', null, 'Half tempo'],
  ['.midbar .btn, .vital .btn, .filebar .btn', 'Double the tempo.', null, 'Double tempo'],
  ['.midbar .btn, .vital .btn, .filebar .btn', 'Undo the last change. You can undo many steps.', 'Ctrl+Z', 'Undo'],
  ['.midbar .btn, .vital .btn, .filebar .btn', 'Redo what you just undid.', 'Ctrl+Y', 'Redo'],
  ['.midbar .btn, .vital .btn, .filebar .btn', 'Save the show with a name.', null, 'Save'],
  ['.midbar .btn, .vital .btn, .filebar .btn', 'Open a saved show. Asks first, because the open show is replaced.', null, 'Load'],
  ['.midbar .btn, .vital .btn, .filebar .btn', 'Start a new, empty show. Asks first.', null, 'New'],
  ['.midbar .btn, .vital .btn, .filebar .btn', 'Quick start: six short steps to your first show, and the keyboard shortcuts.', '?', 'Quick start'],
  ['.decks .tab', 'Show this deck. Double-tap or hold to rename it.'],
  ['.decks .inedit', 'Type the new deck name, then press Enter. Escape cancels.'],
  ['.strip .inedit', 'Type the new layer name, then press Enter. Escape cancels.'],
  ['.fx-head .toggle', 'Switch this effect on or off. Its settings stay.'],
  ['.fx-head .btn', 'Move this effect earlier in the list. Effects run from the top down.', null, 'Move up'],
  ['.fx-head .btn', 'Move this effect later in the list.', null, 'Move down'],
  ['.fx-head .btn', 'Remove this effect.', null, 'Remove'],
  ['.fx-add select', 'Pick an effect to add to this list.'],
  ['.fx-add .primary', 'Add the picked effect at the end of the list.'],
  ['.selblock select', 'Which part of the picture this acts on: all of it, or only a brightness band, a colour, a ring or a stripe.'],
  ['.empty-note .btn', 'Show the list of effects in the browser.'],
  ['.tabs3 .tab', 'Switch the browser between your loops, effects and live sources.'],
  ['.libbar input[type=search]', 'Type to find loops by name or tag.'],
  ['.chip', 'Show only loops with this tag. Tap again to stop filtering.'],
  ['.lcard', 'A loop. Drag it onto a grid cell, or tap it and then tap a cell.'],
  ['.stars', 'Rate this loop. Tap to change the number of stars.'],
  ['.fxitem', 'An effect. Drag it onto the Layer or Clip panel, or use the buttons.'],
  ['.fxitem .btn', 'Add this effect to the selected layer.', null, '+ Layer'],
  ['.fxitem .btn', 'Add this effect to the selected clip.', null, '+ Clip'],
  ['.armed-note', 'A loop is waiting: tap a cell to place it.'],
  ['.armed-note .btn', 'Forget the waiting loop.'],
  ['.sources', 'Live sources: not available yet.'],
  ['.imports', 'Videos and images being added to the library.'],
  ['.imp-sheet', 'Add video or image: for a video choose the loop lengths and tempo, then press Start. An image becomes one clip.'],
  ['.drv-sheet', 'Sound editor: make this control follow the music.'],
  ['.drv-head .btn', 'Close the sound editor. Changes are already saved.'],
  ['.drv-add .btn', 'Add this kind of sound source to the control.'],
  ['.drv-card .toggle', 'Switch this sound source on or off.'],
  ['.drv-card .btn.danger', 'Remove this sound source from the control.'],
  ['.drv-card .row-inline .btn', 'Change the number of steps.'],
  ['.drv-card select', 'Choose an option for this sound source.'],
  ['.steps', 'Drag across the bars to draw the step values.'],
  ['.curve', 'The curve over the clip: drag points, double-tap to add or remove one.'],
  ['.dlg', 'A question. Press Cancel to leave things as they are.'],
  ['.dlg [data-cancel]', 'Cancel: change nothing.'],
  ['.dlg [data-ok]', 'Go ahead.'],
  ['.qs', 'Quick start.'],
  ['.toast .btn', 'Dismiss this message.'],
  ['.popover', 'A menu.'],
  ['#banner', 'The connection to Stage was lost. The panel keeps trying.'],
  ['#toasts', 'Messages from Stage.'],
  ...TL_RULES,                                  // the timeline view's controls (timeline_tips.js)
];

// by label (aria-label, the label text around the field, or the button's own text)
const TIPS = {
  // the Full show (showpilot.js), the autopilot's second mode
  'Full show': 'FULL SHOW: the autopilot plays the whole set by itself. It changes scenes on the phrase lines (your own columns first), follows the energy of the music and lets the picture breathe. Touch any control and it pauses. Opens its settings.',
  'Start or stop the full show': 'Start: the Full show plays the set by itself. Stop: it stops and puts back the opacity and mix it was moving. While it is paused because you took the controls, Hand back starts it again.',
  'Change the scene': 'How often the scene changes, on the phrase lines. A drop in the music can bring a change forward to the next bar.',
  'Take over again': 'When you touch any control the Full show pauses. Choose whether it takes over again after some bars without a touch.',
  'Let the AI set direction': 'Every few scenes the Assistant suggests a style and some tags to favour. Needs the Assistant switched on; without it the Full show works on its own.',
  // FLY (fly.js): fly the playing 3D model by hand
  'Fly by hand': 'FLY, on the OUTPUT monitor: fly the 3D model that is playing with the keys or the pads. It says what the keys move: FLY: CAMERA or FLY: MODEL. Opens its pads and settings. Key: V',
  'Start or stop flying by hand': 'Start: W A S D, Q E and the arrow keys fly the playing 3D model, and Space and R become Stop and Put back. Stop: every key has its usual meaning again. Key: V',
  'Fly the camera': 'The keys and pads move the camera: through a fly-through, or in close and round a single model. Key: C switches',
  'Fly the model': 'The keys and pads move the model itself: turn, tilt, roll and size. Key: C switches',
  'Move pad': 'Drag from the middle: left and right, forward and back (for a model: turn and size). The further you drag, the faster. Let go and it comes to rest. Keys: W A S D',
  'Look pad': 'Drag from the middle to look left, right, up and down (for a model: turn and tilt). Let go and it comes to rest. Keys: the arrows, or J L K I',
  'Fly up': 'Hold to go up (for a model: roll). Key: E',
  'Fly down': 'Hold to go down (for a model: roll the other way). Key: Q',
  'Fly speed slow': 'Slow: a third of the speed, for fine moves. Key: hold Z',
  'Fly speed normal': 'The normal speed.',
  'Fly speed fast': 'Fast: twice the speed. Key: hold Shift',
  'Stop flying where it is': 'Stop at once and stay here. Key: Space (while FLY is on)',
  'Put back what you moved': 'Put the camera or model back where it was before you moved it. Key: R (while FLY is on)',
  'Full show camera waits': 'While you fly, the Full show leaves this model\u2019s camera alone. This is how long after your last move it waits before it flies again. The scenes go on meanwhile.',
  'Show the FLY sign on the output': 'Off: the words FLY: CAMERA or FLY: MODEL show only on this page. On: they are also drawn in the corner of the output window, so they are on the projector too. Never in a recording.',
  // the co-pilot (copilot.js): proposals in PREVIEW
  'Co-pilot': 'CO-PILOT: once per phrase it proposes the next look into PREVIEW, labelled on the PREVIEW monitor. GO takes it; keep playing and it goes away by itself. It never touches the output and never replaces a cue you made. Opens its settings.',
  'Switch the co-pilot on or off': 'Switch on: an idea comes on the next bar line, then one in the last bar before every phrase line. Switch off: its idea is taken back (a cue you changed stays).',
  'Propose an idea': 'How often an idea comes, in bars. If you let several go in a row it proposes less often; taking one brings it back to this.',
  'Idea expires': 'How long an idea stays in PREVIEW before it is taken back by itself.',
  'Take the idea': 'Take it: the same as GO (Space). It launches on the beat chosen in Launch on.',
  'Skip the idea': 'Skip it: the idea leaves PREVIEW and the next ones stay away from it. Key: X.',
  'Next idea': 'Another idea now, in place of this one. Key: N.',
  'Layer name': 'Rename this layer. Press Enter to keep the name.',
  'Clip name': 'Rename this clip on the grid. The library name does not change.',
  Name: 'The name shown on the grid.',
  Blend: 'How this layer mixes with the layers below it: Add brightens, Alpha covers, Multiply darkens.',
  'Crossfader side': 'Which side of the A / B crossfader this layer is on. Both ignores the crossfader.',
  Style: 'How this layer changes from one clip to the next: cut, fade, iris and others.',
  'Length (beats)': 'How many beats the change takes.',
  Softness: 'How soft the edge of the change is.',
  'Centre across': 'Where the change starts, from left to right.',
  'Centre up': 'Where the change starts, from bottom to top.',
  'Applies to': 'Which part of the picture this acts on: all of it, or only a brightness band, a colour, a ring or a stripe.',
  Sync: 'How the clip follows the tempo: with it, half speed, double speed, or free.',
  Direction: 'Play forward, backward, or back and forth.',
  When: 'The sound that triggers this action.',
  Do: 'What happens to the playhead when it triggers.',
  Beats: 'How far to jump, in beats. Negative goes back. Only used by Jump.',
  'Chance %': 'How often the action happens when it triggers, in percent.',
  'Launch on': 'When a launch happens after you press GO or double-tap a clip: now, or on the next beat, bar or phrase.',
  Transition: 'How the picture changes when a clip is launched. Layer default uses each layer\'s own setting.',
  For: 'How many beats the transition takes.',
  'Search loops': 'Type to find loops by name or tag.',
  'Length in beats': 'Show only loops of this length.',
  'Sort loops': 'The order of the loops below.',
  'Add a video or image': 'Bring a video or a still image (PNG, WebP, JPEG, TIFF, BMP) into the library. Stage cuts a video into loops; an image becomes one clip.',
  'Rescan the library': 'Look again for loops in the library folder.',
  Tags: 'Type a tag and press Enter. Tags help you find the loop later.',
  Rescan: 'Look again for loops in the library folder.',
  'Add video': 'Bring a video or a still image into the library. Stage cuts a video into loops; an image becomes one clip.',
  'Add video or image': 'Bring a video or a still image into the library. Stage cuts a video into loops; an image becomes one clip.',
  'Get starter loops': 'Download the free starter pack (about 50 ready-made loops, about 1 GB, CC BY-SA 4.0) into the library. Asks first; clips you already have are skipped.',
  Download: 'Start the download.',
  'Add action': 'Add a rule that moves the playhead when the music hits.',
  Done: 'Close this and keep the changes.',
  Cancel: 'Close this and change nothing.',
  Start: 'Start adding the files.',
  Close: 'Close this panel.',
  Next: 'Next step.',
  Back: 'Previous step.',
  'Rename this deck': 'Rename the deck that is showing, in its tab.',
  'Add a deck': 'Add a new, empty deck, like a new page of clips.',
  'Keyboard shortcuts': 'Show the list of keyboard shortcuts.',
  Dismiss: 'Dismiss this message.',
  ...TL_TIPS,
};

const INTERACTIVE = 'button, input, select, textarea, [role=button], [role=tab], section, .monbox, .phrase, .meters, .decks, .snow, .strip, .tempo, .faders, .show, .imports, .corner, .gridscroll, .fxitem, .armed-note, .sources, .steps, .curve, .dlg, .qs, .popover, .showname, .nosound, #banner, #toasts, #hint';

function labelOf(el) {
  const a = el.getAttribute('aria-label');
  if (a) return a.trim();
  const wrap = el.closest('label');
  if (wrap) { const c = wrap.querySelector('.clabel'); if (c && c.textContent.trim()) return c.textContent.trim(); }
  if (el.tagName === 'BUTTON' || el.getAttribute('role') === 'button') return el.textContent.trim();
  return (el.getAttribute('placeholder') || '').trim();
}

function tip(el) {
  const lab = labelOf(el);
  for (const [sel, text, key, label] of RULES) {
    if (label !== undefined && label !== lab) continue;
    if (!el.matches(sel)) continue;
    return { text, key: typeof key === 'function' ? key(el) : key };
  }
  if (lab && TIPS[lab]) return { text: TIPS[lab] };
  return null;
}

function apply(el) {
  if (!(el instanceof Element)) return;
  if (el.type === 'file' || el.hasAttribute('data-notitle')) return;
  if (el.hasAttribute('title') && el.getAttribute('title').trim()) {
    return;
  }
  const t = tip(el);
  if (t) {
    el.setAttribute('title', t.text);
    if (t.key) el.dataset.hotkey = t.key;
    return;
  }
  // no rule: an own title made from the control's label, so nothing is silent
  const lab = labelOf(el) || (el.tagName === 'BUTTON' ? el.textContent.trim() : '');
  if (lab && /^(BUTTON|INPUT|SELECT|TEXTAREA)$/.test(el.tagName)) el.setAttribute('title', lab);
}

// Forget an element's title and give it the table's again (a control that was disabled with a reason, and is usable again).
export function retitle(el) {
  el.removeAttribute('title');
  apply(el);
}

function visit(root) {
  if (!(root instanceof Element)) return;
  apply(root);
  for (const el of root.querySelectorAll(INTERACTIVE)) apply(el);
}

// ---------------------------------------------------------------- hint bar
const DEFAULT_HINT = 'Point at any control to see what it does here. Press ? for the quick start.';
let hintText = null, hintKey = null;

function showHint(el) {
  if (!hintText) return;
  const t = el && el.closest ? el.closest('[title]') : null;
  const text = t ? t.getAttribute('title') : DEFAULT_HINT;
  const key = t && t.dataset.hotkey ? 'Key: ' + t.dataset.hotkey : '';
  if (hintText.textContent !== text) hintText.textContent = text;
  if (hintKey.textContent !== key) hintKey.textContent = key;
}

// ---------------------------------------------------------------- quick start
const SEEN = 'stage.quickstart.seen';
const STEPS = [
  { title: 'Put a clip on the grid', tab: 'lib', target: ['#browser'],
    text: 'Find a loop in the Library (bottom right on Stage, or the Library tab) and drag it onto a cell of the grid, or tap the loop and then tap a cell. No loops yet? Press Add video or image.' },
  { title: 'Cue it, then press GO', target: ['.gorow'],
    text: 'Tap a clip, or a column number, to cue it. It appears in PREVIEW and nothing changes for the audience. Press GO (or Space) and it goes live on the beat.' },
  { title: 'Tap the tempo', target: ['.vital .tempo', '[data-ui="midbar.tap"]'],
    text: 'Tap TAP (or the T key) along with the music so Stage knows the beat. RESYNC makes this moment beat 1. Launches wait for the next beat, bar or phrase.' },
  { title: 'Add an effect', tab: 'fx', target: ['#browser'],
    text: 'In the Effects tab, tap + Layer or + Clip next to an effect, or drag it onto the Layer or Clip panel. Use + FX layer in the grid for an effect that changes everything below it.' },
  { title: 'Make a control follow the sound', target: ['#clippanel'],
    text: 'Every slider has a Sound button. Press it and add a source, such as a Sound band or a Hit on the kick. The slider then moves with the music.' },
  { title: 'Save the show', target: ['.filebar .show'],
    text: 'Press Save and type a name. Stage also keeps its own backup while you work. Load opens a saved show and New starts an empty one, and both ask first.' },
];
const KEYS = [
  ['Space', 'GO: launch what is cued on the beat chosen in Launch on'], ['Esc', 'cancel the cue, or close a menu'], ['T', 'tap the tempo'], ['R', 'resync: this moment is beat 1'],
  ['Tab', 'flip ADJUST between LIVE and NEXT'], ['1 to 9', 'cue column 1 to 9'], ['Ctrl+Z / Ctrl+Y', 'undo / redo'], ['Ctrl+C / Ctrl+V', 'copy / paste the selected cell'],
  ['Ctrl+X', 'cut the selected cell'], ['Ctrl+S', 'save the show'], ['Shift+B', 'BLACKOUT / RESTORE'], ['Shift+Space', 'GO NOW: launch at once, whatever Launch on says'], ['Delete', 'clear the selected cell or cells'], ['Shift + tap', 'pick several cells'],
  ['Alt+1 to Alt+8', 'the tabs along the top'], ['G / M', 'to the timeline and back (G), to projection mapping and back (M)'], ['Drag a cell', 'move it (Ctrl copies, Alt swaps)'], ['Enter', 'cue the focused cell'], ['F2', 'rename the focused layer'], ['N / X', 'co-pilot: next idea / skip it (while an idea is shown)'],
  ['V', 'FLY: fly the playing 3D model by hand, on / off'], ['W A S D, Q E', 'while FLY is on: forward, left, back, right, down, up'], ['Arrows or J L K I', 'while FLY is on: look or turn'],
  ['Shift / Z', 'while FLY is on: hold for fast / slow'], ['Space, R, C', 'while FLY is on: stop, put back, switch between camera and model'], ['?', 'this quick start'],
];

const OUT_KEYS = [['B', 'blackout, press again to restore'], ['F', 'freeze the picture, press again to let it go'], ['Space', 'GO on the next bar'],
  ['Enter', 'GO now'], ['Backspace', 'cancel the cue'], ['1 to 9, 0', 'cue column 1 to 10'], ['[  ]', 'previous / next deck'], ['T', 'tap the tempo'],
  ['R', 'resync'], ['H', 'show this list on the output'], ['V', 'fly the playing 3D model by hand: W A S D, Q E, arrows, Shift fast, Ctrl or Z slow, Space stop, R put back, C camera / model'], ['Ctrl+R', 'record a video']];

let overlay = null, step = 0, keysView = false;
export const helpOpen = () => !!overlay;

export function closeHelp() {
  if (!overlay) return;
  overlay.style.pointerEvents = 'none';          // gone for clicks at this very moment, even before the node is removed
  overlay.remove();
  overlay = null;
  window.removeEventListener('resize', place);
  for (const e of document.querySelectorAll('.qs-target')) e.classList.remove('qs-target');
  markHelpSeen();
}
export function markHelpSeen() { try { localStorage.setItem(SEEN, '1'); } catch { /* storage blocked: it just shows again next time */ } }

function union(selectors) {
  let box = null;
  for (const s of selectors) {
    const el = document.querySelector(s);
    if (!el) continue;
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height) continue;
    box = box ? { l: Math.min(box.l, r.left), t: Math.min(box.t, r.top), r: Math.max(box.r, r.right), b: Math.max(box.b, r.bottom) } : { l: r.left, t: r.top, r: r.right, b: r.bottom };
  }
  return box;
}

function place() {
  if (!overlay) return;
  const hl = overlay.querySelector('.qs-hl'), card = overlay.querySelector('.qs');
  const box = keysView ? null : union(STEPS[step].target);
  // the top bar lies above the shade: what a step points at in there is outlined by itself
  for (const e of document.querySelectorAll('.qs-target')) e.classList.remove('qs-target');
  if (!keysView) for (const t of STEPS[step].target) { const e = document.querySelector(t); if (e && e.closest('#topbar')) e.classList.add('qs-target'); }
  hl.hidden = !box;
  if (box) {
    const pad = 4;
    hl.style.left = (box.l - pad) + 'px'; hl.style.top = (box.t - pad) + 'px';
    hl.style.width = (box.r - box.l + 2 * pad) + 'px'; hl.style.height = (box.b - box.t + 2 * pad) + 'px';
  }
  // the card goes to the half of the screen the highlight is not in
  const mid = box ? (box.t + box.b) / 2 : 0;
  card.style.top = box && mid < window.innerHeight / 2 ? 'auto' : 'calc(var(--safe-top, 0px) + 12px)';
  card.style.bottom = box && mid < window.innerHeight / 2 ? '40px' : 'auto';
}

function draw() {
  const card = overlay.querySelector('.qs');
  card.replaceChildren();
  if (keysView) {
    card.append(h('div', { class: 'qs-step', text: 'Keyboard shortcuts' }), h('h2', { text: 'Keys' }),
      h('table', { class: 'qs-keys' }, KEYS.map(([k, v]) => h('tr', {}, h('th', { text: k }), h('td', { text: v })))),
      h('h3', { class: 'qs-sub', text: 'Keys in the output window (work even if this page is closed)' }),
      h('table', { class: 'qs-keys' }, OUT_KEYS.map(([k, v]) => h('tr', {}, h('th', { text: k }), h('td', { text: v })))),
      h('div', { class: 'row-inline qs-btns' }, btn('Back to the steps', () => { keysView = false; draw(); }), btn('Close', closeHelp, 'primary')));
  } else {
    const s = STEPS[step];
    card.append(h('div', { class: 'qs-step', text: (step + 1) + ' of ' + STEPS.length }), h('h2', { text: s.title }), h('p', { text: s.text }),
      h('div', { class: 'row-inline qs-btns' },
        btn('Back', () => { step -= 1; draw(); }, '', { disabled: step === 0 }),
        step < STEPS.length - 1 ? btn('Next', () => { step += 1; draw(); }, 'primary') : null,
        btn('Keyboard shortcuts', () => { keysView = true; draw(); }),
        btn('First steps', () => { closeHelp(); emit('welcome'); }, '', { title: 'Choose the screen, get the starter loops, play a show.' }),
        btn('Close', closeHelp, step === STEPS.length - 1 ? 'primary' : '')));
    if (currentTab() !== 'stage') setTab('stage');               // the steps point at things on Stage
    if (s.tab) emit('tab', s.tab);
  }
  requestAnimationFrame(() => { place(); });
}

export function openHelp(from = 0) {
  if (overlay) closeHelp();
  step = from; keysView = false;
  overlay = h('div', { class: 'qs-overlay' }, h('div', { class: 'qs-hl', hidden: true }), h('div', { class: 'qs', role: 'dialog', 'aria-label': 'Quick start' }));
  document.body.appendChild(overlay);
  window.addEventListener('resize', place);
  draw();
  const first = overlay.querySelector('.qs .btn.primary') || overlay.querySelector('.qs .btn');
  if (first) first.focus();
}

export function helpKey(e) {
  if (!overlay) return false;
  if (e.key === 'Escape') { closeHelp(); return true; }
  if (!keysView && e.key === 'ArrowRight' && step < STEPS.length - 1) { step += 1; draw(); return true; }
  if (!keysView && e.key === 'ArrowLeft' && step > 0) { step -= 1; draw(); return true; }
  return true;                       // every other key does nothing behind the overlay
}

export function initHelp() {
  hintText = document.querySelector('#hint .hint-text');
  hintKey = document.querySelector('#hint .hint-key');
  visit(document.body);
  new MutationObserver((list) => { for (const m of list) for (const n of m.addedNodes) visit(n); }).observe(document.body, { childList: true, subtree: true });
  document.addEventListener('pointerover', (e) => showHint(e.target));
  document.addEventListener('focusin', (e) => showHint(e.target));
  document.addEventListener('pointerout', (e) => { if (!e.relatedTarget) showHint(null); });
  document.addEventListener('focusout', (e) => { if (!e.relatedTarget) showHint(null); });
  showHint(null);
  on('help', () => openHelp(0));
  // A new installation gets the first steps (welcome.js) instead of the quick start, whatever this browser has seen before.
  const fresh = S.telemetry.phoneMode ? Promise.resolve(false) : getJson('/api/welcome').then((w) => w.pending === true, () => false);
  let shown = false;
  on('structure', async () => { if (!shown && S.comp) { shown = true; if (await fresh && !overlay) emit('welcome'); } });
  // the first time on this browser the quick start opens by itself, once there is something to look at
  let seen = false;
  try { seen = localStorage.getItem(SEEN) === '1'; } catch { seen = false; }
  if (S.telemetry.phoneMode) seen = true;       // the cards are about the desktop panel, and would lie over the phone page
  if (!seen) {
    // The first run opens it by itself, but never over a person who has already started (a tap or a key since the page loaded
    // has chosen where they are going), and never when it was seen in the meantime (another tab, or closed a moment ago).
    let touched = false;
    for (const ev of ['pointerdown', 'keydown']) document.addEventListener(ev, () => { touched = true; }, { capture: true, once: true });
    const first = async () => {
      if (await fresh) return;
      if (!S.comp || overlay || touched) return;
      try { if (localStorage.getItem(SEEN) === '1') return; } catch { /* blocked storage: show it */ }
      openHelp(0);
    };
    on('structure', function once() { if (!once.done) { once.done = true; setTimeout(first, 200); } });
  }
}
