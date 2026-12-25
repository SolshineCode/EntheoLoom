// Playing together with an AI, in three places that all read the same live packet (ai_state.js says it in words):
//   the CHIP in the top bar, on every tab: who plays now, with TAKE OVER (one press, nothing jumps) and HAND BACK;
//   the AI LANE under the clip grid: AUTO PILOT, FULL SHOW, CO-PILOT, what it does now, what comes next, its idea with Take / Skip /
//     Next idea (copilot.js), and the last change with who made it;
//   the AI TAB: the same three modes explained, the Assistant, and the list of who changed what.
// #ai-control-slot in the lane and #ai-control-card on the AI tab are empty and hidden: the place for a fader that says how much the AI
// may do (docs/AGENTS.md "How much it may do by itself").
import { h, btn } from './ui.js';
import { cmd, postJson } from './api.js';
import { S, on, pushNotice } from './state.js';
import { whoPlays, nowText, nextText, whoWord, whatWord, agoWord } from './ai_state.js';
import { autopilotButton } from './layer_opts.js';
import { showpilotButton } from './showpilot.js';
import { copilotButton, copilotBar } from './copilot.js';
import { assistantPane, assistantRepeats, setAssistantVisible, refresh as pollAssistant } from './assistant.js';
import { setTab, onTab } from './tabs.js';
import { openTheme } from './theme.js';

const KEEP = 60;
const put = (el, t) => { if (el.textContent !== t) el.textContent = t; };
const show = (el, v) => { if (el.hidden === v) el.hidden = !v; };

// ---------------------------------------------------------------- the changes seen since this page was opened (newest first)
const seen = [];
let lastN = 0;
function takeChanges(live) {
  const list = Array.isArray(live.changes) ? live.changes : [];
  const now = performance.now();
  const top = list.length ? list[list.length - 1].n : 0;
  if (top < lastN) { seen.length = 0; lastN = 0; }                       // Stage was started again: it counts from one
  let fresh = false;
  for (const e of list) {
    if (!e || typeof e.n !== 'number') continue;
    const at = now - (Number(e.ago) || 0) * 1000;
    const old = seen.find((x) => x.n === e.n);
    if (old) { old.cmd = e.cmd; old.ok = e.ok; old.at = at; continue; }     // a drag that is still going on
    seen.unshift({ n: e.n, by: e.by, name: e.name, cmd: e.cmd, ok: e.ok, at });
    fresh = true;
    if (e.by === 'ai' && e.name === 'assistant') pollAssistant();         // from another panel, perhaps: is it repeating?
  }
  lastN = Math.max(lastN, top);
  if (seen.length > KEEP) seen.length = KEEP;
  return fresh;
}
const words = (e) => whatWord(e.cmd) + (e.ok === false ? ' (refused)' : '');
const ago = (e) => agoWord((performance.now() - e.at) / 1000);

// ---------------------------------------------------------------- take over, hand back
let tookAutopilot = false, tookAt = -1e9;         // this page switched AUTO PILOT off by TAKE OVER, so HAND BACK switches it on again
export function takeOver() {
  const live = S.live || {};
  const sp = live.showpilot;
  if (sp && sp.on && !sp.paused_by_operator) cmd({ cmd: 'showpilot', on: true, pause: true });
  if (live.autopilot && live.autopilot.on) { tookAutopilot = true; tookAt = performance.now(); cmd({ cmd: 'autopilot', on: false }); }
  if (assistantRepeats()) postJson('/api/assistant/stop', {}, 4000).catch(() => pushNotice('The Assistant could not be stopped. Press STOP on the AI tab.'));
}
export function handBack() {
  const sp = S.live && S.live.showpilot;
  if (sp && sp.on && sp.paused_by_operator) cmd({ cmd: 'showpilot', on: true, resume: true });
  if (tookAutopilot) cmd({ cmd: 'autopilot', on: true });
  tookAutopilot = false;
}

// ---------------------------------------------------------------- the chip in the top bar
// open: what a press on the chip does (the panel goes to the AI tab; the phone has no such page). In the top bar and on the phone.
export function whoChip(open) {
  const label = h('b', {}), who = h('span', { class: 'who-name' }), said = h('span', { class: 'sr-only', role: 'status' });
  const box = h('button', { type: 'button', class: 'whochip', 'data-ui': 'topbar.who', title: 'Who is playing right now.' + (open ? ' Press to open the AI tab: settings, and who changed what.' : ''), disabled: !open }, h('i', { 'aria-hidden': 'true' }), h('span', { class: 'who-words' }, label, who));
  if (open) box.addEventListener('click', () => { if (!document.body.classList.contains('sheet-up')) open(); });       // not away from under an open sheet
  let changedAt = -1e9;                        // the button has just changed its meaning: a second, hasty press must not undo the first
  const act = btn('', () => { if (performance.now() - changedAt < 1000) return; if (act.dataset.do === 'take') takeOver(); else handBack(); }, 'whoact', { 'data-ui': 'topbar.take_over' });
  const paint = (live) => {
    const w = whoPlays(live, assistantRepeats());
    if (live.autopilot && live.autopilot.on && performance.now() - tookAt > 1500) tookAutopilot = false;       // somebody else switched it on (not a packet from before the press)
    const back = w.mode === 'paused' || (tookAutopilot && w.mode !== 'ai');
    if (box.dataset.mode !== w.mode) box.dataset.mode = w.mode;
    const n = w.mode === 'ai' && live.showpilot && live.showpilot.next_change_in_bars;
    put(said, w.label + ', ' + w.who);
    put(label, w.label); put(who, w.who + (typeof n === 'number' ? ' · ' + Math.max(1, Math.ceil(n)) + (n > 1 ? ' bars' : ' bar') : ''));
    const act_ = w.mode === 'ai' || w.mode === 'playlist' ? 'take' : back ? 'back' : '';
    if (act.dataset.do !== act_) {
      changedAt = act.dataset.do ? performance.now() : -1e9;
      act.dataset.do = act_;                     // '': out of sight, but its place is kept, so nothing in the top bar moves
      act.textContent = act_ === 'take' ? 'TAKE OVER' : 'HAND BACK';
      act.title = act_ === 'take' ? 'TAKE OVER: nothing new starts by itself. What plays stays on; a scene already counting down still comes (CANCEL takes it back). Touching any control takes over from the Full show too.'
        : 'HAND BACK: the Full show, and the playlist if you stopped it here, go on by themselves. A repeating request to the Assistant has to be asked again.';
    }
  };
  // said aloud by a screen reader when it changes (the lane's sentence changes too often for that)
  return { el: h('div', { class: 'whobox', role: 'group', 'aria-label': 'Who is playing' }, box, act, said), paint };
}

// ---------------------------------------------------------------- the lane
function lane() {
  const now = h('span', { class: 'lane-text' }), next = h('span', { class: 'lane-text' });
  const nextBox = h('div', { class: 'lane-part lane-next' }, h('span', { class: 'lane-label', text: 'NEXT' }), next);
  const last = h('button', { type: 'button', class: 'lane-last', 'data-ui': 'ailane.last', title: 'The last change and who made it. Press for the whole list.' });
  const whoEl = h('b', {}), whatEl = h('span', { class: 'lane-what' }), agoEl = h('span', { class: 'lane-ago' });
  last.append(whoEl, whatEl, agoEl);
  last.addEventListener('click', () => setTab('ai'));
  const nowBox = h('div', { class: 'lane-part lane-now' }, h('span', { class: 'lane-label', text: 'AI NOW' }), now);
  const el = [
    h('div', { class: 'apstack', role: 'group', 'aria-label': 'Autopilot modes' }, autopilotButton(), showpilotButton(), copilotButton()),
    h('div', { id: 'ai-control-slot', hidden: true }), nowBox, nextBox, copilotBar(), last];
  const paint = (live) => {
    const rep = assistantRepeats();
    put(now, nowText(live, rep));
    if (nowBox.title !== now.textContent) nowBox.title = now.textContent;
    const idea = !!(live.copilot && live.copilot.on && live.copilot.proposal);
    const nx = idea ? '' : nextText(live);
    put(next, nx);
    show(nextBox, !!nx);
    const e = seen[0];
    show(last, !!e);
    if (e) {
      if (last.dataset.by !== e.by) last.dataset.by = e.by;
      put(whoEl, whoWord(e)); put(whatEl, words(e)); put(agoEl, ago(e));
    }
  };
  return { el, paint };
}

// ---------------------------------------------------------------- the AI tab
function historyCard() {
  const list = h('ol', { class: 'hist', 'data-ui': 'ai.history' });
  const none = h('p', { class: 'dim', text: 'Nothing has changed since this page was opened.' });
  const filter = { by: '' };
  const pills = [['', 'All'], ['you', 'You'], ['ai', 'AI']].map(([v, l]) => btn(l, () => { filter.by = v; paint(); }, 'small', { 'data-by': v, 'aria-pressed': 'false', 'aria-label': 'Show changes by: ' + l }));
  let sig = '';
  const paint = () => {
    for (const b of pills) { const v = b.dataset.by === filter.by; b.classList.toggle('on', v); b.setAttribute('aria-pressed', String(v)); }
    const rows = seen.filter((e) => !filter.by || e.by === filter.by);
    show(none, !rows.length);
    const s = filter.by + rows.map((e) => e.n + whatWord(e.cmd) + ago(e)).join('|');
    if (s === sig) return;
    sig = s;
    list.replaceChildren(...rows.map((e) => h('li', { 'data-by': e.by }, h('b', { text: whoWord(e) }), h('span', { text: words(e) }), h('span', { class: 'lane-ago', text: ago(e) }))));
  };
  return { paint, el: h('section', { class: 'panel aicard', 'aria-label': 'Who changed what' }, h('div', { class: 'aicard-head' }, h('h2', { text: 'Who changed what' }), pills), none, list,
    h('p', { class: 'dim', text: 'Since this page was opened. Setup > Session log keeps the whole evening. Undo (Ctrl+Z) takes back the last change, whoever made it.' })) };
}

const MODES = [
  ['AUTO PILOT', 'A playlist, not an AI. Each layer goes to its next clip after the time you set for it. Set it per layer or clip under Launch options.'],
  ['FULL SHOW', 'Listens to the music, chooses scenes from your grid and launches them. Touch any control and it waits until you hand back.'],
  ['CO-PILOT', 'Listens too, but only proposes: one idea per phrase in PREVIEW. You press Take or Skip. It never reaches the audience by itself.'],
];
function modesCard() {
  const theme = btn('Theme show...', () => openTheme(theme), '', { 'data-ui': 'ai.theme', title: 'A show on a theme you say: a storyboard of chapters that the Full show plays in order.' });
  return h('section', { class: 'panel aicard', 'aria-label': 'How the AI plays' }, h('h2', { text: 'Three ways to share the show' }),
    h('p', { class: 'dim', text: 'The three buttons are in the bar above. BLACKOUT, master and your hand always win.' }),
    MODES.map(([name, text]) => h('div', { class: 'aimode' }, h('b', { text: name }), h('p', { text }))),
    h('div', { class: 'aimode' }, h('b', { text: 'THEME' }), h('p', { text: 'Say a theme and the Full show plays a storyboard made from your clips and models.' }), theme));
}

export function initAi({ chipHost, laneHost, page }) {
  const c = whoChip(() => setTab('ai')), l = lane(), hist = historyCard();
  chipHost.appendChild(c.el);
  laneHost.append(...l.el);
  page.append(h('section', { class: 'panel aicard ai-assistant', 'aria-label': 'Assistant' }, assistantPane()),
    h('div', { class: 'aicol' }, h('div', { id: 'ai-control-card', hidden: true }), modesCard()), hist.el);
  pollAssistant();                                 // once: a repeating request goes on when the page is loaded again
  let open = false;
  onTab('ai', (v) => { open = v; setAssistantVisible(v); if (v) hist.paint(); });
  on('live', (live) => { takeChanges(live); c.paint(live); l.paint(live); if (open) hist.paint(); });
}
