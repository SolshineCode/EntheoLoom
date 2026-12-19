// CO-PILOT: AI proposals in PREVIEW (DESIGN.md "Co-pilot (proposals in PREVIEW)"). A button in the middle bar next to
// AUTO PILOT / FULL SHOW opens a popover (On / Off, how often, who proposes, when an idea expires, a status line). While it
// is on, the co-pilot cues an idea into PREVIEW once per phrase; the PREVIEW monitor shows a labelled bar
// "Co-pilot suggests: ..." with Take (GO), Skip and Next idea. GO is the normal GO; keep playing and the idea expires.
// Keys: N next idea, X skip (only while an idea is shown). label and why are plain text: textContent only.
import { h, btn, makeSelect, popover } from './ui.js';
import { cmd } from './api.js';
import { S, on, withTransition } from './state.js';

const EVERY = [4, 8, 16, 32].map((n) => [n, 'every ' + n + ' bars']);
const SOURCES = [['pilot', 'Pilot'], ['ai', 'AI'], ['both', 'Both'], ['local', 'Local model']];
const EXPIRE = [2, 4, 8, 16].map((n) => [n, 'after ' + n + ' bars']);
const MADE_BY = { pilot: 'pilot', ai: 'AI', 'pilot+ai': 'pilot + AI', local: 'local model' };
// The local model's line in the co-pilot menu, from live.copilot.local (stage.localmodel.LocalPicker.status).
export function localText(l) {
  if (!l || l.state === 'off') return '';
  const name = String(l.model || '').split('/').pop();
  if (l.state === 'missing') return 'Local model: not on this computer. ' + (l.hint || 'run: entheoloom model');
  if (l.state === 'no_ollama') return 'Local model: Ollama is not running. ' + (l.hint || 'run: entheoloom model');
  if (l.state === 'aside') return 'Local model: ' + (l.reason || 'standing aside') + '. The pilot proposes meanwhile.';
  if (l.state === 'memory') return 'Local model: ' + (l.reason || 'not enough free memory') + '.';
  if (l.state === 'error') return 'Local model: ' + (l.reason || 'no answer') + '. The pilot proposes meanwhile.';
  const took = typeof l.latency_s === 'number' ? ' Last pick took ' + l.latency_s.toFixed(1) + ' s.' : '';
  return 'Local model: ' + name + (l.state === 'thinking' ? ', choosing…' : ', ready.') + took;
}

let cpBtn = null, pop = null, statusEl = null, startBtn = null, srcBtns = [], everySel = null, expireSel = null, lookBox = null, lookRow = null, descBox = null, descRow = null, localEl = null;
let wantOn = null, wantAt = -1e9;
let bar = null, barText = null, barWhy = null, takeBtn = null, skipBtn = null, nextBtn = null, barSig = '';

export const pk = () => (S.live && S.live.copilot && typeof S.live.copilot === 'object' ? S.live.copilot : null);
const isOn = () => (performance.now() - wantAt < 1500 && wantOn !== null ? wantOn : !!(pk() && pk().on));

// only the field that changed (the engine keeps the others): two quick changes never undo each other before the packet catches up
function send(fields) {
  cmd(Object.assign({ cmd: 'copilot', on: isOn() }, fields));
}

export function skipIdea() { cmd({ cmd: 'copilot_skip' }); }
export function nextIdea() { cmd({ cmd: 'copilot_next' }); }
// keyboard: true when the key was the co-pilot's (N next idea, X skip), only while an idea is shown
export function copilotKey(k) {
  const p = pk();
  if (!p || !p.on || !p.proposal) return false;
  if (k === 'n' || k === 'N') { nextIdea(); return true; }
  if (k === 'x' || k === 'X') { skipIdea(); return true; }
  return false;
}

const bars = (n) => n + (n === 1 ? ' bar' : ' bars');

// The status line: what it is doing now, in plain words.
export function statusText(p) {
  if (!p || !p.on) return 'Co-pilot is off. Switch it on and it proposes the next look in PREVIEW; GO takes it.';
  let t = 'Co-pilot: ' + (p.note || 'on');
  if (p.thinking) t = 'Co-pilot: asking the AI for an idea';
  const n = typeof p.next_in_bars === 'number' ? Math.max(1, Math.ceil(p.next_in_bars - 1e-6)) : null;
  if (!p.proposal && n !== null) t += '. Next idea in ' + bars(n);
  t += '. Taken ' + (p.taken || 0) + ', ignored ' + (p.ignored || 0);
  if (p.effective_every_bars && p.effective_every_bars > p.every_bars) t += '. Ideas now every ' + p.effective_every_bars + ' bars (you let several go)';
  return t + '.';
}

function paint() {
  paintBar();
  if (!cpBtn) return;
  const p = pk();
  const on_ = isOn();
  cpBtn.classList.toggle('on', on_);
  cpBtn.classList.toggle('idea', !!(p && p.on && p.proposal));
  cpBtn.setAttribute('aria-pressed', String(on_));
  if (!pop || !pop.isConnected) return;
  const t = statusText(p);
  if (statusEl.textContent !== t) statusEl.textContent = t;
  const st = on_ ? 'Switch off' : 'Switch on';
  if (startBtn.textContent !== st) startBtn.textContent = st;
  startBtn.classList.toggle('on', on_);
  const cur = (p && p.source) || 'pilot';
  for (const b of srcBtns) {
    const yes = b.dataset.source === cur;
    b.classList.toggle('on', yes);
    b.setAttribute('aria-pressed', String(yes));
  }
  if (p) {
    everySel.set(p.every_bars || 8);
    expireSel.set(p.expire_bars || 4);
    if (document.activeElement !== lookBox) lookBox.checked = !!p.look;
    if (document.activeElement !== descBox) descBox.checked = !!p.describe;
  }
  const lt = cur === 'local' ? localText(p && p.local) || 'Local model: switch the co-pilot on to use it.' : '';
  if (localEl.textContent !== lt) localEl.textContent = lt;
  if (localEl.hidden !== !lt) localEl.hidden = !lt;
  if (lookRow.hidden !== (cur !== 'local')) lookRow.hidden = cur !== 'local';
  if (descRow.hidden !== (cur !== 'local')) descRow.hidden = cur !== 'local';
}

function openPop() {
  const p = pk() || {};
  statusEl = h('p', { class: 'sp-status cp-status', role: 'status', 'aria-live': 'polite', text: statusText(p) });
  startBtn = btn('Switch on', () => {
    const next = !isOn();
    wantOn = next; wantAt = performance.now();
    send({ on: next });
    paint();
  }, 'cp-start wide', { 'aria-label': 'Switch the co-pilot on or off' });
  srcBtns = SOURCES.map(([v, l]) => btn(l, () => send({ source: v }), 'cp-source', { 'data-source': v, 'aria-pressed': 'false',
    title: { pilot: 'Pilot: the Full show\'s own brain picks the idea (works offline).', ai: 'AI: the Assistant picks among the pilot\'s best ideas and says why. Needs the Assistant switched on; without it the pilot proposes.', both: 'Both: the pilot proposes at once, steered by a mood the AI suggests now and then. Needs the Assistant switched on.', local: 'Local model: a small model on this computer picks among the pilot\'s best ideas. Nothing leaves the computer. It only ever chooses an idea for PREVIEW: it cannot press GO, launch, stop, or touch the tempo. It runs on the processor, a few threads, and stands aside when the picture or the sound falls behind. Set it up once with: entheoloom model' }[v] }));
  lookBox = h('input', { type: 'checkbox', 'aria-label': 'Let the local model look at the output', checked: !!p.look });
  lookBox.addEventListener('change', () => send({ look: lookBox.checked }));
  lookRow = h('label', { class: 'fld inline sp-ai cp-look', hidden: true, title: 'Now and then the local model is shown one small still of the OUTPUT (never a camera picture, and none while a camera is open) and says how busy it is and whether it has a clear subject. Brightness is measured, not guessed. It stays on this computer. Slower: a look takes several seconds.' },
    lookBox, h('span', { text: 'Let it look at the output' }));
  descBox = h('input', { type: 'checkbox', 'aria-label': 'Describe the clips to the local model', checked: !!p.describe });
  descBox.addEventListener('change', () => send({ describe: descBox.checked }));
  descRow = h('label', { class: 'fld inline sp-ai cp-describe', hidden: true, title: 'Each clip gets a few words from its thumbnail, made once by the local vision model and kept beside the clip; the ideas the model picks from then say what their clips show. The first pick with a new clip is slower. It stays on this computer.' },
    descBox, h('span', { text: 'Describe the clips' }));
  localEl = h('p', { class: 'dim cp-local', role: 'status', hidden: true, 'data-ui': 'midbar.copilot_local' });
  everySel = makeSelect(EVERY, p.every_bars || 8, (v) => send({ every_bars: Number(v) }));
  everySel.el.setAttribute('aria-label', 'Propose an idea');
  expireSel = makeSelect(EXPIRE, p.expire_bars || 4, (v) => send({ expire_bars: Number(v) }));
  expireSel.el.setAttribute('aria-label', 'Idea expires');
  const body = h('div', { class: 'sp-pop cp-pop', 'data-ui': 'midbar.copilot_menu' },
    h('div', { class: 'sp-head' }, h('strong', { text: 'Co-pilot' }), startBtn),
    h('p', { class: 'dim sp-intro', text: 'Proposes the next look into PREVIEW once per phrase. GO takes it; keep playing and it goes away by itself. It never touches what the audience sees, never overwrites your own cue, never master or BLACKOUT.' }),
    h('label', { class: 'fld inline' }, h('span', { class: 'clabel', text: 'Propose' }), everySel.el),
    h('div', { class: 'sp-row', role: 'group', 'aria-label': 'Who proposes' }, h('span', { class: 'clabel', text: 'From' }), ...srcBtns),
    lookRow, descRow, localEl,
    h('label', { class: 'fld inline' }, h('span', { class: 'clabel', text: 'Expires' }), expireSel.el),
    h('p', { class: 'dim cp-keys', text: 'Keys: Space takes it (GO), N next idea, X skip. MIDI: learn copilot_skip / copilot_next.' }),
    statusEl);
  pop = popover(cpBtn, body);
  paint();
}

export function copilotButton() {
  cpBtn = h('button', { type: 'button', class: 'btn autopilot copilot', 'aria-pressed': 'false', 'aria-label': 'Co-pilot', 'data-ui': 'midbar.copilot' },
    h('span', { text: 'CO-' }), h('span', { text: 'PILOT' }));
  cpBtn.addEventListener('click', openPop);
  on('live', paint);
  return cpBtn;
}

// ---------------------------------------------------------------- the PREVIEW monitor's bar
// Sits at the bottom of the PREVIEW picture (the darkness warning sits at the top: both can show).
export function copilotBar() {
  barText = h('span', { class: 'cpb-text' });
  barWhy = h('span', { class: 'cpb-why' });
  takeBtn = btn('Take (GO)', () => cmd(withTransition({ cmd: 'go' })), 'cpb-take', { 'aria-label': 'Take the idea' });
  skipBtn = btn('Skip', skipIdea, 'cpb-skip', { 'aria-label': 'Skip the idea' });
  nextBtn = btn('Next idea', nextIdea, 'cpb-next', { 'aria-label': 'Next idea' });
  bar = h('div', { class: 'cp-bar', role: 'status', 'aria-live': 'polite', hidden: true, 'data-ui': 'monitors.copilot' },
    h('div', { class: 'cpb-words' }, barText, barWhy), h('div', { class: 'cpb-acts' }, takeBtn, skipBtn, nextBtn));
  on('live', paintBar);
  return bar;
}

function paintBar() {
  if (!bar) return;
  const p = pk();
  const pr = p && p.on ? p.proposal : null;
  const thinking = !!(p && p.on && p.thinking && !pr);
  const sig = pr ? [pr.id, pr.state, pr.label, pr.why, pr.made_by, Math.ceil(pr.expires_in_bars || 0)].join('|') : thinking ? 'thinking' : '';
  if (sig === barSig) return;
  barSig = sig;
  bar.hidden = !(pr || thinking);
  bar.dataset.state = pr ? pr.state : thinking ? 'thinking' : '';
  if (!pr) {
    barText.textContent = thinking ? 'Co-pilot: asking the AI for an idea...' : '';
    barWhy.textContent = '';
    takeBtn.hidden = skipBtn.hidden = nextBtn.hidden = true;
    return;
  }
  const left = Math.max(1, Math.ceil((pr.expires_in_bars || 0) - 1e-6));
  barText.textContent = (pr.state === 'ghost' ? 'Co-pilot idea (your cue stays): ' : 'Co-pilot suggests: ') + pr.label;
  barWhy.textContent = (pr.why ? pr.why + ' · ' : '') + 'by the ' + (MADE_BY[pr.made_by] || pr.made_by) + ' · goes in ' + bars(left);
  takeBtn.hidden = pr.state !== 'cued';               // a ghost is not cued: GO would launch your own cue
  skipBtn.hidden = nextBtn.hidden = false;
}
