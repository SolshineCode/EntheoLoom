// The Assistant tab of the browser: an off state with the privacy notice, then (when on) mode, target, a text box, the answers
// with their steps and commands, Apply buttons, and a STOP button while an autopilot runs. Everything the AI says is shown
// with textContent only. GET /api/assistant is polled once a second, only while the tab is open or a request is thinking.
import { h, btn, makeSelect } from './ui.js';
import { TOKEN } from './api.js';
import { confirmDialog } from './dialog.js';
import { describeCommand } from './assistant_text.js';
import { currentTab, setTab } from './tabs.js';

const MODES = [['coach', 'Coach: shows you where'], ['suggest', 'Suggest: you press Apply'], ['do', 'Do it: applies for you']];
const MODE_NOTE = {
  coach: 'Coach answers "how do I" and "where is" questions and makes the control glow. It changes nothing.',
  suggest: 'Suggest proposes a short plan. Nothing changes until you press Apply.',
  do: 'Do it applies the commands for you. Add "repeat every N bars" to keep going until you press STOP or touch a control.',
};
const TEXT_MAX = 1000;
const PULSE_MS = 4000;

const A = { state: null, visible: false, timer: null, busyFetch: false, mode: 'suggest', target: 'next', liveOk: false, repeat: '', backend: '', seenIds: null, sig: '', err: '' };
let ui = null;

// ---------------------------------------------------------------- the server
async function call(method, path, body) {
  const ac = new AbortController();
  const t = setTimeout(() => ac.abort(), 8000);
  try {
    const r = await fetch(path, { method, cache: 'no-store', signal: ac.signal, headers: Object.assign({ 'X-Token': TOKEN }, body === undefined ? {} : { 'Content-Type': 'application/json' }), body: body === undefined ? undefined : JSON.stringify(body) });
    let data = null;
    try { data = await r.json(); } catch { data = null; }
    if (!r.ok) throw new Error(data && data.error ? String(data.error) : 'The assistant answered ' + r.status + '.');
    return data;
  } finally { clearTimeout(t); }
}

const thinking = () => !!(A.state && (A.state.busy || A.state.conversation.some((e) => e.status === 'thinking')));
function schedule() {
  if (A.timer !== null) return;
  if (!A.visible && !thinking() && !assistantRepeats()) return;
  A.timer = setTimeout(() => { A.timer = null; refresh(); }, A.visible ? 1000 : 2000);
}
export async function refresh() {
  if (A.busyFetch) return;
  A.busyFetch = true;
  try {
    const st = await call('GET', '/api/assistant');
    A.state = st;
    absorb(st);
    render();
  } catch (e) {
    if (A.visible) { A.err = String(e.message || e); renderErr(); }
  } finally { A.busyFetch = false; schedule(); }
}
const pollNow = () => { clearTimeout(A.timer); A.timer = null; refresh(); };

// New answers (not the ones already there when the panel first looked) make the controls they name glow.
function absorb(st) {
  if (A.seenIds === null) { A.seenIds = new Set(st.conversation.filter((e) => e.status !== 'thinking').map((e) => e.id)); return; }
  for (const e of st.conversation) {
    if (e.status === 'thinking' || A.seenIds.has(e.id)) continue;
    A.seenIds.add(e.id);
    if (Array.isArray(e.highlight) && e.highlight.length) highlight(e.highlight);
  }
}

// ---------------------------------------------------------------- highlight
const pulsing = new Map();
function find(id) {
  if (typeof id !== 'string' || !id) return null;
  const esc = (v) => (window.CSS && CSS.escape ? CSS.escape(v) : v.replace(/["\\]/g, ''));
  let el = document.querySelector('[data-ui="' + id.replace(/["\\]/g, '') + '"]');
  if (!el) el = document.querySelector('[data-path="' + id.replace(/["\\]/g, '') + '"]');
  if (!el && !id.includes('/')) el = document.getElementById(id.split('.')[0]) || document.querySelector('[data-ui="' + esc(id.split('.')[0]) + '"]');
  return el;
}
export function highlight(ids) {
  let first = true;
  for (const id of ids) {
    const el = find(id);
    if (!el) continue;
    if (first && !el.getClientRects().length && currentTab() === 'ai') setTab('stage');       // "where is ...": show it where it is
    el.classList.add('ui-pulse');
    if (first) { first = false; try { el.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: 'smooth' }); } catch { /* old browser */ } }
    clearTimeout(pulsing.get(el));
    pulsing.set(el, setTimeout(() => { el.classList.remove('ui-pulse'); pulsing.delete(el); }, PULSE_MS));
  }
}

// ---------------------------------------------------------------- the pane
export function assistantPane() {
  const notice = h('p', { class: 'ast-notice' });
  const backendSel = h('select', { class: 'sel ast-backend', 'aria-label': 'Assistant tool', title: 'Which tool answers: it runs on this computer under your own login.' });
  const enable = btn('Enable', () => setEnabled(true), 'primary', { title: 'Turn the assistant on. Until then nothing is sent anywhere.' });
  const off = h('div', { class: 'ast-off' }, h('h3', { text: 'Assistant' }),
    h('p', { class: 'dim', text: 'Type what you want, and an AI that knows every control explains it, proposes it or does it. It is off until you turn it on.' }),
    notice, h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Tool' }), backendSel), enable);

  const mode = makeSelect(MODES, A.mode, (v) => { A.mode = v; A.err = ''; render(); }, 'ast-mode');
  mode.el.setAttribute('aria-label', 'Assistant mode');
  mode.el.title = 'Coach explains, Suggest proposes, Do it applies.';
  const target = makeSelect([['next', 'Acts on NEXT (preview)'], ['live', 'Acts on LIVE (output)']], A.target, () => {}, 'ast-target');
  target.el.setAttribute('aria-label', 'Assistant target');
  target.el.title = 'NEXT: the result shows in the preview first. LIVE: it changes the output at once.';
  target.el.addEventListener('change', () => {
    const want = target.el.value;
    if (want === 'live' && !A.liveOk) {
      target.el.value = A.target;
      confirmDialog({ title: 'Let the assistant change what is LIVE?', ok: 'Act on LIVE', lines: [
        'Its changes will reach the output at once, while the audience is watching.', 'This question comes back the next time you open Stage.'],
      onOk: () => { A.liveOk = true; A.target = 'live'; render(); } });
      return;
    }
    A.target = want;
    render();
  });
  const repeat = h('input', { type: 'number', class: 'num ast-repeat', min: 1, max: 64, step: 1, placeholder: 'off', 'aria-label': 'Repeat every N bars', title: 'Do it only: run the request again every N bars until you press STOP or touch a control. Leave empty to run once.' });
  repeat.addEventListener('input', () => { A.repeat = repeat.value; });
  const repeatWrap = h('label', { class: 'fld inline ast-repeatwrap' }, h('span', { class: 'clabel', text: 'Repeat every' }), repeat, h('span', { class: 'clabel', text: 'bars' }));
  const turnOff = btn('Turn off', () => setEnabled(false), '', { title: 'Turn the assistant off. Nothing is sent while it is off.' });
  const modeNote = h('p', { class: 'dim ast-modenote' });
  const warn = h('p', { class: 'ast-livewarn', role: 'alert', text: 'LIVE: what the assistant does reaches the output at once, with the audience watching. Switch back to NEXT to see it in the preview first.' });
  const stop = btn('STOP', stopAll, 'danger ast-stop', { title: 'Stop the running request and any autopilot.' });
  const autoNote = h('span', { class: 'ast-autonote' });
  const stopBox = h('div', { class: 'ast-stopbox' }, stop, autoNote);
  const text = h('textarea', { class: 'txt ast-text', maxlength: TEXT_MAX, rows: 3, 'aria-label': 'Ask the assistant', placeholder: 'What do you want? For example: where is the tempo, or make layer 2 pulse on the kick.',
    title: 'Type your request. Enter sends it, Shift+Enter starts a new line.' });
  const count = h('span', { class: 'clabel ast-count' });
  const send = btn('Send', () => ask(), 'primary ast-send', { title: 'Send the request (Enter).' });
  const err = h('p', { class: 'ast-err', role: 'alert', hidden: true });
  const conv = h('div', { class: 'ast-conv', 'aria-live': 'polite' });
  const on_ = h('div', { class: 'ast-on' },
    h('div', { class: 'ast-bar row-inline' }, mode.el, target.el, repeatWrap, turnOff), modeNote, warn, stopBox,
    h('div', { class: 'ast-input' }, text, h('div', { class: 'row-inline' }, count, send)), err, conv);
  const root = h('div', { class: 'pane ast', 'data-ui': 'assistant.pane' }, off, on_);

  text.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); ask(); }
  });
  text.addEventListener('input', () => { count.textContent = text.value.length + ' / ' + TEXT_MAX; });
  conv.addEventListener('click', (e) => {
    const b = e.target.closest('button[data-act]');
    if (!b) return;
    const id = Number(b.dataset.id);
    if (b.dataset.act === 'apply-all') applyIds(id, undefined);
    else if (b.dataset.act === 'apply-one') applyIds(id, [Number(b.dataset.index)]);
  });
  ui = { root, off, on: on_, notice, backendSel, enable, mode, target, repeat, repeatWrap, modeNote, warn, stopBox, autoNote, text, count, err, conv, send };
  count.textContent = '0 / ' + TEXT_MAX;
  render();
  return root;
}

export function setAssistantVisible(v) {
  A.visible = v;
  if (v) pollNow();
}
// "Do it" with "repeat every N bars" is running: the AI changes the show by itself (ai_view.js). While it does, the state is read again
// now and then also when the AI tab is not open, so that the end of it is seen.
export const assistantRepeats = () => !!(A.state && A.state.autopilot);

// ---------------------------------------------------------------- actions
async function setEnabled(enabled) {
  try {
    const body = enabled ? { enabled: true, backend: ui.backendSel.value || undefined } : { enabled: false };
    const r = await call('POST', '/api/assistant/settings', body);
    A.state = r.state || A.state;
    A.err = '';
    render();
    pollNow();
  } catch (e) { A.err = String(e.message || e); renderErr(); }
}

async function ask() {
  const t = ui.text.value.trim();
  if (!t) return;
  const body = { text: t.slice(0, TEXT_MAX), mode: A.mode, target: A.target };
  const n = Number(A.repeat);
  if (A.mode === 'do' && A.repeat !== '' && Number.isFinite(n) && n >= 1) body.repeat_bars = Math.min(64, Math.round(n));
  try {
    await call('POST', '/api/assistant/ask', body);
    ui.text.value = '';
    ui.count.textContent = '0 / ' + TEXT_MAX;
    delete ui.text.dataset.dirty;
    A.err = '';
    renderErr();
    pollNow();
  } catch (e) { A.err = String(e.message || e); renderErr(); }
}

async function applyIds(id, indexes) {
  try {
    await call('POST', '/api/assistant/apply', indexes ? { id, indexes } : { id });
    A.err = '';
    renderErr();
    pollNow();
  } catch (e) { A.err = String(e.message || e); renderErr(); }
}

async function stopAll() {
  try { await call('POST', '/api/assistant/stop', {}); A.err = ''; renderErr(); pollNow(); }
  catch (e) { A.err = String(e.message || e); renderErr(); }
}

// ---------------------------------------------------------------- drawing
function renderErr() {
  if (!ui) return;
  ui.err.textContent = A.err;
  ui.err.hidden = !A.err;
}

function entryNode(e) {
  const pending = e.commands.some((c) => c.status === 'pending');
  const box = h('div', { class: 'ast-entry ast-' + e.status, 'data-id': e.id });
  box.appendChild(h('p', { class: 'ast-q' }, h('b', { text: 'You' }), ' (' + e.mode + ', ' + e.target.toUpperCase() + '): ', e.text));
  if (e.status === 'thinking') { box.appendChild(h('p', { class: 'dim ast-wait', text: 'Thinking...' })); return box; }
  if (e.status === 'stopped') box.appendChild(h('p', { class: 'dim', text: 'Stopped.' }));
  if (e.status === 'failed') box.appendChild(h('p', { class: 'ast-failnote', text: 'The assistant could not answer.' }));
  if (e.say) box.appendChild(h('p', { class: 'ast-say', text: e.say }));
  if (e.steps && e.steps.length) box.appendChild(h('ol', { class: 'ast-steps' }, e.steps.map((s) => h('li', { text: s }))));
  if (e.commands.length) {
    box.appendChild(h('ul', { class: 'ast-cmds' }, e.commands.map((c, i) => {
      const li = h('li', { class: 'ast-cmd ast-cmd-' + c.status },
        h('span', { class: 'ast-cmdtext', text: describeCommand(c.cmd) }),
        h('span', { class: 'chip-status chip-' + c.status, text: c.status }));
      if (c.status === 'rejected' && c.reason) li.appendChild(h('span', { class: 'ast-reason', text: c.reason }));
      if (e.mode === 'suggest' && c.status === 'pending') li.appendChild(btn('Apply', null, 'small ast-apply-one', { 'data-act': 'apply-one', 'data-id': e.id, 'data-index': i, 'aria-label': 'Apply command ' + (i + 1), title: 'Apply just this command.' }));
      return li;
    })));
    if (e.mode === 'suggest' && pending) box.appendChild(btn('Apply all', null, 'primary ast-apply-all', { 'data-act': 'apply-all', 'data-id': e.id, title: 'Apply every command of this answer that is still waiting.' }));
  }
  for (const n of e.notes || []) box.appendChild(h('p', { class: 'dim ast-note', text: n }));
  return box;
}

function render() {
  if (!ui) return;
  const st = A.state;
  const enabled = !!(st && st.enabled);
  ui.off.hidden = enabled;
  ui.on.hidden = !enabled;
  if (!st) return;
  ui.notice.textContent = st.notice || '';
  // the tool chooser lists only tools that are installed
  const avail = (st.backends || []).filter((b) => b.available);
  const sig = avail.map((b) => b.name).join(',');
  if (ui.backendSel.dataset.sig !== sig) {
    ui.backendSel.dataset.sig = sig;
    ui.backendSel.replaceChildren(...avail.map((b) => h('option', { value: b.name, text: b.label })));
    if (st.backend && avail.some((b) => b.name === st.backend)) ui.backendSel.value = st.backend;
  }
  ui.enable.disabled = !avail.length;
  if (!avail.length && !ui.off.querySelector('.ast-none')) ui.off.appendChild(h('p', { class: 'ast-none ast-err', text: 'No assistant tool is installed on this computer (Claude Code or Antigravity).' }));
  if (!enabled) return;
  if (document.activeElement !== ui.mode.el) ui.mode.el.value = A.mode;
  ui.target.el.value = A.target;
  ui.target.el.disabled = st.target_supported === false;
  ui.modeNote.textContent = MODE_NOTE[A.mode] + (st.target_supported === false ? ' This engine cannot aim at NEXT, so changes go live.' : '');
  ui.repeatWrap.hidden = A.mode !== 'do';
  ui.warn.hidden = A.target !== 'live';
  const ap = st.autopilot;
  const running = !!ap || !!st.busy;
  ui.stopBox.hidden = !running;
  ui.autoNote.textContent = ap ? 'Autopilot: "' + ap.text + '" every ' + ap.repeat_bars + ' bars, ' + ap.runs + (ap.runs === 1 ? ' run' : ' runs') + '. Touching a control also stops it.' : 'Working on your request.';
  ui.text.maxLength = (st.limits && st.limits.request_chars) || TEXT_MAX;
  const stopped = st.autopilot_stopped;
  const sig2 = JSON.stringify(st.conversation.map((e) => Object.assign({}, e, { seconds: 0 }))) + '|' + stopped;
  if (sig2 !== A.sig) {
    A.sig = sig2;
    const atEnd = ui.conv.scrollTop + ui.conv.clientHeight >= ui.conv.scrollHeight - 30;
    ui.conv.replaceChildren(...st.conversation.map(entryNode));
    if (stopped && !ap) ui.conv.appendChild(h('p', { class: 'dim ast-stopped', text: 'Autopilot ended: ' + stopped }));
    if (atEnd || st.conversation.length === 1) ui.conv.scrollTop = ui.conv.scrollHeight;
  }
  renderErr();
}
