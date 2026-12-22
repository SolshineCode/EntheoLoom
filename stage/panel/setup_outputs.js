// The Setup sheet's Outputs and OSC cards. Outputs: the live packet's `outputs` (config, windows, program size, notice) and the
// commands output_add / output_remove / output_set / output_span, and the Spout output (`spout_out`, packet and command). OSC: the live packet's `osc` and osc_settings.
// DESIGN.md "Several output windows" and "OSC in and out".
import { h, btn, makeSelect, isDirty } from './ui.js';
import { cmd } from './api.js';
import { confirmDialog } from './dialog.js';
import { addSetupCard } from './setup.js';
import { plainSlider } from './control.js';

const MODE_WORDS = { fullscreen: 'Full screen', windowed: 'In a window' };
const PATH_WORDS = { direct: 'showing the picture', mapped: 'showing its mapping', stretch: 'showing the whole picture, stretched', fallback: 'showing a fallback', skip: 'not drawing' };

// A text or number field that sends on Enter or when it is left, and is not overwritten while it is being typed in.
function field(label, title, attrs, onCommit) {
  const el = h('input', Object.assign({ class: attrs.type === 'number' ? 'num' : 'txt', 'aria-label': label, title }, attrs));
  el.addEventListener('change', () => onCommit(el.value.trim(), el));
  el.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); el.blur(); } });
  return el;
}
const show = (el, v) => { if (document.activeElement !== el && !isDirty(el)) { const t = v === null || v === undefined ? '' : String(v); if (el.value !== t) el.value = t; } };
const intIn = (s, lo, hi) => { if (!/^\d+$/.test(s)) return null; const n = Number(s); return n >= lo && n <= hi ? n : null; };

// ---------------------------------------------------------------- outputs
let O = null;          // the card's elements while the sheet is open
addSetupCard({
  order: 1,
  build() {
    const list = h('div', { class: 'out-list' });
    const notice = h('p', { class: 'out-notice', role: 'status', hidden: true });
    const program = h('p', { class: 'out-program dim' });
    const addBtn = btn('Add output', () => cmd({ cmd: 'output_add' }), '', { title: 'Add an output window for another projector (at most three).' });
    // the span helper: N projectors side by side showing one wide picture
    let overlap = 10;
    const ov = plainSlider({ label: 'Overlap', lo: 0, hi: 50, value: overlap, step: 0.5, format: (v) => v.toFixed(1) + ' %', onInput: (v) => { overlap = v; } });
    ov.input.title = 'Overlap: how much of each projector\'s width overlaps its neighbour, in percent. The overlap strip is blended so it is not brighter.';
    const count = makeSelect([[2, 'Two projectors'], [3, 'Three projectors']], 2, () => {});
    count.el.setAttribute('aria-label', 'Projectors side by side');
    count.el.title = 'How many projectors stand side by side.';
    const spanBtn = btn('Span the picture', () => cmd({ cmd: 'output_span', overlap: Math.round(overlap * 10) / 10, unit: 'pct', outputs: Number(count.el.value) }), 'primary',
      { title: 'Spread one wide picture over the projectors, with their overlap blended. Adds the outputs that are missing and saves a matching program size for the next start.' });
    const span = h('div', { class: 'out-span' }, h('strong', { text: 'Two projectors side by side' }),
      h('p', { class: 'dim', text: 'One wide picture over two or three projectors. Each gets its part of the picture and a soft edge where they overlap.' }),
      h('div', { class: 'setup-line' }, count.el, spanBtn), ov.el);
    const spout = spoutPart();
    O = { list, notice, program, addBtn, spout, rows: [], sig: '' };
    return h('section', { class: 'setup-card wide', 'aria-label': 'Outputs' }, h('h3', { text: 'Outputs (projectors)' }),
      h('p', { class: 'dim', text: 'One output window per projector. Output 1 is the main window.' }),
      list, h('div', { class: 'setup-line' }, addBtn), notice, program, span, spout.el);
  },
  paint(live) {
    if (!O) return;
    const p = live.outputs && typeof live.outputs === 'object' ? live.outputs : null;
    const cfg = p && Array.isArray(p.config) ? p.config : [];
    const max = (p && p.max) || 3;
    const sig = String(cfg.length);
    if (sig !== O.sig) {
      O.sig = sig; O.rows = cfg.map((_, i) => outRow(i));
      const head = h('div', { class: 'out-headrow', 'aria-hidden': 'true' }, h('span'), h('span', { text: 'Name' }), h('span', { text: 'Display' }), h('span', { text: 'Shows as' }), h('span', { text: 'Size in pixels' }));
      O.list.replaceChildren(head, ...O.rows.map((r) => r.el));
    }
    if (!p) { O.list.replaceChildren(h('p', { class: 'dim', text: 'This Stage does not report its outputs.' })); O.sig = 'none'; }
    cfg.forEach((o, i) => O.rows[i] && O.rows[i].paint(o, (p.windows || []).find((w) => w && w.index === i)));
    O.addBtn.disabled = !p || cfg.length >= max;
    const n = p && p.notice;
    O.notice.hidden = !n;
    if (n) {
      const t = String(n.msg || '') + (n.effect === 'next_start' ? '. Takes effect at the next start of Stage.' : '. Done now.');
      if (O.notice.textContent !== t) O.notice.textContent = t;
      O.notice.classList.toggle('next', n.effect === 'next_start');
    }
    const pr = p && p.program;
    const pt = !pr ? '' : 'Program picture ' + pr.current.join(' x ') + (pr.restart && pr.saved ? '. ' + pr.saved.join(' x ') + ' is saved and is used from the next start.' : '.');
    if (O.program.textContent !== pt) O.program.textContent = pt;
    O.spout.paint(live.spout_out && typeof live.spout_out === 'object' ? live.spout_out : null);
  },
  closed() { O = null; },
});

// The picture to other programs on this computer (stage.spout_out). Off unless switched on.
function spoutPart() {
  const sw = h('button', { type: 'button', class: 'btn toggle setup-switch', 'aria-label': 'Send over Spout', 'aria-pressed': 'false',
    title: 'Send the picture to other programs on this computer (OBS, Resolume, MadMapper, TouchDesigner). They find it as a Spout sender under the name beside this.' });
  sw.addEventListener('click', () => cmd({ cmd: 'spout_out', enabled: sw.getAttribute('aria-pressed') !== 'true' }));
  const name = field('Spout name', 'The name other programs see (1 to 48 plain letters, digits, spaces). Changing it while sending means choosing it again in the other program.', { type: 'text', maxlength: 48 },
    (v) => { const ok = /^[ -~]+$/.test(v); name.classList.toggle('bad', !ok); if (ok) cmd({ cmd: 'spout_out', name: v }); });
  const picture = makeSelect([['program', 'The clean picture'], ['mapped', 'With projection mapping (output 1)']], 'program', (v) => cmd({ cmd: 'spout_out', picture: v }));
  picture.el.setAttribute('aria-label', 'Picture to send');
  picture.el.title = 'The clean picture: before projection mapping, at the program size. With projection mapping: what the window of output 1 shows, at that window\'s size.';
  const state = h('p', { class: 'out-spout-state dim', role: 'status' });
  const el = h('div', { class: 'out-span out-spout' }, h('strong', { text: 'To other programs on this computer (Spout)' }),
    h('div', { class: 'setup-line' }, sw, name, picture.el), state);
  return {
    el,
    paint(s) {
      const on = !!(s && s.enabled), un = !!(s && s.state === 'unavailable');
      sw.setAttribute('aria-pressed', String(on)); sw.classList.toggle('on', on);
      const w = on ? 'On' : 'Off'; if (sw.textContent !== w) sw.textContent = w;
      sw.disabled = name.disabled = picture.el.disabled = !s;
      if (s) { show(name, s.name); picture.set(s.picture); }
      const t = !s ? 'This Stage has no Spout output.' : un ? 'Not available: ' + s.message + '.' : !on ? 'Off.'
        : s.state === 'sending' ? 'Sending as "' + s.sent_as + '", ' + (s.size || []).join(' x ') + '.' + (s.sent_as !== s.name ? ' Another program already uses the name "' + s.name + '".' : '')
          : s.state === 'error' ? 'Problem: ' + s.message + '.' : 'Starting.';
      if (state.textContent !== t) state.textContent = t;
    },
  };
}

function outRow(i) {
  const n = i + 1;
  const name = field('Name of output ' + n, 'The output\'s name (1 to 40 characters).', { type: 'text', maxlength: 40 }, (v) => { if (v) cmd({ cmd: 'output_set', index: i, name: v }); });
  const display = field('Display of output ' + n, 'Which display (screen or projector) it goes to: a number from 0, or the display\'s name. Empty: automatic.',
    { type: 'text', maxlength: 120, placeholder: 'auto' }, (v) => cmd({ cmd: 'output_set', index: i, display: v === '' ? null : (/^\d+$/.test(v) ? Number(v) : v) }));
  const mode = makeSelect(Object.entries(MODE_WORDS), 'windowed', (v) => cmd({ cmd: 'output_set', index: i, mode: v }));
  mode.el.setAttribute('aria-label', 'Mode of output ' + n);
  mode.el.title = 'Full screen fills its display with no border; In a window opens a normal window.';
  const w = field('Width of output ' + n, 'Width in pixels (160 to 7680). Leave both empty for the automatic size.', { type: 'number', min: 160, max: 7680, step: 1, placeholder: 'auto' }, () => sendSize());
  const ht = field('Height of output ' + n, 'Height in pixels (90 to 4320). Leave both empty for the automatic size.', { type: 'number', min: 90, max: 4320, step: 1, placeholder: 'auto' }, () => sendSize());
  function sendSize() {
    const a = w.value.trim(), b = ht.value.trim();
    if (a === '' && b === '') { w.classList.remove('bad'); ht.classList.remove('bad'); cmd({ cmd: 'output_set', index: i, size: null }); return; }
    const x = intIn(a, 160, 7680), y = intIn(b, 90, 4320);
    w.classList.toggle('bad', x === null); ht.classList.toggle('bad', y === null);       // out of range: marked, nothing is sent
    if (x !== null && y !== null) cmd({ cmd: 'output_set', index: i, size: [x, y] });
  }
  const state = h('span', { class: 'out-state dim' });
  const remove = i === 0 ? null : btn('Remove', () => confirmDialog({ title: 'Remove output ' + n + '?', ok: 'Remove output',
    lines: ['Its window closes, and its projection mapping (surfaces and edge blend) is removed with it.', 'The outputs after it move down one place.'],
    onOk: () => cmd({ cmd: 'output_remove', index: i }) }), 'danger small', { title: 'Remove this output window and its mapping. Asks first.' });
  const el = h('div', { class: 'out-row' }, h('b', { class: 'out-n', text: String(n) }), name, display, mode.el, h('span', { class: 'out-size' }, w, h('span', { text: 'x' }), ht), remove || h('span'), state);
  return {
    el,
    paint(o, win) {
      show(name, o.name); show(display, o.display);
      mode.set(o.mode || 'windowed');
      if (document.activeElement !== w && document.activeElement !== ht && !isDirty(w) && !isDirty(ht)) { show(w, o.size ? o.size[0] : ''); show(ht, o.size ? o.size[1] : ''); }
      const t = !win ? (i === 0 ? 'the main window' : 'opens at the next start') : win.parked ? 'waiting: its display is not connected' : win.open ? 'open, ' + (PATH_WORDS[win.path] || 'running') : 'closed';
      if (state.textContent !== t) state.textContent = t;
    },
  };
}

// ---------------------------------------------------------------- OSC
let C = null;
addSetupCard({
  order: 2,
  build() {
    const sw = (label, key, tip) => {
      const b = h('button', { type: 'button', class: 'btn toggle setup-switch', 'aria-label': label, 'aria-pressed': 'false', title: tip });
      b.addEventListener('click', () => cmd({ cmd: 'osc_settings', [key]: b.getAttribute('aria-pressed') !== 'true' }));
      return b;
    };
    const num = (label, key, lo, hi, tip) => field(label, tip, { type: 'number', min: lo, max: hi, step: 1 }, (v, el) => {
      const n = intIn(v, lo, hi);
      el.classList.toggle('bad', n === null);
      if (n !== null) cmd({ cmd: 'osc_settings', [key]: n });
    });
    const inSw = sw('OSC in', 'in_enabled', 'OSC in: let another program or a tablet (TouchOSC and the like) drive Stage over the network: GO, cues, tempo and any control.');
    const inPort = num('OSC in port', 'in_port', 1, 65535, 'The port Stage listens on (1 to 65535). The sending program must use the same one.');
    const inHost = makeSelect([['127.0.0.1', 'This computer only'], ['0.0.0.0', 'Every network (anyone on it can drive the show)']], '127.0.0.1',
      (v) => cmd({ cmd: 'osc_settings', in_host: v }));
    inHost.el.setAttribute('aria-label', 'Listen on');
    inHost.el.title = 'Where OSC may come from. This computer only is the safe choice; every network lets anyone on the same network drive the show.';
    const warn = h('p', { class: 'osc-warn', role: 'alert', hidden: true });
    const inStats = h('p', { class: 'osc-in-stats dim' });
    const outSw = sw('OSC out', 'out_enabled', 'OSC out: send the beat, the sound levels and the faders to another program, many times a second.');
    const outHost = field('OSC out host', 'Where to send: an address such as 192.168.1.20, or a computer name.', { type: 'text', maxlength: 253 }, (v) => { if (v) cmd({ cmd: 'osc_settings', out_host: v }); });
    const outPort = num('OSC out port', 'out_port', 1, 65535, 'The port the other program listens on (1 to 65535).');
    const outRate = num('OSC out rate', 'out_rate', 1, 60, 'Bundles sent each second (1 to 60).');
    const outStats = h('p', { class: 'osc-out-stats dim' });
    C = { inSw, inPort, inHost, warn, inStats, outSw, outHost, outPort, outRate, outStats };
    const lab = (t, el) => h('label', { class: 'fld inline' }, h('span', { class: 'clabel', text: t }), el);
    return h('section', { class: 'setup-card', 'aria-label': 'OSC' }, h('h3', { text: 'OSC (network control)' }),
      h('div', { class: 'setup-line' }, inSw, h('strong', { text: 'OSC in' })),
      h('div', { class: 'setup-line' }, lab('Port', inPort), lab('Listen on', inHost.el)), warn, inStats,
      h('div', { class: 'setup-line' }, outSw, h('strong', { text: 'OSC out' })),
      h('div', { class: 'setup-line' }, lab('Host', outHost), lab('Port', outPort), lab('Per second', outRate)), outStats,
      h('p', { class: 'dim', text: 'Off unless switched on. Changes apply at once and are kept for the next start.' }));
  },
  paint(live) {
    if (!C) return;
    const o = live.osc && typeof live.osc === 'object' ? live.osc : null;
    const i = (o && o.in) || {}, out = (o && o.out) || {};
    for (const [b, v] of [[C.inSw, !!i.enabled], [C.outSw, !!out.enabled]]) { b.setAttribute('aria-pressed', String(v)); b.classList.toggle('on', v); b.textContent = v ? 'On' : 'Off'; b.disabled = !o; }
    show(C.inPort, i.port); show(C.outHost, out.host); show(C.outPort, out.port); show(C.outRate, out.rate);
    const known = [...C.inHost.el.options].some((x) => x.value === i.host);
    if (i.host && !known) C.inHost.el.appendChild(h('option', { value: i.host, text: i.host + ' (this computer\'s address on one network)' }));
    if (i.host) C.inHost.set(i.host);
    const open = !!i.host && i.host !== '127.0.0.1';
    C.warn.hidden = !open;
    if (open) C.warn.textContent = 'OSC in listens on ' + i.host + ': anyone on that network can drive the show. Use This computer only unless you need a tablet or another computer.';
    const it = !o ? 'This Stage does not report OSC.' : !i.enabled ? 'OSC in is off.'
      : (i.error ? 'Problem: ' + i.error + '. ' : (i.listening ? 'Listening. ' : 'Starting. ')) + 'Received ' + (i.received || 0) + ', dropped ' + (i.dropped || 0)
        + (i.limited ? ', held back ' + i.limited : '') + (i.last_address ? '. Last: ' + i.last_address : '') + '.';
    if (C.inStats.textContent !== it) C.inStats.textContent = it;
    const ot = !o ? '' : !out.enabled ? 'OSC out is off.' : (out.error ? 'Problem: ' + out.error + '. ' : (out.sending ? 'Sending. ' : 'Starting. ')) + 'Sent ' + (out.sent || 0) + '.';
    if (C.outStats.textContent !== ot) C.outStats.textContent = ot;
  },
  closed() { C = null; },
});
