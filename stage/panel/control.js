// The control component: one labelled slider for one control path, built from the param's metadata.
// Used by every panel. A control with drivers gets a blue ring; its Sound button opens the driver editor.
import { h, clamp, onDoubleTap, dragState } from './ui.js';
import { sender, newGesture } from './api.js';
import { S, bankOf, baseOf } from './state.js';
import { openDrivers } from './drivers.js';

const registry = new Set();

export function fmt(v, p) {
  if (p.kind === 'int' || p.kind === 'bool') return String(Math.round(v));
  const span = Math.abs(p.hi - p.lo);
  return v.toFixed(span >= 20 ? 1 : span >= 3 ? 2 : 3);
}

// A plain slider without a path: used for settings that are not controls (transition softness, say).
// onInput(value, gestureId) is called while dragging. Returns {el, set(v), input}.
export function plainSlider({ label, lo, hi, value, step, onInput, format }) {
  const input = h('input', { type: 'range', min: lo, max: hi, step: step || (hi - lo) / 1000, 'aria-label': label, title: label + ': drag to change it.' });
  input.value = value;
  const val = h('span', { class: 'cval', text: '' });
  const show = () => { val.textContent = format ? format(+input.value) : (+input.value).toFixed(2); };
  let g = null, lastAt = 0;
  const drag = dragState(input, () => { g = newGesture(); });
  input.addEventListener('input', () => {
    const now = performance.now();
    if (!drag.down && (g === null || now - lastAt > 700)) g = newGesture();
    lastAt = now;
    show();
    onInput(+input.value, g);
  });
  const el = h('div', { class: 'ctl plain' }, h('div', { class: 'ctl-head' }, h('span', { class: 'clabel', text: label }), val), input);
  show();
  return {
    el, input,
    set(v) { const now = performance.now(); if (!drag.down && now - lastAt > 400 && now - drag.releasedAt > 400 && document.activeElement !== input) { input.value = v; show(); } },
  };
}

// opts: {path, label, p: {lo, hi, default, kind, wrap}, compact, noSound, bare (the slider alone, label as tooltip),
//        tip (what the control does, for its tooltip)}
export function makeControl(opts) {
  const { path, label, p } = opts;
  const isBool = p.kind === 'bool';
  const bar = h('div', { class: 'livebars', hidden: true });
  const val = h('span', { class: 'cval' });
  const sound = opts.noSound ? null : h('button', { type: 'button', class: 'btn sound', 'aria-label': 'Sound for ' + label, 'data-ui': 'control.sound', text: 'Sound', title: 'Sound: make "' + label + '" follow the music, such as the kick or a sound band.', onclick: () => openDrivers(path, label, p) });
  let input, toggle, drag = { down: false, releasedAt: -1e9 }, g = null, lastAt = 0;

  const send = (v) => {
    const now = performance.now();
    if (!drag.down && now - lastAt > 600) g = newGesture();
    if (drag.down && g === null) g = newGesture();
    lastAt = now;
    sender.sendCoalesced('set:' + path, { cmd: 'set', path, value: v, g });
    val.textContent = fmt(v, p);
  };

  if (isBool) {
    toggle = h('button', { type: 'button', class: 'btn toggle', 'aria-pressed': 'false', 'aria-label': label, title: label + ': tap to switch it on or off.', text: 'Off' });
    toggle.addEventListener('click', () => {
      const on = toggle.getAttribute('aria-pressed') !== 'true';
      g = newGesture();
      setToggle(on);
      sender.sendCoalesced('set:' + path, { cmd: 'set', path, value: on ? 1 : 0, g });
      lastAt = performance.now();
    });
  } else {
    input = h('input', { type: 'range', min: p.lo, max: p.hi, step: p.kind === 'int' ? 1 : (p.hi - p.lo) / 2000, 'aria-label': label, title: label + ': ' + (opts.tip ? opts.tip + ' Drag' : 'drag') + ' to change it, double-tap to reset it.' });
    drag = dragState(input, () => { g = newGesture(); });
    input.addEventListener('input', () => send(+input.value));
    onDoubleTap(input, () => { g = newGesture(); input.value = p.default; send(p.default); });
  }
  function setToggle(on) {
    toggle.setAttribute('aria-pressed', on ? 'true' : 'false');
    toggle.textContent = on ? 'On' : 'Off';
    toggle.classList.toggle('on', on);
    val.textContent = '';
  }

  // An incoming value must not fight the person's hand: not while dragging, nor for 400 ms after the release.
  const quiet = () => { const now = performance.now(); return !drag.down && now - drag.releasedAt >= 400 && now - lastAt >= 450; };
  const show = (v) => {
    if (isBool) { setToggle(v >= 0.5); return; }
    if (input.valueAsNumber !== v) input.value = v;
    const t = fmt(v, p);
    if (val.textContent !== t) val.textContent = t;
  };

  const el = opts.bare
    ? h('div', { class: 'ctl bare', title: label, 'data-path': path }, isBool ? toggle : input)
    : h('div', { class: 'ctl' + (opts.compact ? ' compact' : ''), 'data-path': path },
      h('div', { class: 'ctl-head' }, h('span', { class: 'clabel', text: label }), val, sound),
      isBool ? toggle : input, bar);

  const ctl = {
    el, path,
    refresh() {
      const b = bankOf(path);
      if (!b) return;
      el.classList.toggle('driven', b.drivers.length > 0);
      if (sound) sound.textContent = b.drivers.length ? 'Sound ' + b.drivers.length : 'Sound';
      if (!quiet()) return;
      const v = baseOf(path);
      if (typeof v === 'number') show(v);
    },
    // Called on every live packet. Only a value and a text change here, so nothing is rebuilt.
    live(meters, values) {
      const v = values && values[path];
      if (typeof v === 'number' && quiet()) show(v);
      const m = meters && meters[path];
      if (!m || !m.length) { if (!bar.hidden) bar.hidden = true; return; }
      if (bar.hidden) bar.hidden = false;
      while (bar.children.length < m.length) bar.appendChild(h('span', { class: 'lb' }, h('i')));
      while (bar.children.length > m.length) bar.lastChild.remove();
      for (let i = 0; i < m.length; i++) bar.children[i].firstChild.style.width = (clamp(Number(m[i]) || 0, 0, 1) * 100).toFixed(1) + '%';
    },
  };
  registry.add(ctl);
  if (opts['data-ui']) el.setAttribute('data-ui', opts['data-ui']);
  ctl.refresh();
  return ctl;
}

export function refreshControls() {
  for (const c of registry) { if (!c.el.isConnected) { registry.delete(c); continue; } c.refresh(); }
}
export function liveControls(live) {
  const m = live && live.meters, v = live && (S.adjust.next ? (live.values_next || live.values) : live.values);
  for (const c of registry) { if (!c.el.isConnected) { registry.delete(c); continue; } c.live(m, v); }
}
