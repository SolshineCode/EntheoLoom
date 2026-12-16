// Reusable 2D touch Move and Look pads for 3D model fly-through mode.
// Drives the active 3D model's gen/fly, gen/lane_x, gen/lane_y, gen/look_x, gen/look_y,
// gen/fly_speed and gen/roll controls using coalesced `set` commands.
import { h, btn, onDoubleTap, clamp } from './ui.js';
import { sender, newGesture } from './api.js';
import { S, baseOf } from './state.js';
import { padPointToAxes, findActiveModelCell } from './phone_logic.js';

function sendParam(path, value, g) {
  sender.sendCoalesced('set:' + path, { cmd: 'set', path, value, g });
}

// One 2D touch pad mapped to [-1, 1] on both axes. Double-tap resets to (0, 0).
export function createTouchPad({ title, xLabel, yLabel, xKey, yKey, getPrefix }) {
  const dot = h('span', { class: 'fly-dot', 'aria-hidden': 'true' });
  const readout = h('span', { class: 'fly-val', text: '0.00, 0.00' });
  const pad = h('div', {
    class: 'fly-pad', role: 'slider', tabindex: 0,
    'aria-label': title + ' pad (' + xLabel + ', ' + yLabel + ')',
    'aria-valuemin': '-1', 'aria-valuemax': '1', 'aria-valuenow': '0.00',
    'aria-valuetext': xLabel + ' 0.00, ' + yLabel + ' 0.00',
    title: title + ': drag or use arrow keys to steer, double-tap or Home to center.',
  },
  h('span', { class: 'fly-axis-x', 'aria-hidden': 'true' }),
  h('span', { class: 'fly-axis-y', 'aria-hidden': 'true' }),
  dot);

  let down = false;
  let gesture = null;
  let releasedAt = -1e9;
  let curX = 0;
  let curY = 0;

  function placeDot(x, y) {
    curX = clamp(Number(x) || 0, -1, 1);
    curY = clamp(Number(y) || 0, -1, 1);
    dot.style.left = ((curX + 1) * 50).toFixed(1) + '%';
    dot.style.top = ((1 - curY) * 50).toFixed(1) + '%';
    readout.textContent = curX.toFixed(2) + ', ' + curY.toFixed(2);
    pad.setAttribute('aria-valuenow', curX.toFixed(2));
    pad.setAttribute('aria-valuetext', xLabel + ' ' + curX.toFixed(2) + ', ' + yLabel + ' ' + curY.toFixed(2));
  }

  function emitAxes(x, y, g) {
    const prefix = getPrefix();
    placeDot(x, y);
    if (!prefix) return;
    sendParam(prefix + '/' + xKey, x, g);
    sendParam(prefix + '/' + yKey, y, g);
  }

  function handlePointer(e) {
    const rect = pad.getBoundingClientRect();
    const { x, y } = padPointToAxes(e.clientX, e.clientY, rect, true);
    emitAxes(x, y, gesture);
  }

  pad.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    down = true;
    gesture = newGesture();
    pad.classList.add('active');
    try { pad.setPointerCapture(e.pointerId); } catch { /* pointer gone */ }
    handlePointer(e);
  });
  pad.addEventListener('pointermove', (e) => {
    if (!down) return;
    e.preventDefault();
    handlePointer(e);
  });
  const end = () => {
    if (!down) return;
    down = false;
    releasedAt = performance.now();
    gesture = null;
    pad.classList.remove('active');
  };
  for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture']) pad.addEventListener(ev, end);
  pad.addEventListener('keydown', (e) => {
    const step = e.shiftKey ? 0.25 : 0.1;
    let nx = curX, ny = curY;
    if (e.key === 'ArrowLeft') nx = clamp(curX - step, -1, 1);
    else if (e.key === 'ArrowRight') nx = clamp(curX + step, -1, 1);
    else if (e.key === 'ArrowUp') ny = clamp(curY + step, -1, 1);
    else if (e.key === 'ArrowDown') ny = clamp(curY - step, -1, 1);
    else if (e.key === 'PageUp') ny = clamp(curY + 0.25, -1, 1);
    else if (e.key === 'PageDown') ny = clamp(curY - 0.25, -1, 1);
    else if (e.key === 'Home' || e.key === '0' || e.key === 'Backspace') { nx = 0; ny = 0; }
    else return;
    e.preventDefault();
    emitAxes(nx, ny, newGesture());
  });
  onDoubleTap(pad, () => emitAxes(0, 0, newGesture()));

  const wrap = h('div', { class: 'fly-pad-wrap' },
    h('div', { class: 'fly-pad-head' }, h('b', { text: title }), readout),
    pad);

  return {
    el: wrap,
    paint(prefix) {
      if (down || performance.now() - releasedAt < 400) return;
      if (!prefix) { placeDot(0, 0); return; }
      const x = baseOf(prefix + '/' + xKey);
      const y = baseOf(prefix + '/' + yKey);
      placeDot(typeof x === 'number' ? x : 0, typeof y === 'number' ? y : 0);
    },
  };
}

// Reusable Fly panel: Fly toggle, Center button, Move + Look 2D touch pads, Speed + Roll sliders.
export function createFlyControl() {
  let activeModel = null;
  const getPrefix = () => (activeModel ? activeModel.pathPrefix : null);

  const label = h('p', { class: 'fly-target dim', text: 'No 3D model clip on this deck.' });
  const flyBtn = btn('Fly: Off', () => {
    const p = getPrefix();
    if (!p) return;
    const on_ = flyBtn.getAttribute('aria-pressed') !== 'true';
    sendParam(p + '/fly', on_ ? 1 : 0, newGesture());
  }, 'toggle fly-toggle', { 'aria-pressed': 'false', 'aria-label': 'Toggle 3D fly-through mode' });

  const centerBtn = btn('Center', () => {
    const p = getPrefix();
    if (!p) return;
    const g = newGesture();
    for (const k of ['lane_x', 'lane_y', 'look_x', 'look_y', 'roll']) sendParam(p + '/' + k, 0, g);
  }, 'fly-center', { 'aria-label': 'Center fly camera' });

  const movePad = createTouchPad({ title: 'Move', xLabel: 'lane left/right', yLabel: 'lane up/down', xKey: 'lane_x', yKey: 'lane_y', getPrefix });
  const lookPad = createTouchPad({ title: 'Look', xLabel: 'yaw', yLabel: 'pitch', xKey: 'look_x', yKey: 'look_y', getPrefix });

  function miniSlider(name, key, lo, hi, step, def) {
    const val = h('span', { class: 'cval', text: def.toFixed(2) });
    const inp = h('input', { type: 'range', min: lo, max: hi, step, value: def, 'aria-label': 'Fly ' + name });
    let down = false, g = null, relAt = -1e9;
    inp.addEventListener('pointerdown', () => { down = true; g = newGesture(); });
    for (const ev of ['pointerup', 'pointercancel']) inp.addEventListener(ev, () => { down = false; relAt = performance.now(); g = null; });
    inp.addEventListener('input', () => {
      const v = Number(inp.value);
      val.textContent = v.toFixed(2);
      const p = getPrefix();
      if (p) sendParam(p + '/' + key, v, g || newGesture());
    });
    const el = h('label', { class: 'fly-slider' },
      h('span', { class: 'fly-slider-head' }, h('span', { class: 'clabel', text: name }), val),
      inp);
    return {
      el,
      paint(prefix) {
        if (down || performance.now() - relAt < 400) return;
        const v = prefix ? baseOf(prefix + '/' + key) : undefined;
        const n = typeof v === 'number' ? v : def;
        inp.value = String(n);
        val.textContent = n.toFixed(2);
      },
    };
  }

  const speed = miniSlider('Speed', 'fly_speed', -8, 8, 0.05, 1.0);
  const roll = miniSlider('Roll', 'roll', -1, 1, 0.01, 0.0);

  const controls = h('div', { class: 'fly-body' },
    h('div', { class: 'fly-bar' }, flyBtn, centerBtn),
    h('div', { class: 'fly-pads' }, movePad.el, lookPad.el),
    h('div', { class: 'fly-sliders' }, speed.el, roll.el));

  const root = h('div', { class: 'fly-box', 'data-ui': 'phone.fly' }, label, controls);

  function paint() {
    activeModel = findActiveModelCell(S.comp, S.live, S.sel.cell);
    const has = !!activeModel;
    controls.hidden = !has;
    label.textContent = has
      ? '3D model: ' + activeModel.name + ' (L' + (activeModel.layer + 1) + ' · C' + (activeModel.column + 1) + ')'
      : 'No 3D model clip on this deck. Place a .glb model in a cell to fly.';
    if (!has) return;
    const p = activeModel.pathPrefix;
    const flyOn = (baseOf(p + '/fly') || 0) >= 0.5;
    flyBtn.setAttribute('aria-pressed', String(flyOn));
    flyBtn.classList.toggle('on', flyOn);
    flyBtn.textContent = flyOn ? 'Fly: On' : 'Fly: Off';
    movePad.paint(p);
    lookPad.paint(p);
    speed.paint(p);
    roll.paint(p);
  }

  return { el: root, paint };
}
