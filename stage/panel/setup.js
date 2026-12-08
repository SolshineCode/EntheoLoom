// The Setup sheet: a full-height overlay like the MIDI sheet, opened from the button under GO. Cards: the output flash limiter
// switch (settings.flash_limit), and the cards other modules add with addSetupCard (outputs and OSC: setup_outputs.js).
import { h, btn, closePopover } from './ui.js';
import { cmd } from './api.js';
import { S, on } from './state.js';
import { showRow } from './outfx.js';

let overlay = null, body = null, openBtn = null;
const cards = [];          // {build(): element, paint(live)} in the order they were added
export const setupOpen = () => !!overlay;

export function addSetupCard(card) { cards.push(card); }

export function closeSetup() {
  if (!overlay) return;
  overlay.remove();
  overlay = null; body = null;
  for (const c of cards) if (c.closed) c.closed();
  if (openBtn && openBtn.isConnected) openBtn.focus();
}

export function openSetup() {
  if (overlay) return;
  closePopover();
  const done = btn('Done', closeSetup, 'primary', { 'aria-label': 'Done', title: 'Close Setup. Every change is already applied and saved.' });
  body = h('div', { class: 'setup-body' }, [...cards].sort((a, b) => (a.order || 9) - (b.order || 9)).map((c) => c.build()));
  const sheet = h('div', { class: 'setup-sheet', role: 'dialog', 'aria-modal': 'true', 'aria-label': 'Setup', tabindex: -1 },
    h('div', { class: 'setup-head' }, h('h2', { text: 'Setup' }), done), body);
  overlay = h('div', { class: 'setup-overlay' }, sheet);
  overlay.addEventListener('pointerdown', (e) => { if (e.target === overlay) closeSetup(); });
  overlay.addEventListener('keydown', (e) => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closeSetup(); } });
  document.body.appendChild(overlay);
  sheet.focus();                              // not on a button: a stray Space must not press Done
  paint();
}

function paint() {
  if (!overlay) return;
  for (const c of cards) { try { c.paint(S.live || {}); } catch (err) { console.warn('setup card', err); } }
}

// ---------------------------------------------------------------- the flash limiter
let flashBtn = null, flashAt = -1e9, flashWant = null;
const FLASH_TIP = 'Flash limiter: holds back full-screen flashing above three flashes a second, for people who are sensitive to flashing. '
  + 'It is off unless you switch it on here, and it stays as you leave it.';
addSetupCard({
  order: 3,
  build() {
    flashBtn = h('button', { type: 'button', class: 'btn toggle setup-switch', 'aria-label': 'Flash limiter', 'aria-pressed': 'false', title: FLASH_TIP });
    flashBtn.addEventListener('click', () => {
      const on_ = flashBtn.getAttribute('aria-pressed') !== 'true';
      flashWant = on_; flashAt = performance.now();
      cmd({ cmd: 'settings', flash_limit: on_ });
      this.paint(S.live || {});
    });
    return h('section', { class: 'setup-card', 'aria-label': 'Flash limiter' },
      h('h3', { text: 'Flash limiter' }),
      h('div', { class: 'setup-line' }, flashBtn, h('span', { text: 'Hold back full-screen flashing above three a second' })),
      h('p', { class: 'dim', text: 'Off unless switched on. While it holds a flash back, FLASH LIMIT shows on the OUTPUT monitor. A strobe or a hard flash on the beat then looks softer.' }));
  },
  paint(live) {
    if (!flashBtn) return;
    const known = live.settings && typeof live.settings.flash_limit === 'boolean';
    const v = performance.now() - flashAt < 1500 && flashWant !== null ? flashWant : !!(known && live.settings.flash_limit);
    flashBtn.setAttribute('aria-pressed', String(v));
    flashBtn.classList.toggle('on', v);
    flashBtn.textContent = v ? 'On' : 'Off';
    flashBtn.disabled = !known && performance.now() - flashAt > 1500;
    if (flashBtn.disabled) flashBtn.title = 'This Stage does not report the flash limiter setting.';
    else if (flashBtn.title !== FLASH_TIP) flashBtn.title = FLASH_TIP;
  },
  closed() { flashBtn = null; },
});

export function initSetup() {
  openBtn = btn('Setup', () => (overlay ? closeSetup() : openSetup()), 'setup-btn', { 'data-ui': 'setup.open', 'aria-label': 'Setup',
    title: 'Setup: projectors and output windows, OSC, and the flash limiter.' });
  showRow().appendChild(openBtn);
  on('live', paint);
}
