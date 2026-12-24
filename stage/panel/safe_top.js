// The bar with BLACKOUT, FREEZE and who plays (#topbar; on the phone .phone-panic) lies above everything, at every moment. Whatever covers the
// page (questions, sheets, the quick start, the first steps, menus) starts below it: its height is in --safe-top, and tabs.css does the rest.
// While something modal is up, body.sheet-up greys out the tabs: only what an emergency needs stays live in the bar.
import { on } from './state.js';

const MODAL = '.dlg-overlay, .drv-overlay, .imp-overlay, .setup-overlay, .wl-overlay, .qs-overlay';
const bar = () => [...document.querySelectorAll('#topbar, .phone-panic')].find((e) => e.getClientRects().length) || null;
let last = -1;

// How far down the bar reaches, in px of the window.
export function safeTop() {
  const b = bar();
  return b ? Math.max(0, Math.round(b.getBoundingClientRect().bottom)) : 0;
}
function measure() {
  const v = safeTop();
  if (v !== last) { last = v; document.documentElement.style.setProperty('--safe-top', v + 'px'); }
  document.body.classList.toggle('sheet-up', [...document.body.children].some((e) => e.matches(MODAL)));
}

export function initSafeTop() {
  for (const ev of ['resize', 'scroll']) window.addEventListener(ev, measure, { capture: true, passive: true });
  if (window.ResizeObserver) { const ro = new ResizeObserver(measure); for (const e of document.querySelectorAll('#topbar, .phone-panic, #banner')) ro.observe(e); }
  new MutationObserver(measure).observe(document.body, { childList: true, attributes: true, attributeFilter: ['class', 'data-tab'] });
  on('conn', measure);                          // the banner of a lost connection pushes the bar down
  measure();
}
