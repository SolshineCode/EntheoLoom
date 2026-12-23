// The tabs along the top. One page, eight ways of laying out the same regions: the tab's name is on the body (data-tab) and tabs.css
// places the regions; nothing is built twice. Stage, Timeline and Mapping also choose what the big region shows (timeline_view.js).
// The tab is in the address (#mapping), so it can be linked and the browser's Back goes to the tab before; without one in the
// address the last tab of this browser is opened.
import { h, closePopover } from './ui.js';
import { emit, on } from './state.js';
import { setView, currentView } from './timeline_view.js';
import { flyOn } from './fly.js';

// [name, label, what the big region shows, id of the region the tab is about, tooltip]
export const TABS = [
  ['stage', 'Stage', 'grid', 'grid', 'Stage: play the show. Clip grid, monitors, layer and clip controls, and what the AI is doing.'],
  ['timeline', 'Timeline', 'timeline', 'grid', 'Timeline: arrange the show against bars and beats, record your moves, and play it back.'],
  ['mapping', 'Mapping', 'mapping', 'grid', 'Projection mapping: pin the picture onto the real surfaces of the room.'],
  ['figures', 'Figures', 'grid', 'page-figures', 'Figures: hands, small lights and 3D models that hide, knock and sit down in your mapped room. Made by tapping.'],
  ['library', 'Library', 'grid', 'browser', 'Library: all your loops, effects, sources and looks with room to browse, next to the grid.'],
  ['ai', 'AI', 'grid', 'page-ai', 'AI: ask the Assistant, set up Autopilot, Full show and Co-pilot, and see who changed what.'],
  ['sound', 'Sound & MIDI', 'grid', 'page-sound', 'Sound & MIDI: choose the sound input, the eight dials, and set up controllers.'],
  ['setup', 'Setup', 'grid', 'page-setup', 'Setup: projectors and output windows, lights, OSC, phone, the flash limiter, the senses and the session log.'],
];
const NAMES = TABS.map((t) => t[0]);
const STORE = 'stage.tab';
const buttons = {}, hooks = {};
const PAGES = ['figures', 'ai', 'sound', 'setup'];
let cur = 'stage', prev = 'stage', ready = false;       // prev: the last tab that was not one of PAGES

export const currentTab = () => cur;
export const pageTab = () => PAGES.includes(cur);        // a page without the grid
// fn(true) when the tab is opened, fn(false) when it is left. A page that is expensive to keep builds itself then.
export function onTab(name, fn) { (hooks[name] = hooks[name] || []).push(fn); if (ready && cur === name) fn(true); }
const run = (name, v) => { for (const fn of hooks[name] || []) { try { fn(v); } catch (err) { console.warn('tab', name, err); } } };

function store(v) {
  try { if (v === undefined) return localStorage.getItem(STORE); localStorage.setItem(STORE, v); } catch { /* storage blocked: the address still carries it */ }
  return null;
}
const fromHash = () => { const n = window.location.hash.slice(1).split('?')[0]; return NAMES.includes(n) ? n : null; };

function paint() {
  document.body.dataset.tab = cur;
  for (const [name] of TABS) {
    const b = buttons[name], v = name === cur;
    b.classList.toggle('on', v);
    b.setAttribute('aria-selected', String(v));
    b.tabIndex = v ? 0 : -1;                         // one stop for the Tab key; the arrows go from tab to tab
  }
  // the region the tab is about is its panel, named after it
  for (const id of new Set(TABS.map((t) => t[3]))) {
    const el = document.getElementById(id), here = TABS.find((t) => t[0] === cur)[3] === id;
    if (!el) continue;
    if (here) { el.setAttribute('role', 'tabpanel'); el.setAttribute('aria-labelledby', 'tab-' + cur); } else { el.removeAttribute('role'); el.removeAttribute('aria-labelledby'); }
  }
}

// how: 'push' (the person chose it: a new entry for Back), 'replace' (on load), 'none' (the address already says so)
export function setTab(name, how = 'push') {
  if (!NAMES.includes(name)) name = 'stage';
  if (name === cur && ready) return;
  const was = cur;
  closePopover();
  if (ready) { if (!PAGES.includes(was)) prev = was; cur = name; run(was, false); } else cur = name;
  paint();
  const view = TABS.find((t) => t[0] === name)[2];
  if (currentView() !== view) setView(view);
  store(name);
  if (how !== 'none') {
    const url = window.location.pathname + window.location.search + '#' + name;
    try { window.history[how === 'push' ? 'pushState' : 'replaceState'](null, '', url); } catch { /* a frame that may not */ }
  }
  document.body.scrollTop = document.documentElement.scrollTop = 0;       // a narrow window scrolls the page: a tab starts at its top
  run(name, true);
  emit('maintab', name);
}
export const backTab = () => setTab(prev !== cur ? prev : 'stage');       // Done and Escape on a page: where you came from
export const focusTab = (name) => { if (buttons[name]) buttons[name].focus(); };

export function initTabs(nav) {
  nav.classList.add('tabs', 'viewsw');
  nav.setAttribute('role', 'tablist');
  nav.setAttribute('aria-label', 'Pages');
  TABS.forEach(([name, label, view, region, tip], i) => {
    const attrs = { type: 'button', role: 'tab', class: 'maintab', id: 'tab-' + name, 'data-tab': name, 'aria-controls': region, title: tip, 'data-ui': { setup: 'setup.open', ai: 'assistant' }[name] || 'tabs.' + name };
    if (view !== 'grid' || name === 'stage') attrs['data-view'] = view;
    attrs['data-hotkey'] = ({ timeline: 'G or ', mapping: 'M or ' }[name] || '') + 'Alt+' + (i + 1);
    buttons[name] = h('button', attrs, label);
    nav.appendChild(buttons[name]);
  });
  nav.addEventListener('click', (e) => { const b = e.target.closest('[data-tab]'); if (!b) return; setTab(b.dataset.tab); if (e.detail > 0) b.blur(); });       // clicked, not keyed: the arrows belong to FLY and to the mapping
  nav.addEventListener('keydown', (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    let i = NAMES.indexOf(cur);
    if (step) i = (i + step + NAMES.length) % NAMES.length;
    else if (e.key === 'Home') i = 0;
    else if (e.key === 'End') i = NAMES.length - 1;
    else return;
    if (e.ctrlKey || e.altKey || e.metaKey || flyOn()) return;
    e.preventDefault(); e.stopPropagation();
    setTab(NAMES[i]);
    buttons[NAMES[i]].focus();
  });
  // the keys G and M (timeline_view.js) change the view by themselves: the tab follows
  on('view', (view) => { if (ready && TABS.find((t) => t[0] === cur)[2] !== view) setTab(view === 'grid' ? 'stage' : view); });
  on('tab', (what) => {
    if (ready && what === 'ast') { setTab('ai'); return; }
    if (ready && !['stage', 'timeline', 'library'].includes(cur)) setTab('library');
  });       // "show the Effects tab" from a page without the browser
  window.addEventListener('hashchange', () => { const n = fromHash() || (window.location.hash.length < 2 ? 'stage' : null); if (n) setTab(n, 'none'); });
}

// After every region exists: open the tab of the address, or the last one.
export function startTabs() {
  const want = fromHash() || (NAMES.includes(store()) ? store() : 'stage');
  cur = 'stage';
  paint();
  ready = true;
  const had = fromHash();
  if (want !== 'stage') setTab(want, had ? 'none' : 'replace');
  else if (!had) { try { window.history.replaceState(null, '', window.location.pathname + window.location.search + '#stage'); } catch { /* a frame that may not */ } }      // so that Back comes to it
}

// Alt+1 to Alt+8. By the key's place, since Alt changes the letter on some keyboards.
export function tabKey(e) {
  if (!e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return false;
  const m = /^Digit([1-9])$/.exec(e.code || '');
  if (!m || Number(m[1]) > NAMES.length) return false;
  setTab(NAMES[Number(m[1]) - 1]);
  return true;
}
