// A way for other modules to add to the Sound sheet (the driver editor) without editing it: the sheet is a node
// added to the page, and the control it was opened from is the one whose Sound button was pressed last.
let lastPath = null;

document.addEventListener('click', (e) => {
  const b = e.target && e.target.closest ? e.target.closest('.btn.sound') : null;
  const c = b ? b.closest('[data-path]') : null;
  if (c) lastPath = c.dataset.path;
}, true);

const hooks = [];
// fn(overlay, path) runs each time a Sound sheet opens. `path` is the control path, or null when it is not known.
export function onSoundSheet(fn) { hooks.push(fn); }

new MutationObserver((list) => {
  for (const m of list) {
    for (const n of m.addedNodes) {
      if (!(n instanceof Element) || !n.classList.contains('drv-overlay')) continue;
      for (const fn of hooks) { try { fn(n, lastPath); } catch (err) { console.warn('sound sheet hook', err); } }
    }
  }
}).observe(document.body, { childList: true });
