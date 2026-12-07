// ADJUST: LIVE | NEXT. One switch in the middle bar (and the Tab key), the badge with the pending count, Discard and Apply now,
// the LIVE / NEXT word in panel headers, and the controls that only work on LIVE (disabled on NEXT with a reason).
import { h } from './ui.js';
import { cmd } from './api.js';
import { S, on, setAdjust, viewCell, sameCellAs, select } from './state.js';
import { retitle } from './help.js';

export const flipAdjust = () => setAdjust(!S.adjust.next);

// The word in a panel header. The panels rebuild when the switch moves, so a plain span is enough.
export function adjTag() {
  return h('span', { class: 'adjtag', text: S.adjust.next ? 'NEXT' : 'LIVE', title: S.adjust.next
    ? 'ADJUST is NEXT: edits here change only the preview, until you press GO.' : 'ADJUST is LIVE: edits here change the output at once.' });
}

// A control that the back end refuses on NEXT (a layer's name, bypass, solo and side, adding, removing and moving layers and
// columns, replacing a playing clip): disabled on NEXT, with the reason in its tooltip.
function paint(el) {
  const on = el.dataset.liveOnlyOn === '1';
  if (S.adjust.next) {
    if (!on) { el.dataset.liveOnlyOn = '1'; el.dataset.baseTitle = el.getAttribute('title') || ''; el.dataset.wasDisabled = el.disabled ? '1' : '0'; }
    if ('disabled' in el) el.disabled = true; else el.setAttribute('aria-disabled', 'true');
    el.title = 'Only on LIVE: ' + el.dataset.liveOnly + '. Switch ADJUST to LIVE first.' + (el.dataset.baseTitle ? ' ' + el.dataset.baseTitle : '');
    el.classList.add('live-only-off');
  } else if (on) {
    delete el.dataset.liveOnlyOn;
    if ('disabled' in el) el.disabled = el.dataset.wasDisabled === '1'; else el.removeAttribute('aria-disabled');
    delete el.dataset.wasDisabled;
    if (el.dataset.baseTitle) el.title = el.dataset.baseTitle; else retitle(el);
    delete el.dataset.baseTitle;
    el.classList.remove('live-only-off');
  }
}
export function liveOnly(el, why) {
  el.dataset.liveOnly = why;
  paint(el);
  return el;
}
const repaint = () => { for (const el of document.querySelectorAll('[data-live-only]')) paint(el); };

export function initAdjust(midbar) {
  const mode = (next, label, tip, aria) => h('button', { type: 'button', class: 'btn adj-mode', text: label, 'data-adjust': next, 'aria-pressed': 'false', 'aria-label': aria, title: tip });
  const live = mode('live', 'LIVE', 'ADJUST LIVE: edits change the output at once. Master, BLACKOUT, the crossfader, tempo, GO and CANCEL are always live.', 'Adjust the output side');
  const nxt = mode('next', 'NEXT', 'ADJUST NEXT: edits change only the preview, until you press GO. Master, BLACKOUT, the crossfader, tempo, GO and CANCEL are always live.', 'Adjust the cued side (preview)');
  live.dataset.hotkey = 'Tab';
  nxt.dataset.hotkey = 'Tab';
  const badge = h('span', { class: 'adj-badge', hidden: true, title: 'Changes waiting in NEXT. They go live with the next GO.' });
  const discard = h('button', { type: 'button', class: 'btn adj-act', text: 'Discard', 'data-act': 'discard', hidden: true, title: 'Throw away the changes waiting in NEXT. The cue stays.' });
  const commit = h('button', { type: 'button', class: 'btn adj-act', text: 'Apply now', 'data-act': 'commit', hidden: true, title: 'Make the changes waiting in NEXT live right now, without launching anything.' });
  const el = h('div', { id: 'adjust', class: 'adjust', role: 'group', 'aria-label': 'Adjust target', 'data-ui': 'adjust', title: 'ADJUST: choose whether edits change what is live or only what is cued (the preview). The Tab key flips it.' },
    h('span', { class: 'clabel', text: 'ADJUST' }), live, nxt, badge, h('span', { class: 'adj-pending' }, discard, commit));
  const anchor = midbar.querySelector('.faders');
  if (anchor) midbar.insertBefore(el, anchor); else midbar.appendChild(el);

  el.addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    if (b.dataset.adjust) setAdjust(b.dataset.adjust === 'next');
    else if (b.dataset.act === 'discard') cmd({ cmd: 'adjust_discard' });
    else if (b.dataset.act === 'commit') cmd({ cmd: 'adjust_commit', unit: 'now' });
  });

  const paintSwitch = () => {
    live.setAttribute('aria-pressed', String(!S.adjust.next));
    nxt.setAttribute('aria-pressed', String(S.adjust.next));
    live.classList.toggle('on', !S.adjust.next);
    nxt.classList.toggle('on', S.adjust.next);
    const n = S.pending;
    const t = String(n);
    if (badge.textContent !== t) badge.textContent = t;
    badge.title = n + (n === 1 ? ' change waits' : ' changes wait') + ' in NEXT. They go live with the next GO.';
    badge.hidden = discard.hidden = commit.hidden = !(n > 0);
  };
  document.body.classList.add('adj-live');
  paintSwitch();

  let followed = '';
  on('live', () => {
    paintSwitch();
    // In NEXT the Clip panel shows the cued clip of the selected layer. Selecting that cell too makes the live packet carry its
    // values (it only lists the selected clip's controls), unless the person has just picked something.
    if (!S.adjust.next || !S.comp) return;
    const v = viewCell();
    if (!v || sameCellAs(v, S.sel.cell) || performance.now() - S.selAt < 1500) return;
    const key = v.join(',') + '@' + S.sel.layer;
    if (key === followed) return;
    followed = key;
    select(S.sel.layer, v);
  });
  on('adjust', () => { followed = ''; paintSwitch(); repaint(); });
  on('structure', repaint);
  on('selection', repaint);
  on('edit', repaint);
}
