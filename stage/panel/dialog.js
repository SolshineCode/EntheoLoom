// In-page dialogs (never window.confirm or window.prompt, which block the whole page and the show with it).
// confirmDialog: a question with what will be lost. textDialog: one text field. One dialog at a time.
import { h, btn } from './ui.js';

let overlay = null, back = null;

export const dialogOpen = () => !!overlay;
export function closeDialog() {
  if (!overlay) return;
  overlay.remove();
  overlay = null;
  if (back && back.isConnected) { try { back.focus(); } catch { /* gone */ } }
  back = null;
}

const FOCUSABLE = 'button:not([disabled]), input:not([disabled]), select:not([disabled])';

function open({ title, lines, field, ok, danger }, onOk) {
  closeDialog();
  back = document.activeElement;
  let input = null;
  const err = h('p', { class: 'dlg-err', role: 'alert', hidden: true });
  const go = () => {
    let value = null;
    if (input) {
      value = input.value.trim();
      if (!value) { err.textContent = 'Type a name first.'; err.hidden = false; input.focus(); return; }
    }
    closeDialog();
    onOk(value);
  };
  const okBtn = btn(ok, go, danger ? 'primary danger' : 'primary', { 'data-ok': '1' });
  const cancel = btn('Cancel', closeDialog, '', { 'data-cancel': '1' });
  const body = h('div', { class: 'dlg', role: 'dialog', 'aria-modal': 'true', 'aria-label': title },
    h('h2', { text: title }),
    (lines || []).map((t) => h('p', { class: 'dlg-line', text: t })));
  if (field) {
    input = h('input', { type: 'text', class: 'txt', maxlength: field.maxlength || 48, 'aria-label': field.label, value: field.value || '' });
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); go(); } });
    body.append(h('label', { class: 'fld' }, h('span', { class: 'clabel', text: field.label }), input), err);
  }
  body.append(h('div', { class: 'row-inline dlg-btns' }, cancel, okBtn));
  overlay = h('div', { class: 'dlg-overlay' }, body);
  overlay.addEventListener('pointerdown', (e) => { if (e.target === overlay) closeDialog(); });
  overlay.addEventListener('keydown', (e) => {
    if (e.key !== 'Tab') return;
    const items = [...body.querySelectorAll(FOCUSABLE)];
    if (!items.length) return;
    const first = items[0], last = items[items.length - 1];
    if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
  });
  document.body.appendChild(overlay);
  // a question that destroys something starts on Cancel, so a stray Enter cannot confirm it
  (input || (danger ? cancel : okBtn)).focus();
  if (input) input.select();
}

// confirmDialog({title, lines: [text], ok: 'Remove layer', danger: true, onOk})
export function confirmDialog({ title, lines, ok, danger = true, onOk }) {
  open({ title, lines, ok, danger }, () => onOk());
}

// textDialog({title, lines, label, value, ok, maxlength, onOk(text)})
export function textDialog({ title, lines, label, value, ok, maxlength, onOk }) {
  open({ title, lines, field: { label, value, maxlength }, ok, danger: false }, onOk);
}
