// Renaming a layer or a deck in place. The edit lives in S.edit (not in the DOM), so a panel that rebuilds while the
// person is typing puts the same text back and the focus with it.
import { h, isRebuilding } from './ui.js';
import { S, emit } from './state.js';

export function beginEdit(kind, id, text) { S.edit = { kind, id, text, orig: text, fresh: true }; emit('edit'); }
export function cancelEdit() { if (S.edit) { S.edit = null; emit('edit'); } }
export const editKey = () => (S.edit ? S.edit.kind + ':' + S.edit.id : '');

// The input that replaces a name while it is edited, or null when this name is not the one being edited.
export function editInput(kind, id, label) {
  const e = S.edit;
  if (!e || e.kind !== kind || e.id !== id) return null;
  const el = h('input', { type: 'text', class: 'txt inedit', maxlength: 48, 'aria-label': label, value: e.text });
  const fresh = e.fresh;
  e.fresh = false;
  queueMicrotask(() => {
    if (!el.isConnected) return;
    el.focus();
    if (fresh) el.select(); else el.setSelectionRange(el.value.length, el.value.length);
  });
  return el;
}

// Delegated listeners on a region that may hold such inputs: typing, Enter, Escape, and leaving the field.
// commit(kind, id, text) runs for a changed, non-empty name.
export function wireEdit(root, commit) {
  const mine = (t) => !!(t && t.classList && t.classList.contains('inedit') && S.edit && root.contains(t));
  const finish = (ok) => {
    const ed = S.edit;
    if (!ed) return;
    S.edit = null;
    const text = ed.text.trim();
    if (ok && text && text !== ed.orig) commit(ed.kind, ed.id, text);
    emit('edit');
  };
  root.addEventListener('input', (e) => { if (mine(e.target)) S.edit.text = e.target.value; });
  root.addEventListener('keydown', (e) => {
    if (!mine(e.target)) return;
    if (e.key === 'Enter') { e.preventDefault(); finish(true); }
    else if (e.key === 'Escape') { e.preventDefault(); finish(false); }
  });
  // leaving the field keeps what was typed; a field removed by a rebuild is not "left"
  root.addEventListener('focusout', (e) => { if (mine(e.target) && e.target.isConnected && !isRebuilding()) finish(true); });
}
