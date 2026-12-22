// The effect list, shared by the Layer panel and the Clip panel.
import { h, btn, makeSelect, bind, tapOnce } from './ui.js';
import { cmd } from './api.js';
import { S, emit } from './state.js';
import { copyFx, pasteFx } from './clipboard.js';
import { makeControl } from './control.js';
import { openFxSheet, mixFirst } from './fx_pick.js';
import { depthNote } from './depth_note.js';
import { isfNote } from './isf_list.js';

export const pretty = (n) => { const s = n.replace(/_/g, ' '); return s[0].toUpperCase() + s.slice(1); };

export function selectionBlock(kind, prefix, onKind) {
  const sels = (S.meta && S.meta.selections) || {};
  const opts = Object.entries(sels).filter(([k]) => !(k === 'depth' && prefix.startsWith('comp/'))).map(([k, v]) => [k, v.label || k]);     // the output chain has no clip, so no depth map
  const wrap = h('div', { class: 'selblock' });
  wrap.appendChild(h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Applies to' }), makeSelect(opts.length ? opts : [['all', 'Whole picture']], kind, onKind).el));
  const def = sels[kind];
  if (def && def.params.length) wrap.appendChild(h('div', { class: 'ctlgrid' }, def.params.map((p) => makeControl({ path: prefix + '/sel/' + p.name, label: pretty(p.name), p, compact: true }).el)));
  if (kind === 'depth') wrap.appendChild(depthNote(prefix));
  return wrap;
}

// target: "layer/2" or "clip/0/2/5". effects: that owner's effects array from the structure.
export function effectList(target, effects) {
  const reg = (S.meta && S.meta.effects) || {};
  const list = h('div', { class: 'fxlist' });
  effects.forEach((fx, j) => {
    const def = reg[fx.type] || { label: fx.type, params: [] };
    const prefix = target + '/fx/' + j;
    const on = h('button', { type: 'button', class: 'btn toggle' + (fx.enabled ? ' on' : ''), 'aria-pressed': String(!!fx.enabled), text: fx.enabled ? 'On' : 'Off', 'aria-label': 'Switch ' + def.label,
      onclick: () => cmd({ cmd: 'fx_set', target, index: j, enabled: !fx.enabled }) });
    list.appendChild(h('div', { class: 'fx' + (fx.enabled ? '' : ' off') },
      h('div', { class: 'fx-head' }, on, h('strong', { class: 'fx-name', text: def.label }),
        btn('Copy', () => copyFx(target, j, def.label), '', { 'aria-label': 'Copy effect', title: 'Copy this effect with its settings, selection and sound, then paste it on another layer or clip' }),
        btn('Up', () => cmd({ cmd: 'fx_move', target, index: j, to: j - 1 }), '', { disabled: j === 0, 'aria-label': 'Move up' }),
        btn('Down', () => cmd({ cmd: 'fx_move', target, index: j, to: j + 1 }), '', { disabled: j === effects.length - 1, 'aria-label': 'Move down' }),
        btn('Remove', tapOnce(() => cmd({ cmd: 'fx_remove', target, index: j })), 'danger')),
      fx.type.startsWith('isf_') ? isfNote(fx.type) : null,
      h('div', { class: 'ctlgrid' }, mixFirst(def.params).map((p) => makeControl({ path: prefix + '/' + p.name, label: pretty(p.name), p, compact: true }).el)),
      selectionBlock(fx.selection ? fx.selection.kind : 'all', prefix, (kind) => cmd({ cmd: 'fx_select', target, index: j, kind }))));
  });
  if (!effects.length) {
    list.appendChild(h('div', { class: 'empty-note' },
      h('span', { text: target === 'comp' ? 'The output has no effects: press Add effect.' : 'This ' + (target.startsWith('layer') ? 'layer' : 'clip') + ' has no effects: pick one in the Effects tab.' }),
      target === 'comp' ? null : btn('Open Effects tab', () => emit('tab', 'fx'), '', { title: 'Show the list of effects in the browser' })));
  }
  const opts = Object.entries(reg).map(([k, v]) => [k, v.label || k]);
  const limit = (S.meta && S.meta.limits && S.meta.limits.effects) || 8;
  const paste = btn('Paste effect', () => pasteFx(target), '', { 'aria-label': 'Paste effect' });
  bind(paste, () => {
    paste.disabled = !S.fxClip || effects.length >= limit;
    paste.title = S.fxClip ? 'Paste the copied effect "' + S.fxClip.label + '" here, with its settings' : 'Nothing copied yet: press Copy on an effect first';
  });
  const add = h('div', { class: 'fx-add' }, btn('Add effect', (e) => openFxSheet(e.currentTarget, target), 'primary', { disabled: effects.length >= limit || !opts.length, title: 'Add an effect: opens the list of effects, grouped and searchable.' }), paste);
  const box = h('div', { class: 'fxbox' }, list, add);
  box.addEventListener('dragover', (e) => { if (e.dataTransfer && [...e.dataTransfer.types].includes('text/x-stage-fx')) { e.preventDefault(); box.classList.add('drop'); } });
  box.addEventListener('dragleave', () => box.classList.remove('drop'));
  box.addEventListener('drop', (e) => {
    box.classList.remove('drop');
    const t = e.dataTransfer && e.dataTransfer.getData('text/x-stage-fx');
    if (t) { e.preventDefault(); cmd({ cmd: 'fx_add', target, type: t }); }
  });
  return box;
}

export const effectsSig = (effects) => effects.map((e) => e.type + (e.enabled ? '1' : '0') + (e.selection ? e.selection.kind : '')).join(',');
