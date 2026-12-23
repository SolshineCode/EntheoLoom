// The Layer panel: the selected layer's settings, selection and effects.
import { h, btn, makeSelect, bind, livePanel, append, isDirty } from './ui.js';
import { cmd, sender, newGesture } from './api.js';
import { S, LISTS, TRANSITION_LABEL, paramInfo, on, isFxLayer, layerView } from './state.js';
import { adjTag, liveOnly } from './adjust.js';
import { confirmDialog } from './dialog.js';
import { askRemoveLayer, moveLayer } from './actions.js';
import { makeControl, plainSlider } from './control.js';
import { effectList, effectsSig, selectionBlock } from './fxlist.js';
import { layerOptions, keyBox } from './layer_opts.js';
import { blendPicker } from './blend_pick.js';

// The transition and the selection are folded away until wanted (the summary line still says what they are set to); a fold the
// person opened stays open while the page is open.
const folds = { transition: false, selection: false };
function fold(key, title, uiAttrs, summary, kids) {
  const sum = h('span', { class: 'foldsum' });
  const d = h('details', { class: 'fold', 'data-fold': key }, h('summary', uiAttrs, h('span', { class: 'sub', text: title }), sum), kids);
  d.open = folds[key];
  d.addEventListener('toggle', () => { folds[key] = d.open; });
  bind(d, () => { const t = summary(); if (sum.textContent !== t) sum.textContent = t; });
  return d;
}
const beatsWord = (b) => { const v = Math.round(Number(b) * 100) / 100; return v + (v === 1 ? ' beat' : ' beats'); };

const notes = new Set();      // refreshers of the notes in the panel that is on screen (they follow the live packet)

export function initLayerPanel(root) {
  const update = livePanel(root, (comp) => {
    const i = S.sel.layer, l = layerView(i);
    return !l ? 'none' : [i, comp.layers.length, l.uid, l.selection.kind, l.fx_layer ? 'fx' : '', effectsSig(l.effects), S.meta ? 1 : 0, S.fxClip ? S.fxClip.label : '', S.adjust.next ? 'N' : 'L'].join('|');
  }, (el, comp) => {
    const i = S.sel.layer, l = layerView(i);
    el.dataset.owner = l ? 'layer' + l.uid : '';
    if (!l) { el.appendChild(h('p', { class: 'dim', text: 'No layer selected.' })); return; }
    const head = h('h2', { class: 'ph layer' });
    bind(head, (c) => { const L = (c || S.comp).layers[i]; if (L) head.replaceChildren(adjTag(), 'Layer ' + (i + 1) + ' · ' + L.name); });
    const name = h('input', { type: 'text', class: 'txt', maxlength: 48, 'aria-label': 'Layer name' });
    bind(name, (c) => { const L = (c || S.comp).layers[i]; if (L && document.activeElement !== name && !isDirty(name)) name.value = L.name; });
    name.addEventListener('change', () => { if (name.value.trim()) cmd({ cmd: 'layer_set', layer: i, name: name.value.trim() }); });
    liveOnly(name, 'a layer name is always changed on LIVE');

    const n = comp.layers.length;
    const moves = h('div', { class: 'row-inline layer-actions' },
      liveOnly(btn('Up', () => moveLayer(i, i + 1), '', { 'aria-label': 'Move layer up', disabled: i >= n - 1, title: 'Move this layer one place up, so it draws over the layer below' }), 'moving a layer changes the structure'),
      liveOnly(btn('Down', () => moveLayer(i, i - 1), '', { 'aria-label': 'Move layer down', disabled: i <= 0, title: 'Move this layer one place down' }), 'moving a layer changes the structure'),
      liveOnly(btn('Remove layer', () => askRemoveLayer(i), 'danger', { disabled: n <= 1, title: 'Delete this layer and its clips. Asks first, Ctrl+Z brings it back' }), 'removing a layer changes the structure'));
    const fxBox = h('input', { type: 'checkbox', 'aria-label': 'Effect layer (affects everything below)' });
    const hasClips = () => S.comp.decks.some((d) => Object.keys(d.slots).some((k) => Number(k.split(':')[0]) === i));
    fxBox.addEventListener('change', () => {
      const want = fxBox.checked;
      fxBox.checked = isFxLayer(i);
      if (want && hasClips()) {
        confirmDialog({ title: 'Make layer ' + (i + 1) + ' an effect layer?', ok: 'Make effect layer', danger: false,
          lines: ['Its clips stop playing and its row in the grid becomes inert.', 'The clips stay in the show and come back if you switch this off.'],
          onOk: () => cmd({ cmd: 'layer_set', layer: i, fx_layer: true }) });
      } else cmd({ cmd: 'layer_set', layer: i, fx_layer: want });
    });
    const fxToggle = h('label', { class: 'fld inline fxtoggle' }, fxBox, h('span', { class: 'clabel', text: 'Effect layer (affects everything below)' }));
    fxBox.title = 'Effect layer: its effects change everything below it and its grid row holds no clips.';
    liveOnly(fxBox, 'an effect layer is always switched on LIVE');
    const fxNote = h('p', { class: 'fxnote', hidden: true, text: 'Effect layer: its effects change everything below it, and its grid row has no clips to play. Switch the effect layer setting off to use it for clips again.' });
    const emptyNote = h('p', { class: 'dim emptynote', hidden: true, text: 'This layer has no clips in this deck. Tap a loop in the Library to fill a cell, or make it an effect layer.' });
    const refreshNotes = () => {
      const fx = isFxLayer(i);
      fxBox.checked = fx;
      fxNote.hidden = !fx;
      const has = Object.keys((S.comp.decks[S.comp.deck] || { slots: {} }).slots).some((k) => Number(k.split(':')[0]) === i);
      emptyNote.hidden = fx || has || S.comp.layers[i].effects.length > 0;
    };
    notes.clear();
    notes.add(refreshNotes);
    bind(fxNote, refreshNotes);
    const blends = ((S.meta && S.meta.blends) || ['add']).map((b) => [b, b[0].toUpperCase() + b.slice(1)]);
    const blend = makeSelect(blends, l.blend, (v) => cmd({ cmd: 'layer_set', layer: i, blend: v }));
    bind(blend.el, () => { const L = layerView(i); if (L) blend.set(L.blend); });
    const side = makeSelect(LISTS.sides, l.side, (v) => cmd({ cmd: 'layer_set', layer: i, side: v }));
    bind(side.el, () => { const L = layerView(i); if (L) side.set(L.side); });
    liveOnly(side.el, 'the crossfader side is always changed on LIVE');

    // transition: kind, beats, softness, centre. Sent as one object, latest wins while dragging.
    const tr = () => Object.assign({}, layerView(i).transition);
    let local = tr(), editAt = -1e9;
    const sendTr = (patch, g) => { editAt = performance.now(); local = Object.assign(local, patch); sender.sendCoalesced('tr:' + i, { cmd: 'layer_set', layer: i, transition: Object.assign({}, local), g }); };
    const kinds = ((S.meta && S.meta.transitions) || LISTS.transitions).map((k) => [k, TRANSITION_LABEL[k] || k]);
    const kind = makeSelect(kinds, local.kind, (v) => { local = tr(); sendTr(v === 'blocks' && local.beats < 4 ? { kind: v, beats: 8 } : { kind: v }); });
    const sliders = [
      ['beats', 'Length (beats)', 0, 64, (v) => v.toFixed(2)],
      ['soft', 'Softness', 0, 1, (v) => v.toFixed(2)],
      ['x', 'Centre across', -1, 1, (v) => v.toFixed(2)],
      ['y', 'Centre up', -1, 1, (v) => v.toFixed(2)],
    ].map(([k, label, lo, hi, format]) => {
      const s = plainSlider({ label, lo, hi, value: local[k], format, onInput: (v, g) => sendTr({ [k]: v }, g) });
      bind(s.el, () => { const L = layerView(i); if (L) { s.set(L.transition[k]); } });
      return s;
    });
    // the brick wall's own choices
    const back = btn('Backwards', () => sendTr({ back: !local.back }, newGesture()), 'small', { title: 'Play it the other way round: the blocks fly together from outside, and leave one by one.' });
    const secs = btn('In seconds', () => sendTr({ unit: local.unit === 'seconds' ? 'beats' : 'seconds' }, newGesture()), 'small', { title: 'Count the length in seconds instead of beats.' });
    const secLen = plainSlider({ label: 'Length (seconds)', lo: 0, hi: 60, value: local.seconds || 1, format: (v) => v.toFixed(1), onInput: (v, g) => sendTr({ seconds: v }, g) });
    const wallBox = h('div', { 'data-ui': 'layerpanel.brick_wall' }, h('div', { class: 'row-inline' }, back, secs), secLen.el,
      h('p', { class: 'dim hint', text: 'Blocks cover the old scene one by one, a shape pushes out if one is chosen, then the wall breaks open and the next scene is behind it. Its look: Mapping, Room look, BLOCKS. The centre counts when no shape is chosen. In beats, it breaks open exactly halfway. On measured walls only the projector shows the wall: the preview and recordings show a short fade.' }));
    bind(wallBox, () => { const L = layerView(i); if (!L) return; const t = performance.now() - editAt > 800 ? L.transition : local; wallBox.hidden = t.kind !== 'blocks';
      for (const [b, on] of [[back, !!t.back], [secs, t.unit === 'seconds']]) { b.classList.toggle('on', on); b.setAttribute('aria-pressed', String(on)); }
      secLen.el.hidden = t.unit !== 'seconds'; secLen.set(t.seconds || 1); });
    wallBox.hidden = local.kind !== 'blocks';
    // a structure that predates a local edit must not put the old values back into the next command
    bind(kind.el, () => { const L = layerView(i); if (L) { if (performance.now() - editAt > 800) local = Object.assign({}, L.transition); kind.set(L.transition.kind); } });

    append(el, head, moves, fxToggle, fxNote, emptyNote,
      h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Name' }), name),
      h('div', { class: 'two' },
        h('label', { class: 'fld', 'data-ui': 'layerpanel.blend' }, h('span', { class: 'clabel', text: 'Blend' }), blendPicker(blend.el, i)),
        h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Crossfader side' }), side.el)),
      makeControl({ path: 'layer/' + i + '/opacity', label: 'Opacity', p: paramInfo('layer', 'opacity'), 'data-ui': 'layerpanel.opacity' }).el,
      keyBox(i),
      fold('transition', 'TRANSITION INTO THIS LAYER', { 'data-ui': 'layerpanel.transition' }, () => {
        const t = (layerView(i) || l).transition || {};
        return (TRANSITION_LABEL[t.kind] || t.kind || '') + (t.kind === 'cut' ? '' : ' ' + beatsWord(t.beats));
      }, [h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Style' }), kind.el),
        h('div', { class: 'ctlgrid' }, sliders.map((s) => s.el)), wallBox]),
      fold('selection', 'LAYER SELECTION (CUTS OUT PART OF THE LAYER)', { 'data-ui': 'layerpanel.selection' }, () => {
        const k = (layerView(i) || l).selection.kind, def = S.meta && S.meta.selections && S.meta.selections[k];
        return (def && def.label) || k;
      }, [selectionBlock(l.selection.kind, 'layer/' + i, (k) => cmd({ cmd: 'layer_select', layer: i, kind: k }))]),
      layerOptions(i),
      h('div', { class: 'sub', 'data-ui': 'layerpanel.effects', text: 'LAYER EFFECTS' }),
      effectList('layer/' + i, l.effects));
  });
  on('live', () => { if (S.comp) for (const f of notes) { try { f(); } catch { notes.delete(f); } } });
  const go = () => { if (S.comp && S.meta) update(S.comp); };
  on('structure', go); on('selection', go); on('meta', go); on('adjust', go);
  return go;
}
