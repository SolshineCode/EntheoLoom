// The Clip panel: the selected clip's settings, controls, onset actions and effects.
import { h, btn, makeSelect, bind, livePanel, clone, append, plural, isDirty, tapOnce } from './ui.js';
import { cmd } from './api.js';
import { S, LISTS, paramList, viewCell, viewSlot, on } from './state.js';
import { adjTag } from './adjust.js';
import { motionSection, motionOf } from './motion.js';
import { makeControl } from './control.js';
import { effectList, effectsSig } from './fxlist.js';
import { thumbInto, tint } from './thumbs.js';
import { playbackGroup } from './clip_opts.js';
import { genSection, isGenId, isModelId } from './gen_list.js';

const ON_WORD = { kick: 'kick', snare: 'snare', hat: 'hat', onset: 'hit', beat: 'beat', bar: 'bar' };
const round2 = (n) => Math.round(n * 100) / 100;
// "On every kick: jump ahead 1 beat". The same words the editor's fields below it set.
export function actionSentence(a) {
  let what;
  if (a.do === 'jump') what = 'jump ' + (a.beats < 0 ? 'back ' : 'ahead ') + plural(round2(Math.abs(a.beats)), 'beat');
  else if (a.do === 'restart') what = 'restart the clip';
  else if (a.do === 'reverse') what = 'reverse the direction';
  else what = 'jump to a random spot';
  const odds = a.chance < 1 ? ' (' + Math.round(a.chance * 100) + '% of the time)' : '';
  return 'On every ' + (ON_WORD[a.on] || a.on) + ': ' + what + odds;
}

const LABELS = { speed: 'Speed', scrub: 'Playhead', opacity: 'Opacity', scale: 'Size', x: 'Across', y: 'Up', rotate: 'Turn' };

export function initClipPanel(root) {
  const update = livePanel(root, () => {
    const c = viewCell(), s = viewSlot();
    return !c ? 'none' : !s ? 'empty:' + c.join(',') + (S.adjust.next ? 'N' : 'L') : [c.join(','), s.clip.id, effectsSig(s.effects), JSON.stringify(s.actions), S.meta ? 1 : 0, S.adjust.next ? 'N' : 'L', motionOf(s)].join('|');
  }, (el) => {
    const c = viewCell(), s = viewSlot();
    el.dataset.owner = c && s ? 'clip' + c.join(',') + '|' + s.clip.id : '';       // whose fields these are (ui.js keeps typed text only for the same owner)
    if (!c) { el.appendChild(h('h2', { class: 'ph', text: 'Clip' })); el.appendChild(h('p', { class: 'dim empty-note', text: 'Tap a clip to see its controls here.' })); return; }
    const [d, l, col] = c;
    if (!s) {
      el.appendChild(h('h2', { class: 'ph' }, adjTag(), 'Empty cell'));
      el.appendChild(h('p', { class: 'dim', text: 'Layer ' + (l + 1) + ', column ' + (col + 1) + '. Drag a loop here from the Library, or tap a loop in the Library to fill it.' }));
      return;
    }
    const target = 'clip/' + d + '/' + l + '/' + col;
    const opts = (extra) => Object.assign({ cmd: 'slot_opts', deck: d, layer: l, column: col }, extra);
    const head = h('h2', { class: 'ph clip' });
    bind(head, () => { const x = viewSlot(); if (x) head.replaceChildren(adjTag(), 'Clip · ' + x.name); });
    const name = h('input', { type: 'text', class: 'txt', maxlength: 48, 'aria-label': 'Clip name' });
    bind(name, () => { const x = viewSlot(); if (x && document.activeElement !== name && !isDirty(name)) name.value = x.name; });
    name.addEventListener('change', () => { if (name.value.trim()) cmd(opts({ name: name.value.trim() })); });
    const img = h('img', { class: 'thumb', alt: '' });
    img.style.background = tint(s.clip.id);
    const gen = isGenId(s.clip.id) || isModelId(s.clip.id);      // no file thumbnail for these
    if (!gen) thumbInto(img, s.clip.id);
    const sync = makeSelect(LISTS.syncs, s.sync, (v) => cmd(opts({ sync: v })));
    bind(sync.el, () => { const x = viewSlot(); if (x) sync.set(x.sync); });
    const dir = makeSelect(LISTS.directions, s.direction, (v) => cmd(opts({ direction: v })));
    bind(dir.el, () => { const x = viewSlot(); if (x) dir.set(x.direction); });

    const actions = clone(s.actions);
    const send = () => cmd(opts({ actions: clone(actions) }));
    const rows = actions.map((a, k) => {
      const num = (key, lo, hi, step, label, scale, off) => {
        const i = h('input', { type: 'number', class: 'num', min: lo * scale, max: hi * scale, step, 'aria-label': label, value: round2(a[key] * scale), disabled: !!off });
        i.addEventListener('change', () => { const v = Number(i.value); if (i.value.trim() !== '' && Number.isFinite(v)) { a[key] = Math.min(hi, Math.max(lo, v / scale)); send(); } });
        return h('label', { class: 'fld small' }, h('span', { class: 'clabel', text: label }), i);
      };
      const pick = (label, list, cur, key) => {
        const sel = makeSelect(list, cur, (v) => { a[key] = v; send(); });
        sel.el.setAttribute('aria-label', label);
        return h('label', { class: 'fld small' }, h('span', { class: 'clabel', text: label }), sel.el);
      };
      return h('div', { class: 'action' },
        h('p', { class: 'action-sum', text: actionSentence(a) }),
        pick('When', LISTS.actionOn, a.on, 'on'), pick('Do', LISTS.actionDo, a.do, 'do'),
        num('beats', -64, 64, 0.25, 'Beats', 1, a.do !== 'jump'), num('chance', 0, 1, 5, 'Chance %', 100, false),
        btn('Remove', tapOnce(() => { actions.splice(k, 1); send(); }), 'danger', { 'aria-label': 'Remove action ' + (k + 1), title: 'Remove this action' }));
    });
    const image = s.clip.frames === 1;         // a still picture: one frame, so a playhead, sync and direction mean nothing
    const maxActions = (S.meta && S.meta.limits && S.meta.limits.actions) || 8;

    append(el, head,
      h('div', { class: 'cliptop' }, img, h('div', { class: 'grow' },
        h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Name' }), name),
        isModelId(s.clip.id) ? h('p', { class: 'imgnote', text: '3D model: drawn live from its .glb file. How it turns and looks is under 3D MODEL below.' })
          : gen ? h('p', { class: 'imgnote', text: 'Generator: a picture made live, with no file. Its own controls are under GENERATOR below.' })
          : image ? h('p', { class: 'imgnote', text: 'Image: one still picture, so it has no playhead, sync or direction.' })
          : h('p', { class: 'dim', text: s.clip.beats + ' beats · ' + s.clip.frames + ' frames' }))),
      image ? null : h('div', { class: 'two' },
        h('label', { class: 'fld', 'data-ui': 'clippanel.sync' }, h('span', { class: 'clabel', text: 'Sync' }), sync.el),
        h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Direction' }), dir.el)),
      h('div', { class: 'ctlgrid' }, paramList('clip').filter((p) => !(image && (p.name === 'scrub' || p.name === 'speed')))
        .map((p) => makeControl({ path: target + '/' + p.name, label: LABELS[p.name] || p.name, p }).el)),
      genSection(target, s),
      playbackGroup(c, s),
      motionSection(target, s, c),
      image ? null : h('div', { class: 'sub', 'data-ui': 'clippanel.actions', text: 'ON A HIT' }),
      image ? null : rows,
      image || actions.length ? null : h('p', { class: 'dim actions-empty', text: 'No actions yet. An action makes the playhead react to the music, for example: On every kick: jump ahead 1 beat.' }),
      image ? null : btn('Add action', () => { actions.push({ on: 'kick', do: 'jump', beats: 1, chance: 1 }); send(); }, '', { disabled: actions.length >= maxActions, title: 'Add a rule that moves the playhead when the music hits' }),
      h('div', { class: 'sub', 'data-ui': 'clippanel.effects', text: 'CLIP EFFECTS' }),
      effectList(target, s.effects));
  });
  const go = () => { if (S.comp && S.meta) update(S.comp); };
  on('structure', go); on('selection', go); on('meta', go); on('adjust', go); on('live', go);
}
