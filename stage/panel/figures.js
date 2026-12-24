// The Figures tab: figures that play with the mapped room. Left the figures and the ready-made scenes, in the middle the room (tap a
// thing in it), right the rules as sentences whose words can be tapped. The program keeps the scene (stage/play/desk.py); this file
// shows what GET /api/figures says and sends whole scenes back, so another panel, the assistant and undo all see the same.
import { h, btn, popover, closePopover, clone, debounce } from './ui.js';
import { cmd, getJson, getBlob, newGesture, sender } from './api.js';
import { S, on, emit } from './state.js';
import { textDialog, confirmDialog } from './dialog.js';
import { onTab, setTab } from './tabs.js';

const el = {};
let open = false, D = null, rev = '', busy = false, again = false;
let who = null;                  // the figure a tap in the room speaks for
let menu = null;                 // {n: the tapped thing, rule: the rule that came of it}
let word = null;                 // {rule, field}: the word of a rule that is being chosen
let errId = null, saidId = null, asked = '';                 // the sentence that was sent and not answered yet
let names = false, more = false, shot = '', models = null, sig = '';

// Every change carries a tag; what the program says about the scene counts only once it has seen the last one, or an older answer would put the old scene back for a moment.
let tag = '', tagAt = 0, tagN = 0;
function send(op, extra, key) {
  const c = Object.assign({ cmd: 'figures', op }, extra);
  if (op !== 'fire' && op !== 'key') { tagN += 1; tag = c.tag = 't' + tagN + '.' + Math.random().toString(36).slice(2, 7); tagAt = performance.now(); }
  if (key) sender.sendCoalesced(key, c); else cmd(c);
  soon();
}
const soon = () => { setTimeout(load, 60); setTimeout(load, 260); };
const pic = (kind, name) => '/static/figures/' + kind + '_' + name + '.webp';
const figure = (id) => D.scene.figures.find((f) => f.id === id);
const spec = (kind) => D.catalogue.figures.find((f) => f.kind === kind);
const rule = (id) => D.scene.rules.find((r) => r.id === id);
const things = () => (D && D.room ? D.room.things : []);
const thing = (n) => things().find((t) => t.n === n);
const kindWord = (k) => D.catalogue.kinds[k] || k;
const figName = (f) => f.name || (f.model ? f.model.replace(/_/g, ' ') : spec(f.kind).label);

function change(fn, g) {                                     // one step on the scene
  const s = clone(D.scene);
  fn(s);
  D.scene = s;
  if (g) send('set', { scene: s, g }, 'figures:' + g); else send('set', { scene: s });
}

async function load() {
  if (busy) { again = true; return; }
  busy = true;
  try {
    const d = await getJson('/api/figures?rev=' + encodeURIComponent(rev), 8000);
    if (!d.unchanged && d.scene && tag && d.tag !== tag && performance.now() - tagAt < 4000) setTimeout(load, 90);       // it has not seen my last change yet
    else if (!d.unchanged && d.scene) {
      tag = '';
      if (asked && d.scene.rules.length > (D ? D.scene.rules.length : 0)) { asked = ''; el.say.value = ''; }
      D = d; rev = d.text || rev; paint(); }
  } catch { /* the banner says it when the connection is gone */ }
  busy = false;
  if (again) { again = false; load(); }
}

// ------------------------------------------------------------------ left: figures and scenes
function card(f) {
  const mine = D.scene.figures.find((x) => x.kind === f.kind);
  const add = (at) => (f.model ? pickModel(at) : addFigure({ kind: f.kind }));
  const b = h('button', { type: 'button', class: 'figcard' + (mine ? ' used' : ''), 'data-kind': f.kind, title: f.label + ': ' + f.says + '. ' + (mine ? 'It is in the scene; tap to choose it.' : 'Tap to put it into the scene.') + (f.heavy ? ' Note: ' + f.heavy : '') },
    h('img', { src: pic('figure', f.kind), alt: '', width: 96, height: 72, loading: 'lazy' }), h('b', {}, f.label), f.heavy ? h('small', { class: 'heavy' }, 'heavy here') : null);
  b.addEventListener('click', () => { if (!mine) { add(b); return; } who = mine.id; paint(); note('Chosen: ' + figName(mine) + '. Tap a thing in the room.'); });
  return h('div', { class: 'figslot' }, b, mine ? btn('+', (e) => add(e.currentTarget), 'mini plus', { title: 'One more ' + f.label.toLowerCase(), 'aria-label': 'One more ' + f.label.toLowerCase() }) : null);
}

function addFigure(f) {
  if (D.scene.figures.length >= D.catalogue.most.figures) { note('A scene has room for ' + D.catalogue.most.figures + ' figures.'); return; }
  const ids = new Set(D.scene.figures.map((x) => x.id));
  let id = f.kind, n = 2;
  while (ids.has(id)) { id = f.kind + n; n += 1; }
  who = id;
  change((s) => s.figures.push(Object.assign({ id, size: 1, hue: (spec(f.kind).hue + 0.21 * (n - 2)) % 1, look: spec(f.kind).looks[0] }, n > 2 ? { name: (f.model ? f.model.replace(/_/g, ' ') : spec(f.kind).label) + ' ' + (n - 1) } : {}, f)));
  menu = null; word = null;
  paint();
  note('Now tap a thing in the room.');
}

async function pickModel(at) {
  const box = h('div', { class: 'menu figmodels' }, h('p', { class: 'dim' }, 'Loading the models...'));
  popover(at, box);
  try { models = (await getJson('/api/models', 8000)).models || []; } catch { models = []; }
  const rows = models.filter((m) => m && m.name).map((m) => btn(m.name.replace(/_/g, ' '), () => { closePopover(); addFigure({ kind: 'model', model: m.name }); }, '', { title: 'Put the 3D model ' + m.name + ' into the scene' }));
  box.replaceChildren(...(rows.length ? rows : [h('p', { class: 'dim' }, 'No 3D models yet. Put .glb files into the library\'s models folder.')]));
}

function sceneCard(title, sub, img, go, extra) {
  return h('div', { class: 'readyrow' }, h('button', { type: 'button', class: 'readyc', title: 'Start from “' + title + '”. Undo brings back what you had.', onclick: go },
    img ? h('img', { src: img, alt: '', width: 84, height: 53, loading: 'lazy' }) : null, h('span', {}, h('b', {}, title), h('small', {}, sub))), extra || null);
}

let gallery = '';                                            // what the row shows: built anew only when that changes, so its moving pictures run on
function paintGallery() {
  const now = JSON.stringify([D.catalogue.figures.map((f) => [f.kind, f.heavy]), D.own, D.scene.figures.map((f) => [f.id, f.kind])]);
  if (now === gallery) return;
  gallery = now;
  const ready = Object.entries(D.catalogue.ready).map(([k, r]) => sceneCard(r.name, r.rules + ' rules', pic('ready', k), () => { who = null; menu = null; word = null; send('ready', { name: k }); }));
  const own = D.own.map((n) => sceneCard(n, 'yours', null, () => { who = null; menu = null; word = null; send('load', { name: n }); },
    btn('✕', () => confirmDialog({ title: 'Delete the scene “' + n + '”?', lines: ['Cells that hold a copy of it keep it.'], ok: 'Delete', onOk: () => send('forget', { name: n }) }), 'mini', { title: 'Delete this saved scene', 'aria-label': 'Delete ' + n })));
  el.figs.replaceChildren(...D.catalogue.figures.map(card));
  el.ready.replaceChildren(h('button', { type: 'button', class: 'btn', title: 'Start with an empty scene. Undo brings back what you had.', onclick: () => { who = null; menu = null; send('new'); } }, 'Empty scene'), ...own, ...ready,
    h('button', { type: 'button', class: 'btn', 'data-act': 'room-scenes', title: 'The whole wall, with these figures, films, layers and looks: saved for any other room. Opens "Room scenes" in the Library.', onclick: () => { setTab('library'); emit('tab', 'scenes'); } }, 'Whole wall...'));
}

// ------------------------------------------------------------------ middle: the room
const NS = 'http://www.w3.org/2000/svg';
function svg(tag, attrs, ...kids) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v !== null && v !== undefined && v !== false) e.setAttribute(k, v);
  for (const k of kids) if (k) e.append(k);
  return e;
}
const path = (t, W, H) => t.rings.map((r) => 'M' + r.map((p) => (p[0] * W).toFixed(1) + ',' + (p[1] * H).toFixed(1)).join('L') + 'Z').join('');

function paintRoom() {
  const R = D.room;
  el.roombtn.textContent = R && R.real ? 'Room: yours' : 'Room: test';
  el.roombtn.title = R && R.mapped ? 'Which room the preview shows: yours, or the made-up test room' : 'Nothing is mapped yet: scenes play in a made-up room here, and on one plain wall on the projector. Map your room on the Mapping tab.';
  if (!R) { el.back.replaceChildren(); el.front.replaceChildren(); el.wait.hidden = false; return; }
  el.wait.hidden = true;
  const [W, H] = R.size;
  el.pic.style.setProperty('--ar', String(W / H));
  for (const s of [el.back, el.front]) s.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
  const target = word && word.field === 'to', scale = 0.82 * W / Math.max(el.pic.clientWidth, 300);       // names keep their size, however small the picture is
  el.pic.classList.toggle('names', names || target);
  el.back.replaceChildren(svg('rect', { width: W, height: H, class: 'dark' }), ...R.things.map((t) => svg('path', { d: path(t, W, H), 'fill-rule': 'evenodd', class: 'rb ' + t.kind })));
  el.front.replaceChildren(...R.things.map((t) => {
    const wide = t.kind === 'wall' || t.kind === 'ceiling';
    const label = t.named ? t.name : kindWord(t.kind) + '?';
    const g = svg('g', { class: 'rt' + (wide ? ' wide' : '') + (menu && menu.n === t.n ? ' sel' : '') + (t.named ? '' : ' unnamed'), role: 'button', tabindex: 0, 'data-n': t.n, 'aria-label': label + ': choose what a figure does with it' },
      svg('path', { d: path(t, W, H), 'fill-rule': 'evenodd' }));
    const tag = svg('g', { class: 'rl', transform: 'translate(' + t.at[0] * W + ',' + t.at[1] * H + ') scale(' + scale + ')' });
    const w = 26 + label.length * 9.2;
    tag.append(svg('rect', { x: -w / 2, y: -17, width: w, height: 34, rx: 17 }));
    const tx = svg('text', { 'text-anchor': 'middle', y: 6 });
    tx.textContent = label;
    tag.append(tx);
    g.append(tag);
    return g;
  }));
}

function tapThing(n) {
  const t = thing(n);
  if (!t) return;
  if (word && word.field === 'to') { const id = word.rule; change((s) => { s.rules.find((r) => r.id === id).to = { kind: t.kind, name: t.name }; }); word = null; paint(); return; }
  menu = menu && menu.n === n ? null : { n, rule: null };
  word = null;
  paint();
}

const WHENS = [['Every beat', { on: 'beats', every: 1 }], ['Every bar', { on: 'bars', every: 1 }], ['Every 2 bars', { on: 'bars', every: 2 }], ['Every 4 bars', { on: 'bars', every: 4 }], ['Every 2 phrases', { on: 'phrases', every: 2 }],
  ['On each kick', { on: 'kick', every: 1 }], ['When the bass drops', { on: 'drop' }], ['When it gets loud', { on: 'loud' }], ['When it gets quiet', { on: 'quiet' }], ['Now and then', { on: 'sometimes', every: 4 }],
  ['At the start', { on: 'start' }], ['Only when I tell it to', { on: 'told' }]];
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const chip = (label, isOn, go, title) => h('button', { type: 'button', class: 'word' + (isOn ? ' on' : ''), 'aria-pressed': String(!!isOn), title: title || label, onclick: go }, label);

let menuSig = '';
function paintMenu() {
  const t = menu && thing(menu.n);
  el.menu.hidden = !t;
  el.page.classList.toggle('choosing', !!t);
  if (!t) { el.menu.replaceChildren(); menuSig = ''; return; }
  const now = JSON.stringify([t.n, t.named, t.name, who, D.scene.figures, menu.rule, menu.rule && rule(menu.rule)]);
  if (now === menuSig) return;
  menuSig = now;
  el.menu.classList.toggle('left', t.at[0] > 0.5);
  const F = D.scene.figures;
  const f = figure(who) || F[0];
  who = f ? f.id : null;
  const kids = [btn('✕', () => { menu = null; paint(); }, 'mini close', { title: 'Close', 'aria-label': 'Close' })];
  if (!t.named) {
    kids.push(h('p', { class: 'dim' }, 'What is this really? A name helps every scene to find it.'), h('div', { class: 'chips' }, ['Leaf', 'Plant', 'Table', 'Pot', 'Cloth', 'Lamp'].map((w) => chip(w, false, () => {
      const used = new Set(things().map((x) => x.name.toLowerCase()));
      let name = w, k = 2;
      while (used.has(name.toLowerCase())) { name = w + ' ' + k; k += 1; }
      cmd({ cmd: 'surf', op: 'rename', id: t.id, name }); soon(); setTimeout(load, 900);
    }, 'Call it ' + w))));
  }
  if (!f) {
    kids.push(h('h3', {}, 'Who shall play here?'), h('div', { class: 'figs' }, D.catalogue.figures.map(card)));
    el.menu.replaceChildren(...kids);
    return;
  }
  const r = menu.rule && rule(menu.rule);
  const label = t.named ? t.name : 'this ' + kindWord(t.kind);
  const whoBtn = F.length > 1 ? h('span', { class: 'chips inline' }, F.map((x) => chip(figName(x), x.id === who, () => { who = x.id; menu.rule = null; paint(); }, 'This figure'))) : h('b', {}, 'the ' + figName(f).toLowerCase());
  kids.push(h('h3', {}, 'What shall ', whoBtn, ' do with ', h('b', {}, label), '?'));
  const can = spec(f.kind).acts.filter((k) => D.catalogue.acts[k].target && fits(k, t.kind) > 0);
  can.sort((a, b) => fits(b, t.kind) - fits(a, t.kind));
  kids.push(h('div', { class: 'acts' }, can.map((k) => {
    const a = D.catalogue.acts[k];
    return h('button', { type: 'button', class: 'actb' + (r && r.act === k ? ' on' : ''), 'data-act': k, title: a.label + ' ' + label, onclick: () => putRule(f, t, k) }, h('img', { src: pic('act', k), alt: '', width: 72, height: 54 }), a.label);
  })));
  if (r) {
    kids.push(h('div', { class: 'chips when' }, h('span', { class: 'dim' }, 'When?'), [2, 3, 6, 9, 11].map((i) => chip(WHENS[i][0], same(r.when, WHENS[i][1]), () => setRule(r.id, { when: WHENS[i][1] }))),
      chip('More...', false, () => { word = { rule: r.id, field: 'when' }; menu = null; paint(); }, 'All the moments there are, in the list of rules')));
    const exact = !!r.to.name;
    kids.push(h('div', { class: 'chips' }, h('span', { class: 'dim' }, 'Which?'), chip(label, exact, () => setRule(r.id, { to: { kind: t.kind, name: t.name } }), 'Always this one'),
      chip('Any ' + kindWord(t.kind), !exact && r.to.pick === 'any', () => setRule(r.id, { to: { kind: t.kind, pick: 'any' } }), 'Another one each time. This also works in another room.'),
      chip('The biggest ' + kindWord(t.kind), !exact && r.to.pick === 'largest', () => setRule(r.id, { to: { kind: t.kind, pick: 'largest' } }), 'The largest one of the room it plays in')));
  }
  el.menu.replaceChildren(...kids);
}
const fits = (act, kind) => { const l = D.catalogue.acts[act].likes, i = l.indexOf(kind); return i >= 0 ? 10 - i : l.includes('any') ? 1 : 0; };

function freeId() { let n = 1; while (rule('r' + n)) n += 1; return 'r' + n; }
function putRule(f, t, act) {
  const a = D.catalogue.acts[act], to = { kind: t.kind, name: t.name };
  let id = menu.rule;
  if (id && rule(id)) setRule(id, { act, beats: a.beats });
  else {
    if (full()) return;
    id = menu.rule = freeId();
    change((s) => s.rules.push({ id, when: { on: 'bars', every: 4 }, who: f.id, act, to, beats: a.beats, answer: 'own' }));
  }
  setTimeout(() => send('fire', { rule: id }), 40);                     // it is seen at once, whatever its moment is
  paint();
}
function full() {
  if (D.scene.rules.length < D.catalogue.most.rules) return false;
  note('A scene has room for ' + D.catalogue.most.rules + ' rules.');
  return true;
}
function setRule(id, what) {
  change((s) => {
    const r = s.rules.find((x) => x.id === id);
    Object.assign(r, clone(what));
    if (!D.catalogue.acts[r.act].target) delete r.to;
    else if (!r.to) r.to = { kind: D.catalogue.acts[r.act].likes[0] };
  });
  paint();
}

// ------------------------------------------------------------------ right: the rules
function choices(r) {
  const c = D.catalogue, f = word.field, id = r.id, pick = (what) => () => { word = null; setRule(id, what); };
  if (f === 'when') {
    const g = (label, name, hand) => chip(label, same(r.when, { on: 'gesture', gesture: name, hand }), pick({ when: { on: 'gesture', gesture: name, hand } }), 'When the camera sees your hand do this (Live hands must be on)');
    const others = D.scene.rules.filter((x) => x.id !== id);
    return [WHENS.map(([l, w]) => chip(l, same(r.when, w), pick({ when: w }))),
      others.map((x) => chip('After rule ' + (D.scene.rules.indexOf(x) + 1), r.when.rule === x.id, pick({ when: { on: 'after', rule: x.id } }), 'As soon as that rule has finished')),
      '1 2 3 4 5'.split(' ').map((k) => { const b = chip('Key ' + k, r.when.key === k, pick({ when: { on: 'key', key: k } }), 'When you press ' + k + ' on this tab, or a pad: hold this button to choose the pad'); b.dataset.midi = 'figures_key:' + k; return b; }),
      [g('My open hand', 'open', 'any'), g('My fist', 'fist', 'any'), g('I point', 'point', 'any'), g('I pinch', 'pinch', 'any')]].flat();
  }
  if (f === 'who') return D.scene.figures.map((x) => chip(figName(x), x.id === r.who, () => { word = null; setRule(id, { who: x.id, act: spec(x.kind).acts.includes(r.act) ? r.act : spec(x.kind).acts[0] }); }));
  if (f === 'act') return spec(figure(r.who).kind).acts.map((k, i, all) => [c.acts[k].group && c.acts[k].group !== c.acts[all[i - 1]].group ? h('p', { class: 'dim full' }, c.acts[k].group) : null,
    chip(c.acts[k].label.replace('Hold the mudra ', ''), k === r.act, () => { word = null; setRule(id, { act: k, beats: c.acts[k].beats }); setTimeout(() => send('fire', { rule: id }), 40); }, c.acts[k].label)]).flat();
  if (f === 'to') {
    const here = [...new Set(things().map((t) => t.kind))];
    if (here.includes('leaf') && !here.includes('plant')) here.splice(here.indexOf('leaf') + 1, 0, 'plant');
    const say = { next: 'The next ', nearest: 'The nearest ' };
    return [h('p', { class: 'dim full' }, 'Tap a thing in the picture, or choose a kind: then it also works in another room.'),
      ...here.map((k) => chip('Any ' + kindWord(k), same(r.to, { kind: k, pick: 'any' }), pick({ to: { kind: k, pick: 'any' } }))),
      ...here.filter((k) => things().filter((t) => t.kind === k).length !== 1).map((k) => chip('The biggest ' + kindWord(k), same(r.to, { kind: k, pick: 'largest' }), pick({ to: { kind: k, pick: 'largest' } }))),
      ...(['next', 'nearest'].map((p) => chip(say[p] + kindWord(r.to.kind), !r.to.name && r.to.pick === p, pick({ to: { kind: r.to.kind, pick: p } })))),
      chip('Any thing', same(r.to, { kind: 'any', pick: 'any' }), pick({ to: { kind: 'any', pick: 'any' } })), chip('The same as before', r.to.pick === 'same', pick({ to: { kind: r.to.kind, pick: 'same' } }), 'The thing it was at last')];
  }
  if (f === 'beats') return [[1, '1 beat'], [2, '2 beats'], [4, '1 bar'], [6, '6 beats'], [8, '2 bars'], [16, '4 bars'], [32, '8 bars']].map(([n, l]) => chip(l, r.beats === n, pick({ beats: n })));
  return Object.entries({ own: 'In its own way', ripple: 'Ripples', tremble: 'It trembles', glow: 'It glows', sparks: 'Sparks', none: 'Nothing' }).map(([k, l]) => chip(l, r.answer === k, () => { word = null; setRule(id, { answer: k }); setTimeout(() => send('fire', { rule: id }), 40); }));
}

function sentence(words, r) {
  return h('p', { class: 'say' }, words.map(([f, t]) => (f && r ? h('button', { type: 'button', class: 'word' + (word && word.rule === r.id && word.field === f ? ' on' : ''), 'data-field': f, title: 'Tap to choose something else', onclick: () => {
    word = word && word.rule === r.id && word.field === f ? null : { rule: r.id, field: f };
    menu = null;
    paint();
  } }, t) : f ? h('b', {}, t) : t)));
}

function ruleRow(r, words) {
  const act = word && word.rule === r.id;
  const li = h('li', { class: 'rule' + (r.off ? ' off' : '') + (act ? ' open' : ''), 'data-rule': r.id }, sentence(words, r),
    h('span', { class: 'rtools' }, btn('▶', () => send('fire', { rule: r.id }), 'mini', { title: 'Let it happen now, in the preview', 'aria-label': 'Try this rule' }),
      btn('⋮', (e) => ruleMenu(e.currentTarget, r), 'mini', { title: 'Switch off, copy, remove', 'aria-label': 'More for this rule' })),
    act ? h('div', { class: 'chips picker' }, choices(r)) : null);
  return li;
}
function ruleMenu(at, r) {
  const item = (label, title, go) => btn(label, () => { closePopover(); go(); }, '', { title });
  popover(at, h('div', { class: 'menu' },
    item(r.off ? 'Switch on' : 'Switch off', 'A rule that is off stays in the list and still plays when you press its arrow', () => setRule(r.id, { off: !r.off })),
    item(r.now ? 'Wait for the figure' : 'Interrupt what it does', 'What happens when the figure is still busy with something else', () => setRule(r.id, { now: !r.now })),
    item('Copy', 'The same rule once more, to change', () => { if (full()) return; const id = freeId(); change((s) => s.rules.splice(s.rules.findIndex((x) => x.id === r.id) + 1, 0, Object.assign(clone(r), { id }))); }),
    D && D.wall ? item('Now, on the wall', 'Lets it happen on the wall at once', () => send('fire', { rule: r.id, where: 'wall' })) : null,
    item('Remove', 'Undo brings it back', () => change((s) => { s.rules = s.rules.filter((x) => x.id !== r.id).map((x) => (x.when.rule === r.id ? Object.assign(x, { when: { on: 'bars', every: 4 } }) : x)); }))));
}

let moreSig = '';
function paintRules() {
  el.name.replaceChildren(D.scene.name, h('span', { class: 'pen', 'aria-hidden': 'true' }, ' \u270e'));
  const rows = D.words.map((w) => { const r = rule(w.id); return r ? ruleRow(r, w.words) : null; }).filter(Boolean);
  const hint = !D.scene.figures.length ? 'Choose a figure to begin.' : 'Tap a thing in the room and choose what the ' + figName(figure(who) || D.scene.figures[0]).toLowerCase() + ' shall do with it.';
  el.rules.replaceChildren(...D.ideas.map(ideaRow), ...rows, ...(rows.length ? [] : [h('li', { class: 'dim empty' }, hint)]));
  el.add.hidden = !D.scene.figures.length;
  const now = JSON.stringify([who, D.allow, D.scene.figures.map((f) => [f.id, f.kind, f.name, f.look, f.model])]), held = [...el.more.querySelectorAll('input')].some((i) => i.matches(':active'));
  if (now !== moreSig) { if (!held) { moreSig = now; el.more.replaceChildren(...moreRows()); } }      // a slider that is held stays the same slider
  else if (!held) { const f = figure(who) || D.scene.figures[0]; for (const i of el.more.querySelectorAll('input[data-of]')) if (f) i.value = f[i.dataset.of]; }
}

// Only what is new or goes away; what stays as it is becomes one line.
function ideaWords(i) {
  const have = new Set(D.scene.rules.map((r) => JSON.stringify(r))), keep = new Set(i.scene.rules.map((r) => JSON.stringify(r)));
  const fresh = i.words.filter((w, k) => !have.has(JSON.stringify(i.scene.rules[k])));
  const gone = D.words.filter((w) => { const r = rule(w.id); return r && !keep.has(JSON.stringify(r)) && !i.scene.rules.some((x) => x.id === r.id); });
  const same_ = i.words.length - fresh.length;
  return [...fresh.map((w) => sentence(w.words, null)), ...gone.map((w) => h('p', { class: 'say gone' }, 'Without: ', w.words.map((x) => x[1]).join(''))),
    same_ ? h('p', { class: 'dim' }, same_ === 1 ? 'One rule stays as it is.' : same_ + ' rules stay as they are.') : null];
}
function ideaRow(i) {
  return h('li', { class: 'idea' }, h('div', { class: 'ideahead' }, h('b', {}, 'AI suggests'), h('span', { class: 'dim' }, i.why || i.scene.name)), ...ideaWords(i),
    h('div', { class: 'row-inline' }, btn('Take it', () => { who = null; send('accept', { n: i.n }); }, 'aiok', { title: 'Use this scene. Undo brings back yours.' }), btn('No', () => send('decline', { n: i.n }), '', { title: 'Put the suggestion away' })));
}

function slider(label, title, value, lo, hi, step, set, of) {
  let g = newGesture();
  const i = h('input', { type: 'range', min: lo, max: hi, step, value, title, 'aria-label': label, 'data-of': of });
  i.addEventListener('pointerdown', () => { g = newGesture(); });
  i.addEventListener('input', () => set(Number(i.value), g));
  return h('label', { class: 'fld' }, h('span', { class: 'clabel' }, label), i);
}
function moreRows() {
  const f = figure(who) || D.scene.figures[0];
  if (!f) return [];
  const id = f.id, put = (k) => (v, g) => change((s) => { s.figures.find((x) => x.id === id)[k] = v; }, g);
  const looks = { glow: 'Soft glow', neon: 'Neon lines', solid: 'Solid' };
  return [h('div', { class: 'chips' }, D.scene.figures.map((x) => chip(figName(x), x.id === id, () => { who = x.id; paint(); }, 'The figure these belong to'))),
    slider('Size', 'How large the figure is', f.size, 0.3, 4, 0.05, put('size'), 'size'), slider('Colour', 'The figure\'s own colour', f.hue, 0, 1, 0.01, put('hue'), 'hue'),
    h('div', { class: 'chips' }, spec(f.kind).looks.map((l) => chip(looks[l] || l, f.look === l, () => put('look')(l), 'How the figure is drawn'))),
    btn(D.allow ? 'AI may change this scene: on' : 'AI may change this scene: off', () => send('allow', { on: !D.allow }), 'toggle' + (D.allow ? ' on' : ''), { title: 'Off: what an AI wants comes as a suggestion. On: it may change the scene directly, but never while you are working on it' }),
    btn('Take ' + figName(f) + ' out of the scene', () => { who = null; change((s) => { s.figures = s.figures.filter((x) => x.id !== id); const gone = new Set(s.rules.filter((r) => r.who === id).map((r) => r.id)); s.rules = s.rules.filter((r) => !gone.has(r.id)).map((r) => (gone.has(r.when.rule) ? Object.assign(r, { when: { on: 'bars', every: 4 } }) : r)); }); }, 'danger', { title: 'Its rules go with it. Undo brings both back.' })];
}

// ------------------------------------------------------------------ to the wall
function paintWall() {
  const on_ = D.wall, same_ = D.same, others = D.playing.filter((n, i) => !(on_ && i === D.playing.indexOf(n) && n === D.scene.name)), unit = { now: 'at once', beat: 'on the next beat', bar: 'on the next bar', '4bars': 'on the next 4 bars', phrase: 'on the next phrase' }[S.ui.unit] || 'soon';
  el.go.replaceChildren(h('span', {}, D.waiting ? 'Starting...' : !on_ ? 'Put it on the wall' : same_ ? 'On the wall' : 'Bring the wall up to date'),
    h('small', {}, D.waiting ? unit : !on_ ? (D.playing.length ? unit + ', in place of the other' : 'starts ' + unit) : same_ ? 'changes you make here wait until you say so' : 'the wall still plays the version before'));
  el.go.classList.toggle('waiting', D.waiting);
  el.onwall.hidden = !D.playing.length || (on_ && same_);
  el.onwall.textContent = 'On the wall: ' + (on_ ? D.scene.name + ' (before your changes)' : others.join(', '));
  el.go.classList.toggle('live', on_ && same_);
  el.go.disabled = !D.scene.figures.length || !D.scene.rules.length || (on_ && same_) || D.waiting;
  el.off.hidden = !D.playing.length;
  el.undo.disabled = !D.undo; el.redo.disabled = !D.redo;
}
function keepIn(at) {
  const deck = S.comp ? S.comp.deck : 0, d = S.comp && S.comp.decks[deck];
  if (!d) return;
  const rows = S.comp.layers.map((l, i) => [l, i]).filter(([l]) => !l.fx_layer).reverse();
  popover(at, h('div', { class: 'menu cellpick' }, h('p', { class: 'dim' }, 'Which cell of ' + d.name + '? Layers from top to bottom, columns from left to right.'), ...rows.map(([l, i]) => h('div', { class: 'cellrow' }, h('span', {}, l.name),
    Array.from({ length: Math.min(d.columns, 12) }, (_, c) => { const s = d.slots[i + ':' + c], mine = s && s.clip && s.clip.id === 'gen:room_scene';
      return btn(s ? (mine ? '☺' : '■') : String(c + 1), () => { closePopover(); send('keep', { deck, layer: i, column: c }); }, 'sq', { disabled: !!s && !mine, title: s ? (mine ? 'Replace the scene ' + s.name + ' here' : 'Taken by ' + s.name) : 'Layer ' + l.name + ', column ' + (c + 1) }); })))));
}

function note(text) { el.note.textContent = text; }
function paint() {
  if (!D || !open) return;
  if (who && !figure(who)) who = null;
  if (menu && !thing(menu.n)) menu = null;
  if (word && !rule(word.rule)) word = null;
  const keep = [el.rulesbox.scrollTop, el.gal.scrollTop], a = document.activeElement, had = a && P_().contains(a) ? keyOf(a) : '';
  paintGallery(); paintRoom(); paintMenu(); paintRules(); paintWall();
  [el.rulesbox.scrollTop, el.gal.scrollTop] = keep;
  if (had && !document.contains(a)) { const b = [...P_().querySelectorAll('button, [tabindex], input')].find((x) => keyOf(x) === had); if (b) b.focus({ preventScroll: true }); }
  bring();
}
const P_ = () => el.page;
// What a control is, so that the same one has the focus again after everything was drawn anew.
function keyOf(x) {
  const row = x.closest('[data-rule]');
  return [row ? row.dataset.rule : '', x.getAttribute('data-field') || '', x.getAttribute('data-act') || '', x.getAttribute('data-n') || '', x.getAttribute('data-kind') || '', x.getAttribute('aria-label') || x.textContent].join('|');
}
// On a small screen what was just opened may lie out of sight: the page goes there, once.
let brought = '';
let touchedAt = 0;                 // a hand has scrolled since something was opened
for (const ev of ['wheel', 'touchmove', 'keydown']) window.addEventListener(ev, () => { touchedAt = 1; }, { passive: true });
function bring() {
  const now = menu ? 'm' + menu.n : word ? 'w' + word.rule + word.field : '';
  if (now === brought) return;
  brought = now;
  const at = menu ? el.menu : word && word.field === 'to' ? el.pic : word ? el.rules.querySelector('.rule.open') : null;
  if (!at) return;
  if (menu && document.activeElement && document.activeElement.closest('.rt') && document.activeElement.matches(':focus-visible')) { const b = el.menu.querySelector('.actb'); if (b) b.focus({ preventScroll: true }); }
  if (window.innerWidth > 1100) return;
  const where = () => (menu ? el.menu : word && word.field === 'to' ? el.pic : word ? el.rules.querySelector('.rule.open') : null);
  requestAnimationFrame(() => at.scrollIntoView({ block: 'nearest', behavior: 'smooth' }));
  // The list may be drawn anew while the page still glides, and then it stops half way. Whoever scrolls by hand meanwhile decides.
  touchedAt = 0;
  for (const ms of [500, 1200, 2500]) setTimeout(() => {
    const e = brought === now && !touchedAt ? where() : null, r = e && e.getBoundingClientRect();
    if (r && (r.top < 0 || r.top > window.innerHeight - Math.min(r.height, 120))) e.scrollIntoView({ block: 'nearest' });
  }, ms);
}
// The nearest small thing to a finger that hit the wall beside it.
function nearThing(x, y, n) {
  const t = thing(n), R = D.room, b = el.front.getBoundingClientRect();
  if (!t || !['wall', 'ceiling', 'cloth'].includes(t.kind)) return n;
  let best = 20, got = n;
  for (const o of things()) if (!['wall', 'ceiling', 'cloth'].includes(o.kind)) for (const r of o.rings) for (const p of r) {
    const d = Math.hypot(b.left + p[0] * b.width - x, b.top + p[1] * b.height - y);
    if (d < best) { best = d; got = o.n; }
  }
  return got;
}

async function pictures() {                                   // the preview: figures as light, laid over the drawn room
  while (open) {
    const t0 = performance.now();
    if (!document.hidden) {
      try {
        const b = await getBlob('/monitor/figures.jpg');
        if (b && open) { const u = URL.createObjectURL(b); el.img.src = u; if (shot) URL.revokeObjectURL(shot); shot = u; }
      } catch { /* none yet */ }
    }
    await new Promise((r) => setTimeout(r, Math.max(15, 50 - (performance.now() - t0))));
  }
}

export function initFigures(page) {
  const P = page;
  el.page = page;
  el.figs = h('div', { class: 'figs' }); el.ready = h('div', { class: 'readys' });
  el.gal = h('section', { class: 'panel gal', 'aria-label': 'Figures and ready-made scenes', title: 'Figures and ready-made scenes: tap one to begin' }, h('h2', {}, 'Figures'), el.figs, h('h2', {}, 'Scenes to start from'), el.ready);
  el.back = svg('svg', { class: 'roomback', 'aria-hidden': 'true' }); el.front = svg('svg', { class: 'roomfront', 'aria-label': 'The things in the room' });
  el.img = h('img', { class: 'roomshot', alt: 'Preview of the scene' });
  el.wait = h('p', { class: 'dim roomwait', role: 'status' }, 'Looking at the room...');
  el.menu = h('div', { class: 'actmenu', hidden: true, role: 'dialog', 'aria-label': 'What a figure does with this thing' });
  el.pic = h('div', { class: 'roompic' }, el.back, el.img, el.front, el.wait);
  el.undo = btn('Undo here', () => send('undo'), '', { title: 'Undo the last change of this scene' });
  el.redo = btn('Redo', () => send('redo'), '', { title: 'Do it again' });
  el.names = btn('Names', () => { names = !names; el.names.classList.toggle('on', names); paint(); }, 'toggle', { title: 'Show the names of all things in the picture' });
  el.roombtn = btn('Room', () => { if (D && D.room && D.room.mapped) send('room', { which: D.which === 'test' ? 'auto' : 'test' }); else note(el.roombtn.title); });
  el.note = h('span', { class: 'fignote', role: 'status' }, 'Tap a thing in the room.');
  el.go = h('button', { type: 'button', class: 'go2', title: 'Launches this scene on its own layer, like any clip: on the next launch line, with that layer\'s transition', onclick: () => send('wall') });
  el.onwall = h('p', { class: 'onwall', role: 'status', hidden: true });
  el.off = btn('Take it off', () => send('off'), 'tall', { title: 'Stops the scene on the wall', hidden: true });
  el.keep = btn('Keep in the grid', (e) => keepIn(e.currentTarget), 'tall', { title: 'Puts this scene into a cell of the grid, to launch, cue or combine it like any clip' });
  const stage = h('section', { class: 'panel figstage', 'aria-label': 'Preview', title: 'The preview: tap a thing in the room and choose what the figure does with it' }, h('div', { class: 'picbar' }, h('b', { class: 'pv' }, 'PREVIEW'), el.note, el.names, el.roombtn, el.undo, el.redo), h('div', { class: 'picwrap' }, el.pic, el.menu));
  const wall = h('div', { class: 'sendrow' }, el.onwall, el.go, el.off, el.keep);
  el.name = h('button', { type: 'button', class: 'scenename', title: 'Tap to rename the scene', onclick: () => textDialog({ title: 'Name of the scene', label: 'Name', value: D.scene.name, ok: 'Rename', maxlength: 40, onOk: (v) => { if (v.trim()) change((s) => { s.name = v.trim(); }); } }) });
  const saveAs = (n) => (D.own.includes(n) ? confirmDialog({ title: 'There is a scene \u201c' + n + '\u201d already', lines: ['Saving replaces it.'], ok: 'Replace', onOk: () => send('save', { name: n }) }) : send('save', { name: n }));
  el.save = btn('Save scene', () => textDialog({ title: 'Save this scene', lines: ['It then stands under Scenes to start from, for every show.'], label: 'Name', value: D.scene.name, ok: 'Save', maxlength: 40, onOk: (v) => { const n = v.trim(); if (n) setTimeout(() => saveAs(n), 0); } }), '', { title: 'Save this scene among your own' });
  el.rules = h('ol', { class: 'rules' });
  el.add = btn('+ Another rule', () => { if (full()) return; const f = figure(who) || D.scene.figures[0], id = freeId(), k = spec(f.kind).acts[0], a = D.catalogue.acts[k]; change((s) => s.rules.push(Object.assign({ id, when: { on: 'bars', every: 4 }, who: f.id, act: k, beats: a.beats, answer: 'own' }, a.target ? { to: { kind: a.likes[0] } } : {}))); word = { rule: id, field: 'act' }; menu = null; paint(); }, 'addrule', { title: 'Adds a sentence; tap its words to change it' });
  el.say = h('input', { type: 'text', class: 'txt', maxlength: 300, placeholder: 'a fairy hides behind the biggest plant when the bass drops', 'aria-label': 'Say it in a sentence', title: 'Who does what with which thing, and when. Enter makes a rule of it' });
  const say = () => { const v = el.say.value.trim(); if (!v || full()) return; asked = v; el.said.textContent = ''; send('say', { text: v }); };
  el.say.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); say(); } });
  el.said = h('p', { class: 'said', role: 'status' });
  const saybox = h('div', { class: 'saybox' }, h('span', { class: 'clabel' }, 'Or say it'), h('div', { class: 'row-inline' }, el.say, btn('Add', say, '', { title: 'Make a rule of this sentence' })), el.said);
  el.more = h('div', { class: 'morebox', hidden: true });
  el.moreb = btn('More: size, colour, look', () => { more = !more; el.more.hidden = !more; el.moreb.setAttribute('aria-expanded', String(more)); }, 'moreb', { title: 'Size, colour and look of a figure', 'aria-expanded': 'false' });
  el.rulesbox = h('section', { class: 'panel figrules', 'aria-label': 'What happens', title: 'What happens in this scene, as sentences: tap any underlined word to change it' }, h('div', { class: 'rh' }, el.name, el.save), el.rules, el.add, saybox, el.moreb, el.more);
  P.append(stage, el.gal, el.rulesbox, wall);
  const at = (e) => { const g = e.target.closest('[data-n]'); return g ? Number(g.getAttribute('data-n')) : null; };
  el.front.addEventListener('click', (e) => { const n = at(e); if (n !== null) tapThing(e.detail && window.matchMedia('(pointer: coarse)').matches ? nearThing(e.clientX, e.clientY, n) : n); });
  el.front.addEventListener('keydown', (e) => { if ((e.key === 'Enter' || e.key === ' ') && at(e) !== null) { e.preventDefault(); e.stopPropagation(); tapThing(at(e)); } });
  onTab('figures', (v) => { open = v; if (v) { rev = ''; load(); pictures(); } });
  window.addEventListener('resize', debounce(() => paint(), 150));
  on('live', (live) => {
    const f = live && live.figures;
    if (!open || !f) return;
    const bad = (live.errors || []).filter((e) => e.cmd === 'figures').pop();             // a sentence that was not understood: said where it was typed
    if (bad && bad.id !== errId) { errId = bad.id; if (asked) { asked = ''; saidId = bad.id; el.said.textContent = String(bad.error).replace(/^figures: /, '') + (/size|larger|smaller|colour/i.test(el.say.value) ? ' Size and colour are also under More.' : ''); } }
    if (f.text !== sig) { sig = f.text; load(); }
    for (const li of el.rules.querySelectorAll('.rule')) li.classList.toggle('now', !!f.now && Object.values(f.now).some((x) => x && x.rule === li.dataset.rule));
  });
}

// True for an error that the tab says itself, beside the sentence it belongs to.
export const figuresSays = (e) => e.cmd === 'figures' && open && (!!asked || e.id === saidId);

// Escape, Ctrl+Z, Ctrl+Y and the digit keys on this tab. True when the key was used.
export function figuresKey(e) {
  if (!open || e.altKey || e.metaKey) return false;
  if (e.ctrlKey) {
    const k = e.key.toLowerCase();
    if (k !== 'z' && k !== 'y') return false;
    send(k === 'y' || e.shiftKey ? 'redo' : 'undo');
    return true;
  }
  if (e.key === 'Escape') { if (menu || word) { menu = null; word = null; paint(); } return true; }       // it closes what is open here and never leaves the tab
  if (/^[0-9]$/.test(e.key)) { send('key', { key: e.key }); return true; }
  return false;
}
