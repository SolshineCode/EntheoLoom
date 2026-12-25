// The first steps: a three step screen for someone who has never used the program. 1 the screen the picture goes to, 2 the
// starter loops, 3 play a show. It opens by itself once, on a new installation (GET /api/welcome, stage/welcome.py), can be
// skipped at any point and is opened again from the ? card. Nothing here has its own way of doing things: the screens are the
// `output_place` command (stage/placement.py), the loops are browser.js's starter download, the show is the Full show.
import { h, btn, closePopover } from './ui.js';
import { cmd, getJson, postJson } from './api.js';
import { S, on } from './state.js';
import { starterManifest, startStarter, cancelStarter, starterState, sizeText } from './browser.js';
import { statusText } from './showpilot.js';
import { markHelpSeen, openHelp } from './help.js';

let overlay = null, card = null, step = 0, view = null, back = null;
export const welcomeOpen = () => !!overlay;

const place = () => (S.live && S.live.outputs && S.live.outputs.place) || null;
const trying = () => { const p = place(); return p && p.trying ? p.trying : null; };
const send = (op, more) => cmd(Object.assign({ cmd: 'output_place', op }, more));
const say = (el, text) => { if (el.textContent !== text) el.textContent = text; };
const screenName = (i) => 'Screen ' + (i + 1);
const screenDetail = (d) => d.w + ' x ' + d.h + (d.name && !/generic/i.test(d.name) ? ', ' + d.name : '');

// ---------------------------------------------------------------- 1: the screen
function screenStep() {
  const body = h('div', { class: 'wl-body' });
  const count = h('strong');
  let sig = null, wasTrying = null, kept = false;
  send('look');
  // Drawing again replaces the buttons: the one that had the focus keeps it, and it never falls to the page behind.
  function redraw(p) {
    const at = document.activeElement, name = body.contains(at) ? at.textContent : null;
    draw(p);
    if (name !== null && !(p && p.trying)) { const same = [...body.querySelectorAll('button')].find((b) => b.textContent === name); if (same) same.focus(); }
    focusCard();
  }
  function draw(p) {
    const t = p && p.trying, many = p && p.displays.length > 1;
    if (!p) {
      body.replaceChildren(h('p', { text: 'The picture is in the window called "Stage output". Drag it to where you want it.' }));
      return;
    }
    if (t) {
      const where = t.display === null ? 'in a window' : 'on ' + screenName(t.display);
      const no = btn('No, put it back', () => send('back'));
      body.replaceChildren(h('p', { class: 'wl-big', text: 'The picture is now ' + where + '. Is that where you want it?' }),
        h('p', { class: 'dim' }, 'If you do nothing it goes back by itself in ', count, '.'),
        h('div', { class: 'row-inline' }, btn('Yes, keep it', () => { kept = true; send('keep'); }, 'primary'), no));
      no.focus();                                    // a stray Enter puts it back; it never keeps a picture nobody can see
      return;
    }
    const rows = [row('A window you can move', p.on === null ? 'The picture is here now. Good for trying things out.' : 'Good for trying things out.',
      p.on === null ? null : btn('Use a window', () => send('try', { display: null })))];
    for (const d of p.displays) {
      const here = p.on === d.index, panel = p.panel === d.index;
      if (!many && !here) continue;                  // the only screen: full screen would cover this page
      rows.push(row(screenName(d.index) + ' (' + screenDetail(d) + ')',
        here ? 'The picture fills this screen now.' : panel ? 'You are using this screen for this page, so the picture would cover it.' : 'The picture will fill this screen.',
        here ? null : btn(panel ? 'Use it anyway' : 'Show the picture here', () => send('try', { display: d.index }), many && !panel && p.on === null ? 'primary' : '', { 'aria-label': 'Show the picture on ' + screenName(d.index) })));
    }
    const nums = btn('Show the numbers', () => send('identify'), '', { title: 'Shows a big number in the middle of every screen for a few seconds.' });
    body.replaceChildren(...[
      p.went_back !== null && p.went_back !== undefined ? h('p', { class: 'wl-note', role: 'status', text: 'The picture went back to where it was, because nobody pressed "Yes, keep it".' }) : null,
      kept ? h('p', { class: 'wl-ok', role: 'status', text: 'Done. EntheoLoom remembers this for next time.' }) : null,
      many ? h('p', { text: 'This computer has ' + p.displays.length + ' screens. Choose the one your audience sees, usually the projector. You can take it back.' })
        : h('p', { text: 'This computer has one screen, so the picture stays in a window. That is fine for trying things out.' }),
      h('ul', { class: 'wl-list' }, rows),
      many ? h('div', { class: 'row-inline' }, nums, h('span', { class: 'dim', text: 'Not sure which is which? This puts a number on every screen.' }))
        : h('p', { class: 'dim', text: 'Have a projector or a second screen? Plug it in and switch it on. If it does not appear here, hold the Windows key, press P, and choose Extend.' })].filter(Boolean));
  }
  function row(title, text, button) {
    return h('li', { class: 'wl-row' }, h('div', {}, h('strong', { text: title }), h('span', { class: 'dim', text })), button);
  }
  return {
    title: 'Where should the picture go?', el: body, next: () => !trying(),
    leave() { if (trying()) send('back'); },
    paint() {
      const p = place(), t = p && p.trying;
      if (t && !wasTrying) kept = false;
      const s = JSON.stringify(p && [p.displays, p.on, p.panel, p.went_back, t && [t.display]]) + kept;
      if (t) say(count, t.left_s + (t.left_s === 1 ? ' second' : ' seconds'));
      if (s !== sig) { sig = s; redraw(p); }
      wasTrying = !!t;
    },
  };
}

// ---------------------------------------------------------------- 2: the loops
function loopsStep() {
  const body = h('div', { class: 'wl-body' });
  const bar = h('i'), prog = h('div', { class: 'imp-bar wl-bar', role: 'progressbar', 'aria-label': 'Starter loops downloaded', 'aria-valuemin': 0, 'aria-valuemax': 100 }, bar);
  const line = h('p', { role: 'status' }), more = h('p', { class: 'dim' });
  let have = null, info = null, trouble = null, sig = null, asked = 0;
  async function look() {
    const n = ++asked;
    info = trouble = null; sig = null; api.paint();
    const [lib, man] = await Promise.allSettled([getJson('/api/library?limit=1'), starterManifest()]);
    if (n !== asked) return;
    have = lib.status === 'fulfilled' ? lib.value.total || 0 : 0;
    if (man.status === 'fulfilled') info = man.value; else trouble = man.reason && man.reason.offline ? 'offline' : 'server';
    sig = null; api.paint();
  }
  const problem = (title, what, label, fn) => [h('p', { class: 'wl-big', role: 'alert', text: title }), h('p', { text: what }), h('div', { class: 'row-inline' }, btn(label, fn, 'primary'))];
  const OFFLINE = ['No internet connection', 'The loops could not be reached. Connect this computer to the internet, then press Try again. What has arrived is kept.'];
  const picked = new Set();                // further groups of the pack, each only when it is ticked; the pack itself unless it is unticked
  let base = true;
  const lean = () => !!(S.live && S.live.lean && S.live.lean.active);
  const offered = () => (info && Array.isArray(info.groups) ? info.groups : []).filter((g) => !!g.lean === lean() && g.missing);
  const get = async () => { trouble = null; if (!await startStarter({ groups: offered().filter((g) => picked.has(g.id)).map((g) => g.id), base })) trouble = 'server'; sig = null; api.paint(); };
  function choice(label, words, on_, set) {
    const box = h('input', { type: 'checkbox' });
    box.checked = on_;
    box.addEventListener('change', () => { set(box.checked); sig = null; api.paint(); });
    return h('label', { class: 'wl-pick' }, box, h('span', {}, h('strong', { text: label }), words ? h('span', { class: 'dim', text: ' ' + words }) : null));
  }
  const room = (i) => ['Not enough space on this computer', 'The loops need ' + sizeText(i.need_mb) + ' free and ' + sizeText(i.free_mb) + ' is left. Delete something you do not need, then press Try again.'];
  function draw(s) {
    const st = s && s.state;
    if (st === 'running') {
      body.replaceChildren(h('p', { class: 'wl-big', text: 'Getting the loops' }), prog, line, more, h('div', { class: 'row-inline' }, btn('Cancel the download', cancelStarter)));
    } else if (st === 'failed' && s.reason === 'disk') body.replaceChildren(...problem(...(info && info.need_mb > info.free_mb ? room(info) : ['The disk is full', 'Delete something you do not need, then press Try again. What has arrived is kept.']), 'Try again', recheck));
    else if ((st === 'failed' && s.offline) || trouble === 'offline') body.replaceChildren(...problem(...OFFLINE, 'Try again', recheck));
    else if (st === 'failed' || trouble) body.replaceChildren(...problem('The loops could not be downloaded', 'This is not your computer. Wait a few minutes, then press Try again.', 'Try again', recheck));
    else if (st === 'done' && (s.failed || []).length) body.replaceChildren(...problem('Some loops are missing', s.installed.length + s.skipped.length + ' of ' + s.total + ' arrived. Press Try again to get the rest, or go on without them.', 'Try again', get));
    else if (st === 'cancelled') body.replaceChildren(...problem('Download stopped', (s.installed.length ? s.installed.length + ' loops arrived and are ready. ' : '') + 'Press Go on to get the rest.', 'Go on with the download', get));
    else if (st === 'done') body.replaceChildren(h('p', { class: 'wl-ok', role: 'status', text: 'The loops are here. Press Next.' }));
    else if (!info && have === null) body.replaceChildren(h('p', { role: 'status', text: 'Looking for the loops...' }));
    else if (info && !info.missing && !offered().length) body.replaceChildren(h('p', { class: 'wl-ok', role: 'status', text: 'You have the starter loops. Press Next.' }));
    else if (info && info.free_mb !== null && info.free_mb < info.need_mb) body.replaceChildren(...problem(...room(info), 'Try again', recheck));
    else if (info) {
      const more = offered(), mb = (base ? info.missing_mb : 0) + more.reduce((a, g) => a + (picked.has(g.id) ? g.missing_mb : 0), 0);
      const go = btn('Download the loops', get, 'primary');
      go.disabled = !mb;
      if (!info.missing) base = false;
      if (more.length) {
        body.replaceChildren(...[h('p', { text: 'Loops are short moving pictures that repeat without a visible seam. Choose what you want; you can get the rest later.' }),
          info.missing ? choice(info.missing + ' free loops, ' + sizeText(info.missing_mb), 'a mixture to start with', base, (v) => { base = v; }) : null,
          ...more.map((g) => choice(g.title + ', ' + g.missing + (g.missing === 1 ? ' loop, ' : ' loops, ') + sizeText(g.missing_mb), g.words, picked.has(g.id), (v) => { if (v) picked.add(g.id); else picked.delete(g.id); })),
          h('p', { role: 'status', text: mb ? 'Together ' + sizeText(mb) + ' to download.' + (info.free_mb !== null ? ' You have ' + sizeText(info.free_mb) + ' of free space.' : '') : 'Nothing is chosen.' }),
          h('div', { class: 'row-inline' }, go),
          h('p', { class: 'dim', text: 'Licence: ' + (info.licence || 'see the release page') + '. You may use them in your own shows if you name EntheoLoom.' })].filter(Boolean));
        return;
      }
      body.replaceChildren(...[h('p', { text: 'Loops are short moving pictures that repeat without a visible seam. A show is made of them.' }),
        have ? h('p', { text: 'You already have ' + have + '. You can go on, or get these too.' }) : null,
        h('p', {}, h('strong', { text: info.missing + ' free loops, ' + sizeText(info.missing_mb) + ' to download.' }), info.free_mb !== null ? ' You have ' + sizeText(info.free_mb) + ' of free space.' : ''),
        h('div', { class: 'row-inline' }, btn('Download the loops', get, 'primary')),
        h('p', { class: 'dim', text: 'Licence: ' + (info.licence || 'see the release page') + '. You may use them in your own shows if you name EntheoLoom.' })].filter(Boolean));
    }
  }
  async function recheck() {
    await look();
    if (info && info.missing && !(info.free_mb !== null && info.free_mb < info.need_mb)) get();
    else if (!trouble) { sig = null; api.paint(); }
  }
  const api = {
    title: 'Get something to show', el: body,
    next: () => { const s = starterState(); return !(s && s.state === 'running' && !s.ready && !have); },
    paint() {
      const s = starterState();
      const k = JSON.stringify([s && s.state, s && s.reason, trouble, !!info, have]);
      if (k !== sig) { sig = k; draw(s); focusCard(); }
      if (s && s.state === 'running') {
        const pct = s.mb ? Math.min(100, Math.round(s.got_mb / s.mb * 100)) : 0;
        bar.style.width = pct + '%'; prog.setAttribute('aria-valuenow', String(pct));
        say(line, s.mb ? sizeText(s.got_mb) + ' of ' + sizeText(s.mb) + ' (' + pct + ' %)' : 'Starting...');
        say(more, s.ready || have ? 'There is enough to start with. You can press Next: the rest keeps coming.' : 'This can take a few minutes. Keep EntheoLoom open.');
      }
    },
  };
  look();
  return api;
}

// ---------------------------------------------------------------- 3: play
function playStep() {
  const status = h('p', { role: 'status', 'aria-live': 'polite' }), note = h('p', { class: 'dim' });
  const go = btn('Play a show', () => {
    const p = S.live && S.live.showpilot;
    cmd(p && p.on ? (p.paused_by_operator ? { cmd: 'showpilot', on: true, resume: true } : { cmd: 'showpilot', on: false }) : { cmd: 'showpilot', on: true });
  }, 'primary wl-play');
  const body = h('div', { class: 'wl-body' }, h('p', { text: 'Play some music on this computer, then press the button. EntheoLoom listens, chooses the loops and changes them with the music, all by itself.' }),
    go, status, note);
  let onSince = null;
  return {
    title: 'Play a show', el: body, next: () => true,
    paint() {
      const p = S.live && S.live.showpilot, on_ = !!(p && p.on), a = S.live && S.live.audio && S.live.audio.input;
      const paused = on_ && p.paused_by_operator, tr = S.live && S.live.transport;
      const plays = !!(tr && tr.playing && Object.values(tr.playing).some(Boolean));
      if (!on_) onSince = null; else if (onSince === null) onSince = performance.now();
      const empty = on_ && !plays && performance.now() - onSince > 6000 && /^nothing to play/.test(p.reason || '');       // the first seconds it still looks
      say(go, !on_ ? 'Play a show' : paused ? 'Go on playing' : 'Stop the show');
      go.classList.toggle('primary', !on_ || paused);
      const where = place() && place().on !== null ? 'on ' + screenName(place().on) : 'in the window called "Stage output"';
      say(status, !on_ ? '' : empty ? 'There are no loops to play yet. Press Back and download them first.' : paused ? statusText(p) : plays ? 'Playing. Look at the picture ' + where + '.' : 'Starting. The first picture comes in a few seconds, ' + where + '.');
      say(note, a && (a.ok === false || a.kind === 'none') ? 'EntheoLoom hears no sound, so the picture will change slowly and not follow the music. Check that this computer can play sound.'
        : on_ ? 'The FULL SHOW button in the middle of the page starts and stops it at any time. BLACKOUT makes the picture dark at once.' : '');
    },
  };
}

// ---------------------------------------------------------------- the card
const STEPS = [screenStep, loopsStep, playStep];
let stepEl, titleEl, slot, backBtn, nextBtn, skipBtn;
const LAST = STEPS.length - 1;

// Focus that sat on a button which is gone now goes to the card, never to the page behind it.
function focusCard() { if (card && !card.contains(document.activeElement)) card.focus(); }

function show(i) {
  if (view && view.leave) view.leave();
  step = i;
  view = STEPS[i]();
  stepEl.textContent = 'First steps, ' + (i + 1) + ' of ' + STEPS.length;
  titleEl.textContent = view.title;
  slot.replaceChildren(view.el);
  backBtn.hidden = i === 0;
  skipBtn.hidden = i === LAST;
  nextBtn.textContent = i === LAST ? 'Done' : 'Next';
  paint();
  titleEl.focus();                                  // read out, and Tab goes on from here
}

function paint() {
  if (!overlay) return;
  view.paint();
  nextBtn.disabled = !view.next();
}

export function closeWelcome() {
  if (!overlay) return;
  if (view && view.leave) view.leave();
  overlay.remove();
  overlay = card = view = null;
  markHelpSeen();                                   // the quick start does not open by itself on top of this
  postJson('/api/welcome/done', {}).catch(() => {});
  if (back && back.isConnected) back.focus();
}

function keys(e) {
  if (e.key === 'Escape') {
    e.preventDefault(); e.stopPropagation();
    if (trying()) send('back'); else closeWelcome();
  } else if (e.key === 'Tab') {
    const items = [...card.querySelectorAll('button:not([disabled])')].filter((b) => b.offsetParent);
    const at = items.indexOf(document.activeElement);
    if (e.shiftKey ? at <= 0 : at === items.length - 1) { e.preventDefault(); (e.shiftKey ? items[items.length - 1] : items[0]).focus(); }
  }
}

export function openWelcome() {
  if (overlay) return;
  closePopover();
  back = document.activeElement;
  stepEl = h('div', { class: 'qs-step' });
  titleEl = h('h2', { id: 'wl-title', tabindex: -1 });
  slot = h('div', { class: 'wl-slot' });
  backBtn = btn('Back', () => show(step - 1), '', { title: 'The step before this one.' });
  nextBtn = btn('Next', () => (step === LAST ? closeWelcome() : show(step + 1)), 'primary', { title: 'Go on.' });
  skipBtn = btn('Skip', closeWelcome, '', { title: 'Close the first steps. The ? button opens them again.' });
  const tour = btn('Show me around', () => { closeWelcome(); openHelp(0); }, '', { title: 'Six short steps through the whole panel.' });
  card = h('div', { class: 'wl', role: 'dialog', 'aria-modal': 'true', 'aria-labelledby': 'wl-title', tabindex: -1 }, stepEl, titleEl, slot,
    h('div', { class: 'row-inline wl-foot' }, skipBtn, tour, h('span', { class: 'wl-gap' }), backBtn, nextBtn));
  overlay = h('div', { class: 'wl-overlay' }, card);
  overlay.addEventListener('keydown', keys);
  document.body.appendChild(overlay);
  show(0);
}

export function initWelcome() {
  on('live', paint);
  on('starter', paint);
  on('welcome', openWelcome);
}
