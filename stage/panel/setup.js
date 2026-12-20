// The Setup sheet: a full-height overlay like the MIDI sheet, opened from the button under GO. Cards: the output flash limiter
// switch (settings.flash_limit) and its optional auto setting (settings.flash_limit_auto), the senses (settings.senses: voice, lyrics, room, raised hands), and the cards other modules add with addSetupCard (outputs and OSC: setup_outputs.js).
import { h, btn, closePopover } from './ui.js';
import { cmd } from './api.js';
import { S, on } from './state.js';
import { showRow } from './outfx.js';

let overlay = null, body = null, openBtn = null;
const cards = [];          // {build(): element, paint(live)} in the order they were added
export const setupOpen = () => !!overlay;

export function addSetupCard(card) { cards.push(card); }

export function closeSetup() {
  if (!overlay) return;
  overlay.remove();
  overlay = null; body = null;
  for (const c of cards) if (c.closed) c.closed();
  if (openBtn && openBtn.isConnected) openBtn.focus();
}

export function openSetup() {
  if (overlay) return;
  closePopover();
  const done = btn('Done', closeSetup, 'primary', { 'aria-label': 'Done', title: 'Close Setup. Every change is already applied and saved.' });
  body = h('div', { class: 'setup-body' }, [...cards].sort((a, b) => (a.order || 9) - (b.order || 9)).map((c) => c.build()));
  const sheet = h('div', { class: 'setup-sheet', role: 'dialog', 'aria-modal': 'true', 'aria-label': 'Setup', tabindex: -1 },
    h('div', { class: 'setup-head' }, h('h2', { text: 'Setup' }), done), body);
  overlay = h('div', { class: 'setup-overlay' }, sheet);
  overlay.addEventListener('pointerdown', (e) => { if (e.target === overlay) closeSetup(); });
  overlay.addEventListener('keydown', (e) => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closeSetup(); } });
  document.body.appendChild(overlay);
  sheet.focus();                              // not on a button: a stray Space must not press Done
  paint();
}

function paint() {
  if (!overlay) return;
  for (const c of cards) { try { c.paint(S.live || {}); } catch (err) { console.warn('setup card', err); } }
}

// ---------------------------------------------------------------- the flash limiter
let flashBtn = null, flashNote = null, flashAt = -1e9, flashWant = null;
let autoBtn = null, autoAt = -1e9, autoWant = null;
const FLASH_TIP = 'Flash limiter: holds back full-screen flashing above three flashes a second, for people who are sensitive to flashing. '
  + 'It is off unless you switch it on here, and it stays as you leave it.';
const AUTO_TIP = 'Also limit while an automatic performer plays: with this on, the flash limiter is in force while the Full show, '
  + 'the co-pilot, the assistant or an AI agent plays, or while you fly a 3D model by hand. Off unless you switch it on here.';
const AUTO_WHO = { showpilot: 'the Full show plays', copilot: 'the co-pilot plays', assistant: 'the assistant or an agent plays', humanfly: 'you fly a 3D model by hand' };
addSetupCard({
  order: 3,
  build() {
    flashBtn = h('button', { type: 'button', class: 'btn toggle setup-switch', 'aria-label': 'Flash limiter', 'aria-pressed': 'false', title: FLASH_TIP });
    flashBtn.addEventListener('click', () => {
      const on_ = flashBtn.getAttribute('aria-pressed') !== 'true';
      flashWant = on_; flashAt = performance.now();
      cmd({ cmd: 'settings', flash_limit: on_ });
      this.paint(S.live || {});
    });
    autoBtn = h('button', { type: 'button', class: 'btn toggle setup-switch', 'aria-label': 'Flash limiter for automatic performers', 'aria-pressed': 'false', title: AUTO_TIP });
    autoBtn.addEventListener('click', () => {
      const on_ = autoBtn.getAttribute('aria-pressed') !== 'true';
      autoWant = on_; autoAt = performance.now();
      cmd({ cmd: 'settings', flash_limit_auto: on_ });
      this.paint(S.live || {});
    });
    return h('section', { class: 'setup-card', 'aria-label': 'Flash limiter' },
      h('h3', { text: 'Flash limiter' }),
      h('div', { class: 'setup-line' }, flashBtn, h('span', { text: 'Hold back full-screen flashing above three a second' })),
      h('div', { class: 'setup-line' }, autoBtn, h('span', { text: 'Also limit while an automatic performer plays' })),
      flashNote = h('p', { class: 'dim flash-forced', hidden: '' }),
      h('p', { class: 'dim', text: 'Both off unless switched on: nothing turns the limiter on by itself, whoever plays. While it holds a flash back, FLASH LIMIT shows on the OUTPUT monitor. A strobe or a hard flash on the beat then looks softer.' }));
  },
  paint(live) {
    if (!flashBtn) return;
    const known = live.settings && typeof live.settings.flash_limit === 'boolean';
    const v = performance.now() - flashAt < 1500 && flashWant !== null ? flashWant : !!(known && live.settings.flash_limit);
    flashBtn.setAttribute('aria-pressed', String(v));
    flashBtn.classList.toggle('on', v);
    flashBtn.textContent = v ? 'On' : 'Off';
    flashBtn.disabled = !known && performance.now() - flashAt > 1500;
    const aknown = live.settings && typeof live.settings.flash_limit_auto === 'boolean';
    const av = performance.now() - autoAt < 1500 && autoWant !== null ? autoWant : !!(aknown && live.settings.flash_limit_auto);
    autoBtn.setAttribute('aria-pressed', String(av));
    autoBtn.classList.toggle('on', av);
    autoBtn.textContent = av ? 'On' : 'Off';
    autoBtn.disabled = !aknown && performance.now() - autoAt > 1500;
    // live.flash_limit: {on, setting, auto, by}. The note shows only when the auto setting is what puts it in force.
    const fl = live.flash_limit, byAuto = !!(fl && fl.on && fl.by && fl.auto && !fl.setting);
    flashNote.hidden = !byAuto;
    if (byAuto) flashNote.textContent = 'Flash limiter: on while ' + (AUTO_WHO[fl.by] || 'an automatic performer plays') + ' (your auto setting). Your switch is not changed.';
    if (flashBtn.disabled) flashBtn.title = 'This Stage does not report the flash limiter setting.';
    else if (flashBtn.title !== FLASH_TIP) flashBtn.title = FLASH_TIP;
    if (autoBtn.disabled) autoBtn.title = 'This Stage does not report the automatic performer setting.';
    else if (autoBtn.title !== AUTO_TIP) autoBtn.title = AUTO_TIP;
  },
  closed() { flashBtn = flashNote = autoBtn = null; },
});

// ---------------------------------------------------------------- the senses: voice, lyrics, the room through a camera
const SENSES = [
  ['voice', 'Voice', 'Listen for singing or speech in the music', 'Voice: a small model on this computer listens for a voice in the music, so a control can follow "Voice (singing or speech)" and the Full show can leave room for a singer.'],
  ['lyrics', 'Lyrics (experimental)', 'Turn sung phrases into text', 'Lyrics, experimental: turns finished sung or spoken phrases into text with a speech model on this computer. The sound never leaves this computer and nothing is saved. Needs Voice.'],
  ['room', 'Room', 'Read movement from a camera that is playing', 'Room: while a camera source plays, Stage reads how much the room moves and where. Only those numbers are used: no picture is kept or sent anywhere.'],
  ['pose', 'Raised hands (experimental)', 'Look for raised hands in the camera picture', 'Raised hands, experimental: a pose model on this computer looks for raised hands a few times a second. Needs Room, the mediapipe package and a model file.'],
  ['share_lyrics', 'Share lyrics with AI', 'Let the Assistant and AI agents read the last lyric lines', 'Share lyrics with AI: off, the words Stage hears stay on this computer. On, the last few lyric lines are part of what the Assistant (an AI service) and connected AI agents are told. Needs Lyrics.'],
];
const sense = { btns: {}, want: {}, at: {}, status: null, lines: null };
addSetupCard({
  order: 4,
  build() {
    sense.status = h('p', { class: 'dim', 'data-ui': 'setup.senses_status', role: 'status' });
    sense.lines = h('p', { class: 'senses-lines', 'data-ui': 'setup.senses_lyrics', hidden: true });
    const rows = SENSES.map(([key, name, what, tip]) => {
      const b = h('button', { type: 'button', class: 'btn toggle setup-switch', 'aria-label': name, 'aria-pressed': 'false', title: tip, 'data-ui': 'setup.sense_' + key });
      b.addEventListener('click', () => {
        const v = b.getAttribute('aria-pressed') !== 'true';
        sense.want[key] = v; sense.at[key] = performance.now();
        cmd({ cmd: 'settings', senses: { [key]: v } });
        this.paint(S.live || {});
      });
      sense.btns[key] = b;
      return h('div', { class: 'setup-line' }, b, h('span', { text: name + ': ' + what }));
    });
    return h('section', { class: 'setup-card', 'aria-label': 'Senses' },
      h('h3', { text: 'Senses' }), rows, sense.status, sense.lines,
      h('p', { class: 'dim', text: 'Everything here runs on this computer. Sound and camera pictures are never saved or sent anywhere; only numbers (and, with Lyrics on, the last few lines of text) are kept, in memory. The Assistant and AI agents are told those numbers; they are told the lyric lines only with Share lyrics with AI on.' }));
  },
  paint(live) {
    if (!sense.status) return;
    const cfg = live.settings && live.settings.senses;
    const now = performance.now();
    for (const [key] of SENSES) {
      const b = sense.btns[key];
      const fresh = now - (sense.at[key] || -1e9) < 1500;
      const v = fresh ? !!sense.want[key] : !!(cfg && cfg[key]);
      b.setAttribute('aria-pressed', String(v));
      b.classList.toggle('on', v);
      b.textContent = v ? 'On' : 'Off';
      b.disabled = !cfg && !fresh;
    }
    const said = [];
    const vs = live.audio && live.audio.voice_status;
    if (cfg && cfg.voice && vs) said.push('Voice: ' + (vs.state === 'ready' ? (live.audio.voice_on ? 'a voice is heard' : 'listening') : vs.detail || vs.state));
    const room = live.room;
    if (cfg && cfg.room && room) said.push('Room: ' + (room.on ? 'movement ' + Math.round((Number(room.motion) || 0) * 100) + ' %' : 'no camera is playing'));
    if (cfg && cfg.pose && room && room.pose && room.pose.detail) said.push('Raised hands: ' + room.pose.detail);
    const ly = live.lyrics;
    if (cfg && cfg.lyrics && ly && ly.detail) said.push('Lyrics: ' + ly.detail);
    const text = cfg ? said.join('. ') : 'This Stage does not report the senses.';
    if (sense.status.textContent !== text) sense.status.textContent = text;
    const lines = ly && ly.on && Array.isArray(ly.lines) ? ly.lines.filter((x) => typeof x === 'string').join('\n') : '';
    if (sense.lines.textContent !== lines) sense.lines.textContent = lines;
    sense.lines.hidden = !lines;
  },
  closed() { sense.btns = {}; sense.status = null; sense.lines = null; },
});

export function initSetup() {
  openBtn = btn('Setup', () => (overlay ? closeSetup() : openSetup()), 'setup-btn', { 'data-ui': 'setup.open', 'aria-label': 'Setup',
    title: 'Setup: projectors and output windows, OSC, the flash limiter and the senses (voice, room).' });
  showRow().appendChild(openBtn);
  on('live', paint);
}
