// Mobile-first phone control surface for headless / Lean Mode Stage.
// Auto-selected on small touch screens or `?phone=1`. Keeps essentials up front with large touch targets,
// collapses secondary tools, skips heavy thumbnails/monitors by default, throttles telemetry, shows a
// clear stale/reconnect banner with backoff, and defensively displays `lean` state when present.
import { h, btn, makeSelect, clamp } from './ui.js';
import { cmd, sender, getJson, getBlob, postJson, newGesture, setToken } from './api.js';
import { S, LISTS, TRANSITION_LABEL, slotAt, withTransition, on, emit, setTelemetryConfig, retryNow, pushNotice } from './state.js';
import { goNow, goImmediately, cancelNow, setMonitorsEnabled } from './monitors.js';
import { setThumbsEnabled, tint } from './thumbs.js';
import { confirmDialog } from './dialog.js';
import { addSetupCard, closeSetup } from './setup.js';
import { darkNote, paintDark } from './dark_note.js';
import { statusText as showpilotStatusText } from './showpilot.js';
import { createFlyControl } from './fly.js';
import { starterManifest, startStarter, sizeText } from './browser.js';
import { openTouchMap, initTouchMap } from './touchmap.js';
import { wallPhotoCard } from './mapping_photo.js';
import { playCard } from './play_along.js';
import { focusRow } from './focus_chart.js';
import { whoChip } from './ai_view.js';
import { linkPart } from './link.js';
import { detectPhoneMode, parseTelemetryRate, formatLeanState, formatCapabilityGate } from './phone_logic.js';

let active = false;
let built = false;
let repaintPhone = null;
let rateHz = 4;
let directLaunch = false;
let rootEl = null;

export function isPhoneMode() {
  return active;
}

export function detectInitialPhoneMode() {
  const coarse = !!(window.matchMedia && window.matchMedia('(pointer: coarse)').matches);
  return detectPhoneMode({
    search: window.location ? window.location.search : '',
    width: window.innerWidth || 1280,
    coarsePointer: coarse,
    maxTouchPoints: (navigator && navigator.maxTouchPoints) || 0,
  });
}

function setUrlPhoneParam(on_) {
  try {
    const u = new URL(window.location.href);
    u.searchParams.set('phone', on_ ? '1' : '0');
    window.history.replaceState(null, '', u.pathname + u.search + u.hash);
  } catch { /* ignore */ }
}

export function setPhoneMode(on_, updateUrl = false) {
  active = !!on_;
  document.body.classList.toggle('phone-mode', active);
  if (rootEl) rootEl.hidden = !active;
  setMonitorsEnabled(!active);
  setThumbsEnabled(!active);
  setTelemetryConfig({ phoneMode: active, rateHz });
  if (updateUrl) setUrlPhoneParam(active);
  if (active && rootEl) {
    if (!built) {
      rootEl.prepend(buildPhoneUi(rootEl));          // BLACKOUT, FREEZE and who plays, before everything else
      built = true;
    } else if (repaintPhone) {
      repaintPhone();
    }
  }
}

export function initPhone(root) {
  rootEl = root;
  rateHz = parseTelemetryRate(window.location ? window.location.search : '', 4);
  const initial = detectInitialPhoneMode();
  initTouchMap();
  setPhoneMode(initial, false);

  // Desktop Setup card: lets a desktop operator toggle the projector QR overlay, rotate the token, or switch to Phone view.
  let cardInfo = null, cardQrBtn = null;
  const paintCard = (p) => {
    if (!p) return;
    if (cardQrBtn && typeof p.overlay === 'boolean') {
      cardQrBtn.textContent = p.overlay ? 'On' : 'Off';
      cardQrBtn.classList.toggle('on', p.overlay);
      cardQrBtn.setAttribute('aria-pressed', String(p.overlay));
    }
    if (cardInfo && p.display_url) {
      cardInfo.textContent = (p.lan_enabled ? 'LAN: ' : 'Local only: ') + p.display_url + ' (token v' + (p.token_version || 1) + ')';
    }
  };
  const fetchCard = async () => {
    try { paintCard(await getJson('/api/pairing', 4000)); } catch { /* older server */ }
  };
  addSetupCard({
    order: 5,
    build() {
      cardInfo = h('p', { class: 'dim', text: 'Checking pairing status...' });
      cardQrBtn = btn('Off', async () => {
        try {
          const res = await postJson('/api/pairing/overlay', { toggle: true }, 4000);
          paintCard({ overlay: !!(res && res.overlay) });
        } catch (err) { pushNotice('Could not toggle projector QR: ' + String(err.message || err)); }
      }, 'toggle setup-switch', { 'aria-label': 'Projector QR overlay', 'aria-pressed': 'false' });
      const rotBtn = btn('Rotate token', () => {
        confirmDialog({
          title: 'Rotate panel token?',
          lines: ['Every other device holding the old link will be disconnected.', 'This browser stays connected with the new token.'],
          ok: 'Rotate token',
          onOk: async () => {
            try {
              const res = await postJson('/api/pairing/rotate', {}, 4000);
              if (res && res.token) {
                setToken(res.token);
                pushNotice('Token rotated (v' + (res.token_version || '?') + ').', true);
                fetchCard();
              }
            } catch (err) { pushNotice('Token rotation failed: ' + String(err.message || err)); }
          },
        });
      }, 'danger');
      const mapBtn = btn('Map by touch', () => { closeSetup(); openTouchMap(); }, '', { title: 'The mapping page for a touch screen: one finger, large corners.' });
      const phoneBtn = btn('Open Phone view', () => { closeSetup(); setPhoneMode(true, true); }, '');
      fetchCard();
      return h('section', { class: 'setup-card', 'aria-label': 'Phone and pairing' },
        h('h3', { text: 'Phone & Pairing' }),
        h('div', { class: 'setup-line' }, cardQrBtn, h('span', { text: 'Show pairing QR code on projector output (Q key also toggles it)' })),
        darkNote(),
        cardInfo,
        h('div', { class: 'setup-line' }, phoneBtn, mapBtn, rotBtn));
    },
    paint() {},
    closed() { cardInfo = null; cardQrBtn = null; },
  });
}

// The full panel's Play along card, in the Setup sheet.
let deskPlay = null;
addSetupCard({
  order: 0,
  build() {
    deskPlay = playCard();
    return h('section', { class: 'setup-card wide', 'aria-label': 'Play along' }, h('h3', { text: 'Play along' }), deskPlay.el);
  },
  paint() {},
  closed() { if (deskPlay) deskPlay.closed(); deskPlay = null; },
});

function buildPhoneUi(root) {
  // ---------------------------------------------------------------- 1. Stale / Reconnect Banner
  const staleMsg = h('span', { class: 'phone-stale-msg', text: 'Connection lost: display is stale.' });
  const retryBtn = btn('Retry now', () => retryNow(), 'phone-btn', { 'aria-label': 'Retry connection now' });
  const reloadBtn = btn('Reload', () => window.location.reload(), 'phone-btn', { hidden: true, 'aria-label': 'Reload page' });
  const staleBanner = h('div', { class: 'phone-stale', role: 'alert', hidden: true, 'data-ui': 'phone.stale' },
    staleMsg, h('div', { class: 'phone-row' }, retryBtn, reloadBtn));

  // ---------------------------------------------------------------- 2. Top Status & Lean Badge
  const connDot = h('span', { class: 'phone-dot', 'aria-hidden': 'true' });
  const statLine = h('div', { class: 'phone-stat-line', text: 'Connecting...' });
  const statSub = h('div', { class: 'phone-stat-sub', text: '' });
  const desktopBtn = btn('Desktop', () => setPhoneMode(false, true), 'phone-mode-btn', {
    'aria-label': 'Switch to desktop panel',
    title: 'Switch to the full desktop layout (?phone=0)',
  });
  const figuresBtn = btn('Figures', () => { window.location.hash = '#figures'; setPhoneMode(false, true); }, 'phone-mode-btn', {
    'aria-label': 'Open the Figures tab', title: 'Figures that play with the room: opens that tab of the full panel, which also fits a phone',
  });
  const topBar = h('header', { class: 'phone-top', 'data-ui': 'phone.status' },
    connDot, h('div', { class: 'phone-stat-main' }, statLine, statSub), figuresBtn, desktopBtn);

  const leanSummary = h('span');
  const leanDetails = h('span', { class: 'phone-lean-details', hidden: true });
  const leanGateLine = h('span', { class: 'phone-lean-gate-line', hidden: true });
  const leanBox = h('div', { class: 'phone-lean', role: 'status', hidden: true, 'data-ui': 'phone.lean' },
    leanSummary, leanDetails, leanGateLine);

  // ---------------------------------------------------------------- 3. Panic & Master Fader
  const blackBtn = btn('BLACKOUT', () => {
    const dark = !!(S.live && S.live.safety && S.live.safety.blackout);
    cmd({ cmd: 'blackout', op: dark ? 'off' : 'on' });
  }, 'phone-btn phone-blackout', { 'aria-pressed': 'false', 'data-ui': 'phone.blackout' });

  const freezeBtn = btn('FREEZE', () => {
    const frozen = !!(S.live && S.live.safety && S.live.safety.frozen);
    cmd({ cmd: 'freeze', op: frozen ? 'off' : 'on' });
  }, 'phone-btn phone-freeze', { 'aria-pressed': 'false', 'data-ui': 'phone.freeze' });

  const masterVal = h('span', { class: 'cval', text: '100%' });
  const masterIn = h('input', {
    type: 'range', min: 0, max: 1, step: 0.005, value: 1,
    'aria-label': 'Master output level', 'data-ui': 'phone.master',
  });
  let masterDown = false, masterG = null, masterRel = -1e9;
  masterIn.addEventListener('pointerdown', () => { masterDown = true; masterG = newGesture(); });
  for (const ev of ['pointerup', 'pointercancel']) {
    masterIn.addEventListener(ev, () => { masterDown = false; masterRel = performance.now(); masterG = null; });
  }
  masterIn.addEventListener('input', () => {
    const v = clamp(Number(masterIn.value) || 0, 0, 1);
    masterVal.textContent = Math.round(v * 100) + '%';
    sender.sendCoalesced('set:comp/master', { cmd: 'set', path: 'comp/master', value: v, g: masterG || newGesture() });
  });
  const masterWrap = h('div', { class: 'phone-master' },
    h('div', { class: 'phone-master-head' }, h('span', { text: 'Master' }), masterVal),
    masterIn);

  // BLACKOUT, FREEZE and who plays: at the top of the window at every moment, also when the page is scrolled and under a question (safe_top.js)
  const who = whoChip(null);
  on('live', who.paint);
  const panicBar = h('section', { class: 'phone-panic', 'aria-label': 'Always there: blackout, freeze and who plays' }, h('div', { class: 'phone-panic-row' }, blackBtn, freezeBtn), who.el);
  const panicCard = h('section', { class: 'phone-card', 'aria-label': 'Master' }, masterWrap);

  const wallPhoto = wallPhotoCard();          // hidden unless automatic mapping has its still pattern on the wall

  // ---------------------------------------------------------------- 4. Launch (GO / Scenes / Clips) & Transitions
  const goSub = h('small', { text: 'nothing cued' });
  const goBtn = h('button', {
    type: 'button', class: 'phone-go', onclick: () => goNow(),
    'aria-label': 'Go', 'data-ui': 'phone.go',
  }, h('b', { text: 'GO' }), goSub);
  const nowBtn = btn('NOW', () => goImmediately(), 'phone-btn phone-now', { 'aria-label': 'Go now' });
  const cancelBtn = btn('CANCEL', () => cancelNow(), 'phone-btn phone-cancel', { hidden: true, 'aria-label': 'Cancel cue' });

  const decksWrap = h('div', { class: 'phone-decks', role: 'tablist', 'aria-label': 'Decks' });
  const tapModeBtn = btn('Tap: Cue', () => {
    directLaunch = !directLaunch;
    tapModeBtn.textContent = directLaunch ? 'Tap: Launch' : 'Tap: Cue';
    tapModeBtn.classList.toggle('on', directLaunch);
    tapModeBtn.setAttribute('aria-pressed', String(directLaunch));
  }, 'phone-btn', { 'aria-pressed': 'false', title: 'Choose whether tapping a clip/column cues it or launches it right away.' });

  const colsWrap = h('div', { class: 'phone-cols', 'data-ui': 'phone.columns' });
  const layersWrap = h('div', { class: 'phone-layers', 'data-ui': 'phone.clips' });

  // Transitions synced with S.ui
  const unitSel = makeSelect(LISTS.units, S.ui.unit, (v) => {
    S.ui.unit = v;
    emit('ui');
    cmd({ cmd: 'settings', launch_unit: v });
  });
  unitSel.el.setAttribute('aria-label', 'Launch on');
  let lastDegTrSig = '';
  const trOpts = (degMap) => {
    const dm = (degMap && typeof degMap === 'object') ? degMap : {};
    return [['layer', 'Layer default'], ...LISTS.transitions.map((k) => {
      const base = TRANSITION_LABEL[k] || k;
      return [k, dm[k] ? base + ' (' + (TRANSITION_LABEL[dm[k]] || dm[k]) + ' in Lean)' : base];
    })];
  };
  const trSel = makeSelect(trOpts(), S.ui.trKind, (v) => {
    S.ui.trKind = v;
    trBeatsWrap.hidden = v === 'layer' || v === 'cut';
    emit('ui');
  });
  trSel.el.setAttribute('aria-label', 'Transition kind');
  const trBeats = makeSelect([0.5, 1, 2, 4, 8, 16].map((b) => [b, b + (b === 1 ? ' beat' : ' beats')]), S.ui.trBeats, (v) => {
    S.ui.trBeats = Number(v);
    emit('ui');
  });
  trBeats.el.setAttribute('aria-label', 'Transition beats');
  const trBeatsWrap = h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Length' }), trBeats.el);
  trBeatsWrap.hidden = S.ui.trKind === 'layer' || S.ui.trKind === 'cut';

  const fillSelect = (el, pairs) => {
    const prev = el.value;
    el.replaceChildren(...pairs.map(([v, l]) => h('option', { value: String(v), text: l })));
    el.value = prev;
  };
  on('meta', () => {
    fillSelect(unitSel.el, LISTS.units);
    const dm = S.live && S.live.lean && S.live.lean.active ? S.live.lean.degraded_transitions : null;
    fillSelect(trSel.el, trOpts(dm));
  });
  on('ui', () => {
    unitSel.set(S.ui.unit);
    trSel.set(S.ui.trKind);
    trBeats.set(S.ui.trBeats);
    trBeatsWrap.hidden = S.ui.trKind === 'layer' || S.ui.trKind === 'cut';
  });

  const transGrid = h('div', { class: 'phone-trans', 'data-ui': 'phone.transitions' },
    h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Launch on' }), unitSel.el),
    h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Transition' }), trSel.el),
    trBeatsWrap);

  const launchCard = h('section', { class: 'phone-card', 'aria-label': 'Scene and clip launch' },
    h('div', { class: 'phone-go-row' }, goBtn, nowBtn, cancelBtn),
    h('div', { class: 'phone-row' }, decksWrap, tapModeBtn),
    colsWrap,
    layersWrap,
    transGrid);

  // ---------------------------------------------------------------- 5. Collapsed: Fly-Through (reuses fly.js)
  const flyCtrl = createFlyControl();
  const flyAcc = h('details', { class: 'phone-acc' },
    h('summary', { text: 'Fly-through (Move / Look)' }),
    h('div', { class: 'phone-acc-body' }, flyCtrl.el));

  // ---------------------------------------------------------------- 6. Collapsed: Theme & Show Box
  const spStatus = h('p', { class: 'dim', role: 'status', text: 'Full show is off.' });
  const spToggle = btn('Start Full Show', () => {
    const p = S.live && S.live.showpilot;
    const on_ = !!(p && p.on);
    const paused = !!(p && p.on && p.paused_by_operator);
    if (paused) cmd({ cmd: 'showpilot', on: true, resume: true });
    else cmd({ cmd: 'showpilot', on: !on_ });
  }, 'phone-btn', { 'aria-label': 'Start or stop Full Show' });
  const spStyles = ['calm', 'flow', 'peak'].map((st) => btn(st[0].toUpperCase() + st.slice(1), () => {
    const p = S.live && S.live.showpilot;
    cmd({ cmd: 'showpilot', on: !!(p && p.on), style: st });
  }, 'phone-btn', { 'data-style': st, 'aria-pressed': 'false' }));
  const spEvery = makeSelect([4, 8, 16, 32].map((n) => [n, 'Every ' + n + ' bars']), 8, (v) => {
    const p = S.live && S.live.showpilot;
    cmd({ cmd: 'showpilot', on: !!(p && p.on), scene_bars: Number(v) });
  });
  spEvery.el.setAttribute('aria-label', 'Scene change cadence');

  // Theme prompt via Assistant API (lazy check when opened)
  const themeInput = h('input', {
    type: 'text', class: 'txt', maxlength: 400,
    placeholder: 'Theme / mood prompt (e.g. deep indigo slow ocean)',
    'aria-label': 'Theme show prompt',
  });
  const themeSend = btn('Send', () => sendThemePrompt(), 'phone-btn primary');
  const themeApply = btn('Apply', () => applyLatestTheme(), 'phone-btn primary', { hidden: true });
  const themeStop = btn('Stop AI', () => stopThemeAi(), 'phone-btn danger', { hidden: true });
  const themeNote = h('p', { class: 'dim', text: '' });
  let lastThemeId = null;

  async function refreshThemeState() {
    try {
      const st = await getJson('/api/assistant', 4000);
      const enabled = !!(st && st.enabled);
      themeInput.disabled = !enabled;
      themeSend.disabled = !enabled;
      themeStop.hidden = !(st && (st.busy || st.autopilot));
      if (!enabled) {
        themeNote.textContent = 'Assistant is off. Turn it on in Desktop > Assistant to steer shows by text prompt.';
        themeApply.hidden = true;
        return;
      }
      const conv = Array.isArray(st.conversation) ? st.conversation : [];
      const latest = conv.length ? conv[conv.length - 1] : null;
      if (latest) {
        lastThemeId = latest.id;
        const hasPending = Array.isArray(latest.commands) && latest.commands.some((c) => c.status === 'pending');
        themeApply.hidden = !hasPending;
        themeNote.textContent = latest.status === 'thinking' ? 'Thinking...' : (latest.say || ('Status: ' + latest.status));
      } else {
        themeApply.hidden = true;
        themeNote.textContent = 'Type a theme or mood to propose the next look in preview.';
      }
    } catch {
      themeInput.disabled = true;
      themeSend.disabled = true;
      themeApply.hidden = true;
      themeNote.textContent = 'Assistant is not available on this Stage.';
    }
  }
  async function sendThemePrompt() {
    const text = themeInput.value.trim();
    if (!text) return;
    themeNote.textContent = 'Sending theme...';
    try {
      await postJson('/api/assistant/ask', { text, mode: 'suggest', target: 'next' }, 5000);
      themeInput.value = '';
      setTimeout(refreshThemeState, 600);
    } catch (err) {
      themeNote.textContent = 'Theme request failed: ' + String(err.message || err);
    }
  }
  async function applyLatestTheme() {
    if (lastThemeId === null) return;
    try {
      await postJson('/api/assistant/apply', { id: lastThemeId }, 5000);
      themeApply.hidden = true;
      themeNote.textContent = 'Applied to NEXT. Press GO to take it live.';
    } catch (err) {
      themeNote.textContent = 'Apply failed: ' + String(err.message || err);
    }
  }
  async function stopThemeAi() {
    try { await postJson('/api/assistant/stop', {}, 4000); refreshThemeState(); } catch { /* ignore */ }
  }

  const showLabel = h('p', { class: 'dim', text: 'Show: Untitled' });
  const showsList = h('div', { class: 'phone-shows' });

  const themeAcc = h('details', { class: 'phone-acc', 'data-ui': 'phone.theme' },
    h('summary', { text: 'Theme & Show' }),
    h('div', { class: 'phone-acc-body' },
      h('div', { class: 'phone-row' }, spToggle, spEvery.el),
      h('div', { class: 'phone-styles', role: 'group', 'aria-label': 'Full show style' }, ...spStyles),
      spStatus,
      h('div', { class: 'sub', text: 'THEME PROMPT' }),
      h('div', { class: 'phone-theme-form' }, themeInput, themeSend),
      h('div', { class: 'phone-row' }, themeApply, themeStop),
      themeNote,
      h('div', { class: 'sub', text: 'SAVED SHOWS' }),
      showLabel,
      showsList));
  themeAcc.addEventListener('toggle', () => { if (themeAcc.open) refreshThemeState(); });

  // ---------------------------------------------------------------- 7. Collapsed: Tempo & Sound
  const tempoBpm = h('b', { text: '-- BPM' });
  const levelFill = h('i');
  const kDot = h('span', { class: 'dot', text: 'K' });
  const sDot = h('span', { class: 'dot', text: 'S' });
  const hDot = h('span', { class: 'dot', text: 'H' });
  const tempoAcc = h('details', { class: 'phone-acc' },
    h('summary', { text: 'Tempo & Sound' }),
    h('div', { class: 'phone-acc-body' },
      h('div', { class: 'phone-row' }, tempoBpm, h('div', { class: 'dots' }, kDot, sDot, hDot)),
      h('div', { class: 'phone-tempo-row' },
        btn('TAP', () => sender.sendNow({ cmd: 'tap', t: performance.now() }), 'phone-btn primary'),
        btn('RESYNC', () => cmd({ cmd: 'resync' }), 'phone-btn'),
        btn('1/2', () => cmd({ cmd: 'half' }), 'phone-btn', { 'aria-label': 'Half tempo' }),
        btn('2x', () => cmd({ cmd: 'double' }), 'phone-btn', { 'aria-label': 'Double tempo' })),
      h('div', { class: 'phone-meter-bar', 'aria-label': 'Sound level' }, levelFill),
      linkPart().el));

  // ---------------------------------------------------------------- 8. Collapsed: Status, Telemetry & Pairing
  const statusDetail = h('p', { class: 'dim', text: 'Waiting for Stage...' });
  const rateSel = makeSelect([[2, '2 Hz (battery saver)'], [4, '4 Hz (default)'], [8, '8 Hz (smooth)'], [15, '15 Hz (full)']], rateHz, (v) => {
    rateHz = Number(v);
    setTelemetryConfig({ phoneMode: active, rateHz });
  });
  rateSel.el.setAttribute('aria-label', 'Telemetry update rate');

  const snapImg = h('img', { class: 'phone-snap', alt: 'Output snapshot', hidden: true });
  let snapUrl = null;
  const snapBtn = btn('Fetch output snapshot', async () => {
    try {
      const b = await getBlob('/monitor/output.jpg');
      if (!b) { pushNotice('No output monitor frame available (Lean headless skips monitor readback).', true); return; }
      if (snapUrl) URL.revokeObjectURL(snapUrl);
      snapUrl = URL.createObjectURL(b);
      snapImg.src = snapUrl;
      snapImg.hidden = false;
    } catch { pushNotice('Could not load output snapshot.', true); }
  }, 'phone-btn');

  const pairInfo = h('p', { class: 'dim', text: '' });
  const qrOverlayBtn = btn('Projector QR: Off', async () => {
    try {
      const res = await postJson('/api/pairing/overlay', { toggle: true }, 4000);
      paintPairing({ overlay: !!(res && res.overlay) });
    } catch (err) { pushNotice('Could not toggle projector QR: ' + String(err.message || err)); }
  }, 'phone-btn', { 'aria-pressed': 'false', 'data-ui': 'phone.qr_overlay' });

  const rotateBtn = btn('Rotate token', () => {
    confirmDialog({
      title: 'Rotate panel token?',
      lines: [
        'Every other phone or browser using the old link will be disconnected at once.',
        'This phone stays connected with the new token.',
      ],
      ok: 'Rotate token',
      onOk: async () => {
        try {
          const res = await postJson('/api/pairing/rotate', {}, 4000);
          if (res && res.token) {
            setToken(res.token);
            pushNotice('Token rotated (v' + (res.token_version || '?') + '). Old links are now invalid.', true);
            refreshPairing();
          }
        } catch (err) { pushNotice('Token rotation failed: ' + String(err.message || err)); }
      },
    });
  }, 'phone-btn danger', { 'data-ui': 'phone.rotate_token' });

  function paintPairing(p) {
    if (!p) return;
    if (typeof p.overlay === 'boolean') {
      qrOverlayBtn.textContent = p.overlay ? 'Projector QR: On' : 'Projector QR: Off';
      qrOverlayBtn.classList.toggle('on', p.overlay);
      qrOverlayBtn.setAttribute('aria-pressed', String(p.overlay));
    }
    if (p.display_url) {
      pairInfo.textContent = (p.lan_enabled ? 'LAN: ' : 'Local: ') + p.display_url + ' · token v' + (p.token_version || 1);
    }
  }

  async function refreshPairing() {
    try { paintPairing(await getJson('/api/pairing', 4000)); } catch { /* older server */ }
  }

  const leanGateBox = h('div', { class: 'phone-gate', hidden: true, 'data-ui': 'phone.lean_gate' });
  let lastGateSig = '';
  let cachedLeanCatalog = null;

  function renderGateBox(gate) {
    if (!gate) {
      leanGateBox.hidden = true;
      return;
    }
    const sig = JSON.stringify({
      on: gate.on.map((x) => x.id),
      deg: gate.degraded.map((x) => x.id + ':' + (x.degradedTo || '')),
      off: gate.off.map((x) => x.id),
      tr: gate.degradedTransitions,
      fx: gate.blockedEffects,
      gn: gate.blockedGenerators,
    });
    if (sig === lastGateSig) return;
    lastGateSig = sig;
    const rows = [h('div', { class: 'sub', text: 'CAPABILITY GATE' })];
    if (gate.on.length) {
      rows.push(h('div', { class: 'phone-gate-row' },
        h('span', { class: 'phone-gate-tag on', text: 'ON' }),
        h('span', { text: gate.on.map((x) => x.id).join(', ') })));
    }
    if (gate.degraded.length) {
      rows.push(h('div', { class: 'phone-gate-row' },
        h('span', { class: 'phone-gate-tag deg', text: 'DEGRADED' }),
        h('span', { text: gate.degraded.map((x) => x.degradedTo ? x.id + ' -> ' + x.degradedTo : x.id).join(', ') })));
    }
    if (gate.off.length) {
      rows.push(h('div', { class: 'phone-gate-row' },
        h('span', { class: 'phone-gate-tag off', text: 'OFF' }),
        h('span', { text: gate.off.map((x) => x.id).join(', ') })));
    }
    if (gate.blockedEffects.length) {
      rows.push(h('div', { class: 'phone-gate-row' },
        h('span', { class: 'phone-gate-tag baked', text: 'BAKED FX' }),
        h('span', { text: gate.blockedEffects.join(', ') })));
    }
    if (gate.blockedGenerators.length) {
      rows.push(h('div', { class: 'phone-gate-row' },
        h('span', { class: 'phone-gate-tag baked', text: 'BAKED SCENES' }),
        h('span', { text: gate.blockedGenerators.join(', ') })));
    }
    leanGateBox.replaceChildren(...rows);
    leanGateBox.hidden = false;
  }

  async function refreshLeanCatalog() {
    try {
      cachedLeanCatalog = await getJson('/api/lean', 4000);
      if (cachedLeanCatalog && cachedLeanCatalog.summary && cachedLeanCatalog.summary.active) {
        renderGateBox(formatCapabilityGate(cachedLeanCatalog));
      }
    } catch { /* older server without /api/lean */ }
  }

  const sysAcc = h('details', { class: 'phone-acc' },
    h('summary', { text: 'Status, Telemetry & Pairing' }),
    h('div', { class: 'phone-acc-body' },
      focusRow('phone'),                            // held in the hand while standing at the lens
      statusDetail,
      leanGateBox,
      h('label', { class: 'fld' }, h('span', { class: 'clabel', text: 'Telemetry rate (slower when hidden)' }), rateSel.el),
      h('div', { class: 'phone-row' }, qrOverlayBtn, rotateBtn), darkNote(),
      pairInfo,
      snapBtn,
      snapImg));
  sysAcc.addEventListener('toggle', () => {
    if (sysAcc.open) {
      refreshPairing();
      if (S.live && S.live.lean && S.live.lean.active) refreshLeanCatalog();
    }
  });

  // Hardly any loops yet (a new tablet package holds three test loops): offer the free ones.
  // Left on when a browser went away in the middle of mapping: one tap clears the wall.
  const linesBtn = btn('Outlines are on the wall. Switch them off', () => cmd({ cmd: 'surf', op: 'outline', on: false }), 'phone-btn', { hidden: true, 'data-ui': 'phone.outline' });
  on('live', (l) => { linesBtn.hidden = !(l && l.mapping && l.mapping.outline); });
  const loopsWords = h('span', { class: 'dim', role: 'status', text: 'Only a few loops are here. The free starter loops need the internet once.' });
  const loopsBtn = btn('Get the starter loops', async () => {
    loopsBtn.disabled = true;
    try {
      const i = await starterManifest();
      if (!i.missing) { loopsWords.textContent = 'You have the starter loops.'; return; }
      if (i.free_mb !== null && i.free_mb < i.need_mb) { loopsWords.textContent = 'They need ' + sizeText(i.need_mb) + ' free, and ' + sizeText(i.free_mb) + ' is left.'; loopsBtn.disabled = false; return; }
      await startStarter();
    } catch { loopsWords.textContent = 'They could not be reached. Is there internet? Then try again.'; loopsBtn.disabled = false; }
  }, 'phone-btn', { 'data-ui': 'phone.loops' });
  const loopsCard = h('section', { class: 'phone-card', hidden: true, 'aria-label': 'Loops' }, h('div', { class: 'phone-row' }, loopsBtn), loopsWords);
  getJson('/api/library?limit=1').then((r) => { loopsCard.hidden = (r.total || 0) > 3; }, () => {});
  on('starter', (s) => {
    if (!s || loopsCard.hidden) return;
    if (s.state === 'running') loopsWords.textContent = 'Getting the loops: ' + sizeText(s.got_mb || 0) + (s.mb ? ' of ' + sizeText(s.mb) : '');
    else if (s.state === 'done') loopsWords.textContent = 'The loops are here. Press PLAY A SHOW.';
    else if (s.state === 'failed') { loopsWords.textContent = 'The download stopped. What has arrived is kept; try again.'; loopsBtn.disabled = false; }
  });

  const play = playCard();
  play.opened(false);
  const playAcc = h('details', { class: 'phone-acc', 'data-ui': 'phone.playalong' }, h('summary', { text: 'Play along (Orba, MIDI or microphone)' }), h('div', { class: 'phone-acc-body' }, play.el));
  playAcc.addEventListener('toggle', () => { play.opened(playAcc.open); play.paint(); });
  const mapBtn = btn('MAP THE WALL', openTouchMap, 'phone-btn phone-map', { 'data-ui': 'phone.map', title: 'Fit the picture onto walls, doors and boxes by touch.' });
  // The two things a new tablet is for, before the grid of clips (which starts empty).
  const playBtn = btn('PLAY A SHOW', () => cmd({ cmd: 'showpilot', on: !(S.live && S.live.showpilot && S.live.showpilot.on) }), 'phone-btn phone-map', { 'data-ui': 'phone.play', 'aria-pressed': 'false', title: 'EntheoLoom chooses the loops and changes them with the music, until you stop it.' });
  on('live', (l) => {
    const playing = !!(l && l.showpilot && l.showpilot.on), t = playing ? 'STOP THE SHOW' : 'PLAY A SHOW';
    if (playBtn.textContent !== t) { playBtn.textContent = t; playBtn.classList.toggle('on', playing); playBtn.setAttribute('aria-pressed', String(playing)); }
  });
  root.replaceChildren(staleBanner, topBar, leanBox, panicCard, wallPhoto.card, h('div', { class: 'phone-row phone-two' }, playBtn, mapBtn), playAcc, linesBtn, loopsCard, launchCard, flyAcc, themeAcc, tempoAcc, sysAcc);

  // ---------------------------------------------------------------- structure & live painting
  let lastStructSig = '';
  let lastShowsSig = '';

  function rebuildStructure(comp) {
    if (!comp || !Array.isArray(comp.decks) || !comp.decks.length) return;
    const dIdx = comp.deck;
    const deck = comp.decks[dIdx];
    const sig = dIdx + '|' + deck.columns + '|' + comp.layers.map((l) => l.uid + ':' + l.name + (l.fx_layer ? 'f' : '')).join(',')
      + '|' + Object.entries(deck.slots || {}).map(([k, s]) => k + '=' + s.clip.id + '/' + s.name).join(',');
    if (sig === lastStructSig) return;
    lastStructSig = sig;

    decksWrap.replaceChildren(...comp.decks.map((dk, i) => btn((i + 1) + ' ' + dk.name, () => cmd({ cmd: 'deck_select', deck: i }),
      i === dIdx ? 'tab on' : 'tab', { 'aria-selected': String(i === dIdx) })));
    decksWrap.hidden = comp.decks.length <= 1;

    // Columns / scenes
    const colBtns = [];
    for (let c = 0; c < deck.columns; c++) {
      let firstSlot = null;
      for (let l = 0; l < comp.layers.length; l++) {
        const s = slotAt(dIdx, l, c);
        if (s) { firstSlot = s; break; }
      }
      const b = h('button', {
        type: 'button', class: 'phone-col', 'data-col': c,
        'aria-label': (directLaunch ? 'Launch' : 'Cue') + ' column ' + (c + 1),
        onclick: () => {
          cmd({ cmd: 'cue_column', deck: dIdx, column: c });
          if (directLaunch) goNow();
        },
      }, h('b', { text: 'Scene ' + (c + 1) }), h('small', { text: firstSlot ? firstSlot.name : 'empty' }));
      colBtns.push(b);
    }
    colsWrap.replaceChildren(...colBtns);

    // Layers & clips (color-tinted chips, zero thumbnails!)
    const lRows = [];
    for (let l = comp.layers.length - 1; l >= 0; l--) {
      const L = comp.layers[l];
      if (L.fx_layer) continue;
      const clips = [];
      for (let c = 0; c < deck.columns; c++) {
        const s = slotAt(dIdx, l, c);
        if (!s) continue;
        const b = h('button', {
          type: 'button', class: 'phone-clip', 'data-l': l, 'data-c': c,
          onclick: () => {
            if (directLaunch) {
              cmd(withTransition({ cmd: 'launch_cell', deck: dIdx, layer: l, column: c }));
            } else {
              const q = S.live && S.live.transport && S.live.transport.cued && S.live.transport.cued[l];
              if (q && q[0] === dIdx && q[1] === c) cmd({ cmd: 'uncue', layer: l });
              else cmd({ cmd: 'cue_cell', deck: dIdx, layer: l, column: c });
            }
          },
        }, h('span', { text: s.name }), h('small', { text: 'C' + (c + 1) + ' · ' + s.clip.beats + 'b' }));
        b.style.background = tint(s.clip.id);
        clips.push(b);
      }
      if (!clips.length) continue;
      const stopBtn = btn('Stop', () => cmd({ cmd: 'stop_layer', layer: l, unit: S.ui.unit }), 'small danger', {
        'aria-label': 'Stop layer ' + (l + 1),
      });
      lRows.push(h('div', { class: 'phone-layer-row' },
        h('div', { class: 'phone-layer-head' }, h('span', { class: 'phone-layer-name', text: 'L' + (l + 1) + ' · ' + L.name }), stopBtn),
        h('div', { class: 'phone-clips' }, ...clips)));
    }
    layersWrap.replaceChildren(...lRows);
  }

  function paintConn() {
    const c = S.conn;
    const isStale = !c.ok || c.stale || c.denied;
    staleBanner.hidden = !isStale;
    staleBanner.classList.toggle('denied', !!c.denied);
    reloadBtn.hidden = !c.denied;
    retryBtn.hidden = !!c.denied;
    connDot.classList.toggle('stale', isStale && !c.denied);
    connDot.classList.toggle('down', !!c.denied || c.fails >= 4);
    if (c.denied) {
      staleMsg.textContent = 'Token expired or Stage restarted: scan the new QR or press Reload.';
    } else if (isStale) {
      const secs = Math.max(1, Math.round((c.retryMs || 1000) / 1000));
      staleMsg.textContent = 'Connection lost: display is stale. Retrying in ' + secs + 's...';
    }
  }

  function paintLive(live) {
    if (!active || !live) return;
    wallPhoto.paint(live);
    const ck = live.clock || {};
    const hl = live.health && typeof live.health === 'object' ? live.health : null;
    const tr = live.transport || {};
    const sf = live.safety && typeof live.safety === 'object' ? live.safety : {};
    const playingNames = Object.values(tr.playing || {}).map((p) => p && p.name).filter(Boolean);

    // Top status
    const bpmTxt = typeof ck.bpm === 'number' ? ck.bpm.toFixed(1) + ' BPM' : '-- BPM';
    const fpsTxt = hl && Number(hl.fps) > 0 ? Math.round(Number(hl.fps)) + ' fps' : '';
    const msTxt = hl && Number.isFinite(Number(hl.frame_ms_p95)) ? Math.round(Number(hl.frame_ms_p95)) + ' ms' : '';
    statLine.textContent = [bpmTxt, fpsTxt, msTxt].filter(Boolean).join(' · ');
    statSub.textContent = playingNames.length ? 'Live: ' + playingNames.join(', ') : 'Nothing playing';
    tempoBpm.textContent = bpmTxt;

    // Lean state & capability gate rendering: hidden when absent or Lean OFF (preserves standard view)
    const lean = formatLeanState(live);
    const degMap = (lean && lean.active && lean.gate) ? lean.gate.degradedTransitions : {};
    const degSig = JSON.stringify(degMap);
    if (degSig !== lastDegTrSig) {
      lastDegTrSig = degSig;
      fillSelect(trSel.el, trOpts(degMap));
    }
    if (!lean || !lean.active) {
      leanBox.hidden = true;
      leanGateBox.hidden = true;
    } else {
      leanBox.hidden = false;
      leanBox.classList.remove('off');
      leanSummary.textContent = lean.summary;
      const dTxt = lean.details.filter((d) => !d.startsWith('Gate: ')).join(' · ');
      leanDetails.hidden = !dTxt;
      leanDetails.textContent = dTxt;
      const gTxt = lean.gate && lean.gate.summaryLine ? 'Capability gate: ' + lean.gate.summaryLine : '';
      leanGateLine.hidden = !gTxt;
      leanGateLine.textContent = gTxt;
      if (sysAcc.open) {
        renderGateBox(cachedLeanCatalog && cachedLeanCatalog.summary && cachedLeanCatalog.summary.active
          ? formatCapabilityGate(cachedLeanCatalog) : lean.gate);
      }
    }

    // Panic & Master
    const dark = sf.blackout === true;
    paintDark(live);
    blackBtn.classList.toggle('on', dark);
    blackBtn.setAttribute('aria-pressed', String(dark));
    blackBtn.textContent = dark ? 'RESTORE' : 'BLACKOUT';
    const frozen = sf.frozen === true;
    freezeBtn.classList.toggle('on', frozen);
    freezeBtn.setAttribute('aria-pressed', String(frozen));
    freezeBtn.textContent = frozen ? 'UNFREEZE' : 'FREEZE';

    const mv = live.values && typeof live.values['comp/master'] === 'number' ? live.values['comp/master'] : undefined;
    if (mv !== undefined && !masterDown && performance.now() - masterRel >= 400) {
      masterIn.value = String(mv);
      masterVal.textContent = Math.round(mv * 100) + '%';
    }
    masterWrap.classList.toggle('dark', mv !== undefined && mv <= 0.005);

    // GO / NOW / CANCEL
    const cuedEntries = Object.entries(tr.cued || {});
    const pend = tr.pending;
    const cols = [...new Set(cuedEntries.map(([, c]) => c[1]))];
    let sub = 'nothing cued';
    if (pend) sub = pend.unit === 'now' || pend.beats_left <= 0 ? 'launching' : 'in ' + Math.ceil(pend.beats_left) + ' beats';
    else if (cols.length === 1) sub = 'Scene ' + (cols[0] + 1);
    else if (cols.length > 1) sub = cuedEntries.length + ' clips';
    goSub.textContent = sub;
    goBtn.classList.toggle('armed', !!pend || cuedEntries.length > 0);
    goBtn.classList.toggle('pending', !!pend);
    cancelBtn.hidden = !(pend || cuedEntries.length > 0);

    // Column & clip highlights
    const dIdx = S.comp ? S.comp.deck : 0;
    const cuedCols = new Set(cuedEntries.filter(([, c]) => c[0] === dIdx).map(([, c]) => c[1]));
    for (const b of colsWrap.querySelectorAll('.phone-col')) {
      const c = Number(b.dataset.col);
      b.classList.toggle('live', tr.live_column === c);
      b.classList.toggle('cued', cuedCols.has(c));
    }
    for (const b of layersWrap.querySelectorAll('.phone-clip')) {
      const l = Number(b.dataset.l), c = Number(b.dataset.c);
      const pl = tr.playing && tr.playing[String(l)];
      const cu = tr.cued && tr.cued[String(l)];
      b.classList.toggle('playing', !!(pl && Array.isArray(pl.cell) && pl.cell[0] === dIdx && pl.cell[1] === c));
      b.classList.toggle('cued', !!(cu && cu[0] === dIdx && cu[1] === c));
    }

    // Fly pads (only paint if expanded to save DOM work!)
    if (flyAcc.open) flyCtrl.paint();

    // Theme & Show
    const sp = live.showpilot;
    if (sp && typeof sp === 'object') {
      spStatus.textContent = showpilotStatusText(sp);
      const spOn = !!sp.on, spPaused = !!(sp.on && sp.paused_by_operator);
      spToggle.textContent = spOn ? (spPaused ? 'Hand back' : 'Stop Full Show') : 'Start Full Show';
      spToggle.classList.toggle('on', spOn && !spPaused);
      const curStyle = sp.style || 'flow';
      for (const b of spStyles) {
        const yes = b.dataset.style === curStyle;
        b.classList.toggle('on', yes);
        b.setAttribute('aria-pressed', String(yes));
      }
      if (sp.scene_bars) spEvery.set(sp.scene_bars);
    }
    const sh = live.show || {};
    showLabel.textContent = 'Show: ' + (sh.name || 'Untitled') + (sh.dirty ? ' *' : '');
    const showsSig = (S.shows || []).join('|');
    if (showsSig !== lastShowsSig) {
      lastShowsSig = showsSig;
      showsList.replaceChildren(...(S.shows || []).map((name) => btn(name, () => {
        confirmDialog({
          title: 'Load show "' + name + '"?',
          lines: ['Unsaved changes to the current show will be replaced.'],
          ok: 'Load show',
          onOk: () => cmd({ cmd: 'show_load', name }),
        });
      }, 'phone-btn')));
    }

    // Audio meter (only when expanded)
    if (tempoAcc.open) {
      const au = live.audio || {};
      levelFill.style.width = (clamp(Number(au.level) || 0, 0, 1) * 100).toFixed(0) + '%';
      kDot.classList.toggle('lit', (Number(au.kick) || 0) > 0.3);
      sDot.classList.toggle('lit', (Number(au.snare) || 0) > 0.3);
      hDot.classList.toggle('lit', (Number(au.hat) || 0) > 0.3);
    }

    // Status details (only when expanded)
    if (sysAcc.open) {
      const parts = [];
      if (fpsTxt) parts.push('Render: ' + fpsTxt + (msTxt ? ' (p95 ' + msTxt + ')' : ''));
      if (hl && hl.cache && Number(hl.cache.budget_mb) > 0) {
        parts.push('Cache: ' + Math.round(Number(hl.cache.vram_mb) || 0) + '/' + Math.round(Number(hl.cache.budget_mb)) + ' MB');
      }
      if (hl && hl.flash_limit && hl.flash_limit.engaged) parts.push('Flash limiter engaged');
      if (Array.isArray(live.clip_issues) && live.clip_issues.length) parts.push(live.clip_issues.length + ' clip issue(s)');
      if (lean) parts.push(lean.summary + (lean.details.length ? ' (' + lean.details.join(', ') + ')' : ''));
      statusDetail.textContent = parts.length ? parts.join(' · ') : 'Running normally.';
    }
  }

  repaintPhone = () => {
    if (S.comp) rebuildStructure(S.comp);
    if (S.live) paintLive(S.live);
    paintConn();
  };
  on('structure', (comp) => { if (active) rebuildStructure(comp); });
  on('live', paintLive);
  on('conn', paintConn);
  repaintPhone();
  return panicBar;
}
