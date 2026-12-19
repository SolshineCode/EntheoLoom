// Status badges from the engine's live packet. Each one appears by itself when its key is in the packet and stays out of the way
// when it is not (an older engine):
//   health.flash_limit.engaged   a FLASH LIMIT badge on the OUTPUT monitor, with a tooltip that says what it is
//   health.fps, frame_ms_p95     a small readout in the OUTPUT monitor's corner, amber when frames arrive late
//   obs                          a LOG badge in the same corner while the session log is being written (stage/obs.py)
//   clip_issues                  a warning mark on every grid cell whose clip cannot be shown, with the reason
//   output_check                 a FROZEN? or BLACK? badge when the background output watch (stage/quality.py) sees it
import { h } from './ui.js';
import { S, on } from './state.js';

const AMBER_MS = 16.7, RED_MS = 25;          // the frame time (95th percentile) above which the readout turns amber, then red
const FLASH_TIP = 'FLASH LIMIT: the output is holding back sudden bright flashes, to keep the show safe for people who are sensitive to flashing. '
  + 'It lets go by itself when the picture calms down. A strobe or a hard flash on the beat will look softer while this shows.';

let flash, fps, mem, memFill, frozen, logb, watchb, lastIssues = '', lastGrid = null;
const LOG_ON = 'LOG: the session log is on. Stage is writing down every control change and who made it, in a text file on this computer. Nothing is sent anywhere. Setup > Session log switches it off.';
const LOG_OFF = 'LOG OFF: the session log is switched off, so nothing is written down. Setup > Session log switches it on.';

export function initStatus() {
  const box = document.querySelector('.monbox.out');
  if (box) {
    flash = h('span', { class: 'flashbadge', hidden: true, role: 'status', text: 'FLASH LIMIT', title: FLASH_TIP });
    frozen = h('div', { class: 'frozenband', hidden: true, role: 'status', text: 'FROZEN', title: 'FREEZE is on: the output shows a still picture. Press FREEZE again (or BLACKOUT) to let it go.' });
    fps = h('span', { class: 'fpsread', hidden: true, role: 'status' });
    memFill = h('i');
    mem = h('span', { class: 'membar', hidden: true, role: 'img' }, memFill);
    logb = h('span', { class: 'logbadge', hidden: true, role: 'status', 'data-ui': 'status.session_log' });
    watchb = h('span', { class: 'logbadge off', hidden: true, role: 'status', 'data-ui': 'status.output_check' });
    box.append(flash, frozen, h('div', { class: 'statrow' }, watchb, logb, mem, fps));
  }
  on('live', render);
}

function render(live) {
  const hl = live.health && typeof live.health === 'object' ? live.health : null;
  if (frozen) { const f = !!(live.safety && live.safety.frozen); if (frozen.hidden === f) frozen.hidden = !f; }
  if (flash) {
    const eng = !!(hl && hl.flash_limit && hl.flash_limit.engaged);
    if (flash.hidden === eng) flash.hidden = !eng;
  }
  if (logb) {
    const o = live.obs && typeof live.obs === 'object' ? live.obs : null;
    if (logb.hidden === !!o) logb.hidden = !o;
    if (o) {
      const t = o.on ? 'LOG' : 'LOG OFF', tip = o.on ? LOG_ON : LOG_OFF;
      if (logb.textContent !== t) { logb.textContent = t; logb.title = tip; logb.classList.toggle('off', !o.on); }
    }
  }
  if (watchb) {
    const w = live.output_check && typeof live.output_check === 'object' ? live.output_check : null;
    const bad = !!(w && (w.state === 'frozen' || w.state === 'black'));
    if (watchb.hidden === bad) watchb.hidden = !bad;
    if (bad) {
      const t = w.state === 'black' ? 'BLACK?' : 'FROZEN?';
      const tip = 'Output check: ' + (w.warning || t) + '. The show goes on; this is only a warning. Setup or --output-check off switches the check off.';
      if (watchb.textContent !== t) watchb.textContent = t;
      if (watchb.title !== tip) watchb.title = tip;
    }
  }
  if (fps) {
    const f = hl && Number(hl.fps), ms = hl && Number(hl.frame_ms_p95);
    if (!hl || !Number.isFinite(f) || f <= 0) { if (!fps.hidden) fps.hidden = true; }
    else {
      const bad = Number.isFinite(ms) && ms > RED_MS, late = Number.isFinite(ms) && ms > AMBER_MS;
      const t = Math.round(f) + ' fps · ' + (Number.isFinite(ms) ? Math.round(ms) + ' ms' : '--');
      if (fps.hidden) fps.hidden = false;
      if (fps.textContent !== t) fps.textContent = t;
      fps.classList.toggle('late', late);
      fps.classList.toggle('bad', bad);
      const tip = late ? 'The output is running late: 95% of frames take under ' + Math.round(ms) + ' ms, and it should be under ' + AMBER_MS + ' ms (red above ' + RED_MS + '). Fewer effects, a smaller output or a lighter recording help.'
        : 'How fast the output draws: frames per second, and the time 95% of frames stay under. It turns amber above ' + AMBER_MS + ' ms and red above ' + RED_MS + ' ms.';
      const cs = Number(hl.cpu_speed);                     // cpu_held: the Stage says the computer is holding its processor back
      const held = late && hl.cpu_held === true && Number.isFinite(cs) && cs > 0
        ? ' The processor is running at ' + Math.round(cs * 100) + '% of its speed: the computer is holding it back (heat or power saving). Give it air, plug it in, choose the best performance power mode.' : '';
      if (fps.title !== tip + held) fps.title = tip + held;
    }
  }
  if (mem) {
    const c = hl && hl.cache, used = c && Number(c.vram_mb), budget = c && Number(c.budget_mb);
    if (!c || !Number.isFinite(used) || !(budget > 0)) { if (!mem.hidden) mem.hidden = true; }
    else {
      const share = Math.min(1, used / budget);
      if (mem.hidden) mem.hidden = false;
      memFill.style.width = (share * 100).toFixed(0) + '%';
      mem.classList.toggle('late', share > 0.8);
      mem.classList.toggle('bad', share > 0.95 || Number(c.failed) > 0);
      mem.title = 'Video memory for loops: ' + Math.round(used) + ' of ' + Math.round(budget) + ' MB used'
        + (Number(c.loading) > 0 ? ', ' + c.loading + ' loading' : '') + (Number(c.failed) > 0 ? ', ' + c.failed + ' failed to load' : '') + '.';
    }
  }
  paintIssues(live.clip_issues);
}

// The cells whose clip cannot be shown get a mark; the mark goes when the clip is fine again or the cell holds another clip.
function paintIssues(list) {
  const rows = Array.isArray(list) ? list : [];
  const why = new Map();
  for (const r of rows) if (r && typeof r.clip_id === 'string') why.set(r.clip_id, typeof r.reason === 'string' && r.reason ? r.reason : 'cannot be shown');
  const grid = document.querySelector('.grid');
  if (grid !== lastGrid) { lastGrid = grid; lastIssues = ''; }          // the grid was rebuilt: its new cells have no marks yet
  const sig = rows.map((r) => r && r.clip_id + ':' + r.reason).join('|') + '#' + document.querySelectorAll('.cell[data-clip]').length;
  if (sig === lastIssues) return;
  lastIssues = sig;
  for (const el of document.querySelectorAll('.cell[data-clip]')) {
    const reason = why.get(el.dataset.clip) || null;
    const mark = el.querySelector('.cwarn');
    if (!reason) { if (mark) mark.remove(); el.classList.remove('cissue'); continue; }
    el.classList.add('cissue');
    const text = 'This clip cannot be shown: ' + reason + '. ' + (S.live && S.live.settings && S.live.settings.fallback_clip ? 'The fallback loop plays instead.' : 'Nothing plays on this layer until it is fixed.');
    if (mark) { mark.title = text; mark.setAttribute('aria-label', text); }
    else el.appendChild(h('span', { class: 'cwarn', text: '!', role: 'img', title: text, 'aria-label': text }));
  }
}
