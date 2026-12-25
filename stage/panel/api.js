// HTTP access to the Stage server and the command sender (batching, rate limit, timeouts, no late replays).
import { isSafeToRetry } from './phone_logic.js';

const meta = document.querySelector('meta[name="stage-token"]');
export let TOKEN = meta ? meta.content : '';
// Every /api/* request and every POST carries this header; the cookie only serves the page, /static, /thumb and /monitor.
// X-Stage-Client says these requests come from the panel's pages: the session log labels them "human, via panel" (stage/obs.py).
const HEADERS = { 'X-Token': TOKEN, 'X-Stage-Client': 'panel' };

// Update the in-memory API token after a successful POST /api/pairing/rotate.
export function setToken(next) {
  if (typeof next !== 'string' || !next) return;
  TOKEN = next;
  HEADERS['X-Token'] = next;
  if (meta) meta.content = next;
}

export const API_TIMEOUT_MS = 2500;
export const BULK_TIMEOUT_MS = 8000;       // thumbnails, monitor frames, structure, meta

export class HttpError extends Error {
  constructor(status, text) { super(text || ('HTTP ' + status)); this.status = status; }
}

// fetch with an AbortController timeout that covers the body too: a server that sends headers and then stalls must not hang us.
async function withBody(path, opts, ms, read) {
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), ms);
  try {
    const r = await fetch(path, Object.assign({ cache: 'no-store', signal: ac.signal }, opts));
    return await read(r);
  } finally { clearTimeout(timer); }
}

export function getJson(path, ms = API_TIMEOUT_MS) {
  return withBody(path, { headers: HEADERS }, ms, async (r) => {
    if (!r.ok) throw new HttpError(r.status, path + ' ' + r.status);
    return r.json();
  });
}

// A binary resource (thumbnail, monitor frame). null when the server says 404.
export function getBlob(path, ms = BULK_TIMEOUT_MS) {
  return withBody(path, { headers: HEADERS }, ms, async (r) => {
    if (r.status === 404) return null;
    if (!r.ok) throw new HttpError(r.status, path + ' ' + r.status);
    return r.blob();
  });
}

// Commands sent while the page goes away: the browser finishes this request by itself.
export function lastWords(cmds) {
  fetch('/api/cmd', { method: 'POST', keepalive: true, headers: Object.assign({ 'Content-Type': 'application/json' }, HEADERS), body: JSON.stringify(cmds) }).catch(() => {});
}

export function postJson(path, body, ms = API_TIMEOUT_MS) {
  const opts = { method: 'POST', headers: Object.assign({ 'Content-Type': 'application/json' }, HEADERS), body: JSON.stringify(body) };
  return withBody(path, opts, ms, async (r) => {
    if (!r.ok) throw new HttpError(r.status, path + ' ' + r.status);
    return r.json();
  });
}

const session = Math.random().toString(36).slice(2, 7);
let gestureN = 0;
// One id per drag so the server merges the whole drag into one undo step.
export function newGesture() { gestureN += 1; return 'g' + session + gestureN; }

const MIN_GAP_MS = 1000 / 30;     // at most 30 batches a second
const MAX_BATCH = 64;
const MAX_AGE_MS = 3000;          // an edit older than this is never sent late

// Timing-sensitive commands: a GO that arrives seconds late fires at the wrong moment, so these are never re-sent.
export const PERFORMANCE = new Set(['go', 'launch_cell', 'cue_column', 'cue_cell', 'cue_only', 'uncue', 'cancel', 'stop_layer', 'tap', 'resync', 'nudge', 'drop', 'wall_look', 'cue_look']);
// Safe to send twice (the same value or the same settings again). Everything else (add, remove, move, undo, ...)
// could be applied twice if the first POST reached the server and only the answer was lost, so it is not re-sent.
const RETRY_OK = new Set(['set', 'driver_update', 'layer_set', 'layer_select', 'fx_set', 'fx_select', 'slot_opts', 'slot_text', 'select', 'deck_select', 'deck_rename', 'bpm']);

// ADJUST: LIVE | NEXT. In NEXT every edit command carries `adjust: "next"` (the key the model reads on every command: the
// fx_* commands already use `target` for the effect's owner path). Performance controls never carry it: master, the
// crossfader and macros (comp/ paths), cueing and launching, tempo, undo, selection, deck tabs.
export const adjustMode = { next: false };
const EDITS = new Set(['set', 'driver_add', 'driver_update', 'driver_remove', 'slot_from_library', 'slot_set', 'slot_clear', 'slot_opts', 'slot_skin', 'slot_scene', 'slot_morph', 'slot_text', 'slot_motion',
  'slot_randomize_gen', 'slot_gen_preset',
  'layer_set', 'layer_select', 'layer_add', 'layer_remove', 'layer_move', 'column_add', 'column_remove', 'deck_add',
  'fx_add', 'fx_remove', 'fx_move', 'fx_set', 'fx_select']);
function stamp(c) {
  if (adjustMode.next && c && EDITS.has(c.cmd) && !(typeof c.path === 'string' && c.path.startsWith('comp/')) && c.adjust === undefined) c.adjust = 'next';
  return c;
}

const niceName = (c) => (PERFORMANCE.has(c) ? c.replace(/_/g, ' ').toUpperCase() : c.replace(/_/g, ' '));

// Discrete commands are queued in order. A coalesced command (a fader value) replaces an earlier unsent one with
// the same key, so the latest value wins.
class Sender {
  constructor() {
    this.q = [];            // {key|null, cmd, at}
    this.timer = null;
    this.last = 0;
    this.busy = false;
    this.failures = 0;
    this.onResult = () => {};   // (ok, error) -> void
    this.onNotice = () => {};   // (text) -> void: a command was dropped
  }

  send(cmd) { this.q.push({ key: null, cmd: stamp(cmd), at: performance.now() }); this._schedule(); }

  sendCoalesced(key, cmd) {
    if (stamp(cmd).adjust === 'next') key += '@next';          // a LIVE and a NEXT value of one path never replace each other
    const e = this.q.find((x) => x.key === key);
    if (e) { e.cmd = cmd; e.at = performance.now(); } else this.q.push({ key, cmd, at: performance.now() });
    this._schedule();
  }

  // One command, its own POST, no batching and no waiting (taps: the timestamp inside it is what counts).
  async sendNow(cmd) {
    stamp(cmd);
    try {
      const res = await postJson('/api/cmd', [cmd]);
      this.onResult(true, res);
    } catch (err) {
      if (err instanceof HttpError) this.onResult(false, err);
      else this._dropped([cmd], []);
    }
  }

  _schedule() {
    if (this.timer !== null || this.busy || !this.q.length) return;
    const wait = Math.max(0, MIN_GAP_MS - (performance.now() - this.last)) + (this.failures ? Math.min(2000, 250 * 2 ** this.failures) : 0);
    this.timer = setTimeout(() => { this.timer = null; this._flush(); }, wait);
  }

  // Tell the person what was not sent: one toast for the performance commands, one for stale edits.
  _dropped(lost, stale) {
    if (lost.length) {
      const names = [...new Set(lost.map((c) => niceName(c.cmd)))];
      this.onNotice('Not sent: ' + names.join(', ') + ' (connection lost)');
    }
    if (stale.length) this.onNotice('Not sent: ' + stale.length + (stale.length === 1 ? ' change' : ' changes') + ' older than 3 s (connection lost)');
  }

  _expire() {
    const now = performance.now();
    const lost = [], stale = [];
    this.q = this.q.filter((e) => {
      if (now - e.at <= MAX_AGE_MS) return true;
      (PERFORMANCE.has(e.cmd.cmd) || !isSafeToRetry(e.cmd) ? lost : stale).push(e.cmd);
      return false;
    });
    this._dropped(lost, stale);
  }

  async _flush() {
    if (this.busy) return;
    this._expire();
    if (!this.q.length) return;
    const batch = this.q.splice(0, MAX_BATCH);
    this.busy = true;
    this.last = performance.now();
    try {
      const res = await postJson('/api/cmd', batch.map((e) => e.cmd));
      this.failures = 0;
      this.onResult(true, res);
    } catch (err) {
      if (err instanceof HttpError && err.status >= 400 && err.status < 500) {
        this.failures = 0;
        this.onResult(false, err);                 // the server refused the request itself: do not resend
      } else {
        this.failures += 1;
        const now = performance.now();
        const lost = [], stale = [], keep = [];
        for (const e of batch) {
          if (PERFORMANCE.has(e.cmd.cmd) || !isSafeToRetry(e.cmd)) lost.push(e.cmd);
          else if (now - e.at > MAX_AGE_MS) stale.push(e.cmd);
          else if (e.key !== null && this.q.some((x) => x.key === e.key)) continue;   // a newer value exists
          else keep.push(e);
        }
        this.q.unshift(...keep);                   // in order, ahead of anything newer
        this._dropped(lost, stale);
        this.onResult(false, err);
      }
    } finally {
      this.busy = false;
      this._schedule();
    }
  }
}

export const sender = new Sender();
export const cmd = (c) => sender.send(c);
