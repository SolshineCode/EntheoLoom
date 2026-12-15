// Thumbnails are fetched with the token header and kept as object URLs: at most CAP of them, least recently used
// first out (the URL is revoked on eviction). At most a few fetches run at once so a long library cannot use up the
// browser's connections and starve the polling.
import { getBlob } from './api.js';
import { S } from './state.js';

let cap = 300;
let thumbsEnabled = true;
const cache = new Map();   // clip id -> {url: string | null | undefined (pending)}, oldest use first
const waiting = [];        // ids not yet requested
let running = 0;
const MAX_RUNNING = 3;

// Low-overhead phone mode skips heavy thumbnail fetches by default.
export function setThumbsEnabled(on) { thumbsEnabled = !!on; }

// Clips on the grid are pinned: their thumbnails are on screen, so the cache limit never revokes them.
let pinnedFn = () => {
  const ids = new Set();
  if (S.comp) for (const d of S.comp.decks) for (const s of Object.values(d.slots)) ids.add(s.clip.id);
  return ids;
};
export function setThumbPinned(fn) { pinnedFn = fn; }
export function setThumbCap(n) { cap = Math.max(1, n | 0); evict(); }

// After a rescan: a thumbnail that was missing may exist now. Forget the misses and ask again for the images waiting.
export function forgetMissingThumbs() {
  for (const [id, e] of [...cache]) {
    if (e.url !== null) continue;
    cache.delete(id);
    for (const img of e.imgs.splice(0)) if (img.isConnected) thumbInto(img, id);
  }
}
export function thumbStats() { return { size: cache.size, cap }; }

function evict() {
  const pin = cache.size > cap ? pinnedFn() : null;
  for (const [id, e] of cache) {
    if (cache.size <= cap) break;
    if (e.url === undefined || pin.has(id)) continue;       // still loading, or on screen in the grid: keep
    if (e.url) URL.revokeObjectURL(e.url);
    cache.delete(id);
  }
}

function pump() {
  while (running < MAX_RUNNING && waiting.length) {
    const id = waiting.shift();
    const e = cache.get(id);
    if (!e) continue;
    running += 1;
    getBlob('/thumb/' + encodeURIComponent(id)).then((b) => { e.url = b ? URL.createObjectURL(b) : null; }, () => { cache.delete(id); e.url = null; })
      .then(() => { running -= 1; for (const f of e.subs.splice(0)) f(e.url); evict(); pump(); });
  }
}

function load(id) {
  let e = cache.get(id);
  if (e) { cache.delete(id); cache.set(id, e); }            // most recently used goes last
  else { e = { url: undefined, subs: [], imgs: [] }; cache.set(id, e); waiting.push(id); }
  pump();
  return e;
}

export function thumbInto(img, id) {
  if (!thumbsEnabled || id.startsWith('live:')) { img.classList.add('nothumb'); return; }          // no thumbnail asked for in phone mode or for live inputs
  const e = load(id);
  const apply = (url) => { if (url) { img.src = url; img.classList.remove('nothumb'); } else { img.classList.add('nothumb'); e.imgs.push(img); } };
  if (e.url !== undefined) apply(e.url); else e.subs.push(apply);
}

// A stable dark colour for a clip with no thumbnail.
export function tint(id) {
  let n = 0;
  for (let i = 0; i < id.length; i++) n = (n * 31 + id.charCodeAt(i)) >>> 0;
  return 'hsl(' + (n % 360) + ' 28% 20%)';
}
