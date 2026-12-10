// Why the audience sees nothing, said out loud. Two places in a show can go dark without anything looking wrong in the
// panel: the Master fader at 0 (or a BLACKOUT), and a layer at 0% opacity / bypassed / soloed out / on the far side of the
// crossfader. This module works out the reasons from the live state; monitors.js shows them over OUTPUT and PREVIEW
// with a one-tap fix, grid.js marks cued cells that will not show, midbar.js turns the Master fader red.
import { S } from './state.js';

export const DARK = 0.001;                     // as stage.safety.DARK: a level at or below this is dark
export const HOLD_MS = 600;                    // a level must stay dark this long before the warning shows (a sound-driven master dips)

// Why layer l does not show on the output right now, or '' when it does. The crossfader and opacity are judged from their
// base values, and only when nothing drives them (a driven value is unknown here).
export function mutedWhy(l, anySolo) {
  const L = S.comp && S.comp.layers[l];
  if (!L || L.fx_layer) return '';
  if (anySolo === undefined) anySolo = S.comp.layers.some((x) => x.solo);
  if (L.bypass) return 'BYPASSED';
  if (anySolo && !L.solo) return 'SOLOED OUT';
  const ob = L.params && L.params.opacity, xb = S.comp.params && S.comp.params.crossfade;
  if (ob && !ob.drivers.length && Number(S.values['layer/' + l + '/opacity'] ?? ob.base) < DARK) return '0%';
  const xf = Number(S.values['comp/crossfade'] ?? (xb && xb.base));          // the gain of side A is 0 at the far B end, and of side B at the far A end
  if (xb && !xb.drivers.length && Number.isFinite(xf)) {
    if (L.side === 'a' && xf >= 0.999) return 'XFADE B';
    if (L.side === 'b' && xf <= 0.001) return 'XFADE A';
  }
  return '';
}

const WHY_WORDS = { '0%': 'is at 0% opacity', BYPASSED: 'is bypassed', 'SOLOED OUT': 'is hidden by a solo', 'XFADE A': 'is on side B with the crossfader at A', 'XFADE B': 'is on side A with the crossfader at B' };
export const whyWords = (why) => WHY_WORDS[why] || 'is hidden';

export function masterLevel() {
  const m = S.comp && S.comp.params && S.comp.params.master;
  const v = Number(S.values['comp/master'] ?? (m && m.base));
  return Number.isFinite(v) ? v : 1;
}

const layerName = (l) => (S.comp.layers[l] && S.comp.layers[l].name) || 'Layer ' + (l + 1);

// The OUTPUT warning, or null: {kind: 'blackout' | 'master' | 'layers', text, fix?: {label, cmd}}. Blackout and master win:
// with the master down nothing else matters. 'layers' lists playing clips whose layer does not show.
export function outputWarning(now = performance.now()) {
  if (!S.comp || !S.live) return null;
  const safety = S.live.safety || {};
  if (safety.blackout === true) return { kind: 'blackout', text: 'BLACKOUT is on: the audience sees nothing.', fix: { label: 'Restore', cmd: { cmd: 'blackout', op: 'off' } } };
  if (masterLevel() <= DARK) {
    if (darkSince === null) darkSince = now;
    if (now - darkSince >= HOLD_MS) return { kind: 'master', text: 'MASTER is at 0: the audience sees nothing.', fix: { label: 'Raise master', cmd: { cmd: 'set', path: 'comp/master', value: 1 } } };
  } else darkSince = null;
  const playing = (S.live.transport && S.live.transport.playing) || {};
  const anySolo = S.comp.layers.some((x) => x.solo);
  const hidden = Object.keys(playing).map(Number).filter((l) => playing[l] && playing[l].name && mutedWhy(l, anySolo));
  if (!hidden.length) return null;
  const parts = hidden.map((l) => playing[l].name + ' plays on ' + layerName(l) + ', which ' + whyWords(mutedWhy(l, anySolo)));
  return { kind: 'layers', text: parts.join('. ') + ': it does not show.', layers: hidden };
}
let darkSince = null;
export function resetDarkClock() { darkSince = null; }

// Cued clips that will not show when GO lands, as [{layer, name, why}].
export function hiddenCues() {
  if (!S.comp || !S.live) return [];
  const t = S.live.transport || {}, cued = t.cued || {};
  const anySolo = S.comp.layers.some((x) => x.solo);
  const out = [];
  for (const [ls, c] of Object.entries(cued)) {
    const l = Number(ls), why = mutedWhy(l, anySolo);
    if (!why) continue;
    const d = S.comp.decks[c[0]], slot = d && d.slots[l + ':' + c[1]];
    out.push({ layer: l, column: c[1], deck: c[0], name: slot ? slot.name : 'the cued clip', why });
  }
  return out;
}

export function previewWarning() {
  const hc = hiddenCues();
  if (!hc.length) return null;
  return { kind: 'cue', text: hc.map((x) => x.name + ' is cued on ' + layerName(x.layer) + ', which ' + whyWords(x.why)).join('. ') + ': it will not show after GO.' };
}
