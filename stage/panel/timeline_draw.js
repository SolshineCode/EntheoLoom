// Timeline maths and drawing helpers. No state, no network: the view module (timeline_view.js) owns both.
// Everything here mirrors stage/timeline.py so what is drawn is what the back end plays.

export const MIN_BARS = 1;          // closest zoom: one bar fills the screen
export const MAX_BARS = 256;        // widest zoom: 256 bars fill the screen
export const MIN_LEN = 1 / 64;      // timeline.MIN_LEN
export const CURVES = ['hold', 'linear', 'smooth'];

export const clampN = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

// timeline.quantise: halves round up; snap 0 or null leaves the beat alone.
export function quantise(beat, snap) {
  if (!snap) return beat;
  return Math.round(Math.floor(beat / snap + 0.5) * snap * 1e6) / 1e6;
}

// The id number of "b12" is 12. Ties in time are broken by it, as the back end does.
export const idNum = (id) => Number(String(id).slice(1)) || 0;
const byTimeThenId = (a, b) => (a.start ?? a.beat) - (b.start ?? b.beat) || idNum(a.id) - idNum(b.id);

// The blocks as they play (Arrangement._ensure): on one layer the block that starts later cuts the earlier one short;
// a block with no length left never plays. Returns {id: end}; a missing id has zero length.
export function resolveBlocks(blocks) {
  const byLayer = new Map();
  for (const b of blocks) { const l = byLayer.get(b.layer); if (l) l.push(b); else byLayer.set(b.layer, [b]); }
  const ends = {};
  for (const lst of byLayer.values()) {
    lst.sort(byTimeThenId);
    for (let i = 0; i < lst.length; i++) {
      const b = lst[i];
      let end = b.start + b.length;
      if (i + 1 < lst.length) end = Math.min(end, lst[i + 1].start);
      if (end - b.start > 1e-9) ends[b.id] = Math.round(end * 1e6) / 1e6;
    }
  }
  return ends;
}

export const sortPoints = (pts) => pts.slice().sort(byTimeThenId);

// Arrangement.values_at for one lane: before the first point the first value, after the last the last, between two points
// the curve of the left one (hold: its value, linear, smooth: smoothstep). `pts` must be sorted by (beat, id number).
export function valueAt(pts, beat) {
  const n = pts.length;
  if (!n) return null;
  let lo = 0, hi = n;                                   // bisect_right on the beats
  while (lo < hi) { const mid = (lo + hi) >> 1; if (pts[mid].beat <= beat) lo = mid + 1; else hi = mid; }
  const i = lo - 1;
  if (i < 0) return pts[0].value;
  if (i >= n - 1) return pts[n - 1].value;
  const p = pts[i], q = pts[i + 1];
  if (p.curve === 'hold') return p.value;
  let t = (beat - p.beat) / (q.beat - p.beat);
  if (p.curve === 'smooth') t = t * t * (3 - 2 * t);
  return p.value + (q.value - p.value) * t;
}

// The points of a lane that matter for the beats [b0, b1]: the one before b0 and the one after b1 are kept so the
// curve enters and leaves the picture correctly. Returns the index range [from, to) into `pts`.
export function visibleRange(pts, b0, b1) {
  const n = pts.length;
  let lo = 0, hi = n;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (pts[mid].beat < b0) lo = mid + 1; else hi = mid; }
  const from = Math.max(0, lo - 1);
  lo = from; hi = n;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (pts[mid].beat <= b1) lo = mid + 1; else hi = mid; }
  return [from, Math.min(n, lo + 1)];
}

// The SVG path of a lane between the beats b0 and b1. x is in pixels from b0, y from `yOf(value)`. Hold draws a step,
// linear a straight line, smooth the smoothstep sampled about every 2 px (the points themselves are exact).
export function lanePath(pts, b0, b1, ppb, yOf) {
  if (!pts.length) return '';
  const X = (b) => ((b - b0) * ppb);
  const f = (v) => (Math.round(v * 100) / 100);
  const [from, to] = visibleRange(pts, b0, b1);
  const out = [];
  const first = pts[from];
  if (first.beat > b0) out.push('M0 ' + f(yOf(first.value)), 'L' + f(X(first.beat)) + ' ' + f(yOf(first.value)));
  else out.push('M' + f(X(first.beat)) + ' ' + f(yOf(first.value)));
  for (let i = from; i < to - 1; i++) {
    const p = pts[i], q = pts[i + 1];
    if (p.curve === 'hold') out.push('L' + f(X(q.beat)) + ' ' + f(yOf(p.value)), 'L' + f(X(q.beat)) + ' ' + f(yOf(q.value)));
    else if (p.curve === 'smooth') {
      const px = Math.max(1, Math.min(200, Math.ceil(((q.beat - p.beat) * ppb) / 2)));
      for (let k = 1; k <= px; k++) {
        const t = k / px, s = t * t * (3 - 2 * t);
        out.push('L' + f(X(p.beat + (q.beat - p.beat) * t)) + ' ' + f(yOf(p.value + (q.value - p.value) * s)));
      }
    } else out.push('L' + f(X(q.beat)) + ' ' + f(yOf(q.value)));
  }
  const last = pts[to - 1];
  if (last.beat < b1) out.push('L' + f(X(b1)) + ' ' + f(yOf(last.value)));
  return out.join('');
}

// Ruler: which lines to draw for a given zoom. bpb = beats per bar. Returns {beatStep: beats between thin lines or 0,
// barStep: bars between labelled lines}.
export function rulerSteps(ppb, bpb) {
  const barPx = ppb * bpb;
  let barStep = 1;
  while (barStep * barPx < 56 && barStep < 4096) barStep *= 2;
  return { beatStep: ppb >= 14 ? 1 : 0, barStep, quarter: ppb >= 70 };
}

// The label of a bar line: "12", and beats inside a bar as "12.3".
export const barLabel = (bar) => String(bar + 1);

// "bar . beat" of a position, 1 based, from the beats per bar.
export function posParts(beat, bpb) {
  const b = Math.max(0, beat);
  const bar = Math.floor(b / bpb + 1e-9);
  return { bar: bar + 1, beat: Math.floor((b - bar * bpb) + 1e-9) + 1 };
}

// Pixels per beat for a number of bars across a width.
export const ppbForBars = (bars, width, bpb) => width / (bars * bpb);
export function clampPpb(ppb, width, bpb) {
  return clampN(ppb, ppbForBars(MAX_BARS, width, bpb), ppbForBars(MIN_BARS, width, bpb));
}

// A calm colour for a section name.
export function hueOf(text) {
  let n = 0;
  for (let i = 0; i < text.length; i++) n = (n * 31 + text.charCodeAt(i)) >>> 0;
  return n % 360;
}

// Draw the ruler's lines and numbers on a canvas (device pixels are handled by the caller's scale).
export function drawRuler(ctx, w, h, start, ppb, bpb, colors) {
  ctx.clearRect(0, 0, w, h);
  const { beatStep, barStep, quarter } = rulerSteps(ppb, bpb);
  const b0 = start, b1 = start + w / ppb;
  ctx.font = '10px system-ui, sans-serif';
  ctx.textBaseline = 'top';
  if (quarter) {
    ctx.fillStyle = colors.faint;
    for (let b = Math.floor(b0 * 4) / 4; b <= b1; b += 0.25) { const x = Math.round((b - start) * ppb) + 0.5; ctx.fillRect(x, h - 4, 1, 4); }
  }
  if (beatStep) {
    ctx.fillStyle = colors.dim;
    for (let b = Math.floor(b0); b <= b1; b += 1) { const x = Math.round((b - start) * ppb) + 0.5; ctx.fillRect(x, h - 7, 1, 7); }
  }
  const first = Math.floor(b0 / bpb / barStep) * barStep;
  for (let bar = first; bar * bpb <= b1; bar += barStep) {
    const x = Math.round((bar * bpb - start) * ppb) + 0.5;
    ctx.fillStyle = colors.line;
    ctx.fillRect(x, 0, 1, h);
    ctx.fillStyle = colors.text;
    ctx.fillText(barLabel(bar), x + 3, 2);
    if (ppb * bpb >= 150) {                             // a bar is wide: number the beats inside it as well
      ctx.fillStyle = colors.dim;
      for (let k = 1; k < bpb; k++) ctx.fillText(barLabel(bar) + '.' + (k + 1), x + 3 + k * ppb, 2);
    }
  }
}
