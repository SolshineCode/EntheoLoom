// The depth selection (selection kind "depth": near, far, soft, invert) needs the clip's depth map. Under its controls a note
// says so, and turns into a warning when the back end reports the clip has no usable map (live.health.depth_issues, from
// Compositor.stats()) or when the clip cannot have one (a generator or a live input).
import { h } from './ui.js';
import { S, slotAt, on } from './state.js';

const notes = new Set();

// The clip a selection path acts on: a clip's own effect, else the clip playing on the layer (a layer selection or effect).
function clipOf(prefix) {
  const p = prefix.split('/');
  if (p[0] === 'clip') { const s = slotAt(+p[1], +p[2], +p[3]); return s ? s.clip.id : null; }
  if (p[0] === 'layer') {
    const t = S.live && S.live.transport;
    const pl = t && t.playing && t.playing[String(+p[1])];
    if (pl && Array.isArray(pl.cell)) { const s = slotAt(pl.cell[0], +p[1], pl.cell[1]); return s ? s.clip.id : null; }
  }
  return null;
}

function words(prefix) {
  const id = clipOf(prefix);
  const issues = (S.live && S.live.health && Array.isArray(S.live.health.depth_issues)) ? S.live.health.depth_issues : [];
  const hit = id ? issues.find((x) => x && x.clip_id === id) : null;
  if (id && id.startsWith('gen:')) return [true, 'A generator has no depth map, so the whole picture is used.'];
  if (id && id.startsWith('live:')) return [true, 'A live input has no depth map, so the whole picture is used.'];
  if (id && id.startsWith('model:')) return [true, 'A 3D model has no depth map, so the whole picture is used.'];
  if (hit) return [true, 'This clip has no usable depth map (' + String(hit.reason || 'no map') + '), so the whole picture is used.'];
  return [false, 'Depth slice picks parts of the picture by distance: Far to Near, 1 is nearest. It needs a clip with a depth map.'];
}

export function depthNote(prefix) {
  const el = h('p', { class: 'depthnote', role: 'status' });
  const paint = () => {
    if (!el.isConnected) return false;
    const [warn, text] = words(prefix);
    if (el.textContent !== text) el.textContent = text;
    el.classList.toggle('warn', warn);
    return true;
  };
  const [, text] = words(prefix);
  el.textContent = text;
  el.classList.toggle('warn', words(prefix)[0]);
  notes.add(paint);
  return el;
}

on('live', () => { for (const f of [...notes]) { let keep = false; try { keep = f(); } catch { keep = false; } if (!keep) notes.delete(f); } });
