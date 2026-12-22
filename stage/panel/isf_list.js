// ISF shaders (Interactive Shader Format): .fs files in the library's isf folder. The filters among them are in the effect
// lists, the rest among the generators (GET /api/meta marks both with `isf`). This box in the Sources tab counts them,
// reads the folder again (isf_rescan) and says which files are left out and why (GET /api/isf).
import { h, btn } from './ui.js';
import { cmd, getJson } from './api.js';
import { S, emit, on } from './state.js';

export function isfWords(def) {
  const what = (def.what || '').trim(), by = (def.credit || '').trim();
  return (what ? what.replace(/[.\s]+$/, '') + '. ' : '') + 'ISF shader' + (by ? (/^by /i.test(by) ? ' ' : ' by ') + by : '') + '.';
}

// Under an ISF effect in a list: why it changes nothing, when it is left out.
const notes = new Set();
export function isfNote(type) {
  const el = h('p', { class: 'depthnote warn', role: 'status', hidden: true });
  const paint = () => {
    const bad = (S.live && S.live.health && Array.isArray(S.live.health.isf_issues)) ? S.live.health.isf_issues : [];
    const hit = bad.find((x) => x && x.name === type);
    const gone = S.meta && S.meta.effects && !S.meta.effects[type];
    const text = hit ? 'This ISF shader is left out: ' + String(hit.reason || 'it failed') + '.' : gone ? 'This ISF shader\'s file is not in the library\'s isf folder. Its settings are kept.' : '';
    if (el.textContent !== text) el.textContent = text;
    el.hidden = !text;
  };
  notes.add({ el, paint });
  paint();
  return el;
}
on('live', () => { for (const n of [...notes]) { if (n.el.isConnected) n.paint(); else notes.delete(n); } });

const box = { note: null, list: null, timer: null, sig: '' };

async function load() {
  clearTimeout(box.timer);
  if (!box.note) return;
  let r;
  try { r = await getJson('/api/isf'); } catch { box.note.textContent = 'Could not list the ISF shaders.'; return; }
  const all = Array.isArray(r.shaders) ? r.shaders : [], bad = (Array.isArray(r.issues) ? r.issues : []).map((x) => [x.file, x.reason]);
  for (const s of all) if (s.state === 'failed') bad.push([s.label, s.reason]);
  const checking = all.filter((s) => s.state === 'checking').length;
  const good = all.filter((s) => s.state !== 'failed');          // (one that is left out stays listed, with its reason)
  const fx = good.filter((s) => s.kind === 'filter').length, gens = good.length - fx;
  box.note.textContent = all.length || bad.length
    ? fx + ' in the Effects list, ' + gens + ' among the generators' + (checking ? '. Checking ' + checking + '...' : '.')
    : 'None yet. Put .fs files in the library\'s isf folder, then press Refresh.';
  box.list.replaceChildren(...bad.slice(0, 40).map(([name, why]) => h('p', { class: 'depthnote warn', text: name + ' is left out: ' + (why || 'it failed') + '.' })));
  const sig = all.map((s) => s.name + s.controls).join('|');
  if (sig !== box.sig) {                                  // other shaders than the lists show: read the registry again
    box.sig = sig;
    try { S.meta = await getJson('/api/meta'); emit('meta'); } catch { /* the next poll brings it */ }
  }
  if (checking) box.timer = setTimeout(load, 1500);
}

export function isfBox() {
  box.note = h('p', { class: 'dim hint', text: '' });
  box.list = h('div', { class: 'isflist' });
  on('browsertab', (name) => { if (name === 'src') load(); });
  const el = h('div', { class: 'genbox', 'data-ui': 'sources.isf' },
    h('div', { class: 'libbar' }, h('b', { class: 'grow', text: 'ISF shaders' }),
      btn('Refresh', () => { cmd({ cmd: 'isf_rescan' }); clearTimeout(box.timer); box.timer = setTimeout(load, 700); }, '', { title: 'Read the .fs files in the library\'s isf folder again.' })),
    box.note, box.list);
  load();
  return el;
}
