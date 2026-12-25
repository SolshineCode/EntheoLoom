// "Seen from: a phone photo" (stage/mapping/seen.py): hold the picture still, photograph it from where people sit, bring the photo here.
import { h, btn } from './ui.js';
import { cmd, TOKEN, getJson } from './api.js';

export function seenPhoto() {
  const say = h('p', { class: 'auto-say', role: 'status', text: '' });
  const input = h('input', { type: 'file', accept: 'image/jpeg,image/png,image/webp,image/heic,.heic', 'aria-label': 'Photo taken from the viewers\' place', hidden: true });
  let timer = null;
  const poll = async () => {
    clearTimeout(timer);
    try {
      const d = await getJson('/api/room/seen');
      say.textContent = d.measured ? d.words : 'This needs a measured room: entheoloom rig room, with --use.';
      choose.disabled = !d.held || d.busy;
      if (d.waiting || d.busy) timer = setTimeout(poll, 600); else if (d.good !== null) cmd({ cmd: 'freeze', op: 'off' });
    } catch { /* an older server */ }
  };
  const hold = btn('Hold the picture', () => { cmd({ cmd: 'freeze', op: 'off' }); setTimeout(() => { cmd({ cmd: 'surf', op: 'wall', hold: true }); cmd({ cmd: 'freeze', op: 'on' }); setTimeout(poll, 300); }, 200); }, '',
    { title: 'Freezes what is on the wall and remembers it, so that a photo of it can be compared. Pick a picture full of different shapes.' });
  const choose = btn('Bring the photo', () => input.click(), '', { disabled: true, title: 'A photo of the whole projection, taken from where people sit. It is compared and then forgotten.' });
  input.addEventListener('change', async () => {
    const f = input.files[0];
    input.value = '';
    if (!f) return;
    say.textContent = 'Sending the photo...';
    try {
      const r = await fetch('/api/room/seen/photo', { method: 'POST', headers: { 'X-Token': TOKEN, 'X-Stage-Client': 'panel', 'Content-Type': 'application/octet-stream' }, body: f });
      if (r.ok) { poll(); return; }
      const d = await r.json().catch(() => ({}));
      say.textContent = d.error || 'The photo was not taken (' + r.status + ').';
    } catch { say.textContent = 'The photo could not be sent. Is Stage still running?'; }
  });
  return h('div', { class: 'seen-photo' }, h('div', { class: 'clabel', text: 'From a phone photo' }), h('div', { class: 'row-inline' }, hold, choose), input, say);
}
