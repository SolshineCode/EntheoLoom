// Who is playing, in plain words, from the live packet alone. No DOM, so it can be tested by itself.
// mode: 'you' (nothing moves by itself), 'proposes' (the co-pilot only cues), 'playlist' (AUTO PILOT: no AI), 'ai' (it changes the output),
// 'paused' (you took over).
import { describeCommand } from './assistant_text.js';

const bars = (n) => { const k = Math.max(1, Math.ceil(n - 1e-6)); return k + (k === 1 ? ' bar' : ' bars'); };
const obj = (v) => (v && typeof v === 'object' ? v : {});

export function whoPlays(live, assistantRepeats = false) {
  const sp = obj(live.showpilot), cp = obj(live.copilot), ap = !!obj(live.autopilot).on, th = obj(live.theme).run;
  if (sp.on && !sp.paused_by_operator) return { mode: 'ai', label: 'AI PLAYS', who: th ? 'Theme show' : 'Full show' };
  if (assistantRepeats) return { mode: 'ai', label: 'AI PLAYS', who: 'Assistant' };
  if (ap) return { mode: 'playlist', label: 'PLAYLIST', who: 'Autopilot' };              // also while the Full show waits: something still plays by itself
  if (sp.on) return { mode: 'paused', label: 'YOU PLAY', who: 'Full show waits' };
  if (cp.on) return { mode: 'proposes', label: 'YOU PLAY', who: 'AI proposes' };
  return { mode: 'you', label: 'YOU PLAY', who: 'AI is off' };
}

// What it is doing now, one short sentence.
export function nowText(live, assistantRepeats = false) {
  const sp = obj(live.showpilot), cp = obj(live.copilot), th = obj(live.theme).run, fl = obj(live.flight);
  const parts = [];
  if (sp.on && sp.paused_by_operator) parts.push('Full show waits: you took the controls' + (sp.resume_after_bars ? ' (back after ' + sp.resume_after_bars + ' quiet bars)' : ''));
  else if (sp.on) {
    parts.push('Full show plays, ' + (obj(sp.direction).style || sp.style || 'flow') + (sp.quiet ? ', no sound' : ', energy ' + Math.round((Number(sp.energy) || 0) * 100) + ' %'));
    if (th) parts.push('theme "' + th.theme + '"');
    if (fl.on && fl.flying) parts.push('flying the 3D camera');
  }
  if (assistantRepeats) parts.push('the Assistant repeats your request');
  if (obj(live.autopilot).on) parts.push('Autopilot changes clips on layers set to it');
  if (cp.on && !parts.length) parts.push(cp.thinking ? 'Co-pilot is thinking of an idea' : cp.proposal ? 'Co-pilot has an idea for you' : 'Co-pilot listens');
  return parts.length ? parts.join(' · ') : 'Nothing moves by itself.';
}

// What it will do next, or ''. The co-pilot's idea itself is shown with its buttons (copilot.js).
export function nextText(live) {
  const sp = obj(live.showpilot), cp = obj(live.copilot);
  if (sp.on && !sp.paused_by_operator) {
    const r = String(sp.reason || '');
    if (/^nothing to play|^no layer|^no clip would show|^nothing that would show/.test(r)) return r;
    return typeof sp.next_change_in_bars === 'number' ? 'New scene in ' + bars(sp.next_change_in_bars) : 'Choosing a scene';
  }
  if (cp.on && !cp.proposal) return typeof cp.next_in_bars === 'number' ? 'Next idea in ' + bars(cp.next_in_bars) : '';
  return '';
}

const VIA = { panel: 'You', keyboard: 'You (output window)', midi: 'You (MIDI)', osc: 'OSC' };
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
export function whoWord(e) {
  if (e.by === 'you') return VIA[e.name] || 'You';
  if (e.by === 'ai') return 'AI: ' + (e.name === 'agent' ? 'an agent' : e.name);
  if (e.by === 'playlist') return 'Autopilot';
  return 'Another program';
}

// A change without its free text (stage/changes.py leaves that out) in one short sentence.
const SHORT = {
  slot_text: 'Changed a text', text_show: 'Put a text over the picture', deck_rename: 'Renamed a deck', show_save: 'Saved the show', show_load: 'Opened a show', show_new: 'Started a new show',
  slot_from_library: 'Put a loop on the grid', slot_from_model: 'Put a 3D model on the grid', slot_from_source: 'Put a live source on the grid', slot_set: 'Filled a cell', slot_skin: 'Changed a model’s skin',
  slot_scene: 'Changed a model’s scene', slot_morph: 'Changed a model’s morph chain', settings: 'Changed a setting', look_apply: 'Used a look', look_save: 'Saved a look', preset_apply: 'Used a preset',
  batch: 'Several changes', surf: 'Changed the mapping', automap: 'Automatic mapping', lights: 'Changed the lights', osc_settings: 'Changed OSC', slot_opts: 'Changed a clip’s options',
  layer_set: 'Changed a layer', layer_select: 'Changed a layer’s selection', driver_add: 'Made a control follow the sound', driver_update: 'Changed a sound source', driver_remove: 'Removed a sound source',
  audio_input: 'Chose the sound input', sidechain_input: 'Chose the sidechain input', objcal: 'Calibrated an object', output_add: 'Added an output', output_set: 'Changed an output', output_remove: 'Removed an output',
};
export function whatWord(cmd) {
  if (!cmd || typeof cmd !== 'object') return '';
  if (cmd.cmd === 'blackout') return cmd.op === 'off' ? 'BLACKOUT off' : 'BLACKOUT';
  if (cmd.cmd === 'freeze') return 'FREEZE';
  if (cmd.cmd === 'rec') return cmd.op === 'start' ? 'Started a recording' : cmd.op === 'stop' ? 'Stopped the recording' : 'Recording';
  if (cmd.cmd === 'showpilot' && cmd.pause) return 'Took over from the Full show';
  if (cmd.cmd === 'showpilot' && cmd.resume) return 'Handed back to the Full show';
  if (SHORT[cmd.cmd]) return SHORT[cmd.cmd];
  const t = describeCommand(cmd);
  return t.startsWith('{') ? cap(String(cmd.cmd).replace(/_/g, ' ')) : t;
}
export const agoWord = (s) => (s < 2 ? 'now' : s < 60 ? Math.round(s) + ' s' : s < 3600 ? Math.round(s / 60) + ' min' : Math.round(s / 3600) + ' h');
