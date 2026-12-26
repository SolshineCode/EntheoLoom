// Plain words for MIDI sources and targets. Pure functions (no DOM), so they can be tested alone.
// A target this table does not know is shown as it is, so nothing is ever hidden from the person.
import { pathWords } from './assistant_text.js';
import { roomLabel, wallLookName } from './room_words.js';

const n1 = (s) => Number(s) + 1;
const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);

// The MIDI messages a binding listens to: {type: note | cc | pitchbend | program, ch: 'any' | 0..15, num}.
export function sourceWords(b) {
  const where = b.ch === 'any' || b.ch === null || b.ch === undefined ? 'any channel' : 'channel ' + n1(b.ch);
  if (b.type === 'cc') return 'Knob CC ' + b.num + ', ' + where;
  if (b.type === 'note') return 'Pad note ' + b.num + ', ' + where;
  if (b.type === 'pitchbend') return 'Pitch bend, ' + where;
  if (b.type === 'program') return 'Program change ' + b.num + ', ' + where;
  return String(b.type) + ' ' + b.num + ', ' + where;
}
// "Knob CC 21, any channel" -> shorter, for the table's source column: the same words.
export const sourceKey = (b) => b.type + '|' + (b.type === 'pitchbend' ? 0 : b.num);

const ACTION = {
  go: 'GO', cancel: 'CANCEL', tap: 'TAP', resync: 'RESYNC', 'nudge+': 'Nudge later', 'nudge-': 'Nudge earlier', blackout: 'BLACKOUT',
  undo: 'Undo', redo: 'Redo', rec: 'REC (record)', adjust_toggle: 'Flip ADJUST between LIVE and NEXT', deck_next: 'Next deck', deck_prev: 'Previous deck', drop: 'Drop (dark, then the wall opens on the bar)', link: 'Ableton Link on / off',
};
export const ACTION_LIST = ['go', 'cancel', 'tap', 'resync', 'blackout', 'undo', 'redo', 'rec', 'adjust_toggle', 'deck_prev', 'deck_next', 'nudge-', 'nudge+', 'drop', 'link'];
export const actionName = (t) => ACTION[t] || null;

// The target text a binding holds -> one plain phrase.
export function targetWords(t) {
  if (typeof t !== 'string') return String(t);
  if (ACTION[t]) return ACTION[t];
  let m = /^macro:(\d)$/.exec(t) || /^comp\/macro(\d)$/.exec(t);
  if (m) return 'Macro ' + n1(m[1]);
  if (t === 'comp/master') return 'Master';
  if (t === 'comp/crossfade') return 'Crossfader (A / B)';
  if ((m = /^comp\/(room_\w+)$/.exec(t)) && roomLabel(m[1])) return roomLabel(m[1]);
  if ((m = /^layer\/(\d+)\/opacity$/.exec(t))) return 'Layer ' + n1(m[1]) + ' opacity';
  if ((m = /^wall_look:(\w+)$/.exec(t))) return 'Wall look: ' + wallLookName(m[1]);
  if ((m = /^cue_column:(\d+)$/.exec(t))) return 'Cue column ' + n1(m[1]);
  if ((m = /^launch_cell:(\d+):(\d+)$/.exec(t))) return 'Launch the clip on layer ' + n1(m[1]) + ', column ' + n1(m[2]);
  if ((m = /^stop_layer:(\d+)$/.exec(t))) return 'Stop layer ' + n1(m[1]);
  if ((m = /^select_layer:(\d+)$/.exec(t))) return 'Select layer ' + n1(m[1]);
  if ((m = /^deck:(\d+)$/.exec(t))) return 'Show deck ' + n1(m[1]);
  if ((m = /^figures_key:(\d)$/.exec(t))) return 'Figures: key ' + m[1];
  if ((m = /^grid_pad:(\d+)$/.exec(t))) return 'Grid pad ' + n1(m[1]) + ' (clips row by row)';
  if ((m = /^selected_(layer|clip)\/(.+)$/.exec(t))) {
    const rest = m[2].replace(/^fx\/(\d+)\//, (_, j) => 'effect ' + n1(j) + ' ').replace(/\//g, ' ').replace(/_/g, ' ');
    return 'Selected ' + m[1] + ': ' + rest;
  }
  if (/^(comp|layer|clip)\//.test(t)) return cap(pathWords(t));
  return t;
}

// What a binding's mode means for the person.
const MODE_WORDS = {
  abs: 'Follows the knob', rel: 'Endless knob (turns up or down)', momentary: 'Held while pressed', toggle: 'Press to switch', trigger: 'Press to fire',
};
export const modeWords = (m) => MODE_WORDS[m] || m;
export const CURVE_WORDS = { linear: 'Straight', fine: 'Fine (slow at first)' };

// Which modes make sense for a binding: a knob or fader on a continuous control, or a button.
export function modeChoices(b, kind) {
  if (kind === 'continuous' && (b.type === 'cc' || b.type === 'pitchbend')) return ['abs', 'rel'];
  return ['momentary', 'toggle', 'trigger'];
}
const ACTIONS_RE = /^(go|cancel|tap|resync|nudge\+|nudge-|blackout|undo|redo|rec|adjust_toggle|deck_next|deck_prev|link|cue_column:\d+|launch_cell:\d+:\d+|stop_layer:\d+|select_layer:\d+|deck:\d+|figures_key:\d|wall_look:\w+|grid_pad:\d+)$/;
export const targetKind = (t) => (typeof t === 'string' && ACTIONS_RE.test(t) ? 'action' : 'continuous');

// The live packet's `midi.last.text` ("cc 21 ch2 = 64", "note 36 ch1 = 100", "pitchbend ch1 = 8192") -> {type, num, ch (0-based) or null}.
export function parseLast(text) {
  if (typeof text !== 'string') return null;
  const m = /^(note|cc|pitchbend|program)(?: (\d+))?(?: ch(\d+))?/.exec(text);
  if (!m) return null;
  return { type: m[1], num: m[2] === undefined ? 0 : Number(m[2]), ch: m[3] === undefined ? null : Number(m[3]) - 1 };
}
export function lastMatches(b, last) {
  if (!last) return false;
  if (b.type !== last.type) return false;
  if (b.type !== 'pitchbend' && b.num !== last.num) return false;
  return b.ch === 'any' || last.ch === null || b.ch === last.ch;
}

// A port name with its trailing index removed, lower case (the server's key): lets the panel compare two spellings.
export const portKey = (n) => String(n || '').toLowerCase().replace(/[\s:]*\d+\s*$/, '').trim();
