// Plain-words sentences for the commands the assistant proposes. Pure functions (no DOM), so they can be tested alone.
// A command this table does not know is shown as compact JSON, so nothing is ever hidden from the person.
import { roomLabel, wallLookName } from './room_words.js';

const n1 = (v) => (Number.isInteger(v) ? v + 1 : '?');
const has = (c, k) => c[k] !== undefined && c[k] !== null;
const num = (v) => (typeof v === 'number' && Number.isFinite(v) ? String(Math.round(v * 1000) / 1000) : String(v));
const q = (v) => '"' + String(v).slice(0, 60) + '"';
const layerOf = (i) => 'layer ' + n1(i);
const cellOf = (c) => 'deck ' + n1(c.deck) + ', ' + layerOf(c.layer) + ', column ' + n1(c.column);
const CTL = { opacity: 'opacity', speed: 'speed', scrub: 'playhead', scale: 'size', x: 'position across', y: 'position up', rotate: 'turn' };

// "layer/1/fx/0/amount" -> "the amount of effect 1 on layer 2"
export function pathWords(path) {
  if (typeof path !== 'string') return String(path);
  const p = path.split('/');
  if (p[0] === 'comp' && roomLabel(p[1])) return roomLabel(p[1]);
  if (p[0] === 'comp') return 'the ' + (p[1] || 'master') + ' of the show';
  let owner, rest;
  if (p[0] === 'layer') { owner = layerOf(Number(p[1])); rest = p.slice(2); }
  else if (p[0] === 'clip') { owner = 'the clip at deck ' + n1(Number(p[1])) + ', layer ' + n1(Number(p[2])) + ', column ' + n1(Number(p[3])); rest = p.slice(4); }
  else return path;
  let what = '';
  if (rest[0] === 'fx') { what = ' of effect ' + n1(Number(rest[1])) + ' on'; rest = rest.slice(2); }
  let name = rest.join(' ');
  if (rest[0] === 'sel') name = 'selection ' + rest.slice(1).join(' ');
  else if (rest[0] === 'motion') name = 'motion ' + rest.slice(1).join(' ');
  else if (rest.length === 1) name = CTL[rest[0]] || rest[0].replace(/_/g, ' ');
  return 'the ' + name + (what || ' of') + ' ' + owner;
}

const driverWords = (spec) => {
  if (!spec || typeof spec !== 'object') return 'a driver';
  const src = spec.source ? ' (' + String(spec.source).replace(/_/g, ' ') + ')' : '';
  return 'a ' + String(spec.kind || 'sound').replace(/_/g, ' ') + ' driver' + src;
};
const unitWords = (u) => (u ? ' on the next ' + (u === 'now' ? 'moment' : u === '4bars' ? '4 bars' : u) : '');

// "layer/1" -> "layer 2", "clip/0/1/2" -> "the clip at deck 1, layer 2, column 3", "layer/1/fx/0" -> "effect 1 of layer 2"
const targetWords = (t) => {
  if (typeof t !== 'string') return 'the chosen place';
  const p = t.split('/');
  let owner;
  if (p[0] === 'layer') owner = layerOf(Number(p[1]));
  else if (p[0] === 'clip') owner = 'the clip at deck ' + n1(Number(p[1])) + ', layer ' + n1(Number(p[2])) + ', column ' + n1(Number(p[3]));
  else return t;
  const at = p[0] === 'layer' ? 2 : 4;
  return p[at] === 'fx' && p[at + 1] !== undefined ? 'effect ' + n1(Number(p[at + 1])) + ' of ' + owner : owner;
};
const modeWords = (m, fallback) => ((m || fallback) === 'add' ? ', keeping what is already there' : ', replacing what is there');

const TABLE = {
  look_apply: (c) => 'Apply the saved look ' + q(c.id) + ' to ' + targetWords(c.to) + modeWords(c.mode, 'replace'),
  preset_apply: (c) => 'Add the sound preset ' + q(c.id) + ' to ' + targetWords(c.to) + modeWords(c.mode, 'add'),
  set: (c) => 'Set ' + pathWords(c.path) + ' to ' + (typeof c.value === 'boolean' ? (c.value ? 'on' : 'off') : num(c.value)),
  driver_add: (c) => 'Make ' + pathWords(c.path) + ' follow the sound: add ' + driverWords(c.spec),
  driver_update: (c) => 'Change driver ' + (Number.isInteger(c.index) ? c.index + 1 : '?') + ' of ' + pathWords(c.path) + ' to ' + driverWords(c.spec),
  driver_remove: (c) => 'Remove driver ' + (Number.isInteger(c.index) ? c.index + 1 : '?') + ' from ' + pathWords(c.path),
  slot_from_library: (c) => 'Put the library clip ' + q(c.clip_id) + ' in ' + cellOf(c),
  slot_from_source: (c) => 'Put the live video input ' + q(c.source_id) + ' in ' + cellOf(c),
  slot_clear: (c) => 'Empty the cell at ' + cellOf(c),
  slot_motion: (c) => 'Give the clip at ' + cellOf(c) + ' the motion ' + q(c.kind),
  slot_opts: (c) => {
    const bits = [];
    if (has(c, 'name')) bits.push('name ' + q(c.name));
    if (has(c, 'sync')) bits.push('sync ' + c.sync);
    if (has(c, 'direction')) bits.push('direction ' + c.direction);
    if (Array.isArray(c.actions)) bits.push(c.actions.length + (c.actions.length === 1 ? ' hit action' : ' hit actions'));
    return 'Change the clip at ' + cellOf(c) + (bits.length ? ': ' + bits.join(', ') : '');
  },
  layer_set: (c) => {
    const bits = [];
    if (has(c, 'blend')) bits.push('blend ' + c.blend);
    if (has(c, 'side')) bits.push('crossfader side ' + c.side);
    if (has(c, 'name')) bits.push('name ' + q(c.name));
    if (has(c, 'bypass')) bits.push(c.bypass ? 'bypass on' : 'bypass off');
    if (has(c, 'solo')) bits.push(c.solo ? 'solo on' : 'solo off');
    if (has(c, 'fx_layer')) bits.push(c.fx_layer ? 'make it an effect layer' : 'make it a normal layer');
    if (c.transition && typeof c.transition === 'object') bits.push('transition ' + (c.transition.kind || '') + (has(c.transition, 'beats') ? ' over ' + num(c.transition.beats) + ' beats' : ''));
    return 'Change ' + layerOf(c.layer) + (bits.length ? ': ' + bits.join(', ') : '');
  },
  layer_select: (c) => 'Make ' + layerOf(c.layer) + ' show only ' + q(c.kind) + ' of its picture',
  layer_add: (c) => (c.fx_layer ? 'Add an effect layer on top' : 'Add a layer on top'),
  layer_remove: (c) => 'Remove ' + layerOf(c.layer) + ' and its clips',
  layer_move: (c) => 'Move ' + layerOf(c.layer) + ' to place ' + n1(c.to),
  column_add: (c) => 'Add a column to deck ' + n1(c.deck),
  column_remove: (c) => 'Remove column ' + n1(c.column) + ' of deck ' + n1(c.deck) + ' and its clips',
  deck_add: (c) => 'Add a deck' + (has(c, 'name') ? ' called ' + q(c.name) : ''),
  deck_select: (c) => 'Show deck ' + n1(c.deck),
  deck_rename: (c) => 'Rename deck ' + n1(c.deck) + ' to ' + q(c.name),
  fx_add: (c) => 'Add the ' + q(c.type) + ' effect to ' + (typeof c.target === 'string' ? pathWords(c.target).replace(/^the /, '') : 'a layer'),
  fx_remove: (c) => 'Remove effect ' + n1(c.index) + ' from ' + (typeof c.target === 'string' ? pathWords(c.target).replace(/^the /, '') : 'a layer'),
  fx_move: (c) => 'Move effect ' + n1(c.index) + ' of ' + (typeof c.target === 'string' ? pathWords(c.target).replace(/^the /, '') : 'a layer') + ' to place ' + n1(c.to),
  fx_set: (c) => 'Switch effect ' + n1(c.index) + ' of ' + (typeof c.target === 'string' ? pathWords(c.target).replace(/^the /, '') : 'a layer') + (c.enabled === false ? ' off' : ' on'),
  fx_select: (c) => 'Make effect ' + n1(c.index) + ' of ' + (typeof c.target === 'string' ? pathWords(c.target).replace(/^the /, '') : 'a layer') + ' act on ' + q(c.kind),
  cue_column: (c) => 'Cue column ' + n1(c.column) + ' of deck ' + n1(c.deck) + ' in the preview',
  cue_cell: (c) => 'Cue the clip at ' + cellOf(c) + ' in the preview',
  cue_only: (c) => 'Cue only the clip at ' + cellOf(c) + ': every other layer stops on GO',
  uncue: (c) => 'Take layer ' + n1(c.layer) + ' out of the cue',
  go: (c) => 'Press GO' + unitWords(c.unit),
  cancel: () => 'Cancel the cue and anything waiting to launch',
  launch_cell: (c) => 'Launch the clip at ' + cellOf(c) + unitWords(c.unit || 'bar'),
  stop_layer: (c) => 'Stop ' + layerOf(c.layer) + unitWords(c.unit || 'bar'),
  tap: () => 'Tap the tempo',
  resync: () => 'Make this moment beat 1 of the phrase',
  nudge: (c) => 'Nudge the beat by ' + num(c.rate),
  bpm: (c) => 'Set the tempo to ' + num(c.value) + ' BPM',
  isf_rescan: () => 'Read the ISF shader files in the library again',
  tempo_pause: () => 'Hold the beat: clips that follow the tempo and launches wait',
  tempo_resume: () => 'Carry on from the held beat',
  autopilot: (c) => (c.on === true ? 'Switch the clip autopilot on' : 'Switch the clip autopilot off'),
  copilot: (c) => (c.on === true ? 'Switch the co-pilot on' + (c.every_bars ? ', an idea every ' + num(c.every_bars) + ' bars' : '') : 'Switch the co-pilot off'),
  copilot_skip: () => 'Skip the idea the co-pilot cued',
  mudra: (c) => (Array.isArray(c.names) && !c.names.length ? 'Neon hands: let go of the mudras' : 'Neon hands hold ' + (Array.isArray(c.names) ? c.names.join(', then ') : 'mudras')),
  figures: (c) => (c.text ? 'Suggest for the figures scene: ' + c.text : 'Suggest a change to the figures scene') + ' (you take it or not, on the Figures tab)',
  check_picture: (c) => ({ run: 'Check with the webcam whether the picture still fits the room', stop: 'Stop the picture check' }[c.do] || 'Ask you to let the webcam check whether the picture still fits the room'),
  copilot_next: () => 'Ask the co-pilot for another idea',
  drop: (c) => (c.on === false ? 'Take the drop back' : 'Drop: the wall goes dark, then bursts open on the next ' + ({ '2bars': '2-bar line', '4bars': '4-bar line', '8bars': '8-bar line', phrase: 'phrase' }[c.unit] || 'bar')),
  livehands: (c) => (c.ask ? 'Ask you to switch the hands\' camera on' : c.trigger ? (c.trigger.do === 'none' ? 'The gesture ' + c.trigger.gesture + ' does nothing any more' : 'When you show ' + c.trigger.gesture + ': ' + (c.trigger.do === 'column' ? 'column ' + (Number(c.trigger.column) + 1) : c.trigger.do === 'next' ? 'the next column' : c.trigger.do === 'cast' ? 'cast' : 'the look ' + c.trigger.look))
    : c.mode ? 'Drawn hands: ' + ({ free: 'free', follow: 'follow yours', mudra: 'hold your mudra' }[c.mode] || c.mode) : c.mudra !== undefined ? (c.mudra ? 'Drawn hands hold the mudra ' + c.mudra : 'Let go of the mudra')
      : c.play !== undefined ? (c.play ? 'Play the movement ' + c.play : 'Stop the movement') : c.record !== undefined ? (c.record ? 'Record your hands as ' + c.record : 'Stop recording your hands') : 'Switch the hands\' camera off'),
  humanfly: (c) => (c.on === false ? 'Switch flying by hand off' : c.stop ? 'Stop the hand flight where it is' : c.reset ? 'Put back what was flown by hand'
    : c.axes ? 'Fly the ' + (c.mode || 'camera or model') + ' by hand' + (c.for_s ? ' for ' + num(c.for_s) + ' seconds' : '') : 'Set up flying by hand' + (c.mode ? ' (' + c.mode + ')' : '')),
  mudra: (c) => {
    const names = Array.isArray(c.names) ? c.names : typeof c.names === 'string' ? [c.names] : null;
    const pace = !has(c, 'every') ? '' : c.every ? ', a new one every ' + (c.every === 1 ? 'bar' : num(c.every) + ' bars') : ', and stay with the first';
    if (names === null) return 'Change how long the neon hands hold each gesture' + pace;
    return names.length === 0 ? 'Let the neon hands move freely again' : names.length === 1 ? 'Let the neon hands hold the gesture ' + q(names[0]) : 'Let the neon hands hold these gestures in turn: ' + names.map(q).join(', ') + pace;
  },
  theme: (c) => ({ plan: 'Make a storyboard for the theme ' + q(c.theme) + (c.chapters ? ' in ' + num(c.chapters) + ' chapters' : '') + (c.planner === 'model' ? ', asking the local model' : ''),
    start: 'Start the theme show: put its chapters into empty cells and let the Full show play them', stop: 'Stop the theme show', skip: c.by === -1 ? 'Go back one chapter of the theme show' : 'Go on to the next chapter of the theme show',
    hold: c.on === false ? 'Let the theme show move on again' : 'Hold the theme show on this chapter', reorder: 'Play the chapters of the theme show in another order',
    record: 'Record a video of the theme show, ' + num(c.seconds) + ' seconds long, with its credits beside it' }[c.op] || 'Change the theme show'),
  showpilot: (c) => (c.on === true ? 'Start the Full show' + (c.style ? ' (' + c.style + ')' : '') + (c.scene_bars ? ', a new scene every ' + num(c.scene_bars) + ' bars' : '') : 'Stop the Full show'),
  column_set: (c) => 'Make column ' + n1(c.column) + ' of deck ' + n1(c.deck) + (has(c, 'launch_unit') ? ' launch' + unitWords(c.launch_unit) : has(c, 'room') ? (c.room ? ' bring a Room look along' : ' leave the Room look as it is') : ' follow the launch unit of the whole show'),
  fairy: (c) => ({ peek: 'A fairy looks out', cross: 'A fairy flies across', wave: 'A fairy waves', land: 'A fairy sits down', sleep: 'A fairy falls asleep', caught: 'A fairy is caught peeking', chase: 'Two fairies chase each other', hands: 'Two fairies take hands', whisper: 'Two fairies whisper', whirl: 'The fairies whirl', hide: 'The fairies hide' }[c.act] || 'A fairy does something') + (c.at ? ' at ' + q(c.at) : '') + (c.to ? ', then ' + q(c.to) : ''),
  loopset: (c) => 'Put the set of loops ' + q(c.id) + ' into ' + (c.column === undefined || c.column === null ? 'an empty column' : 'column ' + (Number(c.column) + 1)) + (c.launch === false ? '' : ' and start it'),
  bake: (c) => (c.op === 'cancel' ? 'Stop the harvest' : 'Harvest ' + (c.scene === 'look' ? 'the Room look' : 'the scene ' + q(c.scene)) + ' as a loop (takes minutes of the graphics card)'),
  room_go: () => 'Change the Room look, through a transition',
  wall_look: (c) => 'Wall look: ' + wallLookName(c.name),
  cue_look: (c) => (c.name ? 'Cue the wall look ' + wallLookName(c.name) + ' for the next GO' : 'Take the wall look out of the cue'),
  hands_play: (c) => (c.do ? `Hands: ${c.do}${c.at ? ' on ' + c.at : ''}` : c.on === false ? 'Hands stop playing with the room' : 'Hands play with the room'),
  slot_from_generator: (c) => 'Put the generated picture ' + q(c.generator) + ' in ' + cellOf(c),
  slot_from_model: (c) => 'Put the 3D model ' + q(c.model) + ' in ' + cellOf(c),
  slot_skin: (c) => (c.clip_id ? 'Wrap the loop ' + q(c.clip_id) + ' onto the 3D model in ' : 'Take the skin off the 3D model in ') + cellOf(c),
  slot_morph: (c) => (Array.isArray(c.models) && c.models.length ? 'Make the 3D model re-form into ' + c.models.map(q).join(', then ') + ' in ' : 'Take the morph chain off the 3D model in ') + cellOf(c),
  slot_scene: (c) => (Array.isArray(c.models) && c.models.length ? 'Put ' + c.models.map(q).join(', ') + ' into the 3D space of the model in ' : 'Leave the 3D model alone (no other models) in ') + cellOf(c),
  slot_text: (c) => (has(c, 'text') ? 'Write ' + q(c.text) + ' in the text at ' : c.lyrics === true ? 'Show the heard lyrics in the text at ' : 'Change the text at ') + cellOf(c),
  text_show: (c) => 'Put the text ' + q(c.text) + ' over everything' + unitWords(c.unit),
  text_hide: () => 'Take the text off',
  slot_randomize_gen: (c) => 'Randomize the controls of the generated picture at ' + cellOf(c),
  slot_gen_preset: (c) => 'Load the preset ' + q(c.preset) + ' into the generated picture at ' + cellOf(c),
  half: () => 'Halve the tempo',
  double: () => 'Double the tempo',
  select: (c) => 'Select ' + (has(c, 'layer') ? layerOf(c.layer) : 'the layer') + (Array.isArray(c.cell) ? ' and the clip at deck ' + n1(c.cell[0]) + ', layer ' + n1(c.cell[1]) + ', column ' + n1(c.cell[2]) : ''),
  undo: () => 'Undo the last edit',
  redo: () => 'Redo the last undone edit',
  adjust_commit: (c) => 'Make everything waiting in NEXT live' + (c.unit && c.unit !== 'now' ? unitWords(c.unit) : ' now'),
  adjust_discard: () => 'Throw away everything waiting in NEXT',
  tl_play: () => 'Start the timeline',
  tl_stop: () => 'Stop the timeline',
  tl_seek: (c) => 'Move the timeline playhead to beat ' + num(c.beat),
  tl_jump: (c) => 'Jump the timeline to the marker ' + q(c.marker) + unitWords(c.unit),
  tl_loop: (c) => (c.start === null || c.end === null || c.start === undefined ? 'Clear the timeline loop' : 'Loop the timeline from beat ' + num(c.start) + ' to beat ' + num(c.end)),
  tl_release: (c) => 'Give ' + (c.path ? pathWords(c.path) : 'every automated control') + ' back to the timeline',
  tl_hold_release: () => 'Leave the timeline hold section',
  tl_undo: () => 'Undo the last timeline edit',
  tl_redo: () => 'Redo the last timeline edit',
  tl_add: (c) => 'Add a timeline ' + (c.kind || 'item') + (has(c, 'name') ? ' ' + q(c.name) : '') + (has(c, 'start') ? ' at beat ' + num(c.start) : has(c, 'beat') ? ' at beat ' + num(c.beat) : ''),
  tl_move: (c) => 'Move timeline item ' + q(c.id) + (has(c, 'beat') ? ' to beat ' + num(c.beat) : has(c, 'start') ? ' to beat ' + num(c.start) : ''),
  tl_resize: (c) => 'Resize timeline item ' + q(c.id),
  tl_remove: (c) => 'Remove timeline item ' + q(c.id),
  tl_set: (c) => 'Change timeline item ' + q(c.id),
};

// One command dict -> one plain sentence (or compact JSON for a command that is not in the table).
export function describeCommand(c) {
  try {
    const fn = c && typeof c === 'object' ? TABLE[c.cmd] : null;
    if (fn) { const t = fn(c); if (typeof t === 'string' && t) return t; }
  } catch { /* fall through to JSON */ }
  try { return JSON.stringify(c); } catch { return String(c); }
}
