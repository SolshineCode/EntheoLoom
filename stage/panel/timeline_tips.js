// Tooltips and hint-bar text for the timeline view, in the same shape as the table in help.js
// (RULES: [selector, text, hotkey, label]; TIPS: by label). help.js adds these to its own tables.

export const TL_RULES = [
  ['#mappane', 'Projection mapping: the picture of the projector with every surface on it. Drag a corner to line a surface up with the real thing, or drag inside a surface to move it.'],
  ['#tlpane', 'Timeline: layers as tracks against bars and beats. Scroll sideways with the wheel, zoom with Ctrl and the wheel or the + and - buttons.'],
  ['.tl-b[data-act="play"]', 'PLAY: start the arrangement from the playhead. Clips and cues become ordinary launches on the beat.', 'P'],
  ['.tl-b[data-act="stop"]', 'STOP: pause the arrangement where it is. The layers keep playing what they play.', 'P'],
  ['.tl-b[data-act="rec"]', 'REC MOVES: while it is on and the timeline plays, clips you launch and controls you move are written into the arrangement. It does not record video: that is REC VIDEO at the bottom right.'],
  ['.tl-b[data-act="loop"]', 'LOOP: repeat the picked range (drag across the ruler to pick one). Press again to switch the loop off.'],
  ['.tl-b[data-act="follow"]', 'FOLLOW: keep the playhead in view while the arrangement plays.'],
  ['.tl-b[data-act="undo"]', 'Undo the last arrangement edit. This undo is only for the timeline.', 'Ctrl+Z'],
  ['.tl-b[data-act="redo"]', 'Redo the arrangement edit you just undid.', 'Ctrl+Y'],
  ['.tl-b[data-act="zout"]', 'Zoom out: show more bars. Up to 256 bars fit on the screen.', '-'],
  ['.tl-b[data-act="zin"]', 'Zoom in: show fewer bars. Down to one bar on the screen.', '+'],
  ['.tl-b[data-act="release"]', 'RELEASE: leave the HOLD section now and carry on with the arrangement.'],
  ['.tl-b[data-act="mksection"]', 'Make a named section from the picked range. A HOLD section repeats until you press RELEASE.'],
  ['.tl-b[data-act="loopthis"]', 'Loop the picked range.'],
  ['.tl-b[data-act="clearrange"]', 'Forget the picked range.'],
  ['.tl-holding', 'HOLDING: the playhead repeats this section until you press RELEASE.'],
  ['.tl-pos', 'Where the playhead is, as bar and beat.'],
  ['.tl-secname', 'The section the playhead is in.'],
  ['.tl-strip .btn.flag[data-act="expand"]', 'Show or hide the automation lanes of this layer. A lane draws a curve for one control over time.'],
  ['.tl-strip .btn.flag[data-act="stop"]', 'Stop: take the clip off this layer. It happens on the Launch on timing.'],
  ['.tl-strip .sname', 'This layer. Tap to select it.'],
  ['.tl-lane-add', 'Pick a control of this layer or its clip and give it an automation lane.'],
  ['.tl-lane-del', 'Hide this empty lane.'],
  ['.tl-b[data-act="release-lane"]', 'RELEASE: your hand took over this control. Press to let the lane drive it again.'],
];

export const TL_TIPS = {
  Snap: 'Snap: edits land on this grid. Off puts things exactly where you let go.',
  'Pick a control': 'The control this lane will automate.',
  'Section name': 'The name of the section.',
  'Marker name': 'The name of the marker. Press Enter to keep it.',
  'Make section': 'Make a named section from the picked range. A HOLD section repeats until you press RELEASE.',
  'Hold section': 'HOLD: the playhead repeats this section until you press RELEASE.',
  'Add lane': 'Give the chosen control an automation lane.',
  Hold: 'This point keeps its value until the next point.',
  Linear: 'A straight line to the next point.',
  Smooth: 'A soft curve to the next point.',
  'Remove point': 'Remove this point.',
};
