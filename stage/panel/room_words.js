// Words for the room look's controls (stage/mapping/room.py). No DOM.
// name: [label, what it does] as in room.py CONTROLS
export const ROOM = {
  room_on: ['Room look', 'Fades the look that flows round the mapped shapes in (1) and out (0).'],
  room_kind: ['Lines or eyes', '0 flowing lines, 1 eyes.'],
  room_strength: ['Brightness', 'How bright it is.'],
  room_speed: ['Speed', 'Bands a second that pass a spot; below 0 they flow towards the outlines.'],
  room_size: ['Spacing', 'Projector pixels from band to band. An eye is up to 3.4 times as wide.'],
  room_width: ['Line width', 'Share of the spacing a band takes.'],
  room_fine: ['Fine lines', 'Thin lines between the bands.'],
  room_wave: ['Waviness', 'How far the bands leave the exact shape of the outlines.'],
  room_hue: ['Colour', 'Where in the rainbow the colours begin.'],
  room_range: ['Colour range', '0 one colour, 1 the whole rainbow.'],
  room_film: ['Colours from the film', '0 its own colours, 1 those of the show\'s picture at that spot.'],
  room_edge: ['Edge glow', 'Light along the outlines themselves.'],
  room_music: ['Follow the music', 'How much louder music makes it brighter and wider.'],
  room_from: ['Flow from', '0 only the things, 0.5 every outline, 1 only the borders of the walls.'],
  room_count: ['How many eyes', 'At most, on each surface: only as many as fit whole.'],
  room_blink: ['Blinking', 'How often the eyes blink; 0 never.'],
  room_watch: ['What they watch', '0 a wandering point, 0.5 a point that jumps with the music, 1 the point set below.'],
  room_x: ['Watch left to right', 'Where the eyes look across the picture.'],
  room_y: ['Watch bottom to top', 'Where the eyes look up the picture.'],
  room_things: ['Looks on the things', '0 the things keep the film, 1 every leaf and object gets a look of its own.'],
  room_tint: ['Colour of the things', 'Where in the rainbow their looks begin; 0.67 is the yellow-green real leaves throw back best.'],
  room_walls: ['Walls beside the things', 'How bright the walls stay while the things have looks: leaves and cloth throw back far less light.'],
  room_mix: ['Over the show', '0 the show shines through, 1 the look alone where it is shown.'],
};
export const LOOK_WORDS = { auto: 'By itself', film: 'The film', lines: 'Flowing lines', eyes: 'Eyes', both: 'Film with lines round it',
  run: 'Light that runs through it', veins: 'Veins', scales: 'Scales', stripes: 'Stripes', contours: 'Contour lines', fill: 'Filling with water', each: 'Another one on every leaf' };
export const roomLabel = (name) => (name === 'room_on' ? 'Room look on / off' : ROOM[name] ? 'Room look: ' + ROOM[name][0].toLowerCase() : null);
