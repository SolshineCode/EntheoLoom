// Words for the room look's controls (stage/mapping/room.py). No DOM.
// name: [label, what it does] as in room.py CONTROLS
export const ROOM = {
  room_on: ['Room look', 'Fades the look that flows round the mapped shapes in (1) and out (0).'],
  room_strength: ['Brightness', 'How bright it is.'],
  room_speed: ['Speed', 'Bands a second that pass a spot; below 0 they flow towards the outlines.'],
  room_size: ['Spacing', 'Projector pixels from band to band.'],
  room_width: ['Line width', 'Share of the spacing a band takes.'],
  room_fine: ['Fine lines', 'Thin lines between the bands.'],
  room_wave: ['Waviness', 'How far the bands leave the exact shape of the outlines.'],
  room_hue: ['Colour', 'Where in the rainbow the colours begin.'],
  room_range: ['Colour range', '0 one colour, 1 the whole rainbow.'],
  room_film: ['Colours from the film', '0 its own colours, 1 those of the show\'s picture at that spot.'],
  room_edge: ['Edge glow', 'Light along the outlines themselves.'],
  room_music: ['Follow the music', 'How much louder music makes it brighter and wider.'],
  room_from: ['Flow from', '0 only the things, 0.5 every outline, 1 only the borders of the walls.'],
  room_mix: ['Over the show', '0 the show shines through, 1 the look alone where it is shown.'],
};
export const LOOK_WORDS = { auto: 'By itself', film: 'The film', lines: 'Flowing lines', both: 'Film with lines round it' };
export const roomLabel = (name) => (name === 'room_on' ? 'Room look on / off' : ROOM[name] ? 'Room look: ' + ROOM[name][0].toLowerCase() : null);
