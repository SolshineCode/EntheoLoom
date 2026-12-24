// Where the grid's order cannot be kept on the wall: a film above a room look, or above figures, lies below them (stage/mapping/room_layers.py). Pure words, no DOM.

// {layer: one plain sentence} from the live packet's `mapping.below`: [[layer, the layer it lies under, what that is], ...], counted from 0.
export function belowWords(mapping) {
  const out = {};
  const list = mapping && Array.isArray(mapping.below) ? mapping.below : [];
  for (const [layer, look, kind] of list) out[layer] = 'Lies under the ' + (kind === 'figures' ? 'figures' : 'room look') + ' in layer ' + (look + 1) + ': films go onto the walls first.';
  return out;
}
