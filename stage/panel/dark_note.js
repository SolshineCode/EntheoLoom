// "Hidden while BLACKOUT is on", next to every switch for something drawn on the projector for the operator (grid, outlines, test pictures,
// stretch map, pairing QR code): in a BLACKOUT nothing is lit, whatever is switched on. The switches keep working.
import { h } from './ui.js';

let dark = false;

export const darkNote = () => h('p', { class: 'dark-note', hidden: !dark, text: 'Hidden while BLACKOUT is on. What is switched on appears when it ends.' });

export function paintDark(live) {                          // with every live packet
  dark = !!(live && live.safety && live.safety.blackout === true);
  for (const el of document.querySelectorAll('.dark-note')) if (el.hidden === dark) el.hidden = !dark;
}
