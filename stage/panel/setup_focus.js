// The Setup tab's Focus chart card (the switch itself: focus_chart.js, which must not import setup.js: the mapping uses it too).
import { h } from './ui.js';
import { addSetupCard } from './setup.js';
import { focusRow } from './focus_chart.js';

addSetupCard({
  order: 2,
  build: () => h('section', { class: 'setup-card', 'aria-label': 'Focus chart' }, h('h3', { text: 'Focus chart' }), focusRow(),
    h('p', { class: 'dim', text: 'To turn the projector\u2019s lens by. It covers the show until you press again. The phone has the same switch.' })),
  paint() {},
});
