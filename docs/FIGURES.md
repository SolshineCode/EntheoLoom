# Figures that play with your room

A fairy looks out from behind a real leaf. A hand comes out of the wall, knocks, and rings run over the plaster. A small light sits down on your table. The **Figures** tab makes such scenes, by tapping or by saying them.

It works best on a [mapped room](WALKTHROUGH.md): then the figures know your walls, leaves, pots and tables. Nothing mapped yet? The tab shows a made-up test room, so you can build scenes at home and take them along.

![Two neon hands: one has just knocked on the wall, and rings run out](img/figures_hands.jpg)

## Your first scene

1. Open **Figures**. Press **Empty scene**, or keep the one that is there and change it.
2. Tap a figure in the row under the picture, for example **Fairy**.
3. Tap a thing in the picture, for example a leaf.
4. Choose what the fairy does with it: **Peek out from behind**. You see it at once in the picture.
5. Choose when: **When the bass drops**.
6. Press **Put it on the wall**. It starts on the next bar (or whatever **Launch on** says), on a layer of its own called *Figures*.

![The choices for a leaf](img/figures_choose.jpg)

On the right it now says: *When the bass drops the fairy peeks out from behind Leaf 2 for 6 beats, and it answers in its own way.* Every underlined word is a choice: tap it to pick another.

What you change afterwards shows only in the preview until you press **Bring the wall up to date**. **Undo** goes back 60 steps. The scene you work on is kept when you close EntheoLoom.

## Say it

Type a sentence under the rules and press Enter:

- *make a fairy hide behind the big plant whenever the bass drops*
- *every 4 bars a pair of hands knocks on the biggest wall, and it glows*
- *a wisp flies to the next leaf on each kick, then it hides behind the pot*
- *a big blue fairy waves at us*, or *the fairy is smaller and pink*
- *after the knocking, the fairy sits down on the table*

No AI is needed for that. When something is not understood, the line below says which words. No word is dropped in silence.

## The parts of a rule

| Word | Choices |
|---|---|
| **When** | every beat, bar, phrase or several of them; on a kick or snare; when the bass drops; when it gets loud or quiet; now and then; at the start; after another rule; when you press a digit on this tab; when [your own hand](LIVE_HANDS.md) shows a gesture; only when you press ▶ |
| **Who** | one of the scene's figures, up to six |
| **Does what** | peek out from behind, hide behind, fly to, sit down on, fly round, knock on, push out of, look at the audience, vanish. Fairies also wave, sleep and whirl. Hands stroke, drum, press, pull a line, draw, hold, throw light, cast, wave and hold [mudras](MUDRAS.md) |
| **With which thing** | one certain thing (*Leaf 2*), or a kind: *a leaf*, *the biggest wall*, *the next pot*. A kind works in every room. Where a room has none, the nearest useful thing takes its place |
| **How long** | 1 beat to 8 bars |
| **The answer** | what the thing's light does: its own way, ripples, trembling, glow, sparks, nothing |

A figure does one thing at a time. If a rule comes while it is busy, it waits up to a bar. **⋮** beside a rule lets it interrupt, switches it off, copies or removes it.

**Break through onto the next scene** is special: on the wall, the next column of your grid follows behind a wall of blocks.

## Hands take their time (on trial)

Between two touches the hands wait in the wall. For each thing the arm comes out where a real arm could reach it, touches it on the beat and goes back. That takes a few seconds, so give hands a rule every 4 bars or more; what comes too quickly is left out. If no arm could reach a thing like that, the tab says so.

## On a key or a pad

Tap the moment in a sentence and choose **Key 1** to **Key 5**. The rule then waits until you press that key on this tab. To use a pad of a controller, right-click the button (hold it on a touch screen) and choose **Learn MIDI**.

## Things without names

A dashed outline is a thing that has no name yet. Tap it and choose what it is; from then on every scene finds it. **Names** shows all names at once.

## Scenes are clips

- **Keep in the grid** puts a copy into the grid. There you cue, launch, layer and blend it like any clip, and edit it in NEXT.
- **Save** keeps a scene among your own, for every show.
- On a mapped wall, figures are drawn last, over everything, at the projector's own places. The OUTPUT monitor, recordings and Spout do not show them then, as with the Room look. Where nothing is mapped they are part of the picture.

- What does not work on a mapped wall yet: a layer's effects and blend modes on a scene (its opacity and fades do work), and scenes on a second projector.
- Walls that meet in a corner: hands go round it, the other figures are drawn on the wall they stand at.

## With an AI

The Assistant, Claude Code and other [agents](AGENTS.md#figures-that-play-with-the-room) write the same sentences. What they want appears in violet: **Take it** or **No**. Under **More** you can allow them to change the scene directly; they still never do so within eight seconds of your own change, and they never put anything on the wall.

## Slow computers

Every figure costs a little; hands and large 3D models cost most. A card says **heavy here** when this computer is already busy. Two or three wisps or fairies are light.

## For makers: a new figure or act is one small file

- A figure: copy `stage/play/figures/wisp.py`, give it a name, a line that describes it and a mesh, and add it to the last line of `stage/play/figures/__init__.py`.
- An act: a function of its progress 0 to 1, with `@act(...)` above it, in `stage/play/acts.py` or in the figure's own file.
- Then `python tools/figure_previews.py` makes the moving pictures. The tab, the sentences, the assistant and the agents' tool know the new words by themselves.
