# Vision and roadmap

## The vision

*Psychedelic* comes from Greek words meaning "mind-manifesting". *Entheogenic* means "bringing forth the divine
within". EntheoLoom takes both words literally. It is an instrument for making mind visible: the inner pictures of a
person, of a crowd, of music, and, as AI systems grow, of minds that are not human at all.

Music already has its instruments. EntheoLoom aims to be the visual partner in a duet with the music: pictures that
carry the same qualities as the sound (its pulse, its tension and release, its mood, its story) and answer it in
real time, the way two musicians answer each other.

Three kinds of pilot should be able to play it:

- **A human pilot**, with hands on a touchscreen, MIDI controller or keyboard, in a dark booth, in the moment.
- **An AI pilot**, an agent that can see the show, hear the music, read the room through cameras, and play every
  control the human can.
- **A co-pilot pair**, a human and an AI playing together. The AI senses intent, prepares the next idea, handles fine
  detail and makes the human's gestures more immersive. The human leads, and can take the controls back at any moment.

AI is a first-class performer here, not only a tool. An AI pilot should be able to express itself in the physical
world: light on real walls, in real rooms, mixing what it sees through cameras with the library, with generated
images and video, and with whatever comes next.

## Principles

These hold for every change, human-made or AI-made:

1. **The performer stays in charge.** AI proposes in PREVIEW and the human's GO makes it live, unless the human has
   chosen to hand over. Touching any control takes the controls back at once.
2. **Nothing may harm the audience.** The flash limiter is off by default and never switched on by itself, whoever is playing; switch it on in Setup
   (or `--flash-limit on`), and optionally have it limit only while the Full show, the co-pilot or an AI agent plays
   (**Also limit while an automatic performer plays**, `--flash-limit-auto on`).
   Black means no light.
3. **Live never waits.** The render thread never waits on a network, a model or a file. Slow minds (cloud models)
   plan ahead; fast minds (local models, shaders) react on the beat.
4. **Local first, cloud welcome.** The show must run offline. Cloud models add reach but are never required.
5. **Honest provenance.** Every clip knows where it came from and who may share it. Generated and captured media are
   labelled as such.
6. **Open and plain.** AGPL code, open file formats, plain words in the panel.

## Where it is today

The seeds of the vision are already in the code:

- **Human pilot:** the clip grid, cue and GO, layers, effects, sound-driven controls, tempo and MIDI clock,
  controllers, the timeline, looks, projection mapping, recording.
- **AI co-pilot, first steps:** the **Assistant** knows every control and can coach ("where is...?"), suggest (a plan
  you apply) or act. Its actions land in PREVIEW first. It can repeat a wish by itself ("keep changing scenes every 8 bars in
  this style") stops by itself the moment you touch a control. It works through your own logged-in AI command-line
  tools (Claude Code, Antigravity).
- **AUTO PILOT, a playlist:** each layer can advance through its clips by loops or bars. There is no AI in it.
- **Full show:** press one button and Stage plays the set by itself, with no AI service. It changes scenes on the
  phrase lines (every 4, 8, 16 or 32 bars), follows the energy of the music (calmer loops when it is quiet, a bigger
  change on a drop), launches only what can be seen, avoids repeats and lets the picture breathe. Three styles: calm,
  flow, peak. With "Let the AI set direction" the Assistant's AI sets style and mood every few phrases and the
  offline pilot carries it out. It never touches Master or BLACKOUT. Touching any control pauses it; it can take over
  again by itself after 8, 16 or 32 bars without a touch.
- **Co-pilot:** proposes the next look into PREVIEW once per phrase, from the same rules or picked by the AI. You
  take it with GO or let it pass.
- **AI agents over MCP:** any agent that speaks MCP can read the show and cue into PREVIEW; see
  [AGENTS.md](AGENTS.md).
- **Seeing and hearing:** live camera and Spout sources, sound bands and a small trained drum detector
  (kick, snare, hat) that any control can follow, OSC in and out.
- **3D models:** `.glb` models, made elsewhere (for example by an AI agent driving a CAD tool such as
  [Sculta](https://github.com/wrong-nebula/sculta)), play live with looks that follow the music, and any library
  loop can be wrapped onto them as a skin. Next: a separate workspace where an agent builds models to order.
- **Out into the room and to other programs:** curved mapping for columns, domes and bent walls, stage lights over Art-Net or
  sACN, and Stage's picture sent on over Spout. None of these has met real hardware or a real room yet.
- **Light that follows the room:** walls, cloth, plants and furniture mapped from webcam scans, and looks that flow round their real
  outlines. Tried with one real projector in one room.
- **Text and shared shaders:** titles and tickers over the picture, and effects and generators in the open ISF format.
- **Music videos:** an offline render that times the clips' own key moments to the beat. See
  [the pictures](GALLERY.md).
- **Generated media:** Loop Studio renders looks from shaders. Video loops cut from AI video (for example Veo) and
  your own footage. AI cut-outs and depth maps for library clips.
- **Sister engine:** [EntheoControl](https://github.com/SolshineCode/EntheoControl) makes pictures from code and sound
  and feeds Stage over Spout.

## The road ahead

Each horizon builds on the one before. Items are ideas to build toward, not promises with dates.

### 1. An agent-ready instrument

Make every possibility reachable by an agent as cleanly as by a hand.

- A documented, versioned **pilot API**: every panel action as a command, every control as a path, the live state as
  a stream, over HTTP, WebSocket and OSC.
- An **MCP server** for Stage, so any agent framework can see and play the show. *Started:* `entheoloom mcp`,
  with fleets of screens and a feed for syncing lights; see [AGENTS.md](AGENTS.md).
- **Proposal lanes:** several agents (or one agent's several ideas) cue looks side by side in PREVIEW for the human to
  pick, mix or ignore.
  *Started (December 2026):* the **co-pilot** proposes one look per phrase into PREVIEW, labelled with who made it and
  why; GO takes it, Skip or Next idea answer it, playing on lets it expire, and it never overwrites the human's cue.
- **Pilot hand-over rules:** who may change what, how far and how fast (for example "the AI may move colour and
  effects, I keep the scenes"), shown clearly in the panel. Planned: see
  [1c](#1c-an-agent-that-works-the-room-planned-not-built).

### 1b. A fully autonomous autopilot

**Built:** the Full show (see "Where it is today" and the [walkthrough](WALKTHROUGH.md#19-full-show)). The flash
limiter is off by default, also while the Full show plays; switch it on in Setup (`--flash-limit on`), or switch on
**Also limit while an automatic performer plays** (`--flash-limit-auto on`) to have it in force only while one plays.

Still ahead:

- **The whole night:** an arc for the set (warm-up, peak, come-down) instead of one style until you change it.
- **Colour and look coherence** from the pictures themselves, not only from tags and palettes.
- **Choosing by ear:** song structure (item 2) in place of level and kick alone.
- **A scoped agent token**, checked by Stage itself, so the limits on an AI agent hold even when the agent has
  other access to the computer (today they are enforced in the MCP server only).

### 1c. An agent that works the room (planned, not built)

You say "make me a show for this room", and an agent does what a patient technician does. **None of this exists yet.** The design, with its rules and sketches, is in
[AGENTS.md](AGENTS.md#an-agent-that-works-the-room-design-not-built-yet). In the planned order:

1. **Keys of their own for agents, and a permission desk** in Stage itself: webcam, stripes on the wall, sound, photos to an online model, long renders and the network each need your yes. A **Stop agents** button.
2. **One AI CONTROL fader**, from *Off* to *Runs the show*: it says what may reach the wall without your GO. The three buttons of today stay. Whether each area gets a fader of its own is still open.
3. **Tools to see and map:** a photo of the wall, a scan from several places, and plain words on where to put the camera next.
4. **Tools to choose looks and improve in rounds:** one change, a photo, a measurement, keep or undo, and an honest log.
5. **The same in plain words** through the Assistant, the co-pilot and the Full show.
6. **Films for a mapped room:** planned to the beats of a track, rendered with Blender where it is installed, checked for flicker before they are played. Rendered in layers,
   so that their light and their drop follow the music that is playing: [design](ROOM_FILMS_DESIGN.md).
7. **"Make me a show for this room":** a guided way from a dark wall to a show, with a few plain questions; the **room as a 3D view** in the panel, and 3D models standing in it.
8. **The panel on the network** by request, for one session.

### 2. Hearing the music as a musician does

- Song structure in real time: build-ups, drops, breakdowns, phrase boundaries, key and mood.
- Lyrics and spoken words as cues and as imagery. **Started:** Stage hears when someone sings or speaks ("Voice" is a
  source any control can follow, and the Full show leaves room for a singer), and an experimental, off-by-default
  switch turns sung phrases into text on your own computer (the text is given to an AI service only if you switch
  on sharing). Still ahead: the words as cues and as imagery.
- Tighter sync from the DJ or band. **Started:** Ableton Link: tempo, beat and bar shared over the network, off until you
  switch it on. Tried between two programs on one computer; not yet with a DJ's own software or on a venue's network. Still ahead:
  reading DJ software directly, stems, timecode.

### 3. Seeing the room

- Camera feeds as material and as sensors: dancer pose, crowd energy, faces kept private by default. **Started:** a
  camera that plays in the grid is also a sensor: movement, where it is, crowd energy and sway with the beat are
  sources any control can follow. No frame is stored or sent; the numbers stay on this computer unless you use the
  Assistant or connect an AI agent, which are given them as part of the show summary. Raised hands
  from a pose model is an experimental extra. Still ahead: full dancer pose, and faces never leaving the machine.
- Projection surfaces found and mapped by camera. **Started:** webcam scans from several places give one map of a room with the outlines of its
  things, and a measured room in 3D that Blender can use. Still ahead: that room as a 3D view in the panel, 3D models standing in it, and ordinary photos
  of a running show as a check.
- Many cameras, phones as wireless cameras, depth cameras.

### 4. Generating in the moment

- AI images and video made during a show, from the music, the room or the pilot's words, landing in the library or
  straight into PREVIEW: cloud models (Veo, Gemini and others) and local ones.
- Live image-to-image on the output, so generated detail grows on top of the loops.
- Loops that never end: generated continuations that keep a clip's motion and palette.
- Every generated clip carries its prompt, model and origin.

### 5. Real-time minds

Low-latency LLM APIs, omni models (sound and vision in, actions out) and local models open up a pilot that is truly
in the moment. The plan is a ladder of time scales:

| Time scale | Who acts | Example |
|---|---|---|
| Every frame | Shaders, local models | a visual "voice" that follows the singer's pitch |
| Every beat | Small local models | accents, colour hits, ripples on the kick |
| Every phrase | Fast cloud or local LLM | the next look, cued in PREVIEW at the bar line |
| The whole set | A planning agent | the arc of the night: when to build, when to rest |

### 6. Co-piloting that feels like one mind

- The AI learns a performer's style from their shows (only with consent, stored locally) and offers moves in it.
- **Intention gestures:** a sweep, a word or a hum is understood as "more of this" or "go somewhere darker", and the
  co-pilot fills in the detail.
- Fine-grained help: the AI keeps faders breathing with the music while the human makes the big choices.
- A shared "mood map" both pilots can read and steer.

### 7. AI as an artist in its own right

- A full **agent pilot mode**: the AI plays a whole set, with its own visual voice and its own reasons, under the same
  safety rules.
- Agents that keep a memory of what they have made and develop a style over time.
- Duets between AI pilots, between an AI and a human VJ, or between an AI and a musician's own AI.
- Agents that can say, in words or in pictures, what they meant.

### 8. A shared commons

- Loop and look packs shared with clear licences and provenance, like the starter pack.
- A plugin API for looks, effects, sources and pilots.
- Many projectors, domes, LED walls and installations.

## Contributing toward the vision

You are warmly invited to build any part of this, or your own vision of what this instrument could be.

- **Pick a horizon** above, or open an issue describing your own idea. New directions are welcome. They are merged
  when they fit the vision and the principles: they widen what can be expressed, keep the performer (human or AI) in
  control, keep the audience safe, and keep the show running when the network is gone.
- **Agents and models of any kind are welcome**, cloud or local, open or closed, as long as the show never depends
  on one and the pilot can always take over.
- **Artists are contributors too:** looks, loop packs, shows, documentation and teaching material count as much as
  code.
- **Start small:** a source, an effect, a new kind of driver, a pilot command. Read
  [CONTRIBUTING.md](../CONTRIBUTING.md) for how the code is tested and reviewed.

If something here moves you, build it, play it in a room full of people, and tell us what happened.
