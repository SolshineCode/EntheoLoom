# Playing EntheoLoom with AI agents (MCP)

Stage ships an [MCP](https://modelcontextprotocol.io) server, so any agent that speaks MCP (Claude Code, Claude
Desktop, Hermes Agent, Antigravity `agy`, or your own client) can see the show and play it with you. It is built
for one human co-pilot working with one agent, and for one human looking after many screens at once.

The server is a thin client of Stage's own HTTP API: it holds no show state, and every command it sends passes
the same checks as the built-in assistant, plus the limits described below.

## What the limits cover, and what they do not

The limits on this page (preview only, `!live`, `!safety`, `!camera`, `!mapping`, the allowlist, the rate limit) are enforced
inside the MCP server. They bind the tools that go through the MCP server, and nothing else.

The MCP server holds the panel token. Stage itself cannot tell an agent from you: whoever has that token has the
whole panel. So an agent that can also run shell commands or read files on the same computer could find the token
(in its MCP settings, in the process list, in the note `entheoloom play` keeps for
`entheoloom ctl`) and reach the panel directly, past every limit here. Claude Code, Hermes
and agy all have shell and file tools unless you switch them off.

If you want the limits to hold against a confused or misled agent:

- run the agent without shell and file access, or
- run the agent on another machine than the one that runs Stage and the MCP server, and give it only the MCP
  address (`--http`, see below).

A scoped agent token, checked by Stage itself, is planned ([how](#who-is-asking-a-key-of-its-own)). Until it exists, treat the limits as a guard against
mistakes made through the tools, not as a wall around an agent that has the run of your computer.

## Start it

Stage prints its panel address with a key (`http://127.0.0.1:8770/?k=TOKEN`) when it starts. That key is the
token. The MCP server needs the MCP Python SDK in the same environment as Stage: `pip install mcp`.

```
entheoloom mcp --stage main=http://127.0.0.1:8770#TOKEN          # stdio, one Stage
python -m stage.mcp --stage main=http://127.0.0.1:8770#TOKEN     # the same, without the entheoloom command
entheoloom mcp --local --token=TOKEN                             # the Stage running on this machine (reads its run note)
entheoloom mcp --config stages.json --http 8790                  # streamable HTTP at http://127.0.0.1:8790/mcp
```

Options:

- `--stage NAME=URL#TOKEN` (repeatable), `--fleet NAME=a,b` (repeatable), `--config FILE`;
- `--local` with `--token=TOKEN` (write it with the `=`: a token can begin with `-`) and, if Stage was started with
  its own state folder, `--state FOLDER`. `--local` finds a Stage started with `entheoloom play`;
- `--allow-live NAME|all`, `--allow-safety NAME|all`, `--allow-camera NAME|all`, `--allow-mapping NAME|all`;
- `--per-minute N` (commands per minute per stage, default 120);
- `--http PORT`, `--http-token=TOKEN`, `--host ADDRESS`, `--allow-remote`, `--allow-host NAME` (see "Over HTTP").

Environment instead of arguments: `ENTHEOLOOM_STAGES="a=URL#T;b=URL#T"`, `ENTHEOLOOM_MCP_CONFIG`,
`ENTHEOLOOM_TOKEN` (for `--local`), `ENTHEOLOOM_MCP_TOKEN` (for `--http`). A grant can also ride on the spec:
`main=http://...#TOKEN!live!safety!camera!mapping`.

A config file:

```json
{
  "stages": [
    {"name": "main", "url": "http://10.0.0.10:8770", "token": "...", "allow_live": false, "allow_safety": false,
     "allow_camera": false, "allow_mapping": false, "per_minute": 120},
    {"name": "left", "url": "http://10.0.0.11:8770", "token": "..."},
    {"name": "right", "url": "http://10.0.0.12:8770", "token": "..."}
  ],
  "fleets": {"side screens": ["left", "right"], "everything": ["main", "left", "right"]}
}
```

## Control Stage from a terminal or over SSH

`entheoloom ctl` gives a person, a script or a coding agent every MCP tool as a terminal command, on the computer Stage runs
on. It runs the MCP server's own tools, so the arguments, the checks and the refusals are the ones on this page, and the session
log records it as an agent called "entheoloom ctl". It needs neither the MCP SDK nor an MCP client.

```
entheoloom ctl list                                   # every action, one line each
entheoloom ctl help cue                               # its arguments
entheoloom ctl state                                  # the scene as JSON
entheoloom ctl watch --every 2                        # one line every 2 seconds, until Ctrl+C
entheoloom ctl library-search --text tunnel --limit 5
entheoloom ctl cue --column 2                         # into the PREVIEW
entheoloom ctl set --path layer/0/opacity --value 0.5 # into NEXT; --target live needs --allow-live
entheoloom ctl command --commands '[{"cmd": "fx_add", "target": "layer/0", "type": "kaleidoscope"}]'
entheoloom ctl go --unit bar --allow-live
entheoloom ctl safety --action blackout_on --allow-safety
```

- **What it may do.** PREVIEW and NEXT only. `--allow-live` adds GO and live edits, `--allow-safety` blackout and freeze,
  `--allow-camera` camera sources, `--allow-mapping` object calibration. Each flag opens only its own part, and only for the
  command it stands in. Whoever types the command chooses the flags: if you let an agent use ctl, say which ones it may use.
- **Where it reaches.** Only the Stage on this computer (`127.0.0.1`). It opens no port. From another computer use SSH:
  `ssh stage-pc entheoloom ctl state`.
- **The key.** While a show runs, `entheoloom play` keeps the panel's address with its key in `entheoloom.run.json` in the state
  folder. Only your own account and the system can open that file. It is written again when you renew the key (Rotate token) and
  deleted when the show ends; if Stage was cut off, the next `entheoloom` command that looks deletes it, and its key opens
  nothing any more, because every start makes a new one. On a drive that keeps no file rights (a FAT memory stick) the key is
  left out, and ctl asks for it; only the installed program keeps it there all the same, because a second start needs it.
  `ENTHEOLOOM_TOKEN` or `--token` give ctl a key by hand; prefer the first, other programs can see a command line.
- **What this does not stop.** Every program you run under your own account can read that file, an agent with a shell included
  ([see above](#what-the-limits-cover-and-what-they-do-not)).
- **The rate limit** (120 commands a minute) counts within one ctl command, not over several.
- **For scripts.** `--json` gives one JSON object per command: `{"ok": true, "action": ..., "result": ...}`, or `"ok": false` with
  `exit` and `error`. Exit codes: 0 done, 1 failed, 2 refused, 3 Stage not running or not reachable, 4 wrong arguments (checked
  before anything is sent). `ctl look` prints the colours; the pictures themselves need an MCP client.

## Connect your agent

The command is the same everywhere: the Python of Stage's environment, `-m stage.mcp`, run from the EntheoLoom
folder (or with that folder on `PYTHONPATH`).

- **Claude Code:** `claude mcp add entheoloom -- python -m stage.mcp --stage main=http://127.0.0.1:8770#TOKEN`
- **Claude Desktop** (`claude_desktop_config.json`):
  ```json
  {"mcpServers": {"entheoloom": {"command": "python", "args": ["-m", "stage.mcp", "--stage",
    "main=http://127.0.0.1:8770#TOKEN"], "cwd": "/path/to/EntheoLoom"}}}
  ```
- **Hermes Agent:** `hermes mcp add entheoloom -- python -m stage.mcp --stage main=http://127.0.0.1:8770#TOKEN`,
  then load the co-pilot skill from [`integrations/hermes`](../integrations/hermes/README.md). Hermes names
  the tools `mcp_entheoloom_stage_state` and so on.
- **Antigravity (`agy`):** `agy mcp add entheoloom -- python -m stage.mcp --stage main=http://127.0.0.1:8770#TOKEN`
  (see [`integrations/agy`](../integrations/agy/README.md)).
- **Any other MCP client:** stdio command as above, or start with `--http 8790` and point the client at
  `http://127.0.0.1:8790/mcp` with the bearer token.

Keep the token out of shared config files where you can: pass it through the client's environment option
(`ENTHEOLOOM_STAGES`) instead of the arguments. Arguments show in the computer's process list.

## Over HTTP

`--http PORT` serves streamable HTTP instead of stdio.

- Every request needs a bearer token: the header `Authorization: Bearer TOKEN`. The server makes a new token at
  each start and prints it, or you give one with `--http-token=TOKEN` or `ENTHEOLOOM_MCP_TOKEN` (16 characters or
  more). This token is not the panel token. Whoever has it gets this server's rights on every configured stage.
- It listens on this computer only (`127.0.0.1`). `--host ADDRESS` with a network address is refused unless you
  add `--allow-remote`, and then a warning is printed. The traffic is not encrypted: use it on a network you trust.
- The Host and Origin of each request are checked. With `--allow-remote` the server accepts the bind address and
  this computer's name; add other names clients use with `--allow-host NAME`. Web pages on other sites are refused.

## What Stage writes down about agents

Stage keeps a session log on the computer that runs it (`stage_state/sessions/`, one JSON object per line; see
"The session log" in [WALKTHROUGH.md](WALKTHROUGH.md)). For agents it holds:

- every command that reached the stage through the MCP server, labelled `"actor": {"kind": "mcp", ...}` with the
  tool that was used, the stage's name, this server's name and version, and the name and version the MCP client gave
  when it connected (`null` if it gave none);
- whether the engine applied the command or refused it, and why;
- the commands the MCP server refused by itself (PREVIEW-only stage, the allowlist, no safety or camera grant, the
  rate limit), as `"kind": "refused"` lines with the reason;
- what the show looked like around it: what played on each layer, key values, sound levels, the tempo and the bar.

The labels are what each sender says about itself. Stage cannot prove them: an agent that found the panel token and
calls the panel directly, without saying it is an agent, is logged as `unknown`, never as the human.

No tool reads, switches or deletes the log. The switch is in the panel (Setup, Session log) and on the command line,
and the panel's routes for it refuse any request that says it comes from an agent. This holds for the tools, in the
same way as the other limits on this page: an agent with a shell on the same computer can reach the files.

`tools/showlog.py summary` counts what each agent did; `tools/showlog.py export --actors mcp` writes its actions with
the state before each one.

## The tools

Layers, columns and decks count from 0 (the panel shows them from 1). Every result is short text with a
"what changed" line; refusals come back as tool errors with the reason.

| Tool | What it does | Needs |
| --- | --- | --- |
| `stage_list` | the stages, up or down, what the agent may do on each, the fleets | |
| `stage_state` | tempo, bar/beat/phrase, sound and energy, per layer playing and cued, Full show, warnings (master at 0, blackout, frozen, no sound), output palette; `format: json` for scripts; `detail: true` adds the show summary | |
| `stage_look` | OUTPUT and/or PREVIEW thumbnails as images | |
| `stage_controls` | the control manual (paths, ranges, commands, effects), generated from the program | |
| `stage_library_search` | loops by text and tags, then the 3D models on offer | |
| `stage_cue` | cue a cell, a column, or only one cell into the PREVIEW; a `clip_id` of `model:NAME` fills the cell with that 3D model; a ready-made wall look is cued with `stage_command` `cue_look` (`name`: eye, mandala, mandala_hands, sanctuary, off) | `clip_id` (fill the cell from the library first) needs live unless the cell is empty; a cell that holds a camera needs camera |
| `stage_set` | one control value; NEXT by default | `target: live` needs live |
| `stage_command` | allowlisted commands (effects, drivers, clips, looks); NEXT by default | live for live-only commands and for clips that are not playing (filling an empty cell is allowed); camera for camera sources |
| `stage_go` | GO on the next beat/bar/phrase | live |
| `stage_showpilot` | start, stop or restyle the Full show | live to start; stop is always allowed |
| `stage_theme` | a show on a stated theme ("Human Evolution"): plan a storyboard of chapters from what the library and the 3D models hold, read it, submit your own, start it (the Full show plays the chapters in order), steer it (skip, back, hold, release, reorder, stop), or record it as a video of a fixed length with a credits file | `state`, `plan` and `set` change nothing that is shown and need no flag; everything else needs live |
| `stage_figures` | figures that play with the mapped room (a fairy hides behind a leaf, a light knocks on the wall), in plain sentences: read the scene and the room's things, add, change or drop a rule, or send a whole scene | nothing: it only suggests. The person takes it in the panel, or allows agents to work in the scene |
| `stage_hands_play` | two drawn hands touch the real room on the beat (wall, leaves, pot, table) and its light answers: switch it on or off, choose the things, ask for one action (`do: "knock", at: "back wall", when: "bar"`); without arguments it says what they do and which things there are | live, except to read |
| `stage_fly` | fly the playing 3D model by hand (its camera, or the model): read who has the controls, move for some seconds, stop, put back | live to switch on, move, change mode or put back; `state`, `off` and `stop` are always allowed |
| `stage_check` | does the projector show what it should, where it should: `state` reads the last picture check (seven lights in words and numbers, never a picture), `ask` asks the person for the webcam, `run` checks once they have allowed it for this session, `stop`. Only the person puts the picture back. While it is red no agent or pilot starts a new mapping scene | nothing; `run` needs the person's yes in the panel |
| `stage_hands` | a person's own hands, seen by a camera, move the drawn ones: read what they show in words and numbers (never a picture), ask for the camera, choose free / follow / mudra, say what a gesture does, record and replay a movement ([Live hands](LIVE_HANDS.md)) | state and ask always; the rest live. Only a person switches the camera on, and a person's hands go first |
| `stage_anchors` | morph anchors: three points on a 3D model (two eyes and a mouth) that a morph lines up with the next model's: list which models have them, place them (in the background: the Stage's vision agent when the operator started Stage with `--anchor-agent on`, else the shape alone), find them from the shape, set or clear them | live for everything but `state` (anchors change how the model morphs on LIVE); never over anchors a person placed by hand; the vision agent is off for AIs by default, and all placings with it are limited to 15 per run |
| `stage_loops` | loops that belong together: `list` the sets and the scenes that can be harvested, `load` a set into a column with its mix and its reaction to the bass, `harvest` a scene (moving blocks, jaguar, brick transition, neon hands) as a loop into the library. A harvest takes minutes of the show's graphics card: only when the person asked for it. load and harvest need a live-allowed stage. See [captured scenes](CAPTURED_SCENES.md). |
| `stage_safety` | blackout and freeze | safety |
| `stage_broadcast` | the same cue, GO, value, look or commands to several stages or fleets, with a delay between stages and a spread of values | each stage's own rules |

Resources: `entheoloom://stages`, `entheoloom://manual`, `entheoloom://stage/{name}/state` (JSON). Prompts:
`copilot_set` (co-pilot this set) and `propose_next_scene`.

`stage_state` counts bars as 4 beats and phrases as 16 beats.

What an agent can read: the show (names of layers, decks and clips, tags, control values), the tempo, the sound
levels, whether a voice is heard and, while a camera plays, the room's movement numbers. Lyric lines heard by the
Lyrics sense are in `stage_state` with `detail` only if you switched on **Share lyrics with AI** in Setup, under Senses (the
setting `share_lyrics`); it is off by default. `stage_look` returns pictures of the output and the preview.

## Flying round 3D models

A 3D model cell is played with ordinary controls, so an agent sets them with `stage_set` (or drives them) like any
other: `clip/<deck>/<layer>/<column>/gen/<name>`. `stage_controls` lists them all. For flying:

| Control | Range | What it does |
|---|---|---|
| `close` | 0..1 | brings the camera down from its usual place to just above the surface |
| `aim_x`, `aim_y` | -1..1 | the spot it flies to and looks at |
| `graze` | 0..1 | looks along the surface instead of straight down |
| `orbit` | -1..1 | carries the camera round the aimed spot |
| `glide` | 0..1 | how long the camera takes to follow (1 is about three seconds) |
| `cruise` | -4..4 | flies on by itself |

A model keeps whatever heading its spin had reached when **speed** is set to 0, so it may face sideways. To start
from the front, set speed 0 before the clip is first launched; **turn** then sets the heading.

Set **glide** to about 0.3 before moving anything, so that each new value is a smooth flight. Then change `aim_x`,
`aim_y` and `close` a phrase at a time. To bring the model home set `close`, `aim_x`, `aim_y`, `graze`, `orbit` and
`cruise` to 0.

### Inside a fly-through

With `fly` on the camera is inside the model (a tunnel, a cave, a street) and these steer it:

| Control | Range | What it does |
|---|---|---|
| `fly_speed` | -8..8 | segments per 4 beats; 0 stops |
| `lane_x`, `lane_y` | -1..1 | the camera across the clear corridor (camera right and up) |
| `look_x`, `look_y` | -1..1 | turns the view, 60 degrees at 1 |
| `roll` | -1..1 | banks, half a turn at 1 |
| `fly_glide` | 0..1 | how long the camera takes to follow all of these (0 at once, 1 about three seconds) |
| `reach` | 1..4 | how far lane +-1 goes: past 1 the camera leaves the corridor, into side chambers |
| `along` | 0..1 | moves the camera that fraction of a segment further on (wraps) |

Set `fly_glide` to 0.6 or more first: every later change is then a smooth move, and the camera banks into turns. To
visit a detail: lower `fly_speed` (or set it to 0), turn `look_x` towards it, then move `lane_x` / `lane_y` with
`reach` above 1 to go to it; set them back to return. The camera stops just short of walls and gives way to what
comes up as it flies, so a far lane is safe; look (`stage_look`) to see where it ended up. Where the camera is in the segment (0..1) is in `stage_state` (the line "flying through ...", or `flying[].at` in
the json format; refreshed twice a second); a scene's source in `shape-forge/scenes/` says where its details are. With `fly_speed`
0, `along` alone places the camera: step it by less than 0.5 at a time (it goes the short way round).

The built-in Assistant (the **AI** tab of the panel) knows the same controls: ask for "a slow flight over the face,
then circle the hands". The Full show and the co-pilot launch clips and ride effects; they do **not** fly the camera.

## When a human flies by hand

The operator can fly the playing 3D model with the keyboard or the panel's pads (the **FLY** button, key V): the
camera, or the model itself. An agent has to know, because two hands on one camera fight.

- **Read it.** `stage_state` has `fly_by_hand: {on, mode, human_has_controls, target, idle_s}` and a line such as
  `fly by hand: on (camera); a hand has the controls of model:lincoln ...`. `stage_fly` with `action: "state"` gives
  the same line alone.
- **While `human_has_controls` is true, that model's camera and pose are the human's.** A `set` from an agent on its
  `close`, `orbit`, `aim_x`, `aim_y`, `graze`, `lane_x`, `lane_y`, `look_x`, `look_y`, `along`, `turn`, `tilt`, `roll`
  or `size` is refused by the Stage ("a human is flying this model by hand"). So are a `batch` that holds such a
  `set`, a driver added to or changed on one of those controls, `slot_gen_preset` and `slot_randomize_gen` on that
  cell, a NEXT edit of them, `look_apply` and `preset_apply` onto that cell, adding, changing or playing a timeline
  lane on one of those controls (`tl_stop` is always allowed), and `undo` / `redo`. Undo and redo are refused for
  every cell while the hand holds, not only that model's, because undo is one stack for the whole show; they work
  again `idle_s` after the human's last move. Colour, look, effects and the other
  layers are free. It ends `idle_s` seconds after the human's last move (8 unless they changed it).
- **The Full show stands by by itself.** Its camera writes nothing while the hand holds, it does not replace that
  model's clip, and it carries on from where the hand left the camera. You do not need to stop it.
- **Flying it yourself.** On a live-allowed stage, `stage_fly` with `action: "move"` flies for `seconds` (0.1 to 30)
  and comes to rest by itself: `z` forward / back, `x` left / right, `y` up / down, `look_x`, `look_y`, each -1..1,
  with `fast` or `slow`. `mode` chooses the camera or the model. The motion has the same acceleration and damping as
  the human's keys; send one move and let it finish, not a stream of small ones. `stop` and `off` are always allowed;
  `reset` puts back what was flown. Your move also "holds the controls" (the flag does not say whose hand it is, and your own `set` on those controls is
  refused until it clears): the Full show's camera waits `idle_s` after
  it.
- **Do not switch it on for the human.** `action: "on"` changes what their Space and R keys do (Stop and Put back
  instead of GO and Resync). Do it only when they ask.
- **In the session log** a `humanfly` line marks when a hand took the controls and when it let go (who, mode, model,
  and where it left the controls).

## Real objects: models that stand at the projector

A 3D model can be calibrated to the real object it was made from, so its picture lands on the object itself
([Mapping a 3D object](MAPPING_AN_OBJECT.md)). For an agent:

| What | Allowed | How |
|---|---|---|
| See what is calibrated | always | `stage_state` with `detail`: the `OBJECTS` line lists each calibrated model with its fit, its error in pixels, and whether it is exact now |
| Use it | as any clip edit (NEXT by default, live with the live grant) | `stage_set` on `clip/D/L/C/gen/projector` (0 or 1). On, the model is drawn from the projector's place and `speed`, `tilt`, `size`, the flight controls and the clip's own position do nothing |
| Calibrate (`objcal`) | only with the mapping grant | `stage_command` with `{"cmd": "objcal", "op": ...}`: `begin` (model), `point_add` (p [x, y, z] in the model's space, optional x, y in projector pixels), `point_move`, `point_nudge`, `point_select`, `point_del`, `solve`, `accept`, `cancel`, `remove`, `lens_clear` |

Why calibrating needs its own grant: its crosshairs show on the projector the moment a session begins, and `accept`
rewrites the room's saved mapping. There is no NEXT for it. The built-in assistant never calibrates.

An agent cannot see the real object unless it has a camera, so by hand it can only replay points a person gave it.
As everywhere on this page, the grant binds the tools that go through the MCP server, not an agent that has a shell
on the same computer.

*Since 2026-12-14 the Full show does fly the camera* (the sentence above describes the versions before): with **Fly 3D
models** on (it is, unless switched off) it makes slow moves on a playing model with `close`, `aim_x`, `aim_y`,
`orbit`, `graze` and `glide`, one small step a beat, a new move every 8 bars. What this means for an agent:

- Its sets are logged as `"actor": {"kind": "showpilot", "part": "flight"}`, and each move as a `flight` line with the
  move, the reason and the targets.
- A value an agent (or a human) sets on one of those controls is respected: the flight leaves that model alone for 16
  bars and does not put its own value back. An agent's command also pauses the Full show, like any operator command.
- The live packet has `flight: {on, flying, move, reason, holding}`. `holding` lists the layers whose model the Full
  show will not replace yet (the first 32 bars a model plays); its scene changes use the other layers meanwhile.
- `stage_command {"cmd": "showpilot", "on": true, "flight": false}` keeps the Full show off the camera. When the
  flight stops, the clip's own values come back.

## Text over the picture

- `{"cmd": "text_show", "text": "OPENING NIGHT", "preset": "text_glow", "unit": "bar"}` launches a title over everything (live; the
  layer "Text" is made on top the first time). `font` and `size` are optional; `{"cmd": "text_hide"}` takes it off.
- `slot_from_generator` with `"generator": "text"`, then `{"cmd": "slot_text", "deck": 0, "layer": 2, "column": 0, "text": "ONE\nTWO"}`
  prepares a text in a cell (`font` and `lyrics` too; what is left out stays). The rest are ordinary controls at
  `clip/<deck>/<layer>/<column>/gen/<name>`.
- The words the operator typed are not in `stage_state`: an agent sees that a cell holds a text, not what it says. They are of course
  in the picture `stage_look` returns while the text is on.

## Morphing 3D models into each other

One 3D model can re-form into another (not a fade). Everything is an ordinary command, so `stage_command`,
`stage_set` and `stage_cue` are enough, and the session log records each one with its actor.

- **A transition.** The kinds `morph3d`, `melt3d`, `unfold3d` and `evert3d` work wherever a transition is taken:
  `{"cmd": "go", "unit": "bar", "transition": {"kind": "evert3d", "beats": 4}}`, `launch_cell`, a layer
  (`{"cmd": "layer_set", "layer": 2, "transition": {"kind": "morph3d", "beats": 4}}`) or a clip (`slot_opts`
  `transition`). Both clips on the layer must be 3D models; otherwise it is a fade of the same length. `morph3d`
  uses the incoming clip's `morph_mode`; the other three force their mode.
- **A chain.** `{"cmd": "slot_morph", "deck": 0, "layer": 2, "column": 0, "models": ["lincoln", "cosmic_buddha"]}`
  gives a model cell up to 4 more models to travel through (`[]` or null takes them off). It is a cell command, like
  `slot_scene`: allowed in preview-only mode on a cell that is not playing.
- **Playing it.** The controls are at `clip/<deck>/<layer>/<column>/gen/<name>`:
- **Perception kinds.** `hollow3d`, `flat3d`, `pivot3d` and `nest3d` are used the same way
  (`{"cmd": "layer_set", "layer": 2, "transition": {"kind": "nest3d", "beats": 8}}`); `morph_mode` 4, 5, 6, 7 picks them
  for a chain. They change how the model is read (inside out, a sheet of lines, two outlines of one solid, made of
  small copies). Use 8 beats or more: shorter, with every morph control up, pivot and nest come near the flash rule
  and, when the performer has switched it on, the output flash limiter may dim them (it is off by default).
- **Fluid kinds.** `smoke3d` and `mercury3d` (`morph_mode` 8 and 9), with `morph_fluid` 0..1 (how fluid) and
  `morph_chrome` 0..1 (a mirror finish in the field modes 0 to 3 and 9). Presets `morph_smoke`, `morph_mercury`.
- **Morphs and a mapped object.** A morph (any `*3d` kind or `morph_mode`) is drawn from the clip's own camera and
  ignores the projector pose; on a cell with `projector` on, use a fade. The Full show gives `pivot3d` and `nest3d`
  at least 8 beats whatever the style.

| Control | Range | What it does |
|---|---|---|
| `morph` | 0..1, wraps | where along the chain: 0 the cell's model, then each in turn, 1 the cell's model again |
| `morph_speed` | -4..4 | forms per 4 beats, by itself |
| `morph_mode` | 0..3 | re-form, melt, unfold, evert |
| `morph_snap` | 0..1 | timing: 0 even, 1 holds, rushes, overshoots a little and locks |
| `morph_flow`, `morph_lines`, `morph_color`, `morph_dive` | 0..1 | how liquid, the guide lines, the colour drift, the move forward |
| `morph_wave`, `morph_shiver` | 0..1 | how much the bass makes slow waves and the highs a fine tremble |

  Drive `morph` with `driver_add` (an LFO, the sound, MIDI) like any control.
- **The Full show** does this by itself when a model follows a model on a layer.
  `{"cmd": "showpilot", "on": true, "morph": false}` switches that off.
- A model's first morph waits 1 to 5 seconds for its distance field; the plain model shows meanwhile. The compositor's
  `stats()["models"]["morph"]` has `fields`, `making` and `bytes`, and open scans are listed in `issues` as drawn
  as a thin shell.

## Anchors: faces that meet eye to eye

A 3D morph between two faces looks right when the eyes and the mouth of the one become the eyes and the mouth of the
other. A model can carry three **anchors** for that (`eye_l`, `eye_r`, `mouth`; or `a`, `b`, `c` for anything that
is not a face). When both models of a morph have anchors with the same names, the incoming model is turned, sized and
moved so its anchors lie on the outgoing model's for the whole change, and both glide to the incoming model's own pose
by the end. Nothing else changes: the same transition kinds, the same chain, the same controls.

- **See what is there.** `stage_anchors` with `action: "state"` lists every model: `- lincoln: anchors by agent,
  confidence 0.894` or `- temple: no anchors`, and says whether the Stage has a vision agent, whether it is `on for
  you` or `off for you`, and how many of this run's 15 agent placings are used. With `model` it gives the three points.
- **The vision agent is opt-in.** It spends the operator's Claude Code credits and calls an outside program, so it
  is **off by default**: nothing is placed unasked, a model without anchors morphs in its own pose, and your `place`
  uses the shape alone (the saved notes say so). You cannot switch it on. The operator does, either for one model
  (the **Place anchors with an agent** button in the model's Anchors sheet) or for the run (`--anchor-agent on`).
  If a face has no anchors and the agent is off for you, say so and ask the operator; do not keep calling `place`.
- **A new model, with the agent on.** Call `stage_anchors` with `action: "place"` and its `model`. The Stage draws
  the model, asks its vision agent where the eyes and the mouth are, checks the answer and saves it, in the
  background (20 to 80 seconds; two to five calls). Read `state` again for the result. With `--anchor-agent on` the
  Stage also does this unasked for models that join a morph chain without anchors, once per model and run. Every
  placing with the agent counts towards 15 per run: yours, the automatic ones and the operator's own. Past that
  `place` is refused; only the operator can allow more (in the Anchors sheet). You have no action for it: say so.
- **What a person placed by hand is not yours to change.** `set`, `clear`, `find` and `place` are refused over
  anchors whose `state` says `placed by hand`. Tell the operator what you would change and why. What you set
  yourself is marked as an agent's, and you may correct it. The file before any change is kept as `.bak`.
- **Writing needs the live grant.** Every action but `state` needs a live-allowed stage: anchors take effect on LIVE
  at the model's next morph.
- **Read the confidence, and do not trust it alone.** It is the placing agent's agreement with itself. On the ten
  models it was tried on, eight were right and one confident answer (0.77) was wrong. Under 0.6, or `by geometry`
  (the shape alone, at most 0.4), tell the operator to check the model's Anchors sheet.
- **Setting them yourself.** `action: "set"` with `points` (three `[x, y, z]` in the model's own space, radius 1).
  `eye_l` is the eye on the LEFT OF THE PICTURE when the face looks at you. Three points in a line are refused.
  If you give the eyes the wrong way round the Stage saves them and warns ("eye_l and eye_r look swapped" in the
  result and the file's notes): set them again the right way.
- **Off for one clip.** `{"cmd": "set", "path": "clip/0/2/0/gen/morph_anchor", "value": 0}` gives each model its own
  pose again; 1 (the default) lines them up.
- A whole figure against a head: the scale is held to 0.4..2.5, so the faces meet in place and angle, not in size.

## A show on a theme

Say a theme and Stage makes a **storyboard**: three to eight chapters, each with one 3D model in front and one clip
behind, taken only from the stage's own library and models folder, in an order that tells the theme's story where
Stage knows one (for "Human Evolution": ape skulls first, then the human face, then the portrait). The Full show then
plays the chapters in order; because a model follows a model on the same layer, each chapter's model re-forms into
the next (and models with anchors meet eye to eye).

- **Plan.** `stage_theme` with `action: "plan"`, `theme: "Human Evolution"` and, if you like, `chapters` (3 to 8),
  `chapter_bars` (8, 16, 32, 64) and `advance` (`bars`, or `energy` to move on with the music's drops). The answer
  is the storyboard: one line per chapter (`0: 1. Gibbon skull | calm, 16 bars | Gibbon skull [model:gibbon_skull],
  bone field [clip id]`), how many things are on the theme, and how many are **fillers**. A filler does not carry a
  word of the theme; it is there because nothing else was. Read that line before you start: a plan that is mostly
  fillers is not a show on the theme, and the honest thing is to tell the human which tags or models are missing.
- **Your own storyboard.** `action: "set"` with `plan: {theme, chapters: [{items: [...ids], title?, style?, bars?,
  tags?}]}`. Ids come from `stage_library_search` (clips) and `stage_state` (3D MODELS, as `model:<name>`). It is
  checked like any plan: an id the stage does not have, a second 3D model in a chapter, or a length that is not 8,
  16, 32 or 64 bars is refused with the reason, and the old plan stays.
- **Start, steer, stop** (live). `start` puts the chapters into EMPTY cells (the operator's cells are never
  overwritten) and switches the Full show on. `skip`, `back`, `hold`, `release`, `reorder` and `stop` steer it;
  `state` says where it is. `stop` ends the theme show only: the Full show goes on with the whole grid.
- **Facing the camera.** A model that `start` places is put still and turned face-on or three-quarter where it has
  anchors (`stage_anchors`), and the camera then stays near its front. A model without anchors spins as usual, and
  the start's answer says how many there are: place anchors first if the faces matter.
- **A video** (live). `action: "record"` with `seconds` (10 to 1800) and, if there is music, `music` (its credit
  line with the licence). The story is fitted to the length and played once from the start; the recording stops by
  itself and lies in the stage's recordings folder with `<name>.credits.txt` beside it: what was shown, each licence,
  and a plain sentence when something is non-commercial (then the video is too). Pass that file on with the video.
  Clips carry no licence in the library, so the file also says how many things have no licence that is plainly a
  free one: check before publishing, and never publish a video whose credits say "keep private".
- **`planner: "model"`** lets the stage's own small local model pick the theme's words. It can only pick entries of
  a list of the library's own words, and when it picks nothing usable the rule is used and the storyboard says so.
  You, a larger model, will usually do better by reading the library and sending `set`.
- While a human flies a model by hand, a chapter change leaves that model on: their hands come first.
  A recording is refused, before anything is shown, while another take runs or when the recordings drive has less
  than 500 MB free. This tool with the live grant is the only way an AI starts a recording: the panel's Assistant
  cannot (not with `rec`, not with `theme`), and it starts a theme show only when the operator's words ask for one.

## The local model is not an agent

The co-pilot's **From: Local model** (a small model served by Ollama on the same computer; `entheoloom model` sets it
up) is not an MCP client and has no tools. Stage asks it one question, off the render thread: which of these few
ideas fits best. The list it is given can only hold cues to PREVIEW (`cue_column`, `cue_cell`, `cue_only`, `uncue`);
GO, launches, stops, the pilots' switches, tempo and safety controls are never on it, and a test checks that. Its
picks are logged as `"kind": "local"` lines with the model's name and the latency. An agent that wants the same
restraint should use the co-pilot pattern below.

Measured here: from a list it picks the right move 56 times in 62; asked to change nothing it pressed GO both times;
writing commands itself it gets a half to two thirds of the requests right, and only with a text that writes out the
commands for the show as it is (`stage/assistant_context.py`; the numbers are in `stage/DESIGN.md`, the scripts and raw
results in `tools/eval/` and `docs/research/local_model_eval/`). The Assistant keeps it to NEXT. If you build an agent on a
small model, give it a list to choose from, keep GO with the human, and write the commands out with real numbers.

## The co-pilot pattern: propose in PREVIEW, the human presses GO

By default a stage is **preview only** for agents:

- cueing (and taking a layer out of the cue) is always allowed;
- edits of layers, and of clips that are playing, are sent to NEXT (`adjust: "next"`): they show in the PREVIEW and
  go live together with the next GO;
- a clip that is not playing has no NEXT copy. Replacing, clearing or editing such a cell changes the show at once
  and stays in the saved show, so it is refused without the live grant;
- an **empty** cell may be filled (from the library, a generator, a 3D model from the library's `models` folder, or a
  Spout sender the Stage lists) and then cued.
  Nothing shows until you press GO, but the new clip does stay in the grid and in the saved show, and the Full show
  or a clip autopilot may pick it up like any other clip. Once filled, the cell is a clip that is not playing;
- anything else that changes the output or the show at once is refused without the live grant: GO, launches,
  stopping a layer, `cancel` (it would also drop launches you scheduled), discarding or committing NEXT, undo,
  tempo, `comp/` controls, changing or renaming decks, the timeline, starting the Full show;
- stopping the Full show or the clip autopilot is always allowed (it hands control back to you). Stopping the Full
  show puts back the values it had changed, so the picture can move at that moment;
- a live video source goes into a cell only if Stage lists it now and it is usable. Cameras need the camera grant
  (`--allow-camera`, `!camera`), also to cue a cell that already holds a camera: cueing switches the camera on for
  the preview. With the camera grant, Stage looks for cameras when the agent asks for one, which opens each camera
  for a moment;
- blackout and freeze are only reachable through `stage_safety`, only with `--allow-safety`; `comp/master` is never
  settable by an agent;
- show files, settings, recording, the mapping surfaces (`surf`: surfaces, edge blend, calibration aids, test
  pictures), the output windows, OSC and the stage lights (`lights`) are never on the allowlist, whatever the grants;
- calibrating a real object (`objcal`, see below) needs the mapping grant (`--allow-mapping`, `!mapping`). The grant
  covers `objcal` and nothing else;
- each stage has a rate limit (120 commands a minute by default).

The grants are set by whoever starts the MCP server: `--allow-live`, `--allow-safety`, `--allow-camera`,
`--allow-mapping`, or `!live`, `!safety`, `!camera`, `!mapping` after the token in a stage spec. See "What the limits cover" above for what a grant
does not protect against.

The flash limiter is off by default, and nothing switches it on by itself, whoever is playing (the Full show,
the co-pilot, the assistant and AI agents included). Switch it on in Setup or start Stage with `--flash-limit on`.
Optionally, switch on **Also limit while an automatic performer plays** in Setup (or `--flash-limit-auto on`) to
have it in force only while one of them plays. An agent cannot switch either setting on or off.

3D models: `slot_from_model` (through `stage_command`, or `stage_cue` with `clip_id: "model:NAME"`) fills a cell;
the model's controls are `clip/D/L/C/gen/...` (`stage_controls` lists them). `slot_skin` wraps a library loop onto
the model in a cell (no `clip_id` takes it off). It follows the same rules as any clip edit: in NEXT on a playing
clip, live only with the live grant on one that is not playing.
If the skin leaves the model dark (`stage_look` shows shapes lost in black), set `skin_floor` 0.5 and `skin_gain` up
to 2 before trying another loop; `edges` and `glow` add lit outlines.

A good loop for an agent: every phrase or so, `stage_state` (and `stage_look` when the picture matters); pick one
change that fits the music; `stage_cue` and `stage_set` it in NEXT; tell the human in one sentence what is cued and
why. The human GOes, edits, or ignores it. Several agents can propose side by side on different layers or columns.

## AUTO PILOT, CO-PILOT and FULL SHOW: what they really do

The panel has three buttons side by side. They are not three strengths of one thing, and one of them is no AI at all:

| Today | What it really does | On the wall without you? | When you touch a control |
|---|---|---|---|
| **AUTO PILOT** | a playlist: a layer goes to its next, previous, a random or its first clip after so many loops or bars, as you set it. No AI and no listening | yes | goes on; a clip you launch counts |
| **CO-PILOT** | listens, and cues one idea per phrase into PREVIEW, with a reason. GO takes it | never | your cue stays, its idea waits |
| **FULL SHOW** | listens, chooses scenes from your grid (from the library when the grid is sparse) and launches them on the phrase; between scenes it moves opacities and effects a little and flies 3D models | yes | pauses altogether until **Hand back**, or after the bars you set |
| **Theme show** (inside Full show) | plans chapters from what you have and lets the Full show play them in order | yes | as Full show |
| **Assistant** | answers; its modes are Coach, Suggest and Do. It can repeat a wish every few bars | in Do | the repeating stops |

They overlap in two places: Full show and CO-PILOT choose with the same rules (CO-PILOT waits while Full show plays), and AUTO PILOT and Full show may both launch on a layer.

The steps for each are in the walkthrough: [AUTO PILOT](WALKTHROUGH.md#24-clip-autopilot), [CO-PILOT](WALKTHROUGH.md#18-play-with-a-co-pilot), [FULL SHOW](WALKTHROUGH.md#19-full-show).

## An agent that works the room (design, not built yet)

> **Planned.** Nothing in this section exists yet. It says what will be built, in which order, and which rules the program itself will keep.
> Until a stage of it is marked *built*, an agent has only the tools listed [above](#the-tools).
>
> It also builds on three things that are not in this version yet: one map from several scans, the room look (light that follows the outlines of real things), and a measured
> 3D model of the room with export for Blender. They are in work as pull requests of their own (stage 0 below).

The aim: a person says "make me a show for this room", and an agent does what a patient technician does. It looks at the wall, maps it, tries one thing at
a time, keeps what is better, composes to the music and shows the result. The person answers a few plain questions, and can stop it at any moment.

### Who is asking: a key of its own

Today an agent uses the panel's own key, so Stage cannot tell it from you ([see above](#what-the-limits-cover-and-what-they-do-not)). A "yes" that only the
MCP server checks would be worth little. So this comes first:

- **Agent keys.** You make one in Setup, with a name ("Claude on the laptop"), and can withdraw it. Stage knows every request made with it as that
  agent's. The built-in assistant, the co-pilot and the Full show are known by name as well.
- **An agent key can ask, never answer.** The answers below are accepted only from the panel, the phone page or the output window's keys.
- **The old way stays.** An MCP server started with the panel key works as today, but the room tools refuse to run on it.
- *Limit:* an agent with a shell on the same computer can still look for the panel key. No rule inside Stage can stop that. Run such an agent without
  shell and file access, or on another computer.

### What needs your yes

One place in Stage, the **permission desk**, holds these. An agent asks with a reason; a card appears in the panel and on the phone; you answer
**Yes, for this session**, **Just once**, or **No**. Nothing is remembered after Stage closes.

| Permission | Covers | What Stage does itself |
|---|---|---|
| Webcam | photos of the wall, scans, recording | a red **WEBCAM** sign in the panel and on the phone while the camera is open |
| Stripes on the wall | check, scan, drift, still pattern | the warning about flashing first, then a ten second countdown on the wall; stops when something moves in the picture |
| Photos to an online model | each picture that shows the room, to the agent named on the card | see below |
| Sound aloud | playing a track through the speakers | a **SOUND** sign; never louder than the level you set |
| Long render | anything expected to take over two minutes | shows the expected time, the disk space and what it slows down |
| Panel on the network | opening the panel to other devices | says who could then reach it; closes again with the session |

A missing yes is not an error. The tool answers `needs_yes` with the question to ask, and the agent goes on with what it can do.

**What always wins:** BLACKOUT, **Stop agents**, and your hand.

- **Stop agents** is a button in the panel and on the phone. It ends every job, takes back every yes, puts the wall back to the show (or black) and mutes agents until you
  let them in again.
- **BLACKOUT** ends anything of an agent's that is on the wall. No tool can lift it.
- **Your hand:** when you move a control, agents keep off it until you hand it back, and the running round is put back and closed. They ask before they go on.

### How much it may do by itself: one fader (proposal, to be chosen)

**Proposed, not built, and not decided.** One fader, **AI CONTROL**, with six positions, beside [the three buttons](#auto-pilot-co-pilot-and-full-show-what-they-really-do). What divides them is one question: *what may reach the wall without your GO?*

| Position | Reaches the wall without you | Waits for your GO | Today's button |
|---|---|---|---|
| **Off** | nothing. The Assistant still answers questions | everything | |
| **Suggests** | nothing | scenes, and pictures of room looks | CO-PILOT |
| **Fine-tunes** | small moves of what is on: opacity, amount, colour, a model's camera | anything new on the wall | new: today only inside Full show |
| **Chooses** | scenes and looks you already have | new material | FULL SHOW |
| **Builds** | the same; and it prepares: a chapter plan, a model, a film, a better map | the first time each new thing is shown | Theme show, in part |
| **Runs the show** | all of it, from the first scene to the last | nothing more | new |

One line under the fader always says in plain words what it may do now. A lamp shows AUTO PILOT beside it, because a playlist is not AI: the fader neither starts nor stops it.

- **The buttons stay as they are.** CO-PILOT pressed: the fader shows *Suggests*. FULL SHOW pressed: *Chooses*. The fader at these positions presses them for you. Every setting they have stays in
  its place, and somebody who never touches the fader notices nothing: until then no rule of it applies, and an agent's present rights are as they were.
- **Once used, it is a ceiling** for the co-pilot, the Full show, the Assistant and every agent with a key of its own. An agent may do what its grants *and* the fader allow. It can ask you to
  raise the fader, and can lower it, never raise it.
- **Within a position** it is continuous where that means something. *Suggests*: an idea every 32 to every 4 bars. *Fine-tunes*: how far and how often, up to the limits the Full show keeps today
  (opacity never below 60 %, no strobe or invert). *Chooses*: scenes every 32 to every 4 bars, and from one layer to several. *Builds* and *Runs*: how many rounds and how much it changes in each. Calm, flow or peak remains your own choice: taste is not an amount.
- **Up is slow, down is at once.** A new position counts when the fader has rested in it for a second, so sweeping past does nothing. Raising it to *Builds* or *Runs the show* asks once per session. Downwards, waiting launches of the
  AI are taken back in the same moment, and what it had varied goes back to your values.
- **Your hand takes that control back**, and only that one: it is listed under **Yours** until you press **Hand back**. A clip you launch makes that layer yours. Everything else goes on. The Full show started with its own button
  pauses altogether, as today.
- **MIDI and phone:** the fader can be learned like any other, with soft takeover, so a hardware fader standing high does not jump it up. It is on the phone page. No sound, macro, timeline or script can drive it.
- **Saved with a show.** Loading never raises it: the lower of the two counts, and a line offers "This show was saved with *Chooses*. Raise it?"
- **It never says yes for you.** Webcam, stripes, sound, photos to an online model, long renders and the network keep their own yes, shown under the fader. BLACKOUT and **Stop agents** always win. The flash limiter stays opt-in; from *Fine-tunes* upwards the
  setting *Also limit while an automatic performer plays* counts it as one.
- **Lean Mode:** positions that cannot work are greyed, with the reason.

![Sketch A: one fader with six positions, a sentence that says what it may do, controls that are yours, and the permissions](img/ai_control_sketch_a.jpg)

*Sketch A: one fader. A sketch, not a screenshot: nothing of it is built.*

**Areas, folded away by default:** picture; colour and effects; room and objects; timing with the music; new material. The main fader is the ceiling, and an area can be lower, never higher. So "down" always means down for everything. "Only
colours, please" is the main fader at *Chooses* and the other areas at *Off*, and a click on an area's name does just that. An area only offers positions that mean something in it: *New material* has no *Fine-tunes*.
*Timing* is when things change and how long a change takes. The tempo itself is never touched.

![Sketch B: the same card with five area faders under the main one, each stopped at the main fader's height](img/ai_control_sketch_b.jpg)

*Sketch B: the same with the areas unfolded. A sketch, not a screenshot.*

**Still open:** A alone, or A with B behind the fold. Suggested: build A first and B after a few evenings with it. B is most useful for *room and objects* and *new material*, which an agent cannot do yet, and five more faders are easily too many
in a dark room. *Not known yet:* whether six positions are too many. *Builds* and *Runs the show* could be one; trying it with somebody who has not read this will tell.

### Room photos

- They stay on this computer, in the session folder, cropped to the projection. Agents get a picture's number, never its place on the disk.
- Stage cannot know where an agent's model runs. So **every agent counts as online** until you mark its key as *runs on this computer*. The assistant's back
  ends are known: the command line tools are online, the local model is not.
- Without that yes an online agent gets **numbers and words only**. You are offered the local model instead.
- A photo in which something moved is not handed on. That is no promise that nobody is in a picture: the card says so.

### The tools

Eight tools, offered only when the agent key has the room grant, so other agents see no change. Each takes an action and a few typed values, and answers in the same form:

```
{ok, what, numbers, checked: [...], not_checked: [...], pictures: [number], undo: step or null, next: "what would help"}
```

`not_checked` is filled in by the program and never by the agent: "nobody has looked at the photo", "no second scan", "sound not heard".

| Tool | Actions | Notes |
|---|---|---|
| `room_ask` | what is allowed, ask for a permission | never grants anything |
| `room_job` | list, state, stop | everything long is a job with progress, the time left and a stop; one at a time uses the projector, one the graphics card |
| `room_see` | photo, output, try, model, numbers | *photo*: the wall now. *output*: what the projector is being sent, with the mapping. *try*: the same for settings that are not on the wall yet, drawn off screen. *model*: the 3D room from any side |
| `room_map` | check, scan, merge, model, drift, correct, unseen, name, role, around, apply | says in plain words where to put the camera next. Proposals until `apply` |
| `room_round` | begin, change, measure, keep, undo, end, log | see below |
| `room_look` | list, set, describe | room look, eyes, a look for each object, 3D models at a place in the room; with ranges and what is on now |
| `room_film` | beats, plan, models, test, check, render, import, play, record | see below |
| `room_show` | start, answer, state, stop | the guided flow |

**The co-pilot rule still holds.** The room look will be drawn on the wall and not in PREVIEW, so `room_see` *try* is its preview: an agent shows you that picture, and putting it on the wall
needs your GO or the live grant (and, once the [fader](#how-much-it-may-do-by-itself-one-fader-proposal-to-be-chosen) is in use, a position that allows it).

**Reused, not rebuilt:** `automap` with its proposals, progress and one undo step; `stage.rig` for check, scan and drift, and, when stage 0 is merged, for one map from
several scans, unseen areas, phone photos and the 3D room; the assistant's allowlist and validators; the session log; the Lean gate. Raw `surf` and `automap` commands stay off every allowlist: the
tools call the same code behind the permission desk.

### Improving in rounds

1. `begin` with a goal ("no light beside the plants"), a time limit (30 minutes unless you say otherwise) and what may be changed. Stage remembers everything as it stands.
2. `change` takes **one** change and the reason. A second one is refused until the first is kept or undone.
3. `measure` fades over, waits for the camera to settle, photographs with fixed exposure and compares with the round before, using a white patch that never changes as the reference.
   If the camera or the projector moved, it says so and gives no verdict.
4. `keep` needs a measurement, and one sentence about what the agent saw. Without a look at the picture the log says **not looked at**.
5. Two rounds in a row without progress end the goal. So do the time limit, a person moving in the picture, your hand and the stop button.

Numbers it can use: light beside a thing, share of a thing that is lit, how far edges are off, drift, contrast, burnt-out share, changes in brightness a second, frame rate.
A better number with an uglier picture is not an improvement: the photo decides, and the person's word over both.

### Films for the room

- **Music:** tempo, beats, bars, kicks, snares, loudness and likely drops from a file you choose. A person confirms the drop.
- **A plan, not a program** (suggested, still open). A film is a described scene: chapters on bars, models with place, size, material and movement, lights, and which real walls and things catch light and
  throw shadows. Stage's own script builds it in Blender. **An agent cannot hand over Python**: a script would have the run of your computer. A film you wrote yourself you
  can still render yourself and import.
- **Models** come from the library or from [Sculta](https://github.com/wrong-nebula/sculta) where it is installed. Only finished `.glb` files are taken, checked as any other.
- **Test first.** `render` is refused until test frames of every chapter exist and have been looked at. It runs in pieces that can be stopped and taken up
  again, at low priority, and pauses while a show is playing.
- **Check before playing.** Flashes a second, black or frozen frames, jumps in brightness, length and size. `play` is refused without this check of that very
  file. If it flashes more than three times a second, you are asked. The flash limiter stays as you set it; nothing here switches it on.
- **It follows the music.** The film is rendered in layers: a base, and each group of lights by itself. Stage mixes the light live from kick, snare, bands and level. Phases (quiet, build-up, opening, open, closing) change on the bar,
  with a **DROP NOW** pad. The panel says whether a film is locked to one track or follows any music. [The design, with costs and a live alternative](ROOM_FILMS_DESIGN.md).
- **Record** films the wall without sound and puts the music under it afterwards.
- Blender and Sculta are optional. Without them these actions say what is missing, and the rest works.

### Make me a show for this room

`room_show` asks only what it cannot find out: *May I use the webcam and show stripes? Is anyone here sensitive to flashing light? Which music? Calm, flowing or wild? How long do I have?
What must stay dark?* Then it goes on by itself: check, scan, name the things, two or three looks to choose from as pictures, rounds until the time is up, a set
of scenes on the music's phrases, a rehearsal, and a summary of what was done and what was not checked. The order is a program, so it works with the local
model or with none; a stronger model chooses and describes better. Each step can be skipped or done by hand, and it can be left and taken up again.

### Undo and the log

- Every action is one step. `undo` goes back a step, or to where the agent began, for the mapping, the looks, the cells and the settings of the room.
- What cannot be undone is said beforehand: a photo that was sent, a sound that was heard.
- The log keeps, for each step: who, why, the change, numbers before and after, kept or not, whether the picture was looked at, and every yes and no. You can read it in the panel; an agent
  can read it and never change it.

### Lean Mode

The gate decides as it does now. Off in Lean Mode: webcam, scans, rounds with photos, renders. Still there: looks in their simple form, playing a film that is
light enough, numbers, and `room_show` with a map that already exists.

### Build order

Each stage is a pull request of its own, tested in the simulated room first, and useful by itself. A stage is not *built* until its tests pass, and it says what has met a real wall.

| | Stage | Done when |
|---|---|---|
| 0 | In work as pull requests: a BLACKOUT that is always fully black, one map from several scans and the room look, the room in 3D with films for it | merged |
| 1 | **Agent keys, the permission desk, Stop agents, jobs, the log.** No new powers | with an agent key no request, however made, can give a yes, lift BLACKOUT or go on after a stop: tested against every route of the server |
| 1b | **The AI CONTROL fader** (sketch A or B, still open), on top of the co-pilot and the Full show as they are | every position is tested for what must *not* reach the wall; with the fader never touched, everything behaves exactly as before |
| 2 | **See**: `room_ask`, `room_job`, `room_see` | an agent describes a simulated wall; an online one gets no room picture without a yes |
| 3 | **Map**: `room_map`, and scans that stop when somebody moves | an agent maps the simulated room from two places by its own advice, and `undo` leaves nothing behind |
| 4 | **Look and rounds**: `room_look`, `room_round` | from a map with a fault put in on purpose, an agent finds it, mends it and logs it; one that makes things worse is put back |
| 5 | **The assistant, co-pilot and Full show** use the same tools | "make the leaves glow" works in plain words, also with the local model; the Full show chooses looks that suit the music, never the webcam |
| 6 | **Films** in layers and phases that follow the music ([steps](ROOM_FILMS_DESIGN.md#7-build-order-within-stage-6)): beats, plan, test, render, check, play, record; warning when the room has changed | a short film for the simulated room, made from a sentence, passes its own check and lands within a pixel |
| 7 | **Make me a show for this room**, the room as a 3D view in the panel, and 3D models standing in it | somebody who has never used EntheoLoom gets from a dark wall to a show by answering questions |
| 8 | **Panel on the network** by request | opens after a yes, closes with the session, tested from a second device |

Stage 1 is the one that everything rests on, and it changes nothing you can see until an agent asks for something. After stages 3, 4, 6 and 7 one evening with a real
projector is needed: a simulated room does not show what a real one does, such as a webcam that creeps, or somebody walking in during a scan.

## Figures that play with the room

The panel's **Figures** tab holds scenes: figures (a fairy, a small light, any 3D model) and rules that read as sentences, *When the bass drops the fairy hides behind the biggest plant for 1 bar.* An agent writes the same sentences.

- **Read first.** `stage_figures` with `action: "state"` gives the rules by number, the things of the room by kind and name, and the scene as data.
- **Say it.** `action: "say", text: "Every 4 bars a fairy peeks out from behind a leaf, then she waves at us."` Several sentences make several rules; figures that are missing are added. `change` with a `rule` number says one rule anew, `drop` takes one away. What is not
  understood comes back with the words that can be used. The tool's own description lists them, made from the program, so it is never out of date.
- **Sizes, colours, looks** are not in sentences: send the whole scene with `action: "set"`, starting from the data that `state` gave.
- **It is a suggestion.** The person sees the same sentences in violet and presses **Take it** or **No**. Only where they switched **AI may change this scene** on does it go straight in, never within 8 seconds of their own change, and never on top of a scene you have not read.
- **Not on the wall.** Putting a scene on the wall is the person's; a scene kept in a cell can be cued like any clip (`stage_cue`). With the live grant, `stage_go` launches it as usual.
- **Kinds travel, names do not.** "a leaf" works in every room, "Leaf 3" only in this one. Prefer kinds unless the person means one thing.

The built-in assistant does the same with `{"cmd": "figures", "op": "say", "text": "..."}`.

## Many screens: fleets

A fleet is a named group of stages (`--fleet "side screens=left,right"`). `stage_broadcast` sends to stages and
fleets at once:

- `{"action": "cue", "targets": ["everything"], "column": 3}` cues column 3 everywhere;
- `{"action": "go", "targets": ["side screens"], "unit": "now", "stagger_beats": 1}` launches left at once, then
  right one beat later (a chase across screens). The stagger only delays when the command is sent to each stage;
  each stage then lands it on its own next `unit` boundary. So with `"unit": "bar"` both screens still launch on a
  bar line (the same one, or a bar apart). Use `now` or `beat` for a chase. A delayed send that fails (the stage
  went away, or its rate limit was reached) is reported with the next tool answer;
- `{"action": "set", "targets": ["side screens"], "path": "layer/0/fx/0/amount", "value": 0.1, "spread": 0.25}`
  gives each screen its own hue offset; `"mirror": true` negates the value on every second screen (x, rotation);
- every stage's permissions and rate limit are checked before anything is sent: if one would refuse, nothing is
  sent. If a stage fails during the send (it went away, or the engine refused), the answer is an error that names
  it; the stages before it keep the change.

One human can watch all of it with `stage_list` and `stage_state` per stage, and keep GO for themselves.

## Composing with other MCP servers: lights, OBS, music, cameras

An agent usually holds several MCP servers at once. `stage_state` (with `format: "json"`) is a small feed that
other tools can follow: `bpm`, `beat`, `bar`, `phrase`, `phrase_phase`, `energy`, `sound` bands, and `palette`
(the output's dominant colours with their shares, brightness and warmth).

Example instructions for an agent with a DMX / Art-Net lighting MCP:

> Every bar, read `stage_state` as JSON from EntheoLoom. Set the wash fixtures to the first two palette colours,
> scale their intensity by `energy` (never above 80 percent), and on each new `phrase` run a short chase. Do not
> change Stage itself.

With an OBS MCP: switch the stream scene when `stage_state` shows a new column live, and use `stage_look` for a
thumbnail of what is on screen. With a music player MCP: when the next track starts, call `propose_next_scene`. With
a camera MCP: read the room (how many people, how much movement) and let that steer the energy of what you cue.

Lights and visuals stay one instrument this way, and the human still holds GO and the safety controls on both.
