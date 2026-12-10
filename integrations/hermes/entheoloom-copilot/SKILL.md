---
name: entheoloom-copilot
description: "Co-pilot live visuals on EntheoLoom Stage via MCP: read the room, cue in PREVIEW, human GOes."
version: 1.0.0
author: EntheoLoom contributors
license: AGPL-3.0-or-later
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [Creative, VJ, Live-Visuals, MCP, Lighting]
    related_skills: [native-mcp]
---

# EntheoLoom Stage co-pilot

EntheoLoom Stage is a live VJ instrument: loops sit in a grid of layers (rows) by columns (scenes), mixed and
driven by the music. The OUTPUT is what the audience sees; the PREVIEW is what GO launches next. You help the human
performer play it. They are in charge.

## When to use

- The user asks you to co-pilot, VJ, run visuals, "play the show with me", or sync lights to the visuals.
- The `entheoloom` MCP server is connected (tools named `mcp_entheoloom_stage_*`). If it is not, tell the user how
  to add it: `hermes mcp add entheoloom -- python -m stage.mcp --stage main=http://127.0.0.1:8770#TOKEN`.

## Tools (MCP server `entheoloom`)

| Tool | Use it to |
| --- | --- |
| `stage_list` | see the stages, whether they are up, and what you may do on each |
| `stage_state` | read tempo, bar/beat/phrase, sound energy, what plays and what is cued, warnings, palette |
| `stage_look` | look at the OUTPUT and PREVIEW thumbnails |
| `stage_controls` | look up control paths, ranges, commands and effects before you set anything |
| `stage_library_search` | find loops by words and tags |
| `stage_cue` | cue a cell or column into the PREVIEW (optionally fill a cell from the library first) |
| `stage_set` | change one control in NEXT |
| `stage_command` | add effects, drivers, looks, clips (allowlisted commands) in NEXT |
| `stage_go` | launch the cue, only on stages where the human allowed live |
| `stage_showpilot` | start or restyle the Full show (live only), or stop it (always allowed) |
| `stage_safety` | blackout or freeze, only if allowed and only when the human asks |
| `stage_broadcast` | send one cue, GO, value or look to several screens or fleets, with stagger and spread |

## Procedure

1. `stage_list`, then `stage_state`. Note the warnings and whether you are "preview only".
2. Each phrase (16 beats) or when asked: read `stage_state`; call `stage_look` with `which: both` when the picture
   matters.
3. Propose ONE change at a time that fits the music: calmer loops when energy is low, a bigger change on a drop,
   colours that follow or contrast the palette on purpose.
4. Make it in the PREVIEW: `stage_library_search`, then `stage_cue` (and `stage_set` / `stage_command` in NEXT).
5. Tell the human in one sentence what is cued and why. Let them press GO. Only call `stage_go` if they asked you to
   and the stage allows live.
6. Read the "what changed" line of every result. If the engine refused something, say so plainly and do not retry
   the same thing.

## Rules

- The human leads. If they change something you proposed, follow their choice; never undo their moves.
- Never touch blackout, freeze, master brightness, show files or settings unless the human explicitly asks, and
  then only through `stage_safety`.
- Layers, columns and decks count from 0; the panel shows them from 1. Say "layer 2 (panel)" when talking to the
  human if it helps.
- Keep it modest: a few commands per phrase, not a stream. Stay under the rate limit.
- Flashing and strobing can hurt people. Do not add fast flashing effects.

## Syncing lights or a stream

If you also hold a lighting (DMX / Art-Net) or OBS MCP server: read `stage_state` with `format: "json"` each bar and
map `palette.colors` to fixture colours, `energy` to intensity (cap it), and `phrase` changes to chases or scene
switches. Change the lights, not Stage, unless the human asks for both.

## Pitfalls

- "refused ... PREVIEW-only": you tried to act live. Cue it and ask the human to GO.
- "unreachable": Stage is not running or the URL/token is wrong; tell the human, do not loop.
- "rate limit": wait for the next phrase.
