# Playing EntheoLoom with AI agents (MCP)

Stage ships an [MCP](https://modelcontextprotocol.io) server, so any agent that speaks MCP (Claude Code, Claude
Desktop, Hermes Agent, Antigravity `agy`, or your own client) can see the show and play it with you. It is built
for one human co-pilot working with one agent, and for one human looking after many screens at once.

The server is a thin client of Stage's own HTTP API: it holds no show state, and every command it sends passes
the same checks as the panel and the built-in assistant.

## Start it

Stage prints its panel address with a key (`http://127.0.0.1:8770/?k=TOKEN`) when it starts. That key is the
token. The MCP server needs the MCP Python SDK in the same environment as Stage: `pip install mcp`.

```
entheoloom mcp --stage main=http://127.0.0.1:8770#TOKEN          # stdio, one Stage
python -m stage.mcp --stage main=http://127.0.0.1:8770#TOKEN     # the same, without the entheoloom command
entheoloom mcp --local --token TOKEN                             # the Stage running on this machine (reads its run note)
entheoloom mcp --config stages.json --http 8790                  # streamable HTTP at http://127.0.0.1:8790/mcp
```

Options: `--stage NAME=URL#TOKEN` (repeatable), `--fleet NAME=a,b` (repeatable), `--allow-live NAME|all`,
`--allow-safety NAME|all`, `--per-minute N` (commands per minute per stage, default 120), `--config FILE`,
`--http PORT`. Environment instead of arguments: `ENTHEOLOOM_STAGES="a=URL#T;b=URL#T"`, `ENTHEOLOOM_MCP_CONFIG`,
`ENTHEOLOOM_TOKEN` (for `--local`). A flag can also ride on the spec: `main=http://...#TOKEN!live!safety`.

A config file:

```json
{
  "stages": [
    {"name": "main", "url": "http://10.0.0.10:8770", "token": "...", "allow_live": false},
    {"name": "left", "url": "http://10.0.0.11:8770", "token": "..."},
    {"name": "right", "url": "http://10.0.0.12:8770", "token": "..."}
  ],
  "fleets": {"side screens": ["left", "right"], "everything": ["main", "left", "right"]}
}
```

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
- **Antigravity (`agy`):** `agy mcp add entheoloom python -m stage.mcp --stage main=http://127.0.0.1:8770#TOKEN`
  (see [`integrations/agy`](../integrations/agy/README.md)).
- **Any other MCP client:** stdio command as above, or start with `--http 8790` and point the client at
  `http://127.0.0.1:8790/mcp`.

Keep the token out of shared config files where you can: pass it through the client's environment option
(`ENTHEOLOOM_STAGES`) instead of the arguments.

## The tools

Layers, columns and decks count from 0 (the panel shows them from 1). Every result is short text with a
"what changed" line; refusals come back as tool errors with the reason.

| Tool | What it does | Needs |
| --- | --- | --- |
| `stage_list` | the stages, up or down, what the agent may do on each, the fleets | |
| `stage_state` | tempo, bar/beat/phrase, sound and energy, per layer playing and cued, Full show, warnings (master at 0, blackout, frozen, no sound), output palette; `format: json` for scripts | |
| `stage_look` | OUTPUT and/or PREVIEW thumbnails as images | |
| `stage_controls` | the control manual (paths, ranges, commands, effects), generated from the program | |
| `stage_library_search` | loops by text and tags | |
| `stage_cue` | cue a cell, a column, or only one cell (optionally fill it from the library first) into the PREVIEW | |
| `stage_set` | one control value; NEXT by default | `target: live` needs live |
| `stage_command` | allowlisted commands (effects, drivers, clips, looks); NEXT by default | live for live-only commands |
| `stage_go` | GO on the next beat/bar/phrase | live |
| `stage_showpilot` | start, stop or restyle the Full show | live to start; stop is always allowed |
| `stage_safety` | blackout and freeze | safety |
| `stage_broadcast` | the same cue, GO, value, look or commands to several stages or fleets, with stagger and spread | each stage's own rules |

Resources: `entheoloom://stages`, `entheoloom://manual`, `entheoloom://stage/{name}/state` (JSON). Prompts:
`copilot_set` (co-pilot this set) and `propose_next_scene`.

## The co-pilot pattern: propose in PREVIEW, the human presses GO

By default a stage is **preview only** for agents:

- cueing is always allowed, and edits are sent to NEXT (`adjust: "next"`), so they show in the PREVIEW and go
  live together with the next GO;
- anything that changes the output at once (GO, launches, tempo, `comp/` controls, starting the Full show) is
  refused unless the human started the server with `--allow-live` for that stage;
- blackout and freeze are only reachable through `stage_safety`, only with `--allow-safety`; `comp/master` is never
  settable by an agent;
- show files, settings, recording, projection mapping and OSC are never on the allowlist;
- each stage has a rate limit (120 commands a minute by default).

A good loop for an agent: every phrase or so, `stage_state` (and `stage_look` when the picture matters); pick one
change that fits the music; `stage_cue` and `stage_set` it in NEXT; tell the human in one sentence what is cued and
why. The human GOes, edits, or ignores it. Several agents can propose side by side on different layers or columns.

## Many screens: fleets

A fleet is a named group of stages (`--fleet "side screens=left,right"`). `stage_broadcast` sends to stages and
fleets at once:

- `{"action": "cue", "targets": ["everything"], "column": 3}` cues column 3 everywhere;
- `{"action": "go", "targets": ["side screens"], "unit": "bar", "stagger_beats": 1}` launches left, then right one
  beat later (a chase across screens);
- `{"action": "set", "targets": ["side screens"], "path": "layer/0/fx/0/amount", "value": 0.1, "spread": 0.25}`
  gives each screen its own hue offset; `"mirror": true` negates the value on every second screen (x, rotation);
- every stage is checked before anything is sent: if one would refuse, none is changed.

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
