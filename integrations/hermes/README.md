# EntheoLoom for Hermes Agent

[Hermes Agent](https://github.com/NousResearch/hermes-agent) can co-pilot EntheoLoom Stage through Stage's MCP
server, with a skill that teaches it how to behave around a live show (propose in PREVIEW, the human presses GO).

## 1. Connect the MCP server (one line)

Start Stage (`entheoloom play`) and copy the key from the panel address it prints (`...?k=TOKEN`). Then, using the
Python of Stage's environment with the EntheoLoom folder as the working directory or on `PYTHONPATH`:

```
hermes mcp add entheoloom -- python -m stage.mcp --stage main=http://127.0.0.1:8770#TOKEN
```

To keep the token out of the arguments:

```
hermes mcp add entheoloom --env ENTHEOLOOM_STAGES=main=http://127.0.0.1:8770#TOKEN -- python -m stage.mcp
```

Several screens: add more `--stage` entries and `--fleet "side screens=left,right"`. Letting the agent GO on its own
is opt-in per stage: `--allow-live main`. Check the connection with `hermes mcp test entheoloom`. The tools appear
in Hermes as `mcp_entheoloom_stage_state`, `mcp_entheoloom_stage_cue` and so on.

## 2. Load the skill

The skill is the folder [`entheoloom-copilot`](entheoloom-copilot/SKILL.md). Either:

- copy that folder into your Hermes skills folder (`<HERMES_HOME>/skills/creative/entheoloom-copilot/`), or
- install it from its URL: `hermes skills install <raw URL of entheoloom-copilot/SKILL.md> --category creative`.

Then preload it for a session:

```
hermes -s entheoloom-copilot chat
```

and ask, for example: "co-pilot the visuals with me; propose a scene every phrase and wait for my GO".

## What the agent may do

Through the MCP tools, by default only PREVIEW and NEXT: it cues what is in the grid and shapes the next look, and
you launch it. GO, live edits, putting clips into cells and the Full show need `--allow-live`; blackout and freeze
need `--allow-safety`; cameras need `--allow-camera`. Show files, settings, mapping, recording and master brightness
are not on the MCP allowlist.

These limits bind only the tools that go through the MCP server. The MCP server holds the panel token, and Hermes
has shell and file tools. An agent with shell or file access on the same computer as Stage could find that token
and reach the panel directly, past every limit. If that matters to you, run Hermes without shell and file access
(switch those toolsets off for the session) or on another machine, connected over `--http` with its bearer token. A
scoped agent token, checked by Stage itself, is planned.

The flash limiter is off by default, and nothing switches it on by itself, whoever is playing (the Full show,
the co-pilot, the assistant and AI agents included). Switch it on in Setup or start Stage with `--flash-limit on`.
Optionally, switch on **Also limit while an automatic performer plays** in Setup (or `--flash-limit-auto on`) to
have it in force only while one of them plays.

See [AGENTS.md](../../docs/AGENTS.md) for the full tool list and for syncing lights or OBS through other MCP
servers.
