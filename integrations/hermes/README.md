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

By default only PREVIEW and NEXT: it cues and shapes the next look, and you launch it. GO, live edits and the Full
show need `--allow-live`; blackout and freeze need `--allow-safety`. Show files, settings, mapping, recording and
master brightness are never reachable. See [AGENTS.md](../../docs/AGENTS.md) for the full tool list
and for syncing lights or OBS through other MCP servers.
