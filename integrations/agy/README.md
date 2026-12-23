# EntheoLoom for Antigravity (`agy`)

The Antigravity CLI mounts MCP servers with `agy mcp add`. Flags go before the name; use `--` before a command
whose arguments start with `-`.

Start Stage (`entheoloom play`), copy the key from the panel address it prints (`...?k=TOKEN`), and with the
Python of Stage's environment (run from the EntheoLoom folder or with it on `PYTHONPATH`):

```
agy mcp add --env ENTHEOLOOM_STAGES=main=http://127.0.0.1:8770#TOKEN entheoloom -- python -m stage.mcp
agy mcp list
```

Or over HTTP: start `entheoloom mcp --stage main=http://127.0.0.1:8770#TOKEN --http 8790` and add
`http://127.0.0.1:8790/mcp` to agy as an HTTP MCP server. The server prints a bearer token at start; every request
must carry it as the header `Authorization: Bearer TOKEN` (see agy's own help for how to set a header).

Then ask agy to co-pilot, for example: "read stage_state every phrase, propose one scene at a time with stage_cue
in the PREVIEW, and wait for me to press GO". The rules of the Hermes skill
([`../hermes/entheoloom-copilot/SKILL.md`](../hermes/entheoloom-copilot/SKILL.md)) work as a prompt for any agent.

Any other MCP client: the stdio command is `python -m stage.mcp --stage NAME=URL#TOKEN`; see
[AGENTS.md](../../docs/AGENTS.md).

## What the limits cover

By default the agent may only cue and edit NEXT through the MCP tools; `--allow-live`, `--allow-safety` and
`--allow-camera` widen that. These limits bind only the tools that go through the MCP server. The MCP server holds
the panel token, and agy has shell and file tools. An agent with shell or file access on the same computer as Stage
could find that token and reach the panel directly, past every limit. If that matters to you, run agy without shell
and file access or on another machine, connected over `--http`. A scoped agent token, checked by Stage itself, is
planned.

The flash limiter is off by default, and nothing switches it on by itself, whoever is playing (the Full show,
the co-pilot, the assistant and AI agents included). Switch it on in Setup or start Stage with `--flash-limit on`.
Optionally, switch on **Also limit while an automatic performer plays** in Setup (or `--flash-limit-auto on`) to
have it in force only while one of them plays.
