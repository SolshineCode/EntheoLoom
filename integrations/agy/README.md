# EntheoLoom for Antigravity (`agy`)

The Antigravity CLI mounts MCP servers with `agy mcp add`. Flags go before the name; use `--` before a command
whose arguments start with `-`.

Start Stage (`entheoloom play`), copy the key from the panel address it prints (`...?k=TOKEN`), and with the
Python of Stage's environment (run from the EntheoLoom folder or with it on `PYTHONPATH`):

```
agy mcp add --env ENTHEOLOOM_STAGES=main=http://127.0.0.1:8770#TOKEN entheoloom -- python -m stage.mcp
agy mcp list
```

Or over HTTP: start `entheoloom mcp --stage main=http://127.0.0.1:8770#TOKEN --http 8790` and add it as
`agy mcp add entheoloom http://127.0.0.1:8790/mcp`.

Then ask agy to co-pilot, for example: "read stage_state every phrase, propose one scene at a time with stage_cue
in the PREVIEW, and wait for me to press GO". The rules of the Hermes skill
([`../hermes/entheoloom-copilot/SKILL.md`](../hermes/entheoloom-copilot/SKILL.md)) work as a prompt for any agent.

Any other MCP client: the stdio command is `python -m stage.mcp --stage NAME=URL#TOKEN`; see
[AGENTS.md](../../docs/AGENTS.md).
