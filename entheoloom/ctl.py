"""`entheoloom ctl`: every control of a running Stage from a terminal, for a person or a coding agent on the Stage
machine (for example over SSH).

The actions are the MCP server's own tools (stage.mcp_server.build_server, read once with a stand-in for the MCP SDK),
called through its Hub: the same arguments, the same checks and the same refusals as `entheoloom mcp`, so the two can
never drift apart. ctl only talks to the Stage's panel API on this computer (127.0.0.1); it never opens a listener.

    entheoloom ctl list                      every action, one line each
    entheoloom ctl help ACTION               its arguments
    entheoloom ctl state                     the scene as JSON
    entheoloom ctl watch [--every S] [--count N]   one status line per poll (Ctrl+C ends it)
    entheoloom ctl ACTION [--ARG VALUE ...]  e.g.  ctl cue --column 2   ctl set --path layer/0/opacity --value 0.5

Rights, as for `entheoloom mcp`: PREVIEW and NEXT only unless --allow-live (GO, live edits), --allow-safety (blackout
and freeze), --allow-camera (camera sources), --allow-mapping (object calibration). Exit codes: 0 ok, 1 failed,
2 refused, 3 Stage not running or unreachable, 4 bad arguments.
"""
import inspect
import json
import math
import os
import sys
import time
import types
import typing
import urllib.parse
import urllib.request
from pathlib import Path
from typing import NamedTuple, Optional

from stage import mcp_server as ms

OK, FAILED, REFUSED, NOT_RUNNING, BAD_ARGS = 0, 1, 2, 3, 4
GLOBAL_VALUE = ("--state", "--token", "--stage")
GLOBAL_FLAGS = ("--json", "--allow-live", "--allow-safety", "--allow-camera", "--allow-mapping")
GRANT_HINT = {"safety": "--allow-safety", "permission": "--allow-live (or --allow-camera / --allow-mapping)"}
RENAME = {"stage_list": "stages", "stage_library_search": "library-search"}
CTL_DEFAULTS = {"state": {"format": "json"}}            # `ctl state` prints JSON; --format text for the plain lines
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")


class BadArgs(Exception):
    pass


class Param(NamedTuple):
    name: str
    kind: type                   # int, float, bool, str, list, dict
    choices: Optional[tuple]
    required: bool
    default: object
    help: str
    item: Optional[type] = None  # a list's element type, when it is known
    ge: Optional[float] = None   # the smallest and the largest number the MCP tool takes
    le: Optional[float] = None


class Action(NamedTuple):
    name: str
    tool: str
    summary: str
    doc: str
    params: tuple
    fn: object


class CtlHub(ms.Hub):
    """The MCP Hub, saying it is `entheoloom ctl` in the Stage's session log (as an agent: same rules, same log)."""

    def _info(self, s):
        d = super()._info(s)
        d["client"] = dict(name="entheoloom ctl", version=str(ms.VERSION))
        return d

    def _open(self, req):
        """Straight to this computer: a proxy named in the environment must never be handed the panel's key."""
        return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=self.timeout_s)


# ------------------------------------------------------------------------------------------------ the registry
class _Field:
    """What a tool says about one argument. It stands in for pydantic's Field, which comes with the MCP SDK, so ctl needs
    neither and still knows each argument's limits."""

    def __init__(self, default=None, description="", ge=None, le=None, **k):
        self.description, self.ge, self.le = description, ge, le


class _Server:
    def __init__(self, name, instructions=None):
        self.tools = {}

    def tool(self, *a, **k):
        def deco(fn):
            self.tools[fn.__name__] = fn
            return fn
        return deco

    def resource(self, *a, **k):
        return lambda fn: fn

    def prompt(self, *a, **k):
        return lambda fn: fn


class _Image:
    def __init__(self, data=None, format=None, **k):
        self.data, self.format = data, format


class ToolFailed(Exception):
    pass


class _Ctx:
    pass


def _tools(hub):
    """{tool name: function} exactly as the MCP server registers them, bound to `hub`."""
    saved, pydantic = (ms._sdk, ms._context_type), sys.modules.get("pydantic")
    stand_in = types.ModuleType("pydantic")
    stand_in.Field = _Field
    try:
        import stage.livehands.gesture                    # noqa: F401  build_server reads it: loaded while pydantic is itself
    except ImportError:
        pass
    sys.modules["pydantic"] = stand_in
    ms._sdk, ms._context_type = (lambda: (_Server, _Image, ToolFailed)), (lambda: _Ctx)
    try:
        return ms.build_server(hub).tools
    finally:
        ms._sdk, ms._context_type = saved
        if pydantic is None:
            sys.modules.pop("pydantic", None)
        else:
            sys.modules["pydantic"] = pydantic


def _param(name, p):
    ann = p.annotation
    desc, ge, le = "", None, None
    if typing.get_origin(ann) is typing.Annotated:
        args = typing.get_args(ann)
        ann = args[0]
        for meta in args[1:]:
            if isinstance(meta, _Field):
                desc, ge, le = meta.description or desc, meta.ge, meta.le
    if typing.get_origin(ann) is typing.Union:
        ann = next((a for a in typing.get_args(ann) if a is not type(None)), str)
    choices, item = None, None
    if typing.get_origin(ann) in (list, tuple) and typing.get_args(ann):
        item = typing.get_origin(typing.get_args(ann)[0]) or typing.get_args(ann)[0]
        item = item if isinstance(item, type) else None
    if typing.get_origin(ann) is typing.Literal:
        choices = tuple(typing.get_args(ann))
        kind = type(choices[0]) if choices else str
    elif typing.get_origin(ann) in (list, tuple) or ann in (list, tuple):
        kind = list
    elif typing.get_origin(ann) is dict or ann is dict:
        kind = dict
    elif ann in (int, float, bool, str):
        kind = ann
    else:
        kind = str
    required = p.default is inspect.Parameter.empty
    return Param(name, kind, choices, required, None if required else p.default, desc, item, ge, le)


_ACTIONS = None


def actions(hub=None):
    """{ctl action name: Action}, one per MCP tool (the `stage` argument is left out: ctl has one Stage)."""
    global _ACTIONS
    if hub is None and _ACTIONS is not None:
        return _ACTIONS
    tools = _tools(hub or CtlHub([]))
    out = {}
    for tool in ms.TOOLS:
        fn = tools[tool]
        name = RENAME.get(tool, tool[len("stage_"):].replace("_", "-"))
        doc = " ".join((inspect.getdoc(fn) or "").split())
        params = tuple(_param(n, p) for n, p in inspect.signature(fn).parameters.items() if n not in ("stage", "ctx"))
        first = doc.split(". ")[0].rstrip(".") + "."
        if len(first) > 90:
            first = first[:86].rsplit(" ", 1)[0].rstrip(",;:") + " ..."
        out[name] = Action(name, tool, first, doc, params, fn)
    if hub is None:
        _ACTIONS = out
    return out


# ------------------------------------------------------------------------------------------------ arguments
def _convert(p, text):
    if p.kind is bool:
        t = str(text).strip().lower()
        if t in ("1", "true", "yes", "on"):
            return True
        if t in ("0", "false", "no", "off"):
            return False
        raise BadArgs(f"--{p.name.replace('_', '-')} takes true or false, not {text!r}")
    if p.kind in (int, float):
        try:
            v = p.kind(text)
        except ValueError:
            raise BadArgs(f"--{p.name.replace('_', '-')} takes a {'whole ' if p.kind is int else ''}number, not {text!r}") from None
        if not math.isfinite(v) or (p.ge is not None and v < p.ge) or (p.le is not None and v > p.le):
            span = " and ".join(x for x in (f"at least {p.ge:g}" if p.ge is not None else "",
                                            f"at most {p.le:g}" if p.le is not None else "") if x) or "an ordinary number"
            raise BadArgs(f"--{p.name.replace('_', '-')} must be {span}, not {text}")
    elif p.kind in (list, dict):
        try:
            v = json.loads(text)
        except ValueError:
            if p.kind is list and p.item in (None, str) and not text.strip().startswith(("[", "{")):
                v = [x.strip() for x in text.split(",") if x.strip()]
            else:
                raise BadArgs(f"--{p.name.replace('_', '-')} takes JSON, e.g. '[{{\"cmd\": \"go\"}}]'") from None
        if p.kind is list and isinstance(v, dict):
            v = [v]
        if not isinstance(v, p.kind) or (p.kind is list and p.item is not None and not all(isinstance(x, p.item) for x in v)):
            raise BadArgs(f"--{p.name.replace('_', '-')} takes a JSON {'list of objects' if p.item is dict else 'list' if p.kind is list else 'object'}")
    else:
        v = text
    if p.choices is not None and v not in p.choices:
        raise BadArgs(f"--{p.name.replace('_', '-')} must be one of {', '.join(map(str, p.choices))}, not {text!r}")
    return v


def parse_action_args(action, argv):
    """{param: value} from `--name VALUE` / `--name=VALUE` (a bool alone means true). Raises BadArgs."""
    by = {}
    for p in action.params:
        by["--" + p.name] = by["--" + p.name.replace("_", "-")] = p
    out, i = dict(CTL_DEFAULTS.get(action.name, {})), 0
    while i < len(argv):
        a = argv[i]
        key, eq, val = a.partition("=")
        p = by.get(key)
        if p is None:
            raise BadArgs(f"{action.name} has no option {key!r}. See:  entheoloom ctl help {action.name}")
        if not eq:
            if p.kind is bool and (i + 1 >= len(argv) or argv[i + 1].startswith("--")):
                val = "true"
            elif i + 1 < len(argv):
                i += 1
                val = argv[i]
            else:
                raise BadArgs(f"{key} needs a value")
        out[p.name] = _convert(p, val)
        i += 1
    missing = [p for p in action.params if p.required and p.name not in out]
    if missing:
        raise BadArgs(f"{action.name} needs " + ", ".join("--" + p.name.replace("_", "-") for p in missing)
                      + f". See:  entheoloom ctl help {action.name}")
    return out


def split_globals(argv):
    """(globals, rest): ctl's own options may stand anywhere on the line."""
    g, rest, i = {}, [], 0
    while i < len(argv):
        a = argv[i]
        key, eq, val = a.partition("=")
        if key in GLOBAL_VALUE:
            if not eq:
                if i + 1 >= len(argv):
                    raise BadArgs(f"{key} needs a value")
                i += 1
                val = argv[i]
            g[key] = val
        elif a in GLOBAL_FLAGS:
            g[a] = True
        else:
            rest.append(a)
        i += 1
    return g, rest


# ------------------------------------------------------------------------------------------------ the Stage
def _local_url(url):
    """`url` when it names a panel on this computer. The refusal never repeats it: a pasted panel address holds the key."""
    try:
        u = urllib.parse.urlsplit(url)
        port = u.port
    except ValueError:
        u = port = None
    if u is None or u.scheme != "http" or (u.hostname or "") not in LOCAL_HOSTS or u.username is not None:
        raise BadArgs("ctl only reaches a Stage on this computer (http://127.0.0.1:PORT). To control another machine, "
                      "run ctl there, for example over SSH:  ssh stage-pc entheoloom ctl state")
    if not port or u.path not in ("", "/") or u.query or u.fragment:
        raise BadArgs("--stage takes only http://127.0.0.1:PORT, with nothing after the port. The key goes in "
                      "ENTHEOLOOM_TOKEN or --token.")
    return f"http://{'[::1]' if u.hostname == '::1' else '127.0.0.1'}:{port}"


def _noted_url(run):
    """Where the running show's panel is, from its note."""
    host = str(run.get("host") or "127.0.0.1").strip("[]")
    if host in ("0.0.0.0", "::"):                         # every address of this computer, this one included
        host = "127.0.0.1"
    if host not in LOCAL_HOSTS:
        raise BadArgs(f"This show was started with --host {host}, so its panel does not answer on 127.0.0.1, the only "
                      "address ctl uses. Start it without --host, or with --host 0.0.0.0.")
    return _local_url(f"http://{'[::1]' if host == '::1' else '127.0.0.1'}:{int(run['port'])}")


def connect(g, default_state, env=None):
    """The one Stage ctl talks to, with the grants asked for. Raises BadArgs, or returns (stage, None) / (None, why)."""
    from . import cli
    env = os.environ if env is None else env
    state = Path(g.get("--state") or default_state)
    run, live = cli._running(state)
    if g.get("--stage"):
        url = _local_url(g["--stage"])
    elif live:
        url = _noted_url(run)
    else:
        return None, f"EntheoLoom is not running (no live Stage noted in {state}). Start it with:  entheoloom play"
    token = g.get("--token") or env.get(ms.TOKEN_ENV)
    if not token and live:
        try:                                              # the noted key is for the noted panel, never for another port
            token = cli.panel_key(run) if url == _noted_url(run) else None
        except BadArgs:
            token = None
    if not token:
        raise BadArgs("ctl does not have the panel's key. Set ENTHEOLOOM_TOKEN, or pass --token KEY: it is the k=... in the "
                      "panel address Stage printed. A show started with  entheoloom play  keeps it in its state folder for "
                      "ctl, unless that folder is on a drive that cannot keep a file private.")
    s = ms.Stage("local", url, token, allow_live=bool(g.get("--allow-live")), allow_safety=bool(g.get("--allow-safety")),
                 allow_camera=bool(g.get("--allow-camera")), allow_mapping=bool(g.get("--allow-mapping")))
    return s, None


# ------------------------------------------------------------------------------------------------ output
def _emit(g, say, data, text):
    if g.get("--json"):
        say(json.dumps(data, indent=None, separators=(",", ":"), default=str))
    elif text:
        say(text)


def _fail(g, say, err, action, code, msg):
    if g.get("--json"):
        say(json.dumps(dict(ok=False, action=action, exit=code, error=msg)))
    err(msg)
    return code


def _classify(ex):
    """(exit code, message) for a tool failure, from the Hub's own StageError behind it."""
    cause = ex.__context__ if isinstance(ex, ToolFailed) else ex
    msg = str(ex)
    if isinstance(cause, ms.StageError):
        if "unreachable" in msg or "is Stage running" in msg:
            return NOT_RUNNING, msg
        hint = GRANT_HINT.get(getattr(cause, "category", None) or "")
        if hint is None and "PREVIEW-only" in msg:
            hint = GRANT_HINT["permission"]
        return REFUSED, msg + (f"\n(ctl: add {hint} to allow it)" if hint else "")
    return FAILED, msg


def _result(res):
    """(text, json-able data, images) of a tool's answer."""
    images = []
    if isinstance(res, list):
        texts = [x for x in res if isinstance(x, str)]
        images = [x for x in res if isinstance(x, _Image)]
        res = "\n".join(texts)
    data = res
    if isinstance(res, str):
        try:
            data = json.loads(res)
        except ValueError:
            data = res
    return res, data, images


def _usage(say):
    say("entheoloom ctl list | help ACTION | state | watch | ACTION [--ARG VALUE ...]  [--json] [--allow-live] ...")


def cmd_list(g, say):
    acts = actions()
    if g.get("--json"):
        say(json.dumps(dict(actions=[dict(action=a.name, summary=a.summary, tool=a.tool,
                                          args=[p.name.replace("_", "-") for p in a.params]) for a in acts.values()]
                            + [dict(action="watch", summary="One status line per poll.", tool=None, args=["every", "count"])])))
        return OK
    width = max(len(n) for n in acts)
    for a in acts.values():
        say(f"  {a.name:<{width}}  {a.summary}")
    say(f"  {'watch':<{width}}  One status line per poll (--every S, --count N; Ctrl+C ends it).")
    say("Details:  entheoloom ctl help ACTION")
    return OK


def help_text(a):
    lines = [f"entheoloom ctl {a.name}" + "".join(f" {'' if p.required else '['}--{p.name.replace('_', '-')} "
                                                  f"{'|'.join(map(str, p.choices)) if p.choices else p.kind.__name__.upper()}"
                                                  f"{'' if p.required else ']'}" for p in a.params), "", a.doc, ""]
    for p in a.params:
        dflt = CTL_DEFAULTS.get(a.name, {}).get(p.name, p.default)
        lines.append(f"  --{p.name.replace('_', '-')}  " + (p.help or "") + ("" if p.required else f" (default {dflt!r})"))
    lines.append(f"Same as the MCP tool {a.tool}.")
    return "\n".join(lines)


def cmd_help(rest, say, err):
    if not rest:
        say(__doc__.strip())
        return OK
    a = actions().get(rest[0])
    if a is None:
        if rest[0] == "watch":
            say("entheoloom ctl watch [--every 2] [--count N]\n\nPrints the scene's status line every --every seconds "
                "(JSON lines with --json) until Ctrl+C or --count lines. It only reads.")
            return OK
        err(f"There is no ctl action {rest[0]!r}. See:  entheoloom ctl list")
        return BAD_ARGS
    say(help_text(a))
    return OK


def _status_line(d):
    playing = ", ".join(f"{L['layer']}:{L['playing']}" for L in d.get("layers") or [] if L.get("playing")) or "nothing"
    warn = ("; " + "; ".join(d["warnings"])) if d.get("warnings") else ""
    return (f"{time.strftime('%H:%M:%S')} {d.get('bpm')} bpm bar {d.get('bar')}.{d.get('beat_in_bar')} "
            f"energy {d.get('energy')} playing {playing}{warn}")


def cmd_watch(hub, g, rest, say, err, sleep=time.sleep):
    every, count = 2.0, None
    try:
        words = [w for a in rest for w in (a.split("=", 1) if a.startswith("--") else [a])]
        if len(words) % 2:
            raise ValueError
        for name, value in zip(words[::2], words[1::2]):
            if name == "--every":
                every = float(value)
            elif name == "--count":
                count = int(value)
            else:
                raise ValueError
        if not 0.0 <= every <= 3600.0 or (count is not None and count < 1):
            raise ValueError
    except ValueError:
        return _fail(g, say, err, "watch", BAD_ARGS, "watch takes --every SECONDS and --count N")
    n = 0
    try:
        while count is None or n < count:
            try:
                d = hub.state_dict(hub.stage(), palette=False)
            except ms.StageError as ex:
                code, msg = _classify(ex)
                return _fail(g, say, err, "watch", code, msg)
            say(json.dumps(d, separators=(",", ":"), default=str) if g.get("--json") else _status_line(d))
            n += 1
            if count is None or n < count:
                sleep(every)
    except KeyboardInterrupt:
        pass
    return OK


def main(argv, default_state, say=print, err=None):
    err = err or (lambda t: print(t, file=sys.stderr))
    try:
        g, rest = split_globals(list(argv))
    except BadArgs as ex:
        err(str(ex))
        return BAD_ARGS
    if not rest:
        _usage(say)
        return BAD_ARGS
    verb, rest = rest[0], rest[1:]
    if verb in ("-h", "--help"):
        return cmd_help([], say, err)
    if verb == "list":
        return cmd_list(g, say)
    if verb == "help":
        return cmd_help(rest, say, err)
    a = actions().get(verb)
    if a is None and verb != "watch":
        return _fail(g, say, err, verb, BAD_ARGS, f"There is no ctl action {verb!r}. See:  entheoloom ctl list")
    try:
        kwargs = parse_action_args(a, rest) if a is not None else {}
        s, why = connect(g, default_state)
    except BadArgs as ex:
        return _fail(g, say, err, verb, BAD_ARGS, str(ex))
    if s is None:
        return _fail(g, say, err, verb, NOT_RUNNING, why)
    hub = CtlHub([s])
    try:
        if verb == "watch":
            return cmd_watch(hub, g, rest, say, err)
        fn = actions(hub)[verb].fn
        try:
            res = fn(**kwargs)
        except (ToolFailed, ms.StageError) as ex:
            code, msg = _classify(ex)
            return _fail(g, say, err, verb, code, msg)
        text, data, images = _result(res)
        _emit(g, say, dict(ok=True, action=verb, result=data, images=len(images)), text)
        return OK
    finally:
        hub.close()
