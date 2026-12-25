"""A compact context for a small local model (the Assistant with a local back end).

The full manual (stage.assistant.build_manual, about 33,000 characters) lists every command with placeholders. A small
model cannot use that: measured on this computer, LFM3 1.7B wrote 1 valid, right command in 10 from a short placeholder
manual (LFM2.5 2.6B 3 in 10), and LFM3 1.7B and LFM3-VL 2B 9 in 11 once the text held only the commands that apply to
the show as it is, written out with its real layer numbers and paths, and three worked examples of which one changes
nothing. (The scripts are in tools/eval, the raw results in docs/research/local_model_eval.)

`build` makes that text from the live show: what plays where, then one line per thing that can be done now (a line is a
whole command the model can copy, changing only a number), then the examples. Every line is passed through
`stage.assistant.check_command` before it is written, so nothing is offered that the validator would drop, and nothing
is offered that the assistant may not do (GO, the pilots, blackout, master, show files). Aimed at NEXT it offers cues in
place of launches, and no tempo or stop: the same rule the answer is held to afterwards (`next_refusal`). The answer
goes through `parse_answer` and the same screening as any other back end's; this text is only what the model reads.
The Assistant builds it aimed at NEXT for a local model whatever the request was aimed at (Assistant._new_entry)."""
import json

from .mapping import wall_looks as _looks

MAX_LAYERS = 6                # layers written out (playing ones first)
MAX_READY = 4                 # clips that could be started, written out
MAX_FX = 4                    # effects already there, written out
NAME_MAX = 28
FX_TYPES = ("kaleidoscope", "mirror", "glow", "hue", "edges", "tile", "trails", "blur")
MODEL_CTLS = (("close", 0.9, "camera close over the 3D model", "0 far, 1 touching"),
              ("orbit", 0.3, "camera circles the 3D model", "-1 to 1"),
              ("size", 1.0, "3D model size", "0.1 to 3"),
              ("glide", 0.8, "camera smoothness", "0 to 1"))
# a model that is flown through (`fly` on): the camera is inside it, and the controls above do nothing there
FLY_CTLS = (("fly_speed", 0.3, "flying speed through the 3D model", "-8 to 8, 0 stands still"),
            ("lane_x", 0.6, "fly to the left or right side", "-1 to 1"),
            ("look_x", 0.4, "turn the view left or right while flying", "-1 to 1"),
            ("reach", 2.5, "fly out of the middle, into a side chamber (with lane)", "1 stays in the middle, up to 4"),
            ("fly_glide", 0.7, "smoothness of the flight", "0 to 1"),
            ("along", 0.25, "place along the 3D model's length", "0 to 1"),
            ("skin_gain", 2.0, "brightness of the video on the 3D model", "1 as it is, up to 4"),
            ("skin_floor", 0.5, "keep the 3D model's own colours under a dark video", "0 to 1"))
HEADER = """You control a live visuals show. Do what the request asks, with commands from the list below.
Answer with ONE JSON object and nothing else: {"mode":"%(mode)s","say":"a short sentence","commands":[the commands]}
Copy a line from the list exactly and change only its number, or its word for one from the brackets. Most requests need one command.
Only when the request says to leave the show as it is, commands is []."""


def _name(s):
    """A clip or effect name as data: one line, no quotes, braces or markers a name could use to pose as instructions."""
    s = "".join(ch if ch.isalnum() or ch in " -_.'" else " " for ch in str(s or ""))
    return " ".join(s.split())[:NAME_MAX] or "unnamed"


def _j(c):
    return json.dumps(c, separators=(",", ":"), ensure_ascii=True)


def _show(structure_json, live):
    try:
        st = json.loads(structure_json) if isinstance(structure_json, str) else dict(structure_json or {})
    except (TypeError, ValueError):
        st = {}
    comp = st.get("comp") if isinstance(st.get("comp"), dict) else {}
    layers = [l for l in comp.get("layers") or [] if isinstance(l, dict)]
    decks = [d for d in comp.get("decks") or [] if isinstance(d, dict)]
    deck = comp.get("deck") if isinstance(comp.get("deck"), int) and 0 <= comp.get("deck") < len(decks) else 0
    slots = {}
    for key, s in ((decks[deck].get("slots") or {}).items() if decks else ()):
        try:
            li, col = (int(x) for x in str(key).split(":"))
        except ValueError:
            continue
        if isinstance(s, dict):
            slots[(li, col)] = s
    live = live if isinstance(live, dict) else {}
    playing = {}
    for k, v in ((live.get("transport") or {}).get("playing") or {}).items():
        cell = v.get("cell") if isinstance(v, dict) else None
        try:
            if cell and int(cell[0]) == deck:
                playing[int(k)] = int(cell[1])
        except (TypeError, ValueError, IndexError):
            continue
    bpm = (live.get("clock") or {}).get("bpm")
    return layers, slots, deck, playing, bpm


def _kind(slot):
    cid = str((slot.get("clip") or {}).get("id") or "")
    if cid.startswith("model:"):
        return "model"
    if isinstance(slot.get("gen"), dict):
        return "generator"
    return "loop"


def _what(slot):
    k = _kind(slot)
    n = _name(slot.get("name") or (slot.get("clip") or {}).get("name"))
    return f"3D model {n}" if k == "model" else f'generator "{n}"' if k == "generator" else f'loop "{n}"'


def build(structure_json, live, mode="do", target="live", check=None, lines_only=False):
    """The whole context as text (without the request). `check`: stage.assistant.check_command (the default).
    `lines_only`: just the command lines written for this show (what a larger back end gets beside the full manual)."""
    if check is None:
        from . import assistant as _a
        check = _a.check_command
    layers, slots, deck, playing, bpm = _show(structure_json, live)
    nxt = target == "next"
    out = [HEADER % dict(mode=mode if mode in ("coach", "suggest", "do") else "do"), ""]
    # ---- the show
    out.append("THE SHOW NOW (numbers are exactly what commands use; layers and columns count from 0)")
    order = sorted(range(len(layers)), key=lambda i: (i not in playing, i))[:MAX_LAYERS]
    for i in sorted(order):
        cells = sorted(c for (l, c) in slots if l == i)
        if i in playing and (i, playing[i]) in slots:
            line = f"playing {_what(slots[(i, playing[i])])} (column {playing[i]})"
            rest = [c for c in cells if c != playing[i]]
        else:
            line, rest = "", cells
        ready = "; ".join(f"{_what(slots[(i, c)])} ready in column {c}, not playing" for c in rest[:3])
        fx = ", ".join(_name(e.get("type")) for e in (layers[i].get("effects") or []) if isinstance(e, dict))
        text = "; ".join(x for x in (line, ready) if x) or "empty"
        out.append(f"- layer {i}: {text}" + (f"; effects: {fx}" if fx else ""))
    if not playing:
        out.append("- nothing is playing")
    facing = (live.get("mapping") or {}).get("facing") if isinstance(live, dict) and isinstance(live.get("mapping"), dict) else None
    if isinstance(facing, str) and facing:
        out.append(f"- in the room: {facing[:300]}. Faces and hands stay towards the audience")
    look = (live.get("mapping") or {}).get("wall_look") if isinstance(live, dict) and isinstance(live.get("mapping"), dict) else None
    if look in _looks.LOOKS and look != "off":
        out.append(f"- on the wall: the look {_looks.LOOKS[look].label}")
    if isinstance(bpm, (int, float)) and not isinstance(bpm, bool):
        out.append(f"- tempo {round(float(bpm)):d}")
    if mode == "coach":
        out += ["", "This is a question: answer it in `say`. commands must be [].", "", "EXAMPLE",
                "request: What is playing?", _j(dict(mode="coach", say="I will say what the list above shows.", commands=[])).replace('"commands":[]', '"commands":[]')]
        return "\n".join(out) + "\n"

    # ---- what can be done now, one whole command a line
    lines = []                                             # (label, command, hint)

    def offer(label, c, hint=""):
        try:
            clean = check(c)
        except Exception:
            return None
        if c.get("cmd") != "driver_add":           # a driver's spec is kept short as written (the validator fills in the rest)
            c = clean
        lines.append((label, c, hint))
        return c

    mapped = live.get("mapping") if isinstance(live.get("mapping"), dict) else {}
    looks = any(isinstance(o, dict) and o.get("surfaces") for o in mapped.get("outputs") or [])      # a mapped room: the ready-made looks (stage.mapping.wall_looks), first, or a small model does not find them
    if looks:
        for name, look in _looks.LOOKS.items():
            offer(f"wall look {look.label}", dict(cmd="cue_look" if nxt else "wall_look", name=name), look.hint)
    on = [i for i in sorted(playing) if (i, playing[i]) in slots and i < len(layers)][:MAX_LAYERS]
    names = {i: f"layer {i} ({_what(slots[(i, playing[i])])})" for i in on}
    for i in on:
        offer(f"opacity of {names[i]}", dict(cmd="set", path=f"layer/{i}/opacity", value=1.0), "0 to 1")
    for i in on[:3]:
        offer(f"blend of {names[i]}", dict(cmd="layer_set", layer=i, blend="add"), "alpha, add, screen or multiply")
    if not nxt and isinstance(bpm, (int, float)):
        offer("tempo", dict(cmd="bpm", value=float(round(bpm))), "beats a minute")
    ready = [(l, c) for (l, c) in sorted(slots) if playing.get(l) != c][:MAX_READY]
    for (l, c) in ready:
        if nxt:
            offer(f"cue {_what(slots[(l, c)])} into PREVIEW", dict(cmd="cue_cell", deck=deck, layer=l, column=c), "the operator presses GO")
        else:
            offer(f"launch {_what(slots[(l, c)])}", dict(cmd="launch_cell", deck=deck, layer=l, column=c))
    cols = sorted({c for (_, c) in slots})
    if cols:
        offer("cue a whole column into PREVIEW" + ("" if nxt else " (ready for the next change)"), dict(cmd="cue_column", deck=deck, column=cols[-1]),
              "columns with clips: " + ", ".join(str(c) for c in cols[:8]) + "; the operator presses GO")
    if not nxt:
        for i in on[:3]:
            offer(f"stop {names[i]}", dict(cmd="stop_layer", layer=i))
    for n, i in enumerate(on[:3]):
        offer(f"add an effect to {names[i]}", dict(cmd="fx_add", target=f"layer/{i}", type="kaleidoscope"),
              ", ".join(FX_TYPES) if n == 0 else "the same list")
    n_fx = 0
    for i in sorted(range(len(layers)), key=lambda i: (i not in playing, i)):
        for j, e in enumerate(layers[i].get("effects") or []):
            if n_fx >= MAX_FX or not isinstance(e, dict):
                break
            kind = _name(e.get("type"))
            params = e.get("params") if isinstance(e.get("params"), dict) else {}
            ctl = "mix" if "mix" in params else "amount" if "amount" in params else next(iter(params), None)
            if ctl is not None:
                offer(f"strength of the {kind} on layer {i}", dict(cmd="set", path=f"layer/{i}/fx/{j}/{ctl}", value=0.5), "0 to 1")
            offer(f"remove the {kind} on layer {i}", dict(cmd="fx_remove", target=f"layer/{i}", index=j))
            n_fx += 1
    first = {}                                             # kind -> (layer, column) of the first playing clip of that kind
    for i in on:
        first.setdefault(_kind(slots[(i, playing[i])]), (i, playing[i]))
    if "model" in first:
        l, c = first["model"]
        have = slots[(l, c)].get("gen") or {}
        fly = have.get("fly") if isinstance(have, dict) else None
        fly = fly.get("base") if isinstance(fly, dict) else fly      # a control is {base, drivers} in the structure
        v = (live.get("values") or {}).get(f"clip/{deck}/{l}/{c}/gen/fly") if isinstance(live.get("values"), dict) else None
        fly = v if isinstance(v, (int, float)) else fly              # the live value, when the packet carries it
        cid = (slots[(l, c)].get("clip") or {}).get("id") if isinstance(slots[(l, c)].get("clip"), dict) else None
        health = live.get("health") if isinstance(live.get("health"), dict) else {}
        seen = any(isinstance(f, dict) and f.get("clip_id") == cid for f in (health.get("flying") or []) if cid)
        flown = seen or (isinstance(fly, (int, float)) and not isinstance(fly, bool) and fly >= 0.5)   # the renderer says so, or the switch
        for ctl, v, label, hint in (FLY_CTLS if flown else MODEL_CTLS):
            if ctl in have:
                offer(label, dict(cmd="set", path=f"clip/{deck}/{l}/{c}/gen/{ctl}", value=v), hint)
    if "generator" in first:
        l, c = first["generator"]
        have = [k for k in (slots[(l, c)].get("gen") or {}) if k not in ("fly",)][:3]
        for ctl in have[:2]:
            offer(f"{ctl} of the {_what(slots[(l, c)])}", dict(cmd="set", path=f"clip/{deck}/{l}/{c}/gen/{ctl}", value=0.5))
    if "loop" in first:
        l, c = first["loop"]
        offer(f"speed of the {_what(slots[(l, c)])}", dict(cmd="set", path=f"clip/{deck}/{l}/{c}/speed", value=1.0), "1 is normal, 0.5 half speed, 2 double")
    pulse = None
    if "model" in first and "size" in (slots[first["model"]].get("gen") or {}):
        pulse = f"clip/{deck}/{first['model'][0]}/{first['model'][1]}/gen/size"
    elif on:
        pulse = f"clip/{deck}/{on[0]}/{playing[on[0]]}/scale"
    if pulse:
        offer("pulse on the kick drum", dict(cmd="driver_add", path=pulse, spec=dict(kind="trigger", source="kick", amount=0.5)),
              "source kick, snare or hat")
    if on:
        offer("slow repeating sweep of a value", dict(cmd="driver_add", path=f"layer/{on[0]}/opacity",
                                                     spec=dict(kind="lfo", mode="range", lo=0.3, hi=1.0, rate_beats=8, shape="sine")),
              "any path above; rate_beats is the length of one sweep")
    out += ["", "EVERY COMMAND YOU CAN USE, written for this show (copy a line, change only the numbers)"]
    if nxt:
        out.append("Your commands go to the PREVIEW. Nothing on the output changes until the operator presses GO: you cannot launch, stop or change the tempo here.")
    elif mode == "suggest":
        out.append("Nothing happens until the operator presses Apply.")
    if looks:
        out.append("What the whole wall shows, a mood, a picture, patterns, eyes, hands or a place: that is one wall look and nothing else. Loops and effects only when the request names them.")
    width = min(max((len(l) for l, _, _ in lines), default=0), 46)
    if lines_only:
        return "\n".join(f"{(label + ':').ljust(width + 1)} {_j(c)}" + (f"   ({hint})" if hint else "") for label, c, hint in lines) + "\n"
    for label, c, hint in lines:
        out.append(f"{(label + ':').ljust(width + 1)} {_j(c)}" + (f"   ({hint})" if hint else ""))
    if not lines:
        out.append("(nothing can be changed yet: the grid is empty. Say so, with commands [].)")

    # ---- three worked examples from this show: a change, no change, another change
    def find(test):
        return next(((l, c) for l, c, _ in lines if test(c)), None)
    ex = []
    op = find(lambda c: c.get("cmd") == "set" and str(c.get("path", "")).endswith("/opacity"))
    if op:
        ex.append((f"Make {op[0].split('of ', 1)[-1]} barely visible.", "Dimmed.", [dict(op[1], value=0.15)]))
    ex.append(("Lovely, leave it as it is.", "Holding.", []))
    eye = find(lambda c: c.get("cmd") in ("cue_look", "wall_look") and c.get("name") == "eye")
    if eye:
        ex.append(("Let me see the eye.", "The eye is ready." if nxt else "Here is the eye.", [eye[1]]))
    fxl = find(lambda c: c.get("cmd") == "fx_add")
    if fxl:
        ex.append((f"Give {fxl[0].split('to ', 1)[-1]} a glow.", "Glow on.", [dict(fxl[1], type="glow")]))
    for req, say, cmds in (("Hold it there.", "Holding.", []), ("No changes for now.", "Leaving it.", [])):
        if len(ex) < 3 and not lines:
            ex.append((req, say, cmds))
    if len(ex) < 3:
        any_line = lines[0] if lines else None
        if any_line:
            ex.append((any_line[0].capitalize() + ", please.", "Done.", [any_line[1]]))
    out += ["", "EXAMPLES"]
    for req, say, cmds in ex[:3]:
        good = []
        for c in cmds:
            try:
                check(c)
                good.append(c)
            except Exception:
                pass
        out += ["request: " + req, _j(dict(mode=mode, say=say, commands=good))]
    return "\n".join(out) + "\n"
